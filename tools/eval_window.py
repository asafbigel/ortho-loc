"""Search-window sweep on GPU: how large can the prior be before single-shot FFT stops locking on?

For every frame and every radius R: prior centre = GT + U(-f*R, f*R)^2 (f = --pos-frac, 2/3 -> R=30 gives the
standard +-20 m), yaw = GT + U(-yaw_err, yaw_err), yaw search +-yaw_range (>=180 = full circle).
Coarse: memory-bounded FFT over the whole window (map spectrum once, yaw chunks, running max/argmax over yaw),
NMS peaks; fine: match.search_many on the top-k (same as match.localize, rank = coarse + fine score).
Also records the rank of the first coarse peak within 2 m / 5 deg of GT (multi-hypothesis headroom).
Areas: toronto_full (train/val only; test never read) | tum (zero-shot). Writes runs_local/<name>.json.
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import bev as bevmod, match  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--area", default="toronto_full", choices=["toronto_full", "tum"])
ap.add_argument("--split", default="val", choices=["train", "val"])
ap.add_argument("--n", type=int, default=0, help="evenly spaced subsample (0 = all frames)")
ap.add_argument("--radii", default="30,50,100,200,400")
ap.add_argument("--pos-frac", type=float, default=2 / 3)
ap.add_argument("--yaw-err", type=float, default=15.0)
ap.add_argument("--yaw-range", type=float, default=20.0)
ap.add_argument("--coarse-res", type=float, default=0, help="0 = auto (0.5 m up to R=200, else 1.0 m)")
ap.add_argument("--yaw-step", type=float, default=2.0)
ap.add_argument("--variant", default="seg")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--k-rank", type=int, default=20, help="coarse peaks kept for the GT-rank statistic")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--budget-mb", type=float, default=700)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--name", required=True)
ap.add_argument("--check", action="store_true", help="compare coarse search against match.search on R<=50")
a = ap.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
COARSE_W = (3.0, 1.0, 0.0)
FINE_W = (1.0, 1.0, 0.0)

if a.area == "tum":
    from ortholoc import tum
    FR = tum.all_frames()
    keys = list(FR["ts"])
    load = tum.load_frame
else:
    from ortholoc import scans
    FR = scans.all_frames()
    keys = [t for t, s in zip(FR["ts"], FR["split"]) if int(s) == (a.split == "val")]
    load = scans.load_frame
if a.n:
    keys = [keys[i] for i in np.linspace(0, len(keys) - 1, a.n).round().astype(int)]
radii = [float(r) for r in a.radii.split(",")]
cres = lambda R: a.coarse_res or (0.5 if R <= 200 else 1.0)
class GpuCrop:
    """Full map stays in host RAM (Toronto 0.25 m is ~1.5 GB); only the per-frame window goes to the GPU."""

    def __init__(self, m):
        self.m, self.res, self.x0, self.y1 = m, m.res, m.x0, m.y1
        self.L = torch.empty(0, device=dev)  # match.* read maps.L.device

    def window(self, cx, cy, half):
        w, x0, y1 = self.m.window(cx, cy, half)
        return w.to(dev, non_blocking=True), x0, y1


MAPS = {res: GpuCrop(match.MapLayers.load(a.variant, res, "cpu", area=a.area)) for res in {cres(R) for R in radii} | {0.25}}
bbox = json.loads((ROOT / "data" / a.area / "layers_meta.json").read_text())["bbox_local"]


def coarse(m, B, prior: match.Prior, w, kpk):
    """Same geometry as match.search, but memory-bounded; returns peaks list [(x,y,yaw,score)] (NMS 8 m)."""
    B = B * (1000.0 / B.flatten(1).sum(1).clamp_min(20))[:, None, None]
    n = B.shape[-1]
    nh = n // 2
    Mw, wx0, wy1 = m.window(prior.x, prior.y, prior.radius + bevmod.R_MAX)
    ny = max(1, int(round(2 * prior.yaw_range / math.radians(a.yaw_step))))
    if prior.yaw_range >= math.pi - 1e-6:
        yaws = prior.yaw + torch.arange(ny, device=dev) * (2 * math.pi / ny)
    else:
        yaws = prior.yaw + torch.linspace(-prior.yaw_range, prior.yaw_range, ny + 1, device=dev)
    C, P, Q = Mw.shape
    FM = torch.fft.rfft2(Mw * torch.tensor(w, device=dev)[:, None, None], s=(P, Q))
    per = (C + 1) * P * (Q // 2 + 1) * 8 + 2 * P * Q * 4
    chunk = max(1, int(a.budget_mb * 2**20 // per))
    k = int(round(prior.radius / m.res))
    cpix = (Q - n + 1) // 2
    off = max(cpix - k, 0)
    best = arg = None
    for i in range(0, len(yaws), chunk):
        Sy = match.rotate_bev(B, yaws[i:i + chunk])
        V = torch.fft.irfft2((FM[None] * torch.fft.rfft2(Sy, s=(P, Q)).conj()).sum(1), s=(P, Q))[:, : P - n + 1, : Q - n + 1]
        V = V[:, off:cpix + k + 1, off:cpix + k + 1]
        bm, am = V.max(0)
        if best is None:
            best, arg = bm, am + i
        else:
            upd = bm > best
            best = torch.where(upd, bm, best)
            arg = torch.where(upd, am + i, arg)
        del V, Sy
    vx0 = wx0 + (off + nh) * m.res
    vy1 = wy1 - (off + nh) * m.res
    r = max(1, int(round(8.0 / m.res)))
    mx = F.max_pool2d(best[None, None], 2 * r + 1, 1, r)[0, 0]
    cand = torch.nonzero(best == mx)
    sc = best[cand[:, 0], cand[:, 1]]
    order = torch.argsort(sc, descending=True)[:kpk]
    cand, sc = cand[order].cpu().numpy(), sc[order].cpu().numpy()
    ya = yaws[arg[cand[:, 0], cand[:, 1]]].cpu().numpy() if len(cand) else []
    return [(vx0 + ci * m.res, vy1 - ri * m.res, float(y), float(s)) for (ri, ci), y, s in zip(cand, ya, sc)]


def prep(ts):
    q = load(ts)
    bevs = {res: torch.from_numpy(bevmod.scan_bev(q["points"], res=res, mark=False)).to(dev) for res in MAPS}
    return q, bevs


def angdiff(a_, b_):
    return abs((math.degrees(a_ - b_) + 180) % 360 - 180)


rng = np.random.default_rng(a.seed)
draws = rng.uniform(-1, 1, (len(keys), len(radii), 3))  # same unit draws for all radii -> nested priors
rows = []
pool = ThreadPoolExecutor(a.workers)
futs = {}
t_all = time.perf_counter()
torch.cuda.reset_peak_memory_stats()
for i, ts in enumerate(keys):
    for j in range(i, min(i + 16, len(keys))):
        if j not in futs:
            futs[j] = pool.submit(prep, keys[j])
    q, bevs = futs.pop(i).result()
    gx, gy = map(float, q["gt_xy"])
    gyaw = float(q["gt_yaw"])
    for ri, R in enumerate(radii):
        d = draws[i, ri]
        full = a.yaw_range >= 180
        pr = match.Prior(gx + d[0] * a.pos_frac * R, gy + d[1] * a.pos_frac * R, R, gyaw + math.radians(d[2] * a.yaw_err),
                         math.pi if full else math.radians(a.yaw_range))
        mc = MAPS[cres(R)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pk = coarse(mc, bevs[mc.res], pr, COARSE_W, max(a.k, a.k_rank))
        torch.cuda.synchronize()
        t_c = time.perf_counter() - t0
        top = pk[: a.k]
        bb = match.search_many(MAPS[0.25], [match.Prior(c[0], c[1], 3.0, c[2], math.radians(3.0)) for c in top], 0.5, FINE_W,
                               bevs[0.25].cpu().numpy())
        ref = sorted([(*b[:3], b[3] + c[3]) for b, c in zip(bb, top)], key=lambda t: -t[3])
        torch.cuda.synchronize()
        t_tot = time.perf_counter() - t0
        x, y, yaw, s = ref[0]
        e, ey = math.hypot(x - gx, y - gy), angdiff(yaw, gyaw)
        rank = next((n for n, c in enumerate(pk) if math.hypot(c[0] - gx, c[1] - gy) < 2.0 and angdiff(c[2], gyaw) < 5), -1)
        rows.append(dict(ts=ts, R=R, err_m=e, err_deg=ey, ok=bool(e < 1 and ey < 5), ok2=bool(e < 2 and ey < 5), gross=bool(e > 5),
                         gt_rank=rank, margin=(ref[0][3] - ref[1][3]) if len(ref) > 1 else None, t_coarse=t_c, t_s=t_tot,
                         coarse_res=mc.res, prior_off_m=math.hypot(d[0], d[1]) * a.pos_frac * R))
        if a.check and R <= 50:
            r0 = match.search(mc, None, pr, a.yaw_step, COARSE_W, bev=bevs[mc.res].cpu().numpy())
            b0 = r0["best"]
            assert math.hypot(b0[0] - pk[0][0], b0[1] - pk[0][1]) < 1e-3 and abs(b0[2] - pk[0][2]) < 1e-6, (b0, pk[0])
    if i % 100 == 0:
        print(i, len(keys), f"{time.perf_counter() - t_all:.0f}s", flush=True)
pool.shutdown()


def summ(rs):
    E = np.array([r["err_m"] for r in rs])
    rk = np.array([r["gt_rank"] for r in rs])
    return dict(n=len(rs), ok_1m5=float(np.mean([r["ok"] for r in rs])), ok_2m5=float(np.mean([r["ok2"] for r in rs])),
                gross_gt5m=float(np.mean(E > 5)), median_err_m=float(np.median(E)),
                gt_in_top1=float(np.mean(rk == 0)), gt_in_top3=float(np.mean((rk >= 0) & (rk < 3))),
                gt_in_top5=float(np.mean((rk >= 0) & (rk < 5))), gt_in_top20=float(np.mean(rk >= 0)),
                median_t_s=float(np.median([r["t_s"] for r in rs[1:]] or [rs[0]["t_s"]])),
                p90_t_s=float(np.percentile([r["t_s"] for r in rs], 90)), coarse_res=rs[0]["coarse_res"])


S = {str(R): summ([r for r in rows if r["R"] == R]) for R in radii}
out = dict(args=vars(a), map_bbox_local=bbox, n_frames=len(keys), wall_s=time.perf_counter() - t_all,
           gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20, gpu=torch.cuda.get_device_name(), summary=S, rows=rows)
(ROOT / "runs_local").mkdir(exist_ok=True)
(ROOT / "runs_local" / f"{a.name}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(dict(name=a.name, wall_s=out["wall_s"], gpu_peak_mb=out["gpu_peak_mb"], summary=S), indent=1))
