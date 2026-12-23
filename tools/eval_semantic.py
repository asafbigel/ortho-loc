"""Controlled comparison of the semantic multi-channel variants against the existing Ortho-Loc pipeline.

Every configuration runs on the SAME frames (evenly spaced --n, as tools/cache_lidar_seg.py) and the SAME priors
(eval_window protocol: centre = GT + U(+-2/3 R)^2, yaw = GT + U(+-15 deg), search +-20 deg, seed 1; R = 30 m).
Coarse FFT at 0.5 m over the prior (memory-bounded, eval_window.coarse) -> top-5 NMS peaks -> fine search_many at
0.25 m (radius 3 m, +-3 deg), rank = coarse + fine score. Weights are fixed defaults (not tuned).

Configurations (map variant x scan BEV):
  1   geo  x seg       existing method (fine-tuned UNet layers, geometric scan BEV)
  2   geo  x oem       aerial model swap only (pretrained OEM SegFormer, legacy layer format)
  3   sem  x segsem3   LiDAR segmentation only (pretrained LiDAR model, existing aerial seg as building/tree)
  4   sem  x oemsem3 / oemsem5   semantic on both sides
  5a  geo  x als       ALS oracle map, geometric scan
  5b  sem  x alssem3   ALS oracle map, semantic scan (isolates the LiDAR-segmentation + matcher error)
  6   edge x segedge / oemedge / alsedge   edge-only maps (roof / crown outlines) vs. edge scan BEV
Scan sources sem[<model>__<imode>] come from the cache (data/<area>/lidar_seg); "noconf" = no uncertainty weighting.
Timing: t_bev (scan BEV, CPU), t_match (coarse + fine, GPU, synchronised), LiDAR segmentation time from the cache
timing.json (per-frame median). GPU peak = max allocated during matching (maps are cropped per frame, host-resident).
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
from ortholoc import bev as bevmod, match, semantic as sem  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--area", default="toronto_full", choices=["toronto_full", "tum"])
ap.add_argument("--split", default="val", choices=["train", "val"])
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--R", type=float, default=30.0)
ap.add_argument("--pos-frac", type=float, default=2 / 3)
ap.add_argument("--yaw-err", type=float, default=15.0)
ap.add_argument("--yaw-range", type=float, default=20.0)
ap.add_argument("--coarse-res", type=float, default=0.5)
ap.add_argument("--yaw-step", type=float, default=2.0)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--k-rank", type=int, default=20)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--budget-mb", type=float, default=700)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--sources", default="", help="comma list model__imode (default: all cached for the area)")
ap.add_argument("--primary", default="losc_kitti", help="model for the noconf ablation")
ap.add_argument("--only", default="", help="comma list of config-name prefixes to run")
ap.add_argument("--limit", type=int, default=0, help="debug: only the first L of the --n frames")
ap.add_argument("--name", required=True)
a = ap.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
GEO_CW, GEO_FW = (3.0, 1.0, 0.0), (1.0, 1.0, 0.0)

if a.area == "tum":
    from ortholoc import tum
    keys = list(tum.all_frames()["ts"])
    load = tum.load_frame
else:
    from ortholoc import scans
    FR = scans.all_frames()
    keys = [t for t, s in zip(FR["ts"], FR["split"]) if int(s) == (a.split == "val")]
    load = scans.load_frame
if a.n:
    keys = [keys[i] for i in np.linspace(0, len(keys) - 1, a.n).round().astype(int)]
KEYS_N = len(keys)
if a.limit:
    keys = keys[: a.limit]

SEGD = ROOT / "data" / a.area / "lidar_seg"
sources = a.sources.split(",") if a.sources else sorted(p.name for p in SEGD.iterdir() if (p / "timing.json").exists())
SEG_T = {s: json.loads((SEGD / s / "timing.json").read_text()) for s in sources if (SEGD / s / "timing.json").exists()}
for s in sources:
    assert all((SEGD / s / f"{ts}.npz").exists() for ts in keys), f"cache incomplete: {s}"

# (name, map variant, scan source or "geo", chset, use_conf)
CONFIGS = [("1_geo_seg", "seg", "geo", None, True), ("2_geo_oem", "oem", "geo", None, True),
           ("5a_geo_als", "als", "geo", None, True)]
for s in sources:
    CONFIGS += [(f"3_sem3_seg[{s}]", "segsem3", s, "sem3", True), (f"4_sem3_oem[{s}]", "oemsem3", s, "sem3", True),
                (f"4_sem5_oem[{s}]", "oemsem5", s, "sem5", True), (f"5b_sem3_als[{s}]", "alssem3", s, "sem3", True)]
    # post-hoc hybrid (chosen after seeing sem5 = fewest gross, sem3 = best fine accuracy): coarse sem5, fine sem3
    CONFIGS += [(f"4_sem5c3f_oem[{s}]", "oemsem5/oemsem3", s, "sem5/sem3", True)]
    CONFIGS += [(f"6_edge_{v[:-4]}[{s}]", v, s, "edge2", True) for v in ("segedge", "oemedge", "alsedge")]
    if s.startswith(a.primary):
        CONFIGS += [(f"4_sem3_oem[{s},noconf]", "oemsem3", s, "sem3", False), (f"5b_sem3_als[{s},noconf]", "alssem3", s, "sem3", False)]
if a.only:
    CONFIGS = [c for c in CONFIGS if any(c[0].startswith(p) for p in a.only.split(","))]
print(len(keys), "frames;", len(CONFIGS), "configs:", [c[0] for c in CONFIGS], flush=True)


class GpuCrop:
    def __init__(self, m):
        self.m, self.res, self.x0, self.y1 = m, m.res, m.x0, m.y1
        self.L = torch.empty(0, device=dev)

    def window(self, cx, cy, half):
        w, x0, y1 = self.m.window(cx, cy, half)
        return w.to(dev, non_blocking=True), x0, y1


RESS = (a.coarse_res, 0.25)
def split2(x):
    return (x.split("/") + x.split("/"))[:2] if isinstance(x, str) else (x, x)


MAPS = {(v, r): GpuCrop(match.MapLayers.load(v, r, "cpu", area=a.area)) for c in CONFIGS for v in set(split2(c[1])) for r in RESS}
print("maps loaded", flush=True)


def coarse(m, B, prior, w, kpk):
    """Memory-bounded single-shot FFT over the prior window (identical to tools/eval_window.coarse)."""
    B = B * (1000.0 / B.flatten(1).sum(1).clamp_min(20))[:, None, None]
    n = B.shape[-1]
    nh = n // 2
    Mw, wx0, wy1 = m.window(prior.x, prior.y, prior.radius + bevmod.R_MAX)
    ny = max(1, int(round(2 * prior.yaw_range / math.radians(a.yaw_step))))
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


SCANS = sorted({(c[2], ch, c[4]) for c in CONFIGS for ch in set(split2(c[3]))}, key=str)


def prep(ts):
    q = load(ts)
    p = q["points"]
    out, tb = {}, {}
    g_all = None
    for src, chset, conf in SCANS:
        t0 = time.perf_counter()
        if src == "geo":
            out[(src, chset, conf)] = {r: bevmod.scan_bev(p, res=r, mark=False) for r in RESS}
        else:
            z = np.load(SEGD / src / f"{ts}.npz")
            pk = p[z["keep"]]
            if g_all is None:
                g_all = bevmod.ground_height(p[:, :3])
            out[(src, chset, conf)] = {r: sem.scan_bev_sem(pk, z["p"], chset, res=r, ground=g_all[z["keep"]], use_conf=conf)
                                       for r in RESS}
        tb[(src, chset, conf)] = (time.perf_counter() - t0) / len(RESS)
    return q, out, tb


def angdiff(a_, b_):
    return abs((math.degrees(a_ - b_) + 180) % 360 - 180)


rng = np.random.default_rng(a.seed)
draws = rng.uniform(-1, 1, (KEYS_N, 1, 3))
rows = {c[0]: [] for c in CONFIGS}
peak = {c[0]: 0.0 for c in CONFIGS}
pool = ThreadPoolExecutor(a.workers)
futs = {}
t_all = time.perf_counter()
for i, ts in enumerate(keys):
    for j in range(i, min(i + 12, len(keys))):
        if j not in futs:
            futs[j] = pool.submit(prep, keys[j])
    q, bevs, tb = futs.pop(i).result()
    gx, gy = map(float, q["gt_xy"])
    gyaw = float(q["gt_yaw"])
    d = draws[i, 0]
    pr = match.Prior(gx + d[0] * a.pos_frac * a.R, gy + d[1] * a.pos_frac * a.R, a.R, gyaw + math.radians(d[2] * a.yaw_err),
                     math.radians(a.yaw_range))
    for name, var, src, chset, conf in CONFIGS:
        (vc, vf), (cc, cf) = split2(var), split2(chset)
        cw, fw = (GEO_CW, GEO_FW) if src == "geo" else (sem.COARSE_W[cc], sem.FINE_W[cf])
        Bc = torch.from_numpy(bevs[(src, cc, conf)][a.coarse_res]).to(dev)
        Bf = bevs[(src, cf, conf)][0.25]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pk = coarse(MAPS[(vc, a.coarse_res)], Bc, pr, cw, max(a.k, a.k_rank))
        top = pk[: a.k]
        bb = match.search_many(MAPS[(vf, 0.25)], [match.Prior(c[0], c[1], 3.0, c[2], math.radians(3.0)) for c in top], 0.5, fw, Bf)
        ref = sorted([(*b[:3], b[3] + c[3]) for b, c in zip(bb, top)], key=lambda t: -t[3])
        torch.cuda.synchronize()
        t_m = time.perf_counter() - t0
        peak[name] = max(peak[name], torch.cuda.max_memory_allocated() / 2**20)
        x, y, yaw, _ = ref[0]
        e, ey = math.hypot(x - gx, y - gy), angdiff(yaw, gyaw)
        rank = next((n for n, c in enumerate(pk) if math.hypot(c[0] - gx, c[1] - gy) < 2.0 and angdiff(c[2], gyaw) < 5), -1)
        rows[name].append(dict(ts=ts, dx=x - gx, dy=y - gy, dyaw=math.degrees(yaw - gyaw), err_m=e, err_deg=ey, ok=bool(e < 1 and ey < 5), ok2=bool(e < 2 and ey < 5), gross=bool(e > 5),
                               gt_rank=rank, t_match=t_m, t_bev=sum(tb[(src, ch, conf)] for ch in set(split2(chset)))))
    if i % 50 == 0:
        print(i, len(keys), f"{time.perf_counter() - t_all:.0f}s", flush=True)
pool.shutdown()


def summ(name, src, rs):
    E = np.array([r["err_m"] for r in rs])
    rk = np.array([r["gt_rank"] for r in rs])
    ok = np.array([r["ok"] for r in rs])
    seg = SEG_T[src]["t_total_median"] if src in SEG_T else 0.0
    tm = float(np.median([r["t_match"] for r in rs[1:]]))
    tb = float(np.median([r["t_bev"] for r in rs]))
    return dict(n=len(rs), ok_1m5=float(ok.mean()), ok_2m5=float(np.mean([r["ok2"] for r in rs])), gross_gt5m=float(np.mean(E > 5)),
                median_err_m=float(np.median(E)), median_err_ok_m=float(np.median(E[ok])) if ok.any() else None,
                gt_in_top1=float(np.mean(rk == 0)), gt_in_top5=float(np.mean((rk >= 0) & (rk < 5))), gt_in_top20=float(np.mean(rk >= 0)),
                t_seg_s=seg, t_bev_s=tb, t_match_s=tm, t_total_s=seg + tb + tm, gpu_peak_match_mb=peak[name],
                gpu_peak_seg_mb=SEG_T[src]["gpu_peak_mb"] if src in SEG_T else 0.0)


S = {c[0]: dict(variant=c[1], scan=c[2], chset=c[3], use_conf=c[4], **summ(c[0], c[2], rows[c[0]])) for c in CONFIGS}
out = dict(args=vars(a), n_frames=len(keys), wall_s=time.perf_counter() - t_all, gpu=torch.cuda.get_device_name(),
           weights=dict(geo=[GEO_CW, GEO_FW], sem_coarse=sem.COARSE_W, sem_fine=sem.FINE_W), summary=S, rows=rows)
(ROOT / "runs_local").mkdir(exist_ok=True)
(ROOT / "runs_local" / f"{a.name}.json").write_text(json.dumps(out, indent=1))
for k, v in S.items():
    print(f"{k:38s} ok1={v['ok_1m5']:.3f} ok2={v['ok_2m5']:.3f} gross={v['gross_gt5m']:.3f} med={v['median_err_m']:.2f} "
          f"top5={v['gt_in_top5']:.3f} seg={v['t_seg_s']:.2f}s bev={v['t_bev_s']:.3f}s match={v['t_match_s']:.3f}s")
