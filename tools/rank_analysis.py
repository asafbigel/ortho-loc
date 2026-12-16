"""Where is the true pose when the ortho FFT is wrong? (train/val only; same priors as the NDT runs).

Per frame: coarse volume (0.5 m, 2 deg) inside the prior; rank of the GT cell in the max-over-yaw surface,
rank of the first NMS peak near GT (coarse), and rank of the first near-GT candidate after the fine stage
(k=K candidates, rank='sum' like the deployed config). Writes results/rank_<split>.json.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import match, scans, bev as bevmod  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val", choices=["val", "train"])
ap.add_argument("--k", type=int, default=30)
ap.add_argument("--n", type=int, default=0)
a = ap.parse_args()
src = {"val": "results/full_val_allframes_p20r30.json", "train": "results/train_src_p20r30.json"}[a.split]
rows = json.loads((ROOT / src).read_text())["rows"]
if a.n:
    rows = rows[:a.n]
FULL = {r: match.MapLayers.load("seg", r, "cpu", area="toronto_full") for r in (0.5, 0.25)}
NEU = {r: m.neutral().cuda() for r, m in FULL.items()}


def crop_stages(p):
    """GPU holds only a crop around the prior (the full map does not fit next to the UI server)."""
    st = []
    for r, ys, w in ((0.5, 2.0, (3.0, 1.0, 0.0)), (0.25, 0.5, (1.0, 1.0, 0.0))):
        c, x0, y1 = FULL[r].window(p["x"], p["y"], p["radius"] + bevmod.R_MAX + 12)
        m = match.MapLayers(c.cuda(), r, x0, y1)
        m._neutral = NEU[r]
        st.append((m, ys, w))
    return st
wrap = lambda d: abs((d + 180) % 360 - 180)
near = lambda c, gx, gy, gyaw, pm: math.hypot(c[0] - gx, c[1] - gy) < pm and wrap(math.degrees(c[2]) - gyaw) < 5
out = []
t0 = time.time()
for i, r in enumerate(rows):
    q = scans.load_frame(r["ts"])
    p, g = r["prior"], r["gt"]
    gx, gy, gyaw = g["x"], g["y"], g["yaw_deg"]
    pr = match.Prior(p["x"], p["y"], p["radius"], math.radians(p["yaw_deg"]), math.radians(p["yaw_range_deg"]))
    res = match.localize(q["points"], pr, crop_stages(p), k=a.k, rank="sum", alpha=1.0)
    C = res["coarse"]; V = C["volume"]
    S = V.max(0).values if torch.is_tensor(V) else torch.from_numpy(V).max(0).values
    ci = int(round((gx - C["x0"]) / C["res"])); ri = int(round((C["y1"] - gy) / C["res"]))
    inside = 0 <= ri < S.shape[0] and 0 <= ci < S.shape[1]
    yaws = np.degrees(C["yaws"].cpu().numpy() if torch.is_tensor(C["yaws"]) else C["yaws"])
    yi = int(np.argmin([wrap(y - gyaw) for y in yaws]))
    if inside:
        sg = float(S[ri, ci]); s_gtyaw = float(V[yi, ri, ci])
        # best cell within 1 m of GT (sub-cell / map-warp tolerance), max over yaw
        k1 = 2
        loc = S[max(ri - k1, 0):ri + k1 + 1, max(ci - k1, 0):ci + k1 + 1].max()
        sg1 = float(loc)
        cell_rank = int((S > sg1).sum()) + 1
        n_cells = int(S.numel())
        smax = float(S.max())
    else:
        sg = s_gtyaw = sg1 = smax = None; cell_rank = None; n_cells = int(S.numel())
    pk = match.peaks(C, k=a.k)
    peak_rank = next((j + 1 for j, c in enumerate(pk) if near(c, gx, gy, gyaw, 3.0)), None)
    pk3 = match.peaks(C, k=200, nms_m=3.0)
    peak3_rank = next((j + 1 for j, c in enumerate(pk3) if near(c, gx, gy, gyaw, 2.0)), None)
    fin = res["candidates"]
    fin_rank = next((j + 1 for j, c in enumerate(fin) if near(c, gx, gy, gyaw, 2.0)), None)
    out.append(dict(ts=r["ts"], gt_in_window=inside, cell_rank=cell_rank, n_cells=n_cells, n_yaw=len(yaws),
                    s_best=smax, s_gt1m=sg1, s_gt=sg, s_gt_gtyaw=s_gtyaw, peak_rank=peak_rank, n_peaks=len(pk), peak3_rank=peak3_rank, n_peaks3=len(pk3),
                    fin_rank=fin_rank, n_fin=len(fin),
                    top=[[float(c[0] - gx), float(c[1] - gy), float(wrap(math.degrees(c[2]) - gyaw)), float(c[3]), float(c[4])] for c in fin[:5]]))
    if i % 300 == 0:
        print(i, len(rows), f"{time.time() - t0:.0f}s", flush=True)
(ROOT / f"results/rank_{a.split}.json").write_text(json.dumps(dict(args=vars(a), src=src, rows=out)))
print("done", len(out), f"{time.time() - t0:.0f}s")
