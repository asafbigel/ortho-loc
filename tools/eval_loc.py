"""Evaluate ortho localisation on train/val queries with a synthetic prior (never test).

Prior: centre = GT + U(-pos_err, pos_err)^2, yaw = GT + U(-yaw_err, yaw_err); search square radius / yaw range.
Writes runs_local/<name>.json with per-query results and summary.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc import match, scans  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val", choices=["train", "val"])
ap.add_argument("--n", type=int, default=0, help="subsample (0 = all)")
ap.add_argument("--variant", default="seg")
ap.add_argument("--pos-err", type=float, default=20.0)
ap.add_argument("--radius", type=float, default=30.0)
ap.add_argument("--yaw-err", type=float, default=15.0)
ap.add_argument("--yaw-range", type=float, default=20.0)
ap.add_argument("--coarse", default="0.5,2.0,1,1,0", help="res,yawstep,wf,wh,wm")
ap.add_argument("--fine", default="0.25,0.5,0.3,1,0.3")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--rank", default="fine")
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--name", default=None)
ap.add_argument("--area", default=None, help="data/<area> map (default data/toronto)")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)


def stage(spec):
    v = [float(t) for t in spec.split(",")]
    return (match.MapLayers.load(a.variant, v[0], a.device, area=a.area), v[1], tuple(v[2:5]))


stages = [stage(a.coarse)] + ([stage(a.fine)] if a.fine else [])
keys = scans.list_queries(a.split)
if a.n:
    keys = keys[:: max(1, len(keys) // a.n)][: a.n]
rng = np.random.default_rng(a.seed)
rows = []
for ts in keys:
    q = scans.load_query(a.split, ts)
    gx, gy = q["gt_xy"]; gyaw = q["gt_yaw"]
    dx, dy = rng.uniform(-a.pos_err, a.pos_err, 2)
    dyaw = math.radians(rng.uniform(-a.yaw_err, a.yaw_err))
    full = a.yaw_range >= 180
    pr = match.Prior(gx + dx, gy + dy, a.radius, gyaw + dyaw, math.pi if full else math.radians(a.yaw_range))
    t = time.perf_counter()
    r = match.localize(q["points"], pr, stages, k=a.k, rank=a.rank, alpha=a.alpha)
    if a.device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t
    x, y, yaw = r["pose"]
    e = math.hypot(x - gx, y - gy); ey = abs((math.degrees(yaw - gyaw) + 180) % 360 - 180)
    rows.append(dict(ts=ts, err_m=e, err_deg=ey, dx=x - gx, dy=y - gy, margin=r["margin"], score=r["score"], t_s=dt,
                     ok=bool(e < 1 and ey < 5), ok2=bool(e < 2 and ey < 5)))
E = np.array([r["err_m"] for r in rows])
summ = dict(n=len(rows), success_1m5deg=int(sum(r["ok"] for r in rows)), success_2m5deg=int(sum(r["ok2"] for r in rows)),
            gross_gt5m=int((E > 5).sum()), median_err_m=float(np.median(E)),
            median_err_ok_m=float(np.median(E[E < 5])) if (E < 5).any() else None,
            bias_ok=[float(np.median([r["dx"] for r in rows if r["err_m"] < 5] or [0])), float(np.median([r["dy"] for r in rows if r["err_m"] < 5] or [0]))],
            median_t_s=float(np.median([r["t_s"] for r in rows[1:]] or [rows[0]["t_s"]])))
print(json.dumps(dict(args=vars(a), **summ)))
if a.name:
    out = Path(__file__).resolve().parents[1] / "runs_local"
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(dict(args=vars(a), summary=summ, rows=rows), indent=1))
