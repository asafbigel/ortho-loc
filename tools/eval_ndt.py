"""Ortho FFT init -> 3D NDT refinement against the ALS map (train+val maps only; test never read).

Phase 1 (GPU): re-run the ortho localiser with the exact priors of a previous all-frames run and keep
               the 5 refined candidates and the 5 coarse-only peaks.
Phase 2 (CPU, multiprocess): NDT (ndt_multi definition: voxel Gaussians >=6 pts, eig floor 0.04,
               Newton + step halving, coarse->fine cells) from several initialisations:
  ortho      ortho pose only (no NDT)
  ndt1       NDT from the ortho best pose
  ndt5       NDT from all 5 refined ortho candidates, keep max NDT score
  ndt5c      NDT from the 5 coarse-only peaks (no fine FFT stage), keep max NDT score
  prior      NDT alone from the prior centre / prior yaw (control)
  gt         NDT from the GT pose (basin / map-bias sanity check)
Writes results/<name>.json.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import scans  # noqa: E402
from ortholoc.frames import PREP  # noqa: E402

NDT_SRC = Path("/home/asafb2/Documents/ChatGPT/New project/research_continuation/approved_study_20261102/"
               "final_evaluation/20261202T034702Z-nopr-global-loc-8c85fec9/ndt_multi.py")
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="results/full_val_allframes_p20r30.json")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--sizes", default="3,1.5")
ap.add_argument("--iters", type=int, default=15)
ap.add_argument("--sample", type=int, default=4000)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--cands", default=None, help="reuse phase-1 output (json)")
ap.add_argument("--name", default="ndt_val_allframes")
a = ap.parse_args()
SIZES = tuple(float(s) for s in a.sizes.split(","))

spec = importlib.util.spec_from_file_location("ndt_multi", NDT_SRC)
NM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NM)


def phase1(rows):
    import torch
    from ortholoc import match, bev as bevmod
    dev = "cuda"
    L = lambda r: match.MapLayers.load("seg", r, dev, area="toronto_full")
    stages = [(L(0.5), 2.0, (3.0, 1.0, 0.0)), (L(0.25), 0.5, (1.0, 1.0, 0.0))]
    out = []
    for i, r in enumerate(rows):
        q = scans.load_frame(r["ts"])
        p = r["prior"]
        pr = match.Prior(p["x"], p["y"], p["radius"], math.radians(p["yaw_deg"]), math.radians(p["yaw_range_deg"]))
        t = time.perf_counter()
        res = match.localize(q["points"], pr, stages, k=5, rank="sum", alpha=1.0)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        coarse = [list(map(float, c[:3])) for c in match.peaks(res["coarse"], k=5)]
        out.append(dict(ts=r["ts"], prior=p, gt=r["gt"], t_ortho=dt,
                        fine=[list(map(float, c[:3])) for c in res["candidates"]], coarse=coarse))
        if i % 200 == 0:
            print("phase1", i, len(rows), flush=True)
    return out


def load_map():
    pts = np.concatenate([np.load(PREP / s / "map_0p30.npy") for s in ("train", "val")]).astype(np.float64)
    cls = np.concatenate([np.load(PREP / s / "map_class.npy") for s in ("train", "val")])
    return pts, cls


G = {}


def init_globals():
    pts, cls = load_map()
    t = time.perf_counter()
    G["levels"] = [NM.Level(NM.build_grid(pts, s), s) for s in SIZES]
    # ground DTM (2 m cells, median of LAS ground) for the initial sensor height
    g = pts[cls == 2]
    c = np.floor(g[:, :2] / 2.0).astype(np.int64)
    key = c[:, 0] * 1_000_003 + c[:, 1]
    o = np.lexsort((g[:, 2], key))
    key, z = key[o], g[o, 2]
    u, st, cnt = np.unique(key, return_index=True, return_counts=True)
    G["dtm"] = dict(zip(u.tolist(), z[st + cnt // 2].tolist()))
    print(f"grids {[len(l.keys) for l in G['levels']]} built in {time.perf_counter() - t:.1f}s", flush=True)


def ground_z(x, y):
    cx, cy = int(math.floor(x / 2)), int(math.floor(y / 2))
    for r in range(0, 6):
        v = [G["dtm"].get((cx + i) * 1_000_003 + cy + j) for i in range(-r, r + 1) for j in range(-r, r + 1)]
        v = [t for t in v if t is not None]
        if v:
            return float(np.median(v))
    return 0.0


def T_of(x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def refine(q, T0):
    T = T0
    for lv in G["levels"]:
        T = lv.refine(q, T, a.iters)
    s = G["levels"][-1].score(q @ T[:3, :3].T + T[:3, 3])
    return T, s


def err(T, gt):
    e = math.hypot(T[0, 3] - gt["x"], T[1, 3] - gt["y"])
    yaw = math.atan2(T[1, 0], T[0, 0])
    ey = abs((math.degrees(yaw) - gt["yaw_deg"] + 180) % 360 - 180)
    return e, ey


def work(c):
    os.environ["OMP_NUM_THREADS"] = "1"
    fr = scans.load_frame(c["ts"])
    p = fr["points"][:, :3].astype(np.float64)
    rng = np.random.default_rng(11)
    q = p if len(p) <= a.sample else p[rng.choice(len(p), a.sample, replace=False)]
    near = np.linalg.norm(p[:, :2], axis=1) < 20
    h = -np.percentile(p[near, 2], 5) if near.sum() > 50 else 2.0  # sensor height above ground (from the scan)
    zof = lambda x, y: ground_z(x, y) + h
    gt = c["gt"]
    out = dict(ts=c["ts"], t_ortho=c["t_ortho"], z_err_init=zof(gt["x"], gt["y"]) - fr["z"])
    x, y, yaw = c["fine"][0]
    out["ortho"] = dict(zip(("e", "ey"), err(T_of(x, y, 0, yaw), gt)))

    def run(inits):
        t = time.perf_counter()
        best = None
        for (x, y, yaw) in inits:
            T, s = refine(q, T_of(x, y, zof(x, y), yaw))
            if best is None or s > best[1]:
                best = (T, s)
        e, ey = err(best[0], gt)
        return dict(e=e, ey=ey, s=best[1], t=time.perf_counter() - t)
    out["ndt1"] = run(c["fine"][:1])
    out["ndt5"] = run(c["fine"])
    out["ndt5c"] = run(c["coarse"])
    pr = c["prior"]
    out["prior"] = run([(pr["x"], pr["y"], math.radians(pr["yaw_deg"]))])
    out["gt"] = run([(gt["x"], gt["y"], math.radians(gt["yaw_deg"]))])
    out["s_gt_at_ortho"] = out["ndt1"]["s"]
    return out


def summarise(rows):
    S = {}
    for v in ("ortho", "ndt1", "ndt5", "ndt5c", "prior", "gt"):
        E = np.array([r[v]["e"] for r in rows]); Y = np.array([r[v]["ey"] for r in rows])
        d = dict(ok_1m5=float(((E < 1) & (Y < 5)).mean()), ok_05m=float(((E < 0.5) & (Y < 2)).mean()),
                 ok_2m5=float(((E < 2) & (Y < 5)).mean()), gross=float((E > 5).mean()), median_e=float(np.median(E)))
        if v != "ortho":
            d["median_t_ms"] = 1e3 * float(np.median([r[v]["t"] for r in rows]))
        S[v] = d
    return S


if __name__ == "__main__":
    src = json.loads((ROOT / a.src).read_text())["rows"]
    if a.n:
        src = src[:: max(1, len(src) // a.n)][: a.n]
    assert all(r["split"] in ("train", "val") for r in src)
    if a.cands:
        cands = json.loads((ROOT / a.cands).read_text())
    else:
        t = time.perf_counter()
        cands = phase1(src)
        print(f"phase1 {time.perf_counter() - t:.1f}s", flush=True)
        (ROOT / "results" / f"{a.name}_cands.json").write_text(json.dumps(cands))
    init_globals()
    t = time.perf_counter()
    with Pool(a.workers) as P:
        rows = P.map(work, cands, chunksize=8)
    wall = time.perf_counter() - t
    S = summarise(rows)
    S["n"], S["wall_s"], S["sizes"], S["iters"], S["sample"] = len(rows), wall, SIZES, a.iters, a.sample
    print(json.dumps(S, indent=1))
    (ROOT / "results" / f"{a.name}.json").write_text(json.dumps(dict(args=vars(a), summary=S, rows=rows), indent=1))
