"""Run pretrained LiDAR segmenters (ortholoc.lidar_models) on the evaluation frames and cache per-point group
probabilities, so the matcher comparison (tools/eval_semantic.py) reuses one segmentation per frame.

Frames: same selection as tools/eval_window.py (--area/--split/--n evenly spaced). Only points within bev.R_MAX
(the BEV footprint) are stored: data/<area>/lidar_seg/<model>__<imode>/<ts>.npz {p: (N,G) uint8 = 255*prob,
keep: indices into the loaded scan}. Timings (prep incl. ground estimate, network) and GPU peak per model go to
data/<area>/lidar_seg/<model>__<imode>/timing.json. Scans are read-only; Toronto test frames are never touched.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import bev as bevmod, lidar_models as lm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--area", default="toronto_full", choices=["toronto_full", "tum"])
ap.add_argument("--split", default="val", choices=["train", "val"])
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--models", default="losc_kitti,wi_nusc,wi_kitti")
ap.add_argument("--imodes", default="native,zero")
a = ap.parse_args()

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


def frame_ground(p):
    g = bevmod.ground_height(p[:, :3])
    near = np.linalg.norm(p[:, :2], axis=1) < 10
    return float(np.median(g[near] if near.sum() > 100 else g))


for name in a.models.split(","):
    model = lm.LidarSeg(name)
    for im in a.imodes.split(","):
        out = ROOT / "data" / a.area / "lidar_seg" / f"{name}__{im}"
        out.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tim = []
        pool = ThreadPoolExecutor(4)
        futs = {}
        t_all = time.perf_counter()
        for i, ts in enumerate(keys):
            for j in range(i, min(i + 8, len(keys))):
                if j not in futs:
                    futs[j] = pool.submit(load, keys[j])
            q = futs.pop(i).result()
            f = out / f"{ts}.npz"
            if f.exists():
                continue
            p = q["points"]
            t0 = time.perf_counter()
            g = frame_ground(p)
            tg = time.perf_counter() - t0
            P, t = model(p, g, im)
            keep = np.nonzero((np.abs(p[:, 0]) < bevmod.R_MAX) & (np.abs(p[:, 1]) < bevmod.R_MAX))[0]
            Pk = (P[torch.from_numpy(keep).to(P.device)].float() * 255).round().byte().cpu().numpy()
            np.savez_compressed(f, p=Pk, keep=keep.astype(np.int32), ground_z=np.float32(g))
            tim.append(dict(ts=ts, t_ground=tg, **t))
            if i % 50 == 0:
                print(name, im, i, len(keys), f"{time.perf_counter() - t_all:.0f}s", flush=True)
        pool.shutdown()
        if tim:
            T = {k: float(np.median([r[k] for r in tim[1:] or tim])) for k in ("t_ground", "t_prep", "t_net", "n_in", "n_vox")}
            rep = dict(model=name, imode=im, area=a.area, n=len(tim), groups=lm.GROUPS, median=T,
                       t_total_median=T["t_ground"] + T["t_prep"] + T["t_net"],
                       gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20, gpu=torch.cuda.get_device_name(),
                       i_const=model.i_const, rows=tim)
            (out / "timing.json").write_text(json.dumps(rep, indent=1))
            print(json.dumps({k: rep[k] for k in ("model", "imode", "n", "median", "gpu_peak_mb")}), flush=True)
    del model
    torch.cuda.empty_cache()
