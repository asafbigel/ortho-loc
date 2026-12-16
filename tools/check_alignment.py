"""Estimate ortho vs ALS horizontal offset: ALS DSM gradient vs ortho grey gradient, per-block phase correlation."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc.frames import PREP, TOR_BBOX_LOCAL  # noqa: E402

root = Path(__file__).resolve().parents[1] / "data/toronto"
svc = sys.argv[1] if len(sys.argv) > 1 else "cot_ortho_2020_color_8cm"
ortho = np.load(root / f"ortho_{svc}.npy", mmap_mode="r")
x0, y0, x1, y1 = TOR_BBOX_LOCAL
R = 0.25
f = int(R / 0.125)
grey = cv2.resize(np.asarray(ortho).mean(2).astype(np.float32), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
H, W = grey.shape
res = {}
for split in ("train", "val"):
    pts = np.load(PREP / split / "map_0p30.npy")
    cls = np.load(PREP / split / "map_class.npy")
    c = ((pts[:, 0] - x0) / R).astype(int)
    r = ((y1 - pts[:, 1]) / R).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    dsm = np.full((H, W), -1e9, np.float32)
    np.maximum.at(dsm, (r[ok], c[ok]), pts[ok, 2])
    gnd = np.zeros((H, W), np.float32)
    np.add.at(gnd, (r[ok & (cls == 2)], c[ok & (cls == 2)]), 1)
    has = dsm > -1e8
    dsm[~has] = np.nan
    fill = cv2.dilate(np.nan_to_num(dsm, nan=-1e3), np.ones((3, 3)))
    dsm = np.where(has, dsm, fill)
    dsm[dsm < -500] = np.nan
    # ground-only height & DSM edges
    gx = cv2.Sobel(np.nan_to_num(dsm, nan=0), cv2.CV_32F, 1, 0); gy = cv2.Sobel(np.nan_to_num(dsm, nan=0), cv2.CV_32F, 0, 1)
    edge_als = np.clip(np.hypot(gx, gy), 0, 20) * np.isfinite(dsm)
    ox = cv2.Sobel(grey, cv2.CV_32F, 1, 0); oy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    edge_o = np.hypot(ox, oy)
    sh = []
    B = 800  # 200 m blocks
    rows, cols = np.nonzero(np.isfinite(dsm))
    for rb in range(rows.min(), rows.max() - B, B // 2):
        for cb in range(cols.min(), cols.max() - B, B // 2):
            a = edge_als[rb:rb + B, cb:cb + B]; b = edge_o[rb:rb + B, cb:cb + B]
            if np.isfinite(dsm[rb:rb + B, cb:cb + B]).mean() < 0.5 or (b > 0).mean() < 0.5:
                continue
            win = cv2.createHanningWindow((B, B), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate((a - a.mean()).astype(np.float32), (b - b.mean()).astype(np.float32), win)
            sh.append([dx * R, -dy * R, resp])
    sh = np.array(sh)
    good = sh[sh[:, 2] > 0.05] if len(sh) else sh
    res[split] = dict(blocks=len(sh), good=len(good), median_dx_dy_m=np.median(good[:, :2], 0).tolist() if len(good) else None,
                      all=sh.round(3).tolist())
    vis = cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    e = (edge_als > 3)
    vis[e] = (0, 0, 255)
    cv2.imwrite(str(root / f"align_{split}_{svc}.jpg"), vis[rows.min():rows.max(), cols.min():cols.max()])
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'all'} for k, v in res.items()}, indent=1))
(root / f"alignment_{svc}.json").write_text(json.dumps(res, indent=1))
