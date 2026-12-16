"""Run the trained ortho segmentation (data/toronto/seg_model.pt) on another area's ortho.

Usage: infer_seg.py --area toronto_full   -> data/<area>/seg_probs_0p25.npy (4,H,W float16) + preview_seg.jpg
The model was trained on train-partition ALS labels only; this is pure inference on imagery.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_seg import MEAN, STD, SVC, UNet  # noqa: E402
import os  # noqa: E402

SVC = os.environ.get("ORTHO_SVC", SVC)  # other areas (e.g. tum: by_dop20c); model is always data/toronto/seg_model.pt

ap = argparse.ArgumentParser()
ap.add_argument("--area", default="toronto_full")
a = ap.parse_args()
base = Path(__file__).resolve().parents[1] / "data"
root = base / a.area
o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
ortho = cv2.resize(np.ascontiguousarray(o), (o.shape[1] // 2, o.shape[0] // 2), interpolation=cv2.INTER_AREA)
H, W = ortho.shape[:2]
net = UNet().to("cuda").to(memory_format=torch.channels_last)
net.load_state_dict(torch.load(base / "toronto" / "seg_model.pt", map_location="cuda"))
net.eval()
P = np.zeros((4, H, W), np.float16)
Wt = np.zeros((H, W), np.float32)
S, PAD = 1024, 128
win = np.outer(np.hanning(S + 2)[1:-1], np.hanning(S + 2)[1:-1]).astype(np.float32) + 1e-3
rows = list(range(0, H - S, S - 2 * PAD)) + [H - S]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for i, r in enumerate(rows):
        for c in list(range(0, W - S, S - 2 * PAD)) + [W - S]:
            x = ortho[r:r + S, c:c + S]
            if not x.any():
                continue
            x = (x.astype(np.float32) - MEAN) / STD
            x = torch.from_numpy(x).permute(2, 0, 1)[None].to("cuda").contiguous(memory_format=torch.channels_last)
            p = torch.softmax(net(x).float(), 1)[0].cpu().numpy()
            P[:, r:r + S, c:c + S] = (P[:, r:r + S, c:c + S].astype(np.float32) + p * win).astype(np.float16)
            Wt[r:r + S, c:c + S] += win
        print(f"row {i + 1}/{len(rows)}", flush=True)
for k in range(4):
    P[k] = (P[k].astype(np.float32) / np.maximum(Wt, 1e-6)).astype(np.float16)
valid = ortho.max(2) > 0
P[:, ~valid] = 0
np.save(root / "seg_probs_0p25.npy", P)
pred = P[:, ::2, ::2].argmax(0)
pal = np.array([[90, 90, 90], [0, 200, 255], [40, 40, 220], [40, 160, 40]], np.uint8)
vis = pal[pred]; vis[~valid[::2, ::2]] = 0
cv2.imwrite(str(root / "preview_seg.jpg"), vis)
print("done", P.shape)
