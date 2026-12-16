"""Offline: ortho tile pyramid (Leaflet CRS.Simple, 256px, z0..6 where z6 = native 0.125 m) + overlay PNGs."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parents[1] / "data" / (sys.argv[1] if len(sys.argv) > 1 else "toronto")
LRES = "1p0" if len(sys.argv) > 1 and sys.argv[1] != "toronto" else "0p5"  # big areas: 1 m layer overlays
OUT = D / "ui"
ZMAX = 6
o = np.load(D / f"ortho_{__import__('os').environ.get('ORTHO_SVC', 'cot_ortho_2020_color_8cm')}.npy", mmap_mode="r")
H, W, _ = o.shape
img = np.ascontiguousarray(o)[:, :, ::-1]  # BGR for cv2
for z in range(ZMAX, -1, -1):
    f = 2 ** (ZMAX - z)
    lvl = img if f == 1 else cv2.resize(img, (math.ceil(W / f), math.ceil(H / f)), interpolation=cv2.INTER_AREA)
    h, w = lvl.shape[:2]
    for ty in range(math.ceil(h / 256)):
        for tx in range(math.ceil(w / 256)):
            t = lvl[ty * 256:(ty + 1) * 256, tx * 256:(tx + 1) * 256]
            if t.max() == 0:
                continue
            p = OUT / "tiles" / str(z) / str(tx)
            p.mkdir(parents=True, exist_ok=True)
            if t.shape[:2] != (256, 256):
                t = cv2.copyMakeBorder(t, 0, 256 - t.shape[0], 0, 256 - t.shape[1], cv2.BORDER_CONSTANT)
            cv2.imwrite(str(p / f"{ty}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("z", z, lvl.shape)
# overlays at 0.5 m (RGBA png)
P = np.load(D / "seg_probs_0p25.npy", mmap_mode="r")
lab = np.argmax(np.asarray(P[:, ::2, ::2], dtype=np.float32), 0)
valid = np.load(D / "layers_valid_0p5.npy")
cols = np.array([[0, 0, 0, 0], [60, 200, 60, 140], [230, 60, 60, 170], [20, 120, 20, 170]], np.uint8)  # ground/low/bld/tall (RGBA)
rgba = cols[lab]
rgba[~valid.astype(bool)] = 0
cv2.imwrite(str(OUT / "seg.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
L = np.load(D / f"layers_seg_{LRES}.npy")
valid = np.load(D / f"layers_valid_{LRES}.npy")
for i, name in enumerate(["free", "high", "mark"]):
    a = L[i]
    a = (a - np.percentile(a, 1)) / (np.percentile(a, 99) - np.percentile(a, 1) + 1e-9)
    g = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    c = cv2.applyColorMap(g, cv2.COLORMAP_VIRIDIS)
    al = np.where(valid.astype(bool), 170, 0).astype(np.uint8)
    cv2.imwrite(str(OUT / f"layer_{name}.png"), np.dstack([c, al]))
json.dump(dict(H=H, W=W, res=0.125, zmax=ZMAX, bbox_local=json.loads((D / "layers_meta.json").read_text())["bbox_local"]), open(OUT / "tiles.json", "w"))
print("done")
