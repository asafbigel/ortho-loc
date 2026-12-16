"""ALS-derived label raster (train + val maps only; test never read) in the ortho grid at 0.5 m.

labels: 255 nodata, 0 ground (nDSM<0.4), 1 low object (0.4..2.5 m), 2 building (LAS 6/17), 3 tall non-building (>2.5 m)
Also saves dtm, ndsm (float16) and split id (0 train, 1 val) per cell.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc.frames import PREP, TOR_BBOX_LOCAL  # noqa: E402

RES = 0.5
root = Path(__file__).resolve().parents[1] / "data" / "toronto"
x0, y0, x1, y1 = TOR_BBOX_LOCAL
W, H = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
zmax = np.full(H * W, -np.inf, np.float32)
gmin = np.full(H * W, np.inf, np.float32)
nb = np.zeros(H * W, np.int32)
na = np.zeros(H * W, np.int32)
nhigh_nb = np.zeros(H * W, np.int32)
split = np.full(H * W, 255, np.uint8)
for si, s in enumerate(["train", "val"]):
    xyz = np.load(PREP / s / "map_0p30.npy")
    cls = np.load(PREP / s / "map_class.npy")
    c = ((xyz[:, 0] - x0) / RES).astype(np.int64)
    r = ((y1 - xyz[:, 1]) / RES).astype(np.int64)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    idx = r[ok] * W + c[ok]
    z, k = xyz[ok, 2], cls[ok]
    np.maximum.at(zmax, idx, z)
    g = k == 2
    np.minimum.at(gmin, idx[g], z[g])
    np.add.at(na, idx, 1)
    np.add.at(nb, idx[(k == 6) | (k == 17)], 1)
    split[idx] = si
    print(s, len(xyz))
zmax, gmin = zmax.reshape(H, W), gmin.reshape(H, W)
has = np.isfinite(zmax)
gm = np.isfinite(gmin)
# DTM: fill holes with nearest ground + light smoothing
_, (ri, ci) = ndimage.distance_transform_edt(~gm, return_indices=True)
dtm = gmin[ri, ci]
dtm = cv2.GaussianBlur(dtm.astype(np.float32), (0, 0), 1.0)
ndsm = np.where(has, zmax - dtm, np.nan)
nb, na = nb.reshape(H, W), na.reshape(H, W)
lab = np.full((H, W), 255, np.uint8)
lab[has & (ndsm < 0.4)] = 0
lab[has & (ndsm >= 0.4) & (ndsm < 2.5)] = 1
lab[has & (ndsm >= 2.5)] = 3
lab[has & (nb > 0.5 * na) & (ndsm >= 1.0)] = 2
np.savez_compressed(root / "als_labels_0p5.npz", res=RES, bbox=np.array(TOR_BBOX_LOCAL), labels=lab,
                    dtm=dtm.astype(np.float16), ndsm=np.nan_to_num(ndsm, nan=-99).astype(np.float16),
                    split=split.reshape(H, W))
pal = np.array([[90, 90, 90], [0, 200, 255], [40, 40, 220], [40, 160, 40]] + [[0, 0, 0]] * 252, np.uint8)
cv2.imwrite(str(root / "preview_als_labels.jpg"), pal[lab])
print("frac", {i: float((lab == i).mean()) for i in [0, 1, 2, 3, 255]})
