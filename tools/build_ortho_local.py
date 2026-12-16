"""Mosaic raw EPSG:2958 chunks and warp them into the Boreas local map frame (north-up grid).

Output data/toronto/ortho_<res>.npy (H,W,3 uint8), meta json. Test partition (u > cut_b - guard) is blacked out
and flagged invalid so no part of the test region is used downstream.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc.frames import TOR_BBOX_LOCAL, TorontoFrame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--service", default="cot_ortho_2020_color_8cm")
ap.add_argument("--res", type=float, default=0.125)
ap.add_argument("--area", default="toronto", help="data/<area>; 'toronto_full' = whole Boreas route + margin")
ap.add_argument("--bbox", default=None, help="local x0,y0,x1,y1 (default TOR_BBOX_LOCAL)")
ap.add_argument("--no-test-mask", action="store_true", help="keep imagery over the test partition (display/map only; no test LiDAR or GT is read)")
a = ap.parse_args()
root = Path(__file__).resolve().parents[1] / "data" / a.area
BBOX = tuple(float(v) for v in a.bbox.split(",")) if a.bbox else TOR_BBOX_LOCAL
man = json.loads((root / "raw" / a.service / "manifest.json").read_text())
r = man["res_m"]
ux0, uy0, ux1, uy1 = man["bbox_epsg2958"]
W, H = int(round((ux1 - ux0) / r)), int(round((uy1 - uy0) / r))
mosaic = np.zeros((H, W, 3), np.uint8)
for c in man["chunks"]:
    bx0, by0, bx1, by1 = c["bbox_epsg2958"]
    im = cv2.imread(str(root / "raw" / a.service / c["file"]), cv2.IMREAD_COLOR)[:, :, ::-1]
    c0, r0 = int(round((bx0 - ux0) / r)), int(round((uy1 - by1) / r))
    mosaic[r0:r0 + im.shape[0], c0:c0 + im.shape[1]] = im
fr = TorontoFrame()
x0, y0, x1, y1 = BBOX
res = a.res
Wo, Ho = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
# output pixel (c, r) -> local (x0 + (c+.5)res, y1 - (r+.5)res) -> utm -> mosaic pixel
Minv = np.linalg.inv(fr.M)


def out_to_mosaic(cr):
    loc = np.column_stack([x0 + (cr[:, 0] + .5) * res, y1 - (cr[:, 1] + .5) * res])
    utm = (loc - fr.offset) @ Minv.T + fr.origin
    return np.column_stack([(utm[:, 0] - ux0) / r - .5, (uy1 - utm[:, 1]) / r - .5])


src = np.array([[0, 0], [1000, 0], [0, 1000]], float)
A = cv2.getAffineTransform(src.astype(np.float32), out_to_mosaic(src).astype(np.float32))
out = np.zeros((Ho, Wo, 3), np.uint8)
step = 2048
for rr in range(0, Ho, step):
    h = min(step, Ho - rr)
    At = A.copy()
    At[:, 2] += A[:, 1] * rr
    out[rr:rr + h] = cv2.warpAffine(mosaic, At, (Wo, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
# validity + test mask
cc, rr = np.meshgrid(np.arange(Wo) * res + x0 + res / 2, y1 - np.arange(Ho) * res - res / 2)
u = cc * fr.axis[0] + rr * fr.axis[1]
test = (u > fr.cuts[1] - fr.guard) if not a.no_test_mask else np.zeros_like(u, bool)
valid = (out.max(2) > 0) & ~test
out[~valid] = 0
np.save(root / f"ortho_{a.service}.npy", out)
np.save(root / f"valid_{a.service}.npy", valid)
meta = dict(service=a.service, res=res, bbox_local=list(BBOX), H=Ho, W=Wo,
            convention="row0 = ymax (north-up), col0 = xmin; pixel centre x=x0+(c+.5)res, y=y1-(r+.5)res",
            test_masked=(None if a.no_test_mask else "u > cut_b - guard"), test_boundary=dict(axis=fr.axis.tolist(), u=float(fr.cuts[1] - fr.guard)), frame="Boreas local map frame (prepare_toronto)")
(root / f"ortho_{a.service}.json").write_text(json.dumps(meta, indent=1))
cv2.imwrite(str(root / f"preview_{a.service}.jpg"), cv2.resize(out, (Wo // 8, Ho // 8), interpolation=cv2.INTER_AREA)[:, :, ::-1])
print(Ho, Wo, valid.mean())
