"""Download Bavaria DOP20 (by_dop20c, EPSG:25832, 0.2 m, CC BY 4.0) around the TUM-MLS-2016 route and warp it into
the TUM local ENU frame at 0.125 m (same grid convention as Toronto ortho_<svc>.npy) for zero-shot evaluation.

Source: https://geoservices.bayern.de/od/wms/dop/v1/dop20 (Bayerische Vermessungsverwaltung, open data).
Usage: download_dop20.py [--margin 160]  -> data/tum/raw/by_dop20c/{chunk_*.png, manifest.json},
                                             data/tum/{ortho,valid}_by_dop20c.npy + ortho_by_dop20c.json
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc import tum  # noqa: E402

URL = "https://geoservices.bayern.de/od/wms/dop/v1/dop20"
SVC = "by_dop20c"
ap = argparse.ArgumentParser()
ap.add_argument("--margin", type=float, default=160.0)
ap.add_argument("--res", type=float, default=0.125)
ap.add_argument("--chunk", type=int, default=2000)
a = ap.parse_args()
root = Path(__file__).resolve().parents[1] / "data" / "tum"
raw = root / "raw" / SVC
raw.mkdir(parents=True, exist_ok=True)

F = tum.all_frames()
m = a.margin
BBOX = tuple(float(np.floor(v / 10) * 10) if i < 2 else float(np.ceil(v / 10) * 10) for i, v in enumerate(
    (F["x"].min() - m, F["y"].min() - m, F["x"].max() + m, F["y"].max() + m)))
fr = tum.TumFrame(BBOX)
corners = fr.local_to_utm([[BBOX[0], BBOX[1]], [BBOX[2], BBOX[1]], [BBOX[0], BBOX[3]], [BBOX[2], BBOX[3]]])
r = 0.2
ux0, uy0 = np.floor(corners.min(0) / 10) * 10 - 10
ux1, uy1 = np.ceil(corners.max(0) / 10) * 10 + 10
W, H = int(round((ux1 - ux0) / r)), int(round((uy1 - uy0) / r))
chunks = []
for r0 in range(0, H, a.chunk):
    for c0 in range(0, W, a.chunk):
        w, h = min(a.chunk, W - c0), min(a.chunk, H - r0)
        bb = (ux0 + c0 * r, uy1 - (r0 + h) * r, ux0 + (c0 + w) * r, uy1 - r0 * r)
        fn = f"chunk_{r0:05d}_{c0:05d}.png"
        p = raw / fn
        if not p.exists():
            q = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=SVC, STYLES="", CRS="EPSG:25832",
                     BBOX=",".join(f"{v:.3f}" for v in bb), WIDTH=w, HEIGHT=h, FORMAT="image/png")
            for k in range(4):
                try:
                    with urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(q), timeout=180) as resp:
                        data = resp.read()
                        ct = resp.headers.get("Content-Type", "")
                    if "image" not in ct:
                        raise RuntimeError(data[:300])
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", fn, e)
                    time.sleep(5 * (k + 1))
            else:
                raise SystemExit(f"failed {fn}")
            p.write_bytes(data)
            print("got", fn, len(data) // 1024, "KB", flush=True)
        chunks.append(dict(file=fn, bbox_epsg25832=bb, w=w, h=h, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
man = dict(url=URL, layer=SVC, crs="EPSG:25832", res_m=r, bbox_epsg25832=[ux0, uy0, ux1, uy1], chunks=chunks,
           license="CC BY 4.0, Bayerische Vermessungsverwaltung (geodaten.bayern.de)", bbox_local=list(BBOX),
           downloaded=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
(raw / "manifest.json").write_text(json.dumps(man, indent=1))

mosaic = np.zeros((H, W, 3), np.uint8)
for c in chunks:
    bx0, by0, bx1, by1 = c["bbox_epsg25832"]
    im = cv2.imread(str(raw / c["file"]), cv2.IMREAD_COLOR)[:, :, ::-1]
    c0, r0 = int(round((bx0 - ux0) / r)), int(round((uy1 - by1) / r))
    mosaic[r0:r0 + im.shape[0], c0:c0 + im.shape[1]] = im
x0, y0, x1, y1 = BBOX
res = a.res
Wo, Ho = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
cc, rr = np.meshgrid(np.arange(Wo, dtype=np.float64), np.arange(Ho, dtype=np.float64))
loc = np.c_[x0 + (cc.ravel() + .5) * res, y1 - (rr.ravel() + .5) * res]
utm = fr.local_to_utm(loc)
mx = ((utm[:, 0] - ux0) / r - .5).reshape(Ho, Wo).astype(np.float32)
my = ((uy1 - utm[:, 1]) / r - .5).reshape(Ho, Wo).astype(np.float32)
out = cv2.remap(mosaic, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
valid = out.max(2) > 0
np.save(root / f"ortho_{SVC}.npy", out)
np.save(root / f"valid_{SVC}.npy", valid)
meta = dict(service=SVC, res=res, bbox_local=list(BBOX), H=Ho, W=Wo,
            convention="row0 = ymax (north-up), col0 = xmin; pixel centre x=x0+(c+.5)res, y=y1-(r+.5)res",
            frame="TUM-MLS-2016 local ENU (T_ECEF_MLS, TUM_ALIGNED_BENCHMARK_V1/frames.json)",
            affine_residual_m=fr.residual_m, source_res_m=r, test_masked="none (no test split for TUM; zero-shot only)")
(root / f"ortho_{SVC}.json").write_text(json.dumps(meta, indent=1))
cv2.imwrite(str(root / f"preview_{SVC}.jpg"), cv2.resize(out, (Wo // 8, Ho // 8))[:, :, ::-1])
print(BBOX, Ho, Wo, valid.mean(), "resid", fr.residual_m)
