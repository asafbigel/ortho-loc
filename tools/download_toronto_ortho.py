"""Download City of Toronto orthophoto (ArcGIS MapServer export) over the train+val corridor in EPSG:2958.

Source: https://gis.toronto.ca/arcgis/rest/services/basemap/cot_ortho_<year>_color_<res>/MapServer
Licence: Open Government Licence - Toronto (City of Toronto aerial imagery). Writes raw chunks + manifest.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc.frames import TOR_BBOX_LOCAL, TorontoFrame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--service", default="cot_ortho_2020_color_8cm")
ap.add_argument("--res", type=float, default=0.125)
ap.add_argument("--chunk", type=int, default=4000)
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data/toronto/raw"))
ap.add_argument("--bbox", default=None, help="local x0,y0,x1,y1 (default TOR_BBOX_LOCAL)")
a = ap.parse_args()
fr = TorontoFrame()
BBOX = tuple(float(v) for v in a.bbox.split(",")) if a.bbox else TOR_BBOX_LOCAL
x0, y0, x1, y1 = BBOX
corners = fr.local_to_utm(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
ux0, uy0 = np.floor(corners.min(0) / 10) * 10
ux1, uy1 = np.ceil(corners.max(0) / 10) * 10
out = Path(a.out) / a.service
out.mkdir(parents=True, exist_ok=True)
span = a.chunk * a.res
base = f"https://gis.toronto.ca/arcgis/rest/services/basemap/{a.service}/MapServer/export"
recs = []
for j, cy in enumerate(np.arange(uy0, uy1, span)):
    for i, cx in enumerate(np.arange(ux0, ux1, span)):
        bx1, by1 = min(cx + span, ux1), min(cy + span, uy1)
        w, h = int(round((bx1 - cx) / a.res)), int(round((by1 - cy) / a.res))
        fn = out / f"r{j:02d}_c{i:02d}.png"
        url = (f"{base}?bbox={cx},{cy},{bx1},{by1}&bboxSR=2958&imageSR=2958&size={w},{h}"
               f"&format=png24&transparent=false&f=image")
        if not fn.exists():
            for attempt in range(4):
                try:
                    data = urllib.request.urlopen(url, timeout=180).read()
                    if not data.startswith(b"\x89PNG"):
                        raise ValueError(data[:200])
                    fn.write_bytes(data)
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", fn.name, e, flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                raise SystemExit(f"failed {fn}")
        recs.append(dict(file=fn.name, bbox_epsg2958=[cx, cy, bx1, by1], size=[w, h], url=url,
                         sha256=hashlib.sha256(fn.read_bytes()).hexdigest(), bytes=fn.stat().st_size))
        print(fn.name, w, h, recs[-1]["bytes"], flush=True)
(out / "manifest.json").write_text(json.dumps(dict(
    service=a.service, res_m=a.res, crs="EPSG:2958", licence="Open Government Licence - Toronto",
    source=base.rsplit("/", 1)[0], bbox_epsg2958=[ux0, uy0, ux1, uy1], local_bbox=BBOX,
    downloaded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), chunks=recs), indent=1))
print("done", len(recs))
