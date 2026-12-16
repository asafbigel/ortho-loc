"""Export a static (GitHub Pages) demo of the Ortho-Loc explorer from a RUNNING local server.

For every demo area it picks evenly spaced scans (Boreas: val frames only; the server never lists test frames),
and saves the exact JSON the live UI would receive: meta, variants, scan points, BEV and, per scan, the
localisation result for a (2n+1)x(2n+1) grid of prior centres around the GT (step metres apart).
The static client preserves the requested prior and manual scan pose, while loading the nearest precomputed
prior result and showing its actual search window separately. No new matching is performed.

Usage: .venv/bin/python tools/export_static_demo.py --out site [--areas toronto_full,tum] [--scans 12]
"""
import argparse
import json
import math
import re
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:8812")
ap.add_argument("--out", default="site")
ap.add_argument("--areas", default="toronto_full,tum")
ap.add_argument("--scans", type=int, default=12)
ap.add_argument("--step", type=float, default=10.0)
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--radius", type=float, default=30.0)
ap.add_argument("--yaw-range", type=float, default=20.0)
ap.add_argument("--no-tiles", action="store_true")
a = ap.parse_args()
OUT = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)


def get(path):
    with urllib.request.urlopen(a.server + path, timeout=120) as r:
        return json.load(r)


def post(path, body):
    req = urllib.request.Request(a.server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def dump(p, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, separators=(",", ":"), ensure_ascii=False))


areas = a.areas.split(",")
OUT.mkdir(parents=True, exist_ok=True)
manifest = {"step": a.step, "n": a.n, "radius": a.radius, "yaw_range_deg": a.yaw_range, "areas": {}}
for ar in areas:
    meta = get(f"/api/meta?area={ar}")
    fr = meta["frames"]
    is_boreas = meta["area_info"]["kind"] == "boreas"
    cand = [i for i in range(len(fr["ts"])) if (not is_boreas) or fr["split"][i] == 1]  # val only
    pick = [cand[round(j * (len(cand) - 1) / (a.scans - 1))] for j in range(a.scans)]
    D = OUT / "data" / ar
    sub = {k: [fr[k][i] for i in pick] for k in fr}
    m2 = dict(meta, frames=sub, areas=[x for x in meta["areas"] if x["name"] in areas],
              static=dict(step=a.step, n=a.n, radius=a.radius, yaw_range_deg=a.yaw_range))
    dump(D / "meta.json", m2)
    dump(D / "variants.json", get(f"/api/variants?area={ar}"))
    for k, i in enumerate(pick):
        ts = fr["ts"][i]
        gx, gy, gyaw = fr["x"][i], fr["y"][i], math.degrees(fr["yaw"][i])
        dump(D / "scan" / f"{ts}.json", get(f"/api/scan/{ts}?n=8000&area={ar}"))
        dump(D / "bev" / f"{ts}.json", get(f"/api/bev/{ts}?res=0.5&area={ar}"))
        for ix in range(-a.n, a.n + 1):
            for iy in range(-a.n, a.n + 1):
                body = dict(ts=ts, area=ar, prior=dict(x=gx + ix * a.step, y=gy + iy * a.step, radius=a.radius,
                                                       yaw_deg=gyaw, yaw_range_deg=a.yaw_range),
                            coarse_res=0.5, fine=True, k=5)
                dump(D / "loc" / f"{ts}_{ix}_{iy}.json", post("/api/localize", body))
        print(ar, k + 1, "/", len(pick), ts, flush=True)
    src = ROOT / "data" / ar / "ui"
    if not a.no_tiles:
        if (D / "tiles").exists():
            shutil.rmtree(D / "tiles")
        shutil.copytree(src / "tiles", D / "tiles")
    for f in src.glob("*.png"):
        shutil.copy(f, D / f.name)
    manifest["areas"][ar] = dict(scans=[fr["ts"][i] for i in pick])

st = ROOT / "ui" / "static"
for f in ("style.css", "leaflet.css", "leaflet.js", "explorer.js"):
    shutil.copy(st / f, OUT / f)
for d in ("images",):
    if (st / d).exists():
        shutil.copytree(st / d, OUT / d, dirs_exist_ok=True)
html = (st / "index.html").read_text().replace('"/static/', '"')
html = html.replace('<script src="explorer.js">',
                    f'<script>window.ORTHO_STATIC=1;window.ORTHO_DEFAULT_AREA="{areas[0]}"</script><script src="explorer.js">')
html = html.replace('id="cslink" href="#"', 'id="cslink" href="https://codespaces.new/asafbigel/ortho-loc?quickstart=1"')
(OUT / "index.html").write_text(html)
(OUT / ".nojekyll").write_text("")
dump(OUT / "data" / "manifest.json", manifest)
print("done", OUT)
