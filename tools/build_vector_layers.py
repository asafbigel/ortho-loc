"""Rasterise City of Toronto topographic vector layers into the Boreas local frame.

Output data/toronto/vector_layers_0p25.npz with uint8 masks (same bbox as ortho, 0.25 m):
  building (filled), building_edge, road (edge-of-road polygons filled), road_edge, sidewalk, pole.
Test partition (u > cut_b - guard) is zeroed.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pyogrio
from pyproj import Transformer
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortholoc.frames import TOR_BBOX_LOCAL, TorontoFrame  # noqa: E402

RES = 0.25
root = Path(__file__).resolve().parents[1] / "data" / "toronto"
fr = TorontoFrame()
x0, y0, x1, y1 = TOR_BBOX_LOCAL
W, H = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
t_fwd = Transformer.from_crs(2952, 2958, always_xy=True)
t_inv = Transformer.from_crs(2958, 2952, always_xy=True)
corners = fr.local_to_utm(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
bx, by = t_inv.transform(corners[:, 0], corners[:, 1])
bbox = (bx.min() - 50, by.min() - 50, bx.max() + 50, by.max() + 50)


def to_px(xy):
    ux, uy = t_fwd.transform(xy[:, 0], xy[:, 1])
    loc = fr.utm_to_local(np.column_stack([ux, uy]))
    c = (loc[:, 0] - x0) / RES - 0.5
    r = (y1 - loc[:, 1]) / RES - 0.5
    return np.column_stack([c, r])


def rings(geom):
    for poly in shapely.get_parts(geom):
        yield shapely.get_coordinates(poly.exterior), True
        for it in poly.interiors:
            yield shapely.get_coordinates(it), False


SH = 4  # cv2 sub-pixel shift bits


def read(name):
    meta, _, geom, fields = pyogrio.raw.read(root / "vector" / f"topographic-mapping-{name}.gpkg", bbox=bbox)
    cols = dict(zip(meta["fields"], fields))
    return shapely.from_wkb(geom), cols


def raster_polys(name):
    geoms, cols = read(name)
    fill = np.zeros((H, W), np.uint8)
    edge = np.zeros((H, W), np.uint8)
    for g in geoms:
        if g is None:
            continue
        ext, holes = [], []
        for xy, outer in rings(g):
            p = np.round(to_px(xy[:, :2]) * (1 << SH)).astype(np.int32)
            (ext if outer else holes).append(p)
        cv2.fillPoly(fill, ext, 1, shift=SH)
        if holes:
            cv2.fillPoly(fill, holes, 0, shift=SH)
        cv2.polylines(edge, ext + holes, True, 1, 1, shift=SH)
    print(name, len(geoms), sorted(set(map(str, cols.get("SUBTYPE_DESC", []))))[:10])
    return fill, edge, cols


bld, bld_e, _ = raster_polys("building-outlines")
road, road_e, _ = raster_polys("edge-of-road")
side, _, _ = raster_polys("physical-area-of-sidewalks")
pgeoms, _ = read("poles")
pole = np.zeros((H, W), np.uint8)
pp = to_px(shapely.get_coordinates(pgeoms))
for c, r in np.round(pp).astype(int):
    if 0 <= r < H and 0 <= c < W:
        cv2.circle(pole, (c, r), 1, 1, -1)
print("poles", len(pgeoms))

cc, rr = np.meshgrid(np.arange(W), np.arange(H))
u = np.stack([x0 + (cc + .5) * RES, y1 - (rr + .5) * RES], -1) @ fr.axis
test = u > fr.cuts[1] - fr.guard
out = dict(building=bld, building_edge=bld_e, road=road, road_edge=road_e, sidewalk=side, pole=pole)
for k in out:
    out[k][test] = 0
np.savez_compressed(root / "vector_layers_0p25.npz", res=RES, bbox=np.array(TOR_BBOX_LOCAL), **out)
prev = np.zeros((H, W, 3), np.uint8)
prev[out["road"] > 0] = (90, 90, 90)
prev[out["sidewalk"] > 0] = (160, 160, 60)
prev[out["building"] > 0] = (40, 40, 200)
prev[out["road_edge"] > 0] = (255, 255, 255)
prev[out["pole"] > 0] = (0, 255, 0)
cv2.imwrite(str(root / "preview_vector.jpg"), cv2.resize(prev, (W // 4, H // 4), interpolation=cv2.INTER_AREA))
print({k: float(v.mean()) for k, v in out.items()})
