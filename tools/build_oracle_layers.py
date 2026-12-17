"""Diagnostic "oracle" map layers from ALS labels (instead of the learned ortho segmentation) + seg-vs-ALS IoU.

Usage: build_oracle_layers.py <area>   (area = tum | toronto_full)
  tum:          Bavaria ALS 2022 LAZ tiles (mls1tumcc3sec/air, EPSG:25832) -> TUM local ENU via TumFrame.
  toronto_full: prepared Toronto ALS train+val maps (PREP/{train,val}/map_0p30.npy; test never read).
Labels (same rule as build_als_labels.py): 255 nodata, 0 ground (nDSM<0.4), 1 low (0.4..2.5), 2 building, 3 tall (>2.5).
Writes data/<area>/als_labels_0p5.npz, layers_als_{0p25,0p5,1p0}.npy (variant "als"), seg_vs_als_iou.json.
The "als" variant isolates the matcher + scan side from the image segmentation: if it localizes and "seg" does not,
the failure is the segmentation (training generalization / ortho), not the runtime matcher.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc.frames import PREP  # noqa: E402

AREA = sys.argv[1]
D = ROOT / "data" / AREA
RES = 0.5
EPS = 0.05
bbox = json.loads((D / "layers_meta.json").read_text())["bbox_local"]
x0, y0, x1, y1 = bbox
W, H = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))


def clouds():
    """Yields (xyz local, is_building bool, is_ground bool, split id)."""
    if AREA == "tum":
        import laspy
        from ortholoc import tum
        F = tum.TumFrame(bbox)
        for f in sorted((Path.home() / "datasets/mls1tumcc3sec/air").glob("*.laz")):
            las = laspy.read(f)
            e, n, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z, np.float32)
            loc = F.utm_to_local(np.c_[e, n])
            ok = (loc[:, 0] >= x0) & (loc[:, 0] < x1) & (loc[:, 1] >= y0) & (loc[:, 1] < y1)
            c = np.asarray(las.classification)[ok]
            print(f.name, int(ok.sum()))
            yield np.c_[loc[ok], z[ok]], c == 6, c == 2, 1
    else:
        for si, s in enumerate(["train", "val"]):
            xyz = np.load(PREP / s / "map_0p30.npy")
            cls = np.load(PREP / s / "map_class.npy")
            print(s, len(xyz))
            yield xyz, (cls == 6) | (cls == 17), cls == 2, si


zmax = np.full(H * W, -np.inf, np.float32)
gmin = np.full(H * W, np.inf, np.float32)
nb = np.zeros(H * W, np.int32)
na = np.zeros(H * W, np.int32)
split = np.full(H * W, 255, np.uint8)
for xyz, isb, isg, si in clouds():
    c = ((xyz[:, 0] - x0) / RES).astype(np.int64)
    r = ((y1 - xyz[:, 1]) / RES).astype(np.int64)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    idx = r[ok] * W + c[ok]
    z = xyz[ok, 2].astype(np.float32)
    np.maximum.at(zmax, idx, z)
    g = isg[ok]
    np.minimum.at(gmin, idx[g], z[g])
    np.add.at(na, idx, 1)
    np.add.at(nb, idx[isb[ok]], 1)
    split[idx] = si
zmax, gmin = zmax.reshape(H, W), gmin.reshape(H, W)
has = np.isfinite(zmax)
gm = np.isfinite(gmin)
_, (ri, ci) = ndimage.distance_transform_edt(~gm, return_indices=True)
dtm = cv2.GaussianBlur(gmin[ri, ci].astype(np.float32), (0, 0), 1.0)
ndsm = np.where(has, zmax - dtm, np.nan)
nb, na = nb.reshape(H, W), na.reshape(H, W)
lab = np.full((H, W), 255, np.uint8)
lab[has & (ndsm < 0.4)] = 0
lab[has & (ndsm >= 0.4) & (ndsm < 2.5)] = 1
lab[has & (ndsm >= 2.5)] = 3
lab[has & (nb > 0.5 * na) & (ndsm >= 1.0)] = 2
split = split.reshape(H, W)
np.savez_compressed(D / "als_labels_0p5.npz", res=RES, bbox=np.array(bbox), labels=lab, split=split)
print("label frac", {i: round(float((lab == i).mean()), 4) for i in [0, 1, 2, 3, 255]})

# --- seg vs ALS IoU (seg probs 0.25 m -> 0.5 m mean, argmax) ---
P = np.load(D / "seg_probs_0p25.npy", mmap_mode="r")
Hp, Wp = P.shape[1] // 2, P.shape[2] // 2
P5 = np.asarray(P[:, :2 * Hp, :2 * Wp], np.float32).reshape(4, Hp, 2, Wp, 2).mean((2, 4))
hh, ww = min(H, Hp), min(W, Wp)
seg = P5[:, :hh, :ww].argmax(0)
segvalid = P5[:, :hh, :ww].sum(0) > 0.5
L = lab[:hh, :ww]
names = ["ground", "low", "building", "tall"]
rep = {}
for s_name, smask in ([("all", np.ones_like(L, bool))] if AREA == "tum" else
                      [("train", split[:hh, :ww] == 0), ("val", split[:hh, :ww] == 1)]):
    m = segvalid & (L != 255) & smask
    iou = {}
    for k, nm in enumerate(names):
        a, b = (seg == k) & m, (L == k) & m
        u = (a | b).sum()
        iou[nm] = round(float((a & b).sum() / u), 3) if u else None
    conf = np.zeros((4, 4), int)
    np.add.at(conf, (L[m], seg[m]), 1)
    rep[s_name] = dict(cells=int(m.sum()), iou=iou, miou=round(float(np.mean([v for v in iou.values() if v is not None])), 3),
                       acc=round(float((seg[m] == L[m]).mean()), 3), confusion_rows_als_cols_seg=conf.tolist())
    # binary "structure" (building|tall) agreement: what the matcher's L_high actually needs
    a, b = (seg >= 2) & m, (L >= 2) & m
    rep[s_name]["iou_structure"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 3)
    # best global shift of seg building vs ALS building (ortho lean / georef offset), +-6 m
    A = ndimage.gaussian_filter(((seg == 2) & m).astype(np.float32), 1)
    B = ndimage.gaussian_filter(((L == 2) & m).astype(np.float32), 1)
    best = (0, 0, -1)
    for dy in range(-12, 13):
        for dx in range(-12, 13):
            v = float((np.roll(np.roll(A, dy, 0), dx, 1) * B).sum())
            if v > best[2]:
                best = (dx * RES, -dy * RES, v)
    rep[s_name]["best_shift_seg_to_als_m(dx,dy)"] = best[:2]
(D / "seg_vs_als_iou.json").write_text(json.dumps(rep, indent=1))
print(json.dumps({k: {kk: v[kk] for kk in ("cells", "iou", "miou", "iou_structure", "best_shift_seg_to_als_m(dx,dy)")} for k, v in rep.items()}, indent=1))

# --- oracle layers on the area's 0.25 m layer grid ---
meta = json.loads((D / "layers_meta.json").read_text())
H25, W25 = meta["seg_0p25"]["shape"][1:]
lab25 = cv2.resize(lab, (W25, H25), interpolation=cv2.INTER_NEAREST) if (lab.shape[0] * 2, lab.shape[1] * 2) != (H25, W25) \
    else np.repeat(np.repeat(lab, 2, 0), 2, 1)
valid = lab25 != 255
pb = (lab25 == 2).astype(np.float32)
pt = (lab25 == 3).astype(np.float32)


def pool(a, f):
    Hh, Ww = a.shape[-2] // f * f, a.shape[-1] // f * f
    a = a[..., :Hh, :Ww]
    return a.reshape(*a.shape[:-2], Hh // f, f, Ww // f, f).mean((-3, -1))


Lg = np.log(EPS + np.clip(1 - pb - pt, 0, 1))
Lh = np.log(EPS + np.clip(ndimage.maximum_filter(pb, 7) + pt, 0, 1))
for res, f in [(0.25, 1), (0.5, 2), (1.0, 4)]:
    Ls = np.stack([pool(Lg, f), pool(Lh, f), np.zeros_like(pool(Lg, f))])
    v = pool(valid.astype(np.float32), f) > 0.5
    for k in range(2):
        Ls[k][~v] = np.median(Ls[k][v])
    ref = meta[f"seg_{str(res).replace('.', 'p')}"]["shape"]
    out = np.zeros(ref, np.float32)
    hh, ww = min(ref[1], Ls.shape[1]), min(ref[2], Ls.shape[2])
    out[:] = np.median(Ls[:, v], axis=1)[:, None, None] if v.any() else 0
    out[:, :hh, :ww] = Ls[:, :hh, :ww]
    np.save(D / f"layers_als_{str(res).replace('.', 'p')}.npy", out)
    print("layers_als", res, out.shape)
pal = np.array([[90, 90, 90], [0, 200, 255], [40, 40, 220], [40, 160, 40]] + [[0, 0, 0]] * 252, np.uint8)
cv2.imwrite(str(D / "preview_als_labels.jpg"), pal[lab][::2, ::2] if AREA != "tum" else pal[lab])
