"""Is the ortho error a camera-angle (relief-displacement) effect, and can it be calibrated offline?

Offline only, ALS train+val maps and the ortho; test never read.
1) Per ALS building (LAS class 6): shift of the ortho building probability relative to the ALS footprint
   (masked NCC, +-4 m) and roof height (median nDSM). Relief displacement predicts shift = b + h * t locally
   (t = tan(view angle) * direction away from the photo nadir, b = ground-level georeferencing error).
   Leave-one-out within 150 m neighbourhoods: constant model (b) vs height model (b + h t).
2) Displacement field: ortho structure (building|tall) vs ALS structure, 60 m windows on a 20 m grid,
   +-3 m search. Applied to the FFT pose as a fixed offline correction; global ALS->GT datum vector from TRAIN GT only.
Writes results/relief_buildings.json, data/toronto_full/map2d/ortho_shift_field.npz, results/relief_correction.json.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "--maps", "als"]
sys.path.insert(0, str(ROOT / "tools"))
import eval_2d as E  # noqa: E402

RES, H, W, X0, Y1 = E.RES, E.H, E.W, E.X0, E.Y1
cv2.setNumThreads(8)


def als_height_and_masks():
    pts = np.concatenate([np.load(E.PREP / s / "map_0p30.npy") for s in ("train", "val")]).astype(np.float64)
    cls = np.concatenate([np.load(E.PREP / s / "map_class.npy") for s in ("train", "val")])
    f = 8
    gh, gw = H // f + 1, W // f + 1
    g = pts[cls == 2]
    gi = np.clip(((Y1 - g[:, 1]) / (RES * f)).astype(int), 0, gh - 1)
    gj = np.clip(((g[:, 0] - X0) / (RES * f)).astype(int), 0, gw - 1)
    key = gi * gw + gj
    o = np.lexsort((g[:, 2], key))
    key, z = key[o], g[o, 2]
    u, st, cnt = np.unique(key, return_index=True, return_counts=True)
    dtm = np.full(gh * gw, np.nan)
    dtm[u] = z[st + cnt // 2]
    dtm = dtm.reshape(gh, gw)
    _, (ri, ci) = ndimage.distance_transform_edt(np.isnan(dtm), return_indices=True)
    dtm = dtm[ri, ci]
    i = ((Y1 - pts[:, 1]) / RES).astype(int)
    j = ((pts[:, 0] - X0) / RES).astype(int)
    ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    h = pts[:, 2] - dtm[np.clip(i // f, 0, gh - 1), np.clip(j // f, 0, gw - 1)]
    cover = np.zeros((H // 8 + 1, W // 8 + 1), bool)
    cover[i[ok] // 8, j[ok] // 8] = True
    hb = np.zeros((H, W), np.float32)
    sel = ok & (h > 2.5) & (h < 150) & (cls != 2)
    np.maximum.at(hb, (i[sel], j[sel]), h[sel].astype(np.float32))
    st3 = np.ones((3, 3), bool)
    obj = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(hb > 0, st3, iterations=2)), st3)
    bsel = ok & (h > 2.0) & (h < 150) & (cls == 6)
    bld = np.zeros((H, W), bool)
    bld[i[bsel], j[bsel]] = True
    bld = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(bld, st3, iterations=2)), st3)
    oth = np.zeros((H, W), bool)
    sel = ok & (h > 2.5) & (h < 40) & (cls != 6) & (cls != 2)
    oth[i[sel], j[sel]] = True
    oth = ndimage.binary_closing(oth, st3) & ~bld
    return bld, hb, oth, cover, obj


def match(tpl, img, mask=None):
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=-1, posinf=-1, neginf=-1)
    i, j = np.unravel_index(np.argmax(res), res.shape)
    if not (0 < i < res.shape[0] - 1 and 0 < j < res.shape[1] - 1):
        return None

    def sub(v0, v1, v2):
        d = v0 - 2 * v1 + v2
        return 0.0 if abs(d) < 1e-9 else 0.5 * (v0 - v2) / d
    di, dj = sub(*res[i - 1:i + 2, j]), sub(*res[i, j - 1:j + 2])
    c0, c1 = (res.shape[0] - 1) / 2, (res.shape[1] - 1) / 2
    return (j + dj - c1) * RES, -(i + di - c0) * RES, float(res[i, j])


def buildings(bld, hb, P):
    lab, n = ndimage.label(bld)
    sl = ndimage.find_objects(lab)
    S, PAD = int(5 / RES), int(6 / RES)
    out = []
    for k, s in enumerate(sl, 1):
        area = (s[0].stop - s[0].start) * (s[1].stop - s[1].start) * RES * RES
        if area < 30 or area > 20000:
            continue
        r0, r1 = s[0].start - PAD, s[0].stop + PAD
        c0, c1 = s[1].start - PAD, s[1].stop + PAD
        if r0 - S < 0 or c0 - S < 0 or r1 + S > H or c1 + S > W:
            continue
        m = (lab[r0:r1, c0:c1] == k)
        if m.sum() * RES * RES < 25:
            continue
        tpl = m.astype(np.float32)
        img = np.asarray(P[r0 - S:r1 + S, c0 - S:c1 + S], np.float32)
        if img.max() < 0.5:
            continue
        r = match(tpl, img)
        if r is None or r[2] < 0.45:
            continue
        hh = hb[r0:r1, c0:c1][m]
        hh = hh[hh > 0]
        if len(hh) < 20:
            continue
        cy, cx = ndimage.center_of_mass(m)
        out.append(dict(x=X0 + (c0 + cx + .5) * RES, y=Y1 - (r0 + cy + .5) * RES, h=float(np.median(hh)),
                        area=float(m.sum() * RES * RES), dx=r[0], dy=r[1], ncc=r[2]))
    return out


def loo_models(B, rad=150.0, kmin=10):
    X = np.array([[b["x"], b["y"]] for b in B])
    h = np.array([b["h"] for b in B])
    d = np.array([[b["dx"], b["dy"]] for b in B])
    tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(X)
    e0, e1, e_none, T, Bc = [], [], [], [], []
    for i in range(len(B)):
        nb = [j for j in tree.query_ball_point(X[i], rad) if j != i]
        if len(nb) < kmin or np.ptp(h[nb]) < 3:
            continue
        hn, dn = h[nb], d[nb]
        # robust (Huber-ish) via 2 IRLS passes
        A = np.column_stack([np.ones(len(nb)), hn])
        w = np.ones(len(nb))
        for _ in range(3):
            coef = np.linalg.lstsq(A * w[:, None], dn * w[:, None], rcond=None)[0]
            rr = np.hypot(*(dn - A @ coef).T)
            w = 1 / np.maximum(1, rr / 0.5)
        b0 = np.average(dn, axis=0, weights=1 / np.maximum(1, np.hypot(*(dn - np.median(dn, 0)).T) / 0.5))
        pred1 = coef[0] + coef[1] * h[i]
        e1.append(np.hypot(*(d[i] - pred1)))
        e0.append(np.hypot(*(d[i] - b0)))
        e_none.append(np.hypot(*d[i]))
        T.append(coef[1]); Bc.append(coef[0])
    if not e0:
        return dict(n=0, T=[], B=[])
    return dict(n=len(e0), loo_none=float(np.median(e_none)), loo_const=float(np.median(e0)),
                loo_height=float(np.median(e1)), tan_med=float(np.median(np.hypot(*np.array(T).T))),
                b_med=float(np.median(np.hypot(*np.array(Bc).T))), T=np.array(T).tolist(), B=np.array(Bc).tolist())


def shift_field(A_, O_, cover, step=20.0, win=60.0, sr=3.0):
    s, w, r = int(step / RES), int(win / RES), int(sr / RES)
    gy = np.arange(w // 2 + r, H - w // 2 - r, s)
    gx = np.arange(w // 2 + r, W - w // 2 - r, s)
    F = np.full((len(gy), len(gx), 3), np.nan, np.float32)
    for a, i in enumerate(gy):
        for b, j in enumerate(gx):
            if not cover[i // 8, j // 8]:
                continue
            tpl = A_[i - w // 2:i + w // 2, j - w // 2:j + w // 2]
            if tpl.mean() < 0.03 or tpl.mean() > 0.6:
                continue
            img = O_[i - w // 2 - r:i + w // 2 + r, j - w // 2 - r:j + w // 2 + r]
            m = match(tpl, img)
            if m is not None and m[2] > 0.3:
                F[a, b] = m
    return dict(x=(X0 + (gx + .5) * RES), y=(Y1 - (gy + .5) * RES), F=F)


def field_at(fd, x, y, sig=25.0):
    gx, gy, F = fd["x"], fd["y"], fd["F"]
    j0, i0 = np.searchsorted(gx, x), np.searchsorted(-gy, -y)
    k = int(3 * sig / (gx[1] - gx[0])) + 1
    ii = slice(max(i0 - k, 0), i0 + k); jj = slice(max(j0 - k, 0), j0 + k)
    sub = F[ii, jj]
    yy, xx = np.meshgrid(gy[ii], gx[jj], indexing="ij")
    ok = np.isfinite(sub[..., 0])
    if ok.sum() < 3:
        return None
    wgt = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))[ok] * sub[..., 2][ok]
    return np.array([np.average(sub[..., 0][ok], weights=wgt), np.average(sub[..., 1][ok], weights=wgt)])


def main():
    P = np.load(E.AREA / "seg_probs_0p25.npy", mmap_mode="r")
    print("ALS masks...", flush=True)
    bld, hb, oth, cover, obj = als_height_and_masks()
    Pb = np.asarray(P[2][:H, :W], np.float32)
    Po = np.asarray(P[3][:H, :W], np.float32)
    O_ = np.maximum(Pb, Po)
    B = buildings(obj, hb, O_)
    print("buildings", len(B), flush=True)
    M = loo_models(B)
    hs = np.array([b["h"] for b in B]); ds = np.hypot(*np.array([[b["dx"], b["dy"]] for b in B]).T)
    bins = [(2, 6), (6, 10), (10, 15), (15, 25), (25, 150)]
    hb_tab = [dict(h=f"{lo}-{hi}", n=int(((hs >= lo) & (hs < hi)).sum()), med_shift=float(np.median(ds[(hs >= lo) & (hs < hi)])) if ((hs >= lo) & (hs < hi)).any() else None) for lo, hi in bins]
    (ROOT / "results/relief_buildings.json").write_text(json.dumps(dict(buildings=B, loo={k: v for k, v in M.items() if k not in ("T", "B")}, T=M["T"], Bc=M["B"], height_bins=hb_tab)))
    print(json.dumps({k: v for k, v in M.items() if k not in ("T", "B")}), hb_tab, flush=True)

    print("shift field...", flush=True)
    A_ = (bld | oth).astype(np.float32)
    fd = shift_field(A_, O_, cover)
    np.savez_compressed(E.AREA / "map2d/ortho_shift_field.npz", **fd)
    print("field cells", int(np.isfinite(fd["F"][..., 0]).sum()), flush=True)

    correction(fd)


def correction(fd):
    """FFT pose corrected by the offline field D (ALS-vs-ortho, map only) and optionally the TRAIN-GT datum c."""
    def rows(n):
        return [r for r in json.loads((ROOT / f"results/{n}.json").read_text())["rows"] if "skip" not in r]
    c = np.mean([r["als"] for r in rows("bias_train")], 0)
    res = dict(datum_train=c.tolist(), metric="share with err<thr and |dyaw|<5 deg over all frames; med over err<2 m")
    for split, n in (("train", "bias_train"), ("val", "bias_val")):
        R = rows(n)
        f = np.array([r["fft"] for r in R])
        D = np.array([field_at(fd, *(np.array(r["gt"][:2]) + ff)) if field_at(fd, *(np.array(r["gt"][:2]) + ff)) is not None
                      else [0.0, 0.0] for r, ff in zip(R, f)])
        yaw = np.array([abs((r["fft_dyaw"] + 180) % 360 - 180) for r in R]) < 5
        V = dict(fft=f, datum_only=f - c, field_only=f - D, field_datum=f - D - c)
        res[split] = dict(n=len(R), **{k: dict(ok1=float(((np.hypot(*v.T) < 1) & yaw).mean()),
                                              ok05=float(((np.hypot(*v.T) < 0.5) & yaw).mean()),
                                              med_ok2=float(np.median(np.hypot(*v.T)[np.hypot(*v.T) < 2])))
                                        for k, v in V.items()})
    (ROOT / "results/relief_correction.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res

if __name__ == "__main__":
    main()
