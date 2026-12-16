"""Scan -> BEV channels (levelled sensor frame, sensor at centre, x right / y up)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

R_MAX = 40.0
CH = ("free", "high", "mark")  # free = ground return with no structure above (open sky)


def ground_height(xyz, cell=2.0, r=R_MAX):
    n = int(2 * r / cell)
    ix = np.clip(((xyz[:, 0] + r) / cell).astype(int), 0, n - 1)
    iy = np.clip(((xyz[:, 1] + r) / cell).astype(int), 0, n - 1)
    g = np.full(n * n, np.inf, np.float32)
    np.minimum.at(g, iy * n + ix, xyz[:, 2])
    g = g.reshape(n, n)
    ok = np.isfinite(g)
    if not ok.any():
        return np.full(len(xyz), -2.0, np.float32)
    # reject cells far above the robust local ground (cells with only walls/cars)
    _, (ri, ci) = ndimage.distance_transform_edt(~ok, return_indices=True)
    g = g[ri, ci]
    lo = ndimage.minimum_filter(g, 5)
    g = np.where(g > lo + 1.0, lo, g)
    g = ndimage.uniform_filter(g, 3)
    return g[iy, ix]


def scan_bev(points, res=0.5, r=R_MAX, h_hi=2.0, h_gnd=0.25, mark=True):
    """points Nx4 (x,y,z,i). Returns (C,H,W) float32, row0 = +y (north-up like the map).
    mark=False leaves the markings channel empty (skips the costly median filter; use when its weight is 0)."""
    xyz, inten = points[:, :3], points[:, 3]
    h = xyz[:, 2] - ground_height(xyz, r=r)
    n = int(round(2 * r / res))
    c = ((xyz[:, 0] + r) / res).astype(int)
    rr = ((r - xyz[:, 1]) / res).astype(int)
    ok = (c >= 0) & (c < n) & (rr >= 0) & (rr < n)
    out = np.zeros((len(CH), n, n), np.float32)
    gnd = ok & (h < h_gnd)
    hi = ok & (h > h_hi) & (h < 25)
    out[0][rr[gnd], c[gnd]] = 1
    out[1][rr[hi], c[hi]] = 1
    out[0] *= 1 - out[1]
    # markings: ground returns with intensity well above the local ground median
    if mark and gnd.any():
        ig = np.zeros((n, n), np.float32); cnt = np.zeros((n, n), np.float32)
        np.add.at(ig, (rr[gnd], c[gnd]), inten[gnd]); np.add.at(cnt, (rr[gnd], c[gnd]), 1)
        im = np.where(cnt > 0, ig / np.maximum(cnt, 1), 0)
        med = ndimage.median_filter(im, size=int(4 / res) | 1)
        thr = np.maximum(2.0 * med, med + 15)
        out[2] = ((im > thr) & (cnt > 0)).astype(np.float32)
    return out
