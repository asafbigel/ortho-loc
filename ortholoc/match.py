"""Fast BEV-to-orthophoto-layer matcher: FFT correlation over yaw, coarse-to-fine.

Conventions: map layers (C,H,W), row0 = ymax, col0 = xmin; scan BEV (C,n,n) centred on the sensor, row0 = +y.
pose = (x, y, yaw) of the sensor in the local map frame (world = Rz(yaw) p + t).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import bev as bevmod

DATA = Path(__file__).resolve().parents[1] / "data" / "toronto"
WEIGHTS = (1.0, 1.0, 1.0)


@dataclass
class MapLayers:
    L: torch.Tensor  # (C,H,W)
    res: float
    x0: float
    y1: float

    @classmethod
    def load(cls, variant="seg", res=0.5, device="cpu", area=None):
        d = DATA if area is None else DATA.parent / area
        meta = json.loads((d / "layers_meta.json").read_text())
        x0, _, _, y1 = meta["bbox_local"]
        L = np.load(d / f"layers_{variant}_{str(res).replace('.', 'p')}.npy")
        return cls(torch.from_numpy(L).to(device), res, x0, y1)

    def neutral(self):
        if not hasattr(self, "_neutral"):
            self._neutral = self.L.flatten(1).median(1).values
        return self._neutral

    def window(self, cx, cy, half):
        """Crop (C, 2h, 2h) centred at (cx, cy); pads with neutral. Returns crop and its (x0, y1)."""
        n = int(math.ceil(half / self.res))
        c0 = int(round((cx - self.x0) / self.res)) - n
        r0 = int(round((self.y1 - cy) / self.res)) - n
        C, H, W = self.L.shape
        out = self.neutral()[:, None, None].expand(C, 2 * n, 2 * n).clone()
        rs, re, cs, ce = max(r0, 0), min(r0 + 2 * n, H), max(c0, 0), min(c0 + 2 * n, W)
        if rs < re and cs < ce:
            out[:, rs - r0:re - r0, cs - c0:ce - c0] = self.L[:, rs:re, cs:ce]
        return out, self.x0 + c0 * self.res, self.y1 - r0 * self.res


def rotate_bev(B, yaws):
    """B (C,n,n) -> (Y,C,n,n): BEV rotated into map orientation for each yaw."""
    Y = len(yaws)
    c, s = torch.cos(yaws), torch.sin(yaws)
    theta = torch.zeros(Y, 2, 3, dtype=B.dtype, device=B.device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
    grid = F.affine_grid(theta, (Y, B.shape[0], B.shape[1], B.shape[2]), align_corners=False)
    rotated = F.grid_sample(B[None].expand(Y, -1, -1, -1), grid, mode="bilinear", align_corners=False)
    # Bilinear resampling on a discrete lattice is not mass-preserving.
    # Keep the original per-channel mass (including the sparse-channel cap
    # applied by the caller), so a constant map gives a yaw-independent score.
    # The scan loaders supply circular support within the square BEV.
    mass = rotated.sum(dim=(-2, -1), keepdim=True)
    target = B.sum(dim=(-2, -1), keepdim=True)[None]
    scale = torch.where(mass > 0, target / mass.clamp_min(torch.finfo(B.dtype).tiny), 0.0)
    return rotated * scale


def correlate(Mw, Sy, w):
    """Mw (C,Hm,Wm), Sy (Y,C,n,n) -> scores (Y, Hm-n+1, Wm-n+1) = sum_c w_c sum_p S(p) M(p+t)."""
    C, Hm, Wm = Mw.shape
    n = Sy.shape[-1]
    P, Q = Hm, Wm
    FM = torch.fft.rfft2(Mw * w[:, None, None], s=(P, Q))
    out = None
    FS = torch.fft.rfft2(Sy, s=(P, Q))
    out = torch.fft.irfft2((FM[None] * FS.conj()).sum(1), s=(P, Q))
    return out[:, : Hm - n + 1, : Wm - n + 1]


@dataclass
class Prior:
    x: float
    y: float
    radius: float  # metres (square half-size)
    yaw: float = 0.0  # rad
    yaw_range: float = math.pi  # +- rad


def search(maps: MapLayers, scan_points, prior: Prior, yaw_step_deg=2.0, w=WEIGHTS, chunk=36, bev=None):
    """Dense search inside the prior. Returns dict(volume (Y,h,w) np, yaws, x0, y1, res, best=(x,y,yaw,score))."""
    dev = maps.L.device
    r = bevmod.R_MAX
    if bev is None:
        bev = bevmod.scan_bev(scan_points, res=maps.res)
    B = torch.from_numpy(bev).to(dev)
    # per-channel normalisation: score = sum_c w_c * mean log-likelihood over that channel's scan cells
    B = B * (1000.0 / B.flatten(1).sum(1).clamp_min(20))[:, None, None]
    n = B.shape[-1]
    nh = n // 2
    Mw, wx0, wy1 = maps.window(prior.x, prior.y, prior.radius + r)
    ny = max(1, int(round(2 * prior.yaw_range / math.radians(yaw_step_deg))))
    if prior.yaw_range >= math.pi - 1e-6:
        yaws = prior.yaw + torch.arange(ny, device=dev) * (2 * math.pi / ny)
    else:
        yaws = prior.yaw + torch.linspace(-prior.yaw_range, prior.yaw_range, ny + 1, device=dev)
    wt = torch.tensor(w, dtype=Mw.dtype, device=dev)
    vols = []
    for i in range(0, len(yaws), chunk):
        vols.append(correlate(Mw, rotate_bev(B, yaws[i:i + chunk]), wt))
    V = torch.cat(vols)  # (Y, h, w): index t -> sensor at pixel t + nh
    # restrict to the prior square
    k = int(round(prior.radius / maps.res))
    cpix = V.shape[-1] // 2
    V = V[:, max(cpix - k, 0):cpix + k + 1, max(cpix - k, 0):cpix + k + 1]
    off = max(cpix - k, 0)
    vx0 = wx0 + (off + nh) * maps.res  # sensor x for column 0 of V (sensor sits on a pixel corner)
    vy1 = wy1 - (off + nh) * maps.res
    flat = int(torch.argmax(V))
    yi, ri, ci = np.unravel_index(flat, V.shape)
    best = (vx0 + ci * maps.res, vy1 - ri * maps.res, float(yaws[yi]), float(V[yi, ri, ci]))
    return dict(volume=V, yaws=yaws, x0=vx0, y1=vy1, res=maps.res, best=best, n_points=int(bev[0].sum() + bev[1].sum()))


def search_many(maps: MapLayers, priors, yaw_step_deg, w, bev):
    """Same as search() for several priors sharing radius / yaw_range, in one batched GPU pass. Returns list of best."""
    dev = maps.L.device
    r = bevmod.R_MAX
    B = torch.from_numpy(bev).to(dev)
    B = B * (1000.0 / B.flatten(1).sum(1).clamp_min(20))[:, None, None]
    n = B.shape[-1]
    nh = n // 2
    p0 = priors[0]
    wins = [maps.window(p.x, p.y, p.radius + r) for p in priors]
    Mw = torch.stack([m for m, _, _ in wins])  # (K,C,Hm,Wm)
    ny = max(1, int(round(2 * p0.yaw_range / math.radians(yaw_step_deg))))
    lin = torch.linspace(-p0.yaw_range, p0.yaw_range, ny + 1, device=dev)
    yaws = torch.tensor([p.yaw for p in priors], device=dev)[:, None] + lin[None]  # (K,Y)
    K, Y = yaws.shape
    wt = torch.tensor(w, dtype=Mw.dtype, device=dev)
    Sy = rotate_bev(B, yaws.flatten()).view(K, Y, *B.shape)
    _, C, Hm, Wm = Mw.shape
    FM = torch.fft.rfft2(Mw * wt[None, :, None, None], s=(Hm, Wm))
    FS = torch.fft.rfft2(Sy, s=(Hm, Wm))
    V = torch.fft.irfft2((FM[:, None] * FS.conj()).sum(2), s=(Hm, Wm))[..., : Hm - n + 1, : Wm - n + 1]
    k = int(round(p0.radius / maps.res))
    cpix = V.shape[-1] // 2
    off = max(cpix - k, 0)
    V = V[..., off:cpix + k + 1, off:cpix + k + 1]
    sc, flat = V.flatten(1).max(1)
    flat, sc, yaws_c = flat.cpu().numpy(), sc.cpu().numpy(), yaws.cpu().numpy()
    out = []
    for i, (_, wx0, wy1) in enumerate(wins):
        yi, ri, ci = np.unravel_index(int(flat[i]), V.shape[1:])
        out.append((wx0 + (off + nh) * maps.res + ci * maps.res, wy1 - (off + nh) * maps.res - ri * maps.res, float(yaws_c[i, yi]), float(sc[i])))
    return out


def peaks(res, k=5, nms_m=8.0):
    """Top-k peaks of max-over-yaw with spatial NMS."""
    V = res["volume"]
    best, arg = V.max(0)
    r = max(1, int(round(nms_m / res["res"])))
    mx = F.max_pool2d(best[None, None], 2 * r + 1, 1, r)[0, 0]
    cand = torch.nonzero(best == mx)
    sc = best[cand[:, 0], cand[:, 1]]
    order = torch.argsort(sc, descending=True)[:k]
    out = []
    for o in order:
        ri, ci = cand[o].tolist()
        out.append((res["x0"] + ci * res["res"], res["y1"] - ri * res["res"], float(res["yaws"][arg[ri, ci]]), float(sc[o])))
    return out


def need_bevs(stages, w=WEIGHTS):
    """{res: mark_needed} for the given stages (same rule localize uses)."""
    out = {}
    for st in stages:
        ws = st[2] if len(st) > 2 else w
        out[st[0].res] = out.get(st[0].res, False) or (len(ws) > 2 and ws[2] != 0)
    return out


def localize(scan_points, prior: Prior, stages, w=WEIGHTS, k=5, refine_radius=3.0, refine_yaw_deg=3.0, rank="fine", alpha=1.0, bevs=None):
    """Coarse-to-fine. stages: list of (MapLayers, yaw_step_deg[, weights]). Returns pose, candidates, timings."""
    if not stages or k < 1:
        raise ValueError("localize requires at least one stage and k >= 1")
    t0 = time.perf_counter()
    cache = dict(bevs or {})  # optional precomputed {res: bev} (must use need_bevs() semantics)

    stages = [(st[0], st[1], st[2] if len(st) > 2 else w) for st in stages]
    # the markings channel is only rasterised if some stage at that resolution actually weights it
    need_mark = need_bevs(stages)

    def B(m):
        if m.res not in cache:
            cache[m.res] = bevmod.scan_bev(scan_points, res=m.res, mark=need_mark[m.res])
        return cache[m.res]
    m0, ys0, w0 = stages[0]
    r0 = search(m0, scan_points, prior, ys0, w0, bev=B(m0))
    cands = peaks(r0, k=k)
    times = {"coarse": time.perf_counter() - t0}
    # refine all candidates together (one batched pass per stage)
    cur = [c[:3] for c in cands]
    best_s = [c[3] for c in cands]
    rad, yr = refine_radius, math.radians(refine_yaw_deg)
    for m, ys, ws in stages[1:]:
        bb = search_many(m, [Prior(c[0], c[1], rad, c[2], yr) for c in cur], ys, ws, B(m))
        cur = [b[:3] for b in bb]
        best_s = [b[3] for b in bb]
        rad, yr = 2.5 * m.res, math.radians(ys) * 1.5
    refined = [(*c, bs, cd[3]) for c, bs, cd in zip(cur, best_s, cands)]
    times["total"] = time.perf_counter() - t0
    if len(stages) == 1 or rank == "coarse":
        key = lambda t: t[4]
    elif rank == "sum":
        key = lambda t: t[3] + alpha * t[4]
    else:
        key = lambda t: t[3]
    refined.sort(key=lambda t: -key(t))
    margin = key(refined[0]) - key(refined[1]) if len(refined) > 1 else float("nan")
    return dict(pose=refined[0][:3], score=key(refined[0]), margin=margin, candidates=refined, coarse=r0, times=times)
