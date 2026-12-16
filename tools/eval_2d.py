"""2D refinement after the ortho FFT: 2D scans against 2D maps (train+val only; test never read).

Scan forms (levelled sensor frame, heights from the scan's own ground estimate):
  flat   3D scan collapsed to 2D: structure returns 2..25 m above ground, 0.25 m voxel, <= --sample pts
  laser  simulated single-plane 2D laser: returns within +-0.4 deg of the sensor's horizontal plane,
         first hit per 0.5 deg azimuth bin (<= 720 rays), range 40 m
Maps (0.25 m raster over toronto_full, built offline and cached):
  als    ALS projected to 2D: building (cls 6) edges + other structure (cls 1/17, 2..25 m above DTM)
  ortho  orthophoto segmentation only: building (p>0.5) edges + tall vegetation (p>0.5); no ALS at runtime
Refiners (init = ortho FFT best pose fine[0], or GT for the basin / map-bias check):
  dt     Gauss-Newton on a truncated distance field to the map (likelihood field), IRLS Cauchy 0.3->0.15 m, gate 1 m (val-tuned on 40 frames)
  ndt    2D NDT (Biber & Strasser): 4 half-cell-shifted grids, 2 m then 1 m cells, Newton + backtracking
Writes results/<name>.json.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import bev as bevmod  # noqa: E402
from ortholoc import scans  # noqa: E402
from ortholoc.frames import PREP  # noqa: E402

AREA = ROOT / "data" / "toronto_full"
CACHE = AREA / "map2d"
RES = 0.25
TRUNC = 5.0
NDT_CELLS = (2.0, 1.0)
SHIFTS = ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5))

ap = argparse.ArgumentParser()
ap.add_argument("--cands", default="results/ndt_val_allframes_cands.json")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--sample", type=int, default=1500)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--maps", default="als,ortho")
ap.add_argument("--scans", default="flat,laser")
ap.add_argument("--methods", default="dt,ndt")
ap.add_argument("--dt_iters", type=int, default=15)
ap.add_argument("--dt_sig", default="0.3,0.15", help="Cauchy scale schedule start,end (m)")
ap.add_argument("--dt_gate", type=float, default=1.0, help="ignore points farther than this from the map (m)")
ap.add_argument("--basin", action="store_true", help="init = GT + offset (0.5,1,2,3,4 m random dir, yaw +-2 deg) instead of ortho/GT")
ap.add_argument("--ndt_iters", type=int, default=8)
ap.add_argument("--multi", action="store_true", help="also refine all fine candidates (dt) and keep the best cost")
ap.add_argument("--no_gt", action="store_true")
ap.add_argument("--name", default="r2d_val")
a = ap.parse_args()

META = json.loads((AREA / "layers_meta.json").read_text())
X0, _, _, Y1 = META["bbox_local"]
H, W = META["seg_0p25"]["shape"][1:]


# ----------------------------------------------------------------------------- offline map building
def edges(m):
    return m & ~ndimage.binary_erosion(m, iterations=1)


def als_masks():
    pts = np.concatenate([np.load(PREP / s / "map_0p30.npy") for s in ("train", "val")]).astype(np.float64)
    cls = np.concatenate([np.load(PREP / s / "map_class.npy") for s in ("train", "val")])
    # DTM at 2 m from ground returns, holes filled by nearest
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
    bad = np.isnan(dtm)
    _, (ri, ci) = ndimage.distance_transform_edt(bad, return_indices=True)
    dtm = dtm[ri, ci]
    i = ((Y1 - pts[:, 1]) / RES).astype(int)
    j = ((pts[:, 0] - X0) / RES).astype(int)
    ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    h = pts[:, 2] - dtm[np.clip(i // f, 0, gh - 1), np.clip(j // f, 0, gw - 1)]
    hi = ok & (h > 2.0) & (h < 25)
    bld = np.zeros((H, W), bool)
    oth = np.zeros((H, W), bool)
    sel = hi & (cls == 6)
    bld[i[sel], j[sel]] = True
    sel = hi & (cls != 6) & (cls != 2)
    oth[i[sel], j[sel]] = True
    st3 = np.ones((3, 3), bool)
    bld = ndimage.binary_closing(bld, st3, iterations=2)
    bld = ndimage.binary_fill_holes(bld)
    bld = ndimage.binary_opening(bld, st3)
    oth = ndimage.binary_closing(oth, st3) & ~bld
    return bld, oth


def ortho_masks():
    P = np.load(AREA / "seg_probs_0p25.npy", mmap_mode="r")  # (4,H,W) ground, low, bld, tall
    st3 = np.ones((3, 3), bool)
    bld = ndimage.binary_opening(np.asarray(P[2]) > 0.5, st3)
    bld = ndimage.binary_fill_holes(bld)
    oth = ndimage.binary_opening(np.asarray(P[3]) > 0.5, st3) & ~bld
    return bld[:H, :W], oth[:H, :W]


def build_ndt(pts, cell, shift):
    """pts (N,2) map points -> sorted keys, means (K,2), inverse covs (K,3: a,b,c of [[a,b],[b,c]])."""
    cx = np.floor((pts[:, 0] - X0) / cell - shift[0]).astype(np.int64)
    cy = np.floor((pts[:, 1] - (Y1 - H * RES)) / cell - shift[1]).astype(np.int64)
    key = cx * 1_000_003 + cy
    o = np.argsort(key, kind="stable")
    key, p = key[o], pts[o]
    u, st, cnt = np.unique(key, return_index=True, return_counts=True)
    keep = cnt >= 3
    s = lambda v: np.add.reduceat(v, st)
    n = cnt.astype(np.float64)
    mx, my = s(p[:, 0]) / n, s(p[:, 1]) / n
    sxx = s(p[:, 0] ** 2) / n - mx ** 2
    syy = s(p[:, 1] ** 2) / n - my ** 2
    sxy = s(p[:, 0] * p[:, 1]) / n - mx * my
    # eigen floor: lambda_min >= max(0.01 * lambda_max, (0.05 cell)^2) (2D analogue of the 3D floor)
    C = np.stack([np.stack([sxx, sxy], -1), np.stack([sxy, syy], -1)], -2)
    ev, V = np.linalg.eigh(C)
    lo = np.maximum(0.01 * ev[:, 1:], (0.05 * cell) ** 2)
    ev = np.maximum(ev, lo)
    Ci = (V / ev[:, None, :]) @ np.swapaxes(V, -1, -2)
    k = keep
    return dict(keys=u[k], mean=np.stack([mx, my], -1)[k].astype(np.float32),
                ci=np.stack([Ci[k, 0, 0], Ci[k, 0, 1], Ci[k, 1, 1]], -1).astype(np.float32), cell=cell, shift=shift)


def build_map(name):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return dict(dt=z["dt"], ndt=list(z["ndt"]), stats=z["stats"].item())
    t = time.perf_counter()
    bld, oth = als_masks() if name == "als" else ortho_masks()
    if name == "orthob":
        oth = np.zeros_like(bld)
    target = edges(bld) | oth
    dt = ndimage.distance_transform_edt(~target) * RES
    dt = np.minimum(dt, TRUNC).astype(np.float16)
    ii, jj = np.nonzero(target)
    pts = np.stack([X0 + (jj + 0.5) * RES, Y1 - (ii + 0.5) * RES], -1)
    ndt = [build_ndt(pts, c, s) for c in NDT_CELLS for s in SHIFTS]
    stats = dict(build_s=time.perf_counter() - t, target_cells=int(target.sum()), bld_cells=int(bld.sum()),
                 dt_mb=dt.nbytes / 1e6, ndt_cells=[int(len(g["keys"])) for g in ndt],
                 ndt_mb=sum(g["mean"].nbytes + g["ci"].nbytes + g["keys"].nbytes for g in ndt) / 1e6)
    np.savez(f, dt=dt, ndt=np.array(ndt, dtype=object), stats=np.array(stats, dtype=object))
    print(name, stats, flush=True)
    return dict(dt=dt, ndt=ndt, stats=stats)


# ----------------------------------------------------------------------------- scan forms
def scan_forms(points, rng):
    xyz = points[:, :3]
    h = xyz[:, 2] - bevmod.ground_height(xyz)
    r = np.linalg.norm(xyz[:, :2], axis=1)
    out = {}
    if "flat" in a.scans:
        s = (h > 2.0) & (h < 25) & (r > 2)
        q = xyz[s, :2]
        v = np.unique(np.floor(q / 0.25).astype(np.int64), axis=0, return_index=True)[1]
        q = q[v]
        if len(q) > a.sample:
            q = q[rng.choice(len(q), a.sample, replace=False)]
        out["flat"] = q.astype(np.float64)
    if "laser" in a.scans:
        el = np.degrees(np.arctan2(xyz[:, 2], np.maximum(r, 1e-6)))
        s = (np.abs(el) < 0.4) & (h > 0.3) & (r > 2)
        az = ((np.degrees(np.arctan2(xyz[s, 1], xyz[s, 0])) + 180) / 0.5).astype(int) % 720
        rr, q = r[s], xyz[s, :2]
        o = np.lexsort((rr, az))
        az, q = az[o], q[o]
        _, first = np.unique(az, return_index=True)
        out["laser"] = q[first].astype(np.float64)
    return out


# ----------------------------------------------------------------------------- refiners
M = {}


def dt_eval(D, q):
    u = (q[:, 0] - X0) / RES - 0.5
    v = (Y1 - q[:, 1]) / RES - 0.5
    j0 = np.floor(u).astype(np.int64)
    i0 = np.floor(v).astype(np.int64)
    ok = (i0 >= 0) & (i0 < H - 1) & (j0 >= 0) & (j0 < W - 1)
    i0, j0 = np.clip(i0, 0, H - 2), np.clip(j0, 0, W - 2)
    fu, fv = u - j0, v - i0
    d00, d01 = D[i0, j0].astype(np.float64), D[i0, j0 + 1].astype(np.float64)
    d10, d11 = D[i0 + 1, j0].astype(np.float64), D[i0 + 1, j0 + 1].astype(np.float64)
    d = (d00 * (1 - fu) + d01 * fu) * (1 - fv) + (d10 * (1 - fu) + d11 * fu) * fv
    du = ((d01 - d00) * (1 - fv) + (d11 - d10) * fv) / RES
    dv = ((d10 - d00) * (1 - fu) + (d11 - d01) * fu) / RES
    d = np.where(ok, d, TRUNC)
    return d, du * ok, -dv * ok  # gradient w.r.t. world x, y


def refine_dt(D, p, pose, iters):
    x, y, th = pose
    s0, s1 = (float(v) for v in a.dt_sig.split(","))
    sig_sched = np.geomspace(s0, s1, iters)
    for k in range(iters):
        c, s = math.cos(th), math.sin(th)
        rx, ry = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
        d, gx, gy = dt_eval(D, np.stack([rx + x, ry + y], -1))
        sg = sig_sched[k]
        w = (d < a.dt_gate) / (1 + (d / sg) ** 2)
        J = np.stack([gx, gy, -ry * gx + rx * gy], -1)
        Hm = (J * w[:, None]).T @ J + np.diag([1e-3, 1e-3, 1e-2]) * max(w.sum(), 1)
        g = (J * (w * d)[:, None]).sum(0)
        dx = -np.linalg.solve(Hm, g)
        dx[:2] = np.clip(dx[:2], -1.0, 1.0)
        dx[2] = np.clip(dx[2], -0.05, 0.05)
        x, y, th = x + dx[0], y + dx[1], th + dx[2]
        if k > 3 and abs(dx[0]) + abs(dx[1]) < 1e-3 and abs(dx[2]) < 1e-4:
            break
    c, s = math.cos(th), math.sin(th)
    d, _, _ = dt_eval(D, np.stack([c * p[:, 0] - s * p[:, 1] + x, s * p[:, 0] + c * p[:, 1] + y], -1))
    cost = float(np.mean(np.minimum(d, 1.0)))  # truncated mean distance (lower = better fit)
    return (x, y, th), cost


def ndt_terms(grids, p, pose, need_h=True):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    rx, ry = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
    qx, qy = rx + x, ry + y
    f, g, Hs = 0.0, np.zeros(3), np.zeros((3, 3))
    for G in grids:
        cell, sh = G["cell"], G["shift"]
        cx = np.floor((qx - X0) / cell - sh[0]).astype(np.int64)
        cy = np.floor((qy - (Y1 - H * RES)) / cell - sh[1]).astype(np.int64)
        key = cx * 1_000_003 + cy
        idx = np.searchsorted(G["keys"], key)
        idx = np.minimum(idx, len(G["keys"]) - 1)
        hit = G["keys"][idx] == key
        if not hit.any():
            continue
        idx = idx[hit]
        mu, ci = G["mean"][idx].astype(np.float64), G["ci"][idx].astype(np.float64)
        dx, dy = qx[hit] - mu[:, 0], qy[hit] - mu[:, 1]
        a_, b_, c_ = ci[:, 0], ci[:, 1], ci[:, 2]
        Cdx, Cdy = a_ * dx + b_ * dy, b_ * dx + c_ * dy  # C d
        e = np.exp(-0.5 * (dx * Cdx + dy * Cdy))
        f -= e.sum()
        if not need_h:
            continue
        jr = np.stack([-ry[hit], rx[hit]], -1)  # dq/dth
        dCJ = np.stack([Cdx, Cdy, Cdx * jr[:, 0] + Cdy * jr[:, 1]], -1)  # d^T C J_k
        g += (e[:, None] * dCJ).sum(0)
        # J^T C J
        JCJ = np.zeros((len(e), 3, 3))
        JCJ[:, 0, 0], JCJ[:, 0, 1], JCJ[:, 1, 1] = a_, b_, c_
        JCJ[:, 0, 2] = a_ * jr[:, 0] + b_ * jr[:, 1]
        JCJ[:, 1, 2] = b_ * jr[:, 0] + c_ * jr[:, 1]
        JCJ[:, 2, 2] = jr[:, 0] * (a_ * jr[:, 0] + b_ * jr[:, 1]) + jr[:, 1] * (b_ * jr[:, 0] + c_ * jr[:, 1])
        JCJ[:, 1, 0], JCJ[:, 2, 0], JCJ[:, 2, 1] = JCJ[:, 0, 1], JCJ[:, 0, 2], JCJ[:, 1, 2]
        sec = np.zeros((len(e), 3, 3))
        sec[:, 2, 2] = -(Cdx * rx[hit] + Cdy * ry[hit])  # d^T C d2q/dth2, d2q/dth2 = -R p
        Hs += (e[:, None, None] * (-dCJ[:, :, None] * dCJ[:, None, :] + JCJ + sec)).sum(0)
    return f, g, Hs


def refine_ndt(levels, p, pose, iters):
    pose = np.array(pose, float)
    for grids in levels:
        f, g, Hs = ndt_terms(grids, p, pose)
        for _ in range(iters):
            ev = np.linalg.eigvalsh(Hs)
            if ev.min() <= 1e-6 * max(abs(ev).max(), 1e-9):
                Hs = Hs + (abs(ev.min()) + 1e-3 * max(abs(ev).max(), 1.0)) * np.eye(3)
            step = -np.linalg.solve(Hs, g)
            step[:2] = np.clip(step[:2], -1.0, 1.0)
            step[2] = np.clip(step[2], -0.05, 0.05)
            t = 1.0
            for _ in range(6):
                f2 = ndt_terms(grids, p, pose + t * step, need_h=False)[0]
                if f2 < f:
                    break
                t *= 0.5
            else:
                break
            pose = pose + t * step
            f, g, Hs = ndt_terms(grids, p, pose)
            if np.abs(t * step[:2]).sum() < 1e-3 and abs(t * step[2]) < 1e-4:
                break
    f = ndt_terms(levels[-1], p, pose, need_h=False)[0]
    return tuple(pose), float(-f / max(len(p), 1))


def err(pose, gt):
    e = math.hypot(pose[0] - gt["x"], pose[1] - gt["y"])
    ey = abs((math.degrees(pose[2]) - gt["yaw_deg"] + 180) % 360 - 180)
    return e, ey


def init_globals():
    for m in a.maps.split(","):
        z = build_map(m)
        M[m] = dict(dt=z["dt"], levels=[[g for g in z["ndt"] if g["cell"] == c] for c in NDT_CELLS], stats=z["stats"])


def work(c):
    rng = np.random.default_rng(11)
    t = time.perf_counter()
    fr = scans.load_frame(c["ts"])
    t_load = time.perf_counter() - t
    t = time.perf_counter()
    S = scan_forms(fr["points"], rng)
    t_scan = time.perf_counter() - t
    gt = c["gt"]
    out = dict(ts=c["ts"], t_load=t_load, t_scan=t_scan, npts={k: int(len(v)) for k, v in S.items()})
    out["ortho"] = dict(zip(("e", "ey"), err(c["fine"][0], gt)))
    inits = {"o": [tuple(c["fine"][0])]}
    if not a.no_gt:
        inits["g"] = [(gt["x"], gt["y"], math.radians(gt["yaw_deg"]))]
    if a.basin:
        rb = np.random.default_rng(int(c["ts"]) % 2**32)
        inits = {}
        for d in (0.5, 1, 2, 3, 4):
            ang, dy = rb.uniform(0, 2 * math.pi), rb.uniform(-2, 2)
            inits[f"b{d:g}"] = [(gt["x"] + d * math.cos(ang), gt["y"] + d * math.sin(ang), math.radians(gt["yaw_deg"] + dy))]
    for mname, mp in M.items():
        for sname, p in S.items():
            if len(p) < 10:
                for meth in a.methods.split(","):
                    for ik, ini in inits.items():
                        e, ey = err(ini[0], gt)
                        out[f"{mname}_{sname}_{meth}_{ik}"] = dict(e=e, ey=ey, s=0, t=0, few=True)
                continue
            for meth in a.methods.split(","):
                for ik, ini in inits.items():
                    t = time.perf_counter()
                    if meth == "dt":
                        pose, s = refine_dt(mp["dt"], p, ini[0], a.dt_iters)
                    else:
                        pose, s = refine_ndt(mp["levels"], p, ini[0], a.ndt_iters)
                    dt_ = time.perf_counter() - t
                    e, ey = err(pose, gt)
                    out[f"{mname}_{sname}_{meth}_{ik}"] = dict(e=e, ey=ey, s=s, t=dt_)
            if a.multi:
                t = time.perf_counter()
                best = None
                for ini in c["fine"]:
                    pose, s = refine_dt(mp["dt"], p, tuple(ini), a.dt_iters)
                    if best is None or s < best[1]:
                        best = (pose, s)
                e, ey = err(best[0], gt)
                out[f"{mname}_{sname}_dt5_o"] = dict(e=e, ey=ey, s=best[1], t=time.perf_counter() - t)
    return out


def summarise(rows):
    S = {}
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict) and "e" in rows[0][k]]
    for v in keys:
        E = np.array([r[v]["e"] for r in rows]); Y = np.array([r[v]["ey"] for r in rows])
        d = dict(ok_1m5=float(((E < 1) & (Y < 5)).mean()), ok_05m=float(((E < 0.5) & (Y < 2)).mean()),
                 ok_2m5=float(((E < 2) & (Y < 5)).mean()), gross=float((E > 5).mean()), median_e=float(np.median(E)),
                 median_ey=float(np.median(Y)))
        if v != "ortho":
            d["median_t_ms"] = 1e3 * float(np.median([r[v]["t"] for r in rows]))
            d["p90_t_ms"] = 1e3 * float(np.percentile([r[v]["t"] for r in rows], 90))
        S[v] = d
    S["scan_prep_ms_median"] = 1e3 * float(np.median([r["t_scan"] for r in rows]))
    S["npts_median"] = {k: float(np.median([r["npts"][k] for r in rows])) for k in rows[0]["npts"]}
    return S


if __name__ == "__main__":
    cands = json.loads((ROOT / a.cands).read_text())
    if a.n:
        cands = cands[:: max(1, len(cands) // a.n)][: a.n]
    init_globals()
    t = time.perf_counter()
    if a.workers > 1:
        with Pool(a.workers) as P:
            rows = P.map(work, cands, chunksize=8)
    else:
        rows = [work(c) for c in cands]
    wall = time.perf_counter() - t
    S = summarise(rows)
    S["n"], S["wall_s"], S["map_stats"] = len(rows), wall, {k: v["stats"] for k, v in M.items()}
    print(json.dumps({k: v for k, v in S.items() if k != "map_stats"}, indent=1))
    (ROOT / "results" / f"{a.name}.json").write_text(json.dumps(dict(args=vars(a), summary=S, rows=rows), indent=1))
