"""TUM-MLS-2016 (Munich) as a zero-shot area: frame conversion and per-scan queries.

Frame: the MLS local ENU frame of TUM_ALIGNED_DATASET_PER_SCAN (x east, y north, z up), p_ECEF = T_ECEF_MLS p_MLS
(T from TUM_ALIGNED_BENCHMARK_V1/frames.json, parsed from the original MLS README). The fused scans are already
INS-georeferenced in that frame, so a query is built by centring the world points on the sensor-header position and
rotating by the driving direction: the "GT" pose is exact by construction (only the INS georeference and the
orthophoto georeference are compared). Intensity does not exist in these PCDs (markings channel unused, weight 0).
No split exists for this survey (research-lab splits.yaml: historical_evaluation, no test); nothing is tuned here.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

TUM = Path.home() / "datasets/TUM_ALIGNED_DATASET_PER_SCAN"
FRAMES_JSON = Path.home() / "datasets/TUM_ALIGNED_BENCHMARK_V1/frames.json"
CACHE = Path(__file__).resolve().parents[1] / "data" / "tum" / "scans"
FRAMES_CACHE = Path(__file__).resolve().parents[1] / "data" / "tum" / "frames.json"
RANGE_M = 40.0
Z_GROUND = -25.0  # local height used only for the 2D ENU <-> UTM fit (effect << 1 mm)


class TumFrame:
    """local ENU (x, y) <-> EPSG:25832 (UTM32 E, N): least-squares affine over a bbox via ECEF (residual reported)."""

    def __init__(self, bbox):
        import pyproj
        fc = json.loads(FRAMES_CACHE.read_text()) if FRAMES_CACHE.exists() else {}
        # the published repo ships the 4x4 in data/tum/frames.json; locally it is read from the benchmark
        T = np.array(fc["T_ECEF_MLS"] if "T_ECEF_MLS" in fc else json.loads(FRAMES_JSON.read_text())["T_ECEF_MLS_from_original_readme"])
        self.T = T
        gx, gy = np.meshgrid(np.linspace(bbox[0], bbox[2], 31), np.linspace(bbox[1], bbox[3], 31))
        loc = np.c_[gx.ravel(), gy.ravel()]
        ecef = np.c_[loc, np.full(len(loc), Z_GROUND)] @ T[:3, :3].T + T[:3, 3]
        tr = pyproj.Transformer.from_crs(4978, 25832, always_xy=True)
        e, n, _ = tr.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2])
        utm = np.c_[e, n]
        X = np.c_[loc, np.ones(len(loc))]
        self.A, *_ = np.linalg.lstsq(X, utm, rcond=None)  # utm = [x y 1] @ A
        self.residual_m = float(np.abs(X @ self.A - utm).max())
        Xi = np.c_[utm, np.ones(len(utm))]
        self.Ai, *_ = np.linalg.lstsq(Xi, loc, rcond=None)
        tg = pyproj.Transformer.from_crs(4978, 4326, always_xy=True)
        lon, lat, _ = tg.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2])
        self.geo = (loc, np.asarray(lat), np.asarray(lon))

    def local_to_utm(self, loc):
        loc = np.atleast_2d(loc)
        return np.c_[loc, np.ones(len(loc))] @ self.A

    def utm_to_local(self, utm):
        utm = np.atleast_2d(utm)
        return np.c_[utm, np.ones(len(utm))] @ self.Ai


def _header(path):
    with open(path, "rb") as f:
        for _ in range(12):
            ln = f.readline()
            if ln.startswith(b"VIEWPOINT"):
                return [float(v) for v in ln.split()[1:4]]
    raise ValueError(f"no VIEWPOINT in {path}")


def _heading(P, win=1.5):
    """Driving direction from positions +-win metres along the path; stopped scans take the nearest moving one."""
    n = len(P)
    h = np.full(n, np.nan)
    for i in range(n):
        j = i
        while j > 0 and np.linalg.norm(P[i] - P[j]) < win:
            j -= 1
        k = i
        while k < n - 1 and np.linalg.norm(P[k] - P[i]) < win:
            k += 1
        d = P[k] - P[j]
        if np.linalg.norm(d) > 1.0:
            h[i] = np.arctan2(d[1], d[0])
    ok = np.flatnonzero(np.isfinite(h))
    miss = np.flatnonzero(~np.isfinite(h))
    if len(miss):
        h[miss] = h[ok[np.abs(ok[None, :] - miss[:, None]).argmin(1)]]
    return h


@lru_cache(maxsize=1)
def all_frames():
    """Every TUM scan. Returns dict like scans.all_frames (split = 1 for all: zero-shot evaluation pool)."""
    if FRAMES_CACHE.exists():
        d = json.loads(FRAMES_CACHE.read_text())
    else:
        ids = sorted(p.stem for p in (TUM / "LIDAR_SCANS/laserscanner1").glob("*.pcd"))
        P = np.array([np.mean([_header(TUM / f"LIDAR_SCANS/laserscanner{s}/{i}.pcd") for s in (1, 2)], 0) for i in ids])
        yaw = _heading(P[:, :2])
        d = dict(ts=ids, x=P[:, 0].tolist(), y=P[:, 1].tolist(), z=P[:, 2].tolist(), yaw=yaw.tolist(),
                 note="position = mean of the two PCD VIEWPOINT translations; yaw = driving direction (+-1.5 m)")
        FRAMES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        FRAMES_CACHE.write_text(json.dumps(d))
    n = len(d["ts"])
    return dict(ts=d["ts"], x=np.array(d["x"]), y=np.array(d["y"]), z=np.array(d["z"]), yaw=np.array(d["yaw"]),
                split=np.ones(n, np.int8), idx=np.arange(n))


def _read_ply(path):
    """Binary little-endian PLY (fused_scans): returns float32 xyz (other properties skipped)."""
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            ln = f.readline().strip()
            if ln.startswith(b"element vertex"):
                n = int(ln.split()[-1])
            elif ln.startswith(b"property"):
                _, t, name = ln.split()
                props.append((name.decode(), t.decode()))
            elif ln == b"end_header":
                break
        T = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4",
             "uint": "<u4", "ushort": "<u2", "short": "<i2", "int32": "<i4", "uint32": "<u4", "uint16": "<u2"}
        dt = np.dtype([(nm, T[t]) for nm, t in props])
        a = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
    return np.c_[a["x"], a["y"], a["z"]].astype(np.float32)


def load_frame(ts):
    F = all_frames()
    try:
        k = F["ts"].index(str(ts))
    except ValueError:
        raise KeyError(f"{ts} is not a TUM scan") from None
    o = np.array([F["x"][k], F["y"][k], F["z"][k]])
    yaw = float(F["yaw"][k])
    f = CACHE / f"{ts}.npy"
    if f.exists():
        loc = np.load(f)
    else:
        w = _read_ply(TUM / "LIDAR_SCANS/fused_scans" / f"{ts}.ply")
        w = w[np.isfinite(w).all(1)] - o
        r = np.linalg.norm(w[:, :2], axis=1)
        w = w[(r <= RANGE_M) & (r >= 1.0)]
        c, s = np.cos(yaw), np.sin(yaw)
        loc = (w @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])).astype(np.float32)  # world -> levelled sensor frame
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, loc)
    pts = np.c_[loc, np.zeros(len(loc), np.float32)].astype(np.float32)
    P = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    P[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    P[:3, 3] = o
    return dict(points=pts, gt_xy=o[:2].copy(), gt_yaw=yaw, z=float(o[2]), pose=P, split="val")
