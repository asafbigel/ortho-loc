"""Boreas query scans with intensity, gravity-levelled, for 3DoF (x, y, yaw) localisation.

Re-reads RAW_SEQUENCE/lidar/<ts>.bin exactly like prepare_toronto.sweep (motion compensation
via lidar_study.boreas_prepare.Trajectory) but keeps intensity. Roll/pitch are taken from the
GT pose (IMU-observable); only x, y, yaw remain unknown.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .frames import BOREAS, PREP, SPLITS_ALLOWED

G2A_SRC = Path("/home/asafb2/Documents/ChatGPT/New project/submission_audit_20261208/delivery/"
               "live/ground-to-airborne-lidar/src")
RANGE_M = 40.0
CACHE = Path(__file__).resolve().parents[1] / "data" / "toronto" / "scans"


@lru_cache(maxsize=1)
def trajectory():
    if G2A_SRC.is_dir() and str(G2A_SRC) not in sys.path:
        sys.path.insert(0, str(G2A_SRC))
    try:
        from lidar_study.boreas_prepare import Trajectory
    except ImportError:
        from .boreas_traj import Trajectory
    return Trajectory.read(BOREAS / "metadata/lidar_poses_original.csv")


def reference(split):
    assert split in SPLITS_ALLOWED
    return json.loads((PREP / split / "reference.json").read_text())


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def level_rotation(R):
    """R = Rz(yaw) @ Rlev  ->  Rlev (roll/pitch only)."""
    y = yaw_of(R)
    c, s = np.cos(y), np.sin(y)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return Rz.T @ R


def raw_scan(ts):
    """Nx4 (x, y, z, intensity) in the de-skewed sensor frame at time ts (range 2..40 m)."""
    tr = trajectory()
    from lidar_study.boreas_prepare import read_scan
    idx = int(np.searchsorted(tr.timestamps, int(ts)))
    assert tr.timestamps[idx] == int(ts)
    q, _ = read_scan(BOREAS / "RAW_SEQUENCE/lidar" / f"{ts}.bin", RANGE_M)
    world = tr.world_points(q, idx)
    gt = tr.transforms[idx]
    loc = (world - gt[:3, 3]) @ gt[:3, :3]
    keep = np.linalg.norm(loc, axis=1) <= RANGE_M
    return np.column_stack([loc[keep], q[keep, 3]]).astype(np.float32)


def load_query(split, ts):
    """Return dict(points Nx4 levelled sensor frame, gt_xy, gt_yaw, z_sensor)."""
    ref = reference(split)[str(ts)]
    P = np.array(ref["pose"])
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{split}_{ts}.npy"
    if f.exists():
        pts = np.load(f)
    else:
        pts = raw_scan(ts)
        np.save(f, pts)
    lev = level_rotation(P[:3, :3])
    xyz = pts[:, :3] @ lev.T
    return dict(points=np.column_stack([xyz, pts[:, 3]]).astype(np.float32),
                gt_xy=P[:2, 3].copy(), gt_yaw=yaw_of(P[:3, :3]), z=float(P[2, 3]), pose=P)


def list_queries(split):
    return sorted(reference(split).keys())


@lru_cache(maxsize=1)
def all_frames():
    """Every train/val LiDAR frame of the Boreas sequence (test and guard-band frames are dropped here).

    Returns dict(ts list[str], x, y, yaw arrays, split array 0=train 1=val). Pose = trajectory GT.
    """
    from .frames import TorontoFrame
    tr = trajectory()
    T = np.asarray(tr.transforms)
    part = TorontoFrame().partition(T[:, :2, 3])
    ok = (part == 0) | (part == 1)
    ok[[0, -1]] = False  # sequence ends: sweep times fall outside pose coverage (no extrapolation)
    keep = np.flatnonzero(ok)
    yaw = np.arctan2(T[keep, 1, 0], T[keep, 0, 0])
    return dict(ts=[str(int(tr.timestamps[i])) for i in keep], x=T[keep, 0, 3].copy(), y=T[keep, 1, 3].copy(),
                yaw=yaw, split=part[keep].astype(np.int8), idx=keep)


def load_frame(ts):
    """Like load_query but for any train/val frame of the sequence (refuses test / guard frames)."""
    F = all_frames()
    try:
        k = F["ts"].index(str(ts))
    except ValueError:
        raise KeyError(f"{ts} is not a train/val frame") from None
    P = np.asarray(trajectory().transforms[F["idx"][k]])
    f = CACHE / f"frame_{ts}.npy"
    CACHE.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS_ALLOWED:  # reuse query caches
        g = CACHE / f"{sp}_{ts}.npy"
        if g.exists():
            f = g
    if f.exists():
        pts = np.load(f)
    else:
        pts = raw_scan(ts)
        np.save(f, pts)
    lev = level_rotation(P[:3, :3])
    xyz = pts[:, :3] @ lev.T
    return dict(points=np.column_stack([xyz, pts[:, 3]]).astype(np.float32), gt_xy=P[:2, 3].copy(),
                gt_yaw=yaw_of(P[:3, :3]), z=float(P[2, 3]), pose=P, split=("train", "val")[int(F["split"][k])])
