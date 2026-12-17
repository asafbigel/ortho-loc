"""Boreas trajectory (pose CSV) + motion compensation.

Vendored verbatim from ground-to-airborne-lidar `lidar_study/boreas_prepare.py::Trajectory`
so this repo is self-contained; scans.py prefers the original module when it is importable.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class Trajectory:
    def __init__(self, timestamps: np.ndarray, positions: np.ndarray, rpy: np.ndarray):
        self.timestamps = np.asarray(timestamps, dtype=np.int64)
        positions = np.asarray(positions, dtype=np.float64)
        rpy = np.asarray(rpy, dtype=np.float64)
        n = len(self.timestamps)
        if n < 3 or positions.shape != (n, 3) or rpy.shape != (n, 3):
            raise ValueError("Expected at least three matching timestamps, XYZ and roll/pitch/yaw")
        if not np.isfinite(positions).all() or not np.isfinite(rpy).all():
            raise ValueError("Nonfinite trajectory")
        if np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Pose timestamps must be strictly increasing")
        self.times = (self.timestamps - self.timestamps[0]) * 1e-6
        self.origin = positions[0].copy()
        self.positions = positions - self.origin
        # Boreas uses passive roll(r) @ pitch(p) @ yaw(y), not active ZYX.
        self.rotations = Rotation.from_euler("ZYX", rpy[:, ::-1]).inv()
        self.slerp = Slerp(self.times, self.rotations)
        self.transforms = np.tile(np.eye(4), (n, 1, 1))
        self.transforms[:, :3, :3] = self.rotations.as_matrix()
        self.transforms[:, :3, 3] = self.positions

    @classmethod
    def read(cls, path: Path) -> Trajectory:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        timestamps = np.array([int(r["GPSTime"]) for r in rows], dtype=np.int64)
        positions = np.array(
            [[float(r[k]) for k in ("easting", "northing", "altitude")] for r in rows]
        )
        angles = np.array([[float(r[k]) for k in ("roll", "pitch", "heading")] for r in rows])
        return cls(timestamps, positions, angles)

    def world_points(self, points: np.ndarray, index: int) -> np.ndarray:
        offsets, inverse = np.unique(points[:, 5].astype(np.float64), return_inverse=True)
        times = self.times[index] + offsets
        if times.min() < self.times[0] or times.max() > self.times[-1]:
            raise ValueError("Point times fall outside pose coverage; no extrapolation permitted")
        right = np.clip(np.searchsorted(self.times, times, side="right"), 1, len(self.times) - 1)
        if np.max(self.times[right] - self.times[right - 1]) > 0.25:
            raise ValueError("Pose gap exceeds 0.25 seconds during motion compensation")
        rotations = self.slerp(times).as_matrix()
        translations = np.column_stack(
            [np.interp(times, self.times, self.positions[:, axis]) for axis in range(3)]
        )
        return np.einsum("nij,nj->ni", rotations[inverse], points[:, :3]) + translations[inverse]
