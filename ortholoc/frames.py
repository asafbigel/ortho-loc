"""Coordinate frames for Toronto (Boreas local map frame <-> EPSG:2958) and split masks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TOR = Path("/home/asafb2/Documents/ChatGPT/New project/research_continuation/approved_study_20261102/"
           "analysis/toronto_airborne_holdout_20261203")
PREP = TOR / "run" / "prepared"
BOREAS = Path.home() / "datasets/BOREAS_PREPARED_2020-11-26"
SPLITS_ALLOWED = ("train", "val")  # test is never read (AGENTS.md rule 6)


def split_info():
    return json.loads((PREP / "split.json").read_text())


class TorontoFrame:
    """local = (utm - origin) @ M.T + offset  (similarity fitted by prepare_toronto.xy_transform)."""

    def __init__(self):
        sp = split_info()
        xy = sp["xy"]
        self.origin = np.array(xy["utm_origin"])
        self.M = np.array(xy["matrix"])
        self.offset = np.array(xy["offset"])
        self.axis = np.array(sp["axis"])
        self.cuts = np.array(sp["cuts_m"])
        self.guard = float(sp["map_guard_m"])

    def utm_to_local(self, utm):
        return (np.asarray(utm) - self.origin) @ self.M.T + self.offset

    def local_to_utm(self, loc):
        return (np.asarray(loc) - self.offset) @ np.linalg.inv(self.M).T + self.origin

    def partition(self, loc, margin=None):
        """0 train, 1 val, 2 test, -1 guard band (same rule as prepare_toronto.partitions)."""
        m = self.guard if margin is None else margin
        u = np.asarray(loc) @ self.axis
        a, b = self.cuts
        return np.select([u < a - m, (u > a + m) & (u < b - m), u > b + m], [0, 1, 2], default=-1)


# Local-frame area used for the Toronto orthophoto (train+val corridor + margin; test masked out).
TOR_BBOX_LOCAL = (-1300.0, -240.0, 360.0, 1340.0)  # xmin, ymin, xmax, ymax
