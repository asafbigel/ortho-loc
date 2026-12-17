"""3D NDT refinement of an ortho (FFT) pose against the Toronto ALS map — used by the UI.

Same definition as tools/eval_ndt.py (vendored from ndt_multi.py of the nopr-global-loc study so the
published repo is self-contained): voxel Gaussians with >=6 points, eigenvalue floor 0.04, Newton steps
with step halving, coarse->fine cells (3 m, 1.5 m). The map is the train+val ALS map only (test never read).
Initial z = ground DTM (2 m cells, median of LAS ground) + sensor height estimated from the scan.
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np

MIN_POINTS, FLOOR, OFF = 6, 0.04, 1 << 20
SIZES = (3.0, 1.5)
PRESETS = {  # validated settings (results/ndt_val_fast.json, results/ndt_val_allframes.json)
    "fast": dict(iters=5, sample=1500),
    "default": dict(iters=15, sample=4000),
}


def pack(c):
    c = c + OFF
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def build_grid(p, size):
    keys = pack(np.floor(p / size).astype(np.int64))
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n = len(uniq)
    mean = np.stack([np.bincount(inv, p[:, j], minlength=n) for j in range(3)], 1) / counts[:, None]
    cov = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = (np.bincount(inv, p[:, i] * p[:, j], minlength=n)
                                           - counts * mean[:, i] * mean[:, j]) / np.maximum(counts - 1, 1)
    keep = counts >= MIN_POINTS
    val, vec = np.linalg.eigh(cov[keep])
    invc = (vec / np.maximum(val, FLOOR)[..., None, :]) @ np.swapaxes(vec, -1, -2)
    return dict(keys=uniq[keep], mean=mean[keep], inv=invc)


class Level:
    def __init__(self, g, size):
        self.keys, self.mean, self.inv, self.size = g["keys"], g["mean"].astype(float), g["inv"].astype(float), size

    def lookup(self, w):
        if not len(self.keys):
            return np.zeros(len(w), dtype=np.int64), np.zeros(len(w), dtype=bool)
        k = pack(np.floor(w / self.size).astype(np.int64))
        ids = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        return ids, self.keys[ids] == k

    def score(self, w):
        if not len(self.keys) or not len(w):
            return 0.0
        ids, ok = self.lookup(w)
        d = w - self.mean[ids]
        q = np.einsum("ni,nij,nj->n", d, self.inv[ids], d)
        return float(np.where(ok, np.exp(-0.5 * q), 0.0).mean())

    def refine(self, q, T, iters):
        if not len(self.keys) or not len(q):
            return T.copy(), 0

        def at(T):
            w = q @ T[:3, :3].T + T[:3, 3]
            ids, ok = self.lookup(w)
            w, ids = w[ok], ids[ok]
            d = w - self.mean[ids]
            A = self.inv[ids]
            Ad = np.einsum("nij,nj->ni", A, d)
            s = np.exp(-0.5 * np.einsum("ni,ni->n", d, Ad))
            return w, A, Ad, s, float(s.sum() / len(q))

        w, A, Ad, s, best = at(T)
        n = 0
        for _ in range(iters):
            if len(w) < 10:
                break
            n += 1
            r = w - T[:3, 3]
            J = np.zeros((len(w), 3, 6))
            J[:, 0, 1], J[:, 0, 2], J[:, 1, 0] = r[:, 2], -r[:, 1], -r[:, 2]
            J[:, 1, 2], J[:, 2, 0], J[:, 2, 1] = r[:, 0], r[:, 1], -r[:, 0]
            J[:, :, 3:] = np.eye(3)
            g = np.einsum("n,nki,nk->i", s, J, Ad)
            H = np.einsum("n,nki,nkl,nlj->ij", s, J, A, J) + 1e-6 * np.eye(6)
            delta = -np.linalg.solve(H, g)
            moved = False
            for sc in (1.0, 0.5, 0.25):
                dl = sc * delta
                th = np.linalg.norm(dl[:3])
                K = np.array([[0, -dl[2], dl[1]], [dl[2], 0, -dl[0]], [-dl[1], dl[0], 0]])
                Rm = np.eye(3) + (np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K if th > 1e-12 else K)
                Tn = T.copy()
                Tn[:3, :3] = Rm @ T[:3, :3]
                Tn[:3, 3] = T[:3, 3] + dl[3:]
                c = at(Tn)
                if c[4] >= best - 1e-9:
                    T, (w, A, Ad, s, best), moved = Tn, c, True
                    break
            if not moved or (np.linalg.norm(delta[3:]) < 1e-3 and np.linalg.norm(delta[:3]) < 1e-4):
                break
        return T, n


def T_of(x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


class NDTMap:
    """Lazily built (and disk-cached) multi-resolution NDT map + ground DTM."""

    def __init__(self, prep: Path, cache: Path):
        self.prep, self.cache = Path(prep), Path(cache)
        self.levels = None
        self.dtm = None
        self.state, self.error, self.t_build = "idle", None, None
        self._lock = threading.Lock()

    def available(self):
        return all((self.prep / s / f).exists() for s in ("train", "val") for f in ("map_0p30.npy", "map_class.npy")) \
            or all((self.cache / f"ndt_trainval_{s:g}.npz").exists() for s in SIZES) and (self.cache / "dtm_trainval_2m.npz").exists()

    def status(self):
        return dict(state=self.state, error=self.error, t_build=self.t_build, available=self.available(),
                    cells=[len(l.keys) for l in self.levels] if self.levels else None, sizes=SIZES, presets=PRESETS,
                    map="Toronto ALS 2015 (Boreas train+val map, 0.30 m voxel)")

    def ensure(self):
        if self.levels is not None:
            return self
        with self._lock:
            if self.levels is not None:
                return self
            self.state = "building"
            try:
                t = time.perf_counter()
                self.cache.mkdir(parents=True, exist_ok=True)
                pts = None

                def src():
                    nonlocal pts
                    if pts is None:
                        # train + val maps only: the test map is never read
                        pts = (np.concatenate([np.load(self.prep / s / "map_0p30.npy") for s in ("train", "val")]).astype(np.float64),
                               np.concatenate([np.load(self.prep / s / "map_class.npy") for s in ("train", "val")]))
                    return pts
                levels = []
                for sz in SIZES:
                    f = self.cache / f"ndt_trainval_{sz:g}.npz"
                    if not f.exists():
                        np.savez(f, **build_grid(src()[0], sz))
                    with np.load(f) as z:
                        levels.append(Level({k: z[k] for k in z.files}, sz))
                f = self.cache / "dtm_trainval_2m.npz"
                if not f.exists():
                    p, cls = src()
                    g = p[cls == 2]
                    c = np.floor(g[:, :2] / 2.0).astype(np.int64)
                    key = c[:, 0] * 1_000_003 + c[:, 1]
                    o = np.lexsort((g[:, 2], key))
                    key, z = key[o], g[o, 2]
                    u, st, cnt = np.unique(key, return_index=True, return_counts=True)
                    np.savez(f, key=u, z=z[st + cnt // 2])
                with np.load(f) as z:
                    self.dtm = dict(zip(z["key"].tolist(), z["z"].tolist()))
                self.levels = levels
                self.t_build, self.state = time.perf_counter() - t, "ready"
            except Exception as e:  # surfaced to the UI
                self.state, self.error = "error", f"{type(e).__name__}: {e}"
                raise
        return self

    def ground_z(self, x, y):
        cx, cy = int(math.floor(x / 2)), int(math.floor(y / 2))
        for r in range(0, 6):
            v = [self.dtm.get((cx + i) * 1_000_003 + cy + j) for i in range(-r, r + 1) for j in range(-r, r + 1)]
            v = [t for t in v if t is not None]
            if v:
                return float(np.median(v))
        return 0.0

    def refine(self, points, inits, iters=15, sample=4000, seed=11):
        """NDT from each (x, y, yaw) init; returns all tracks and the max-NDT-score result."""
        self.ensure()
        p = np.asarray(points)[:, :3].astype(np.float64)
        rng = np.random.default_rng(seed)
        q = p if len(p) <= sample else p[rng.choice(len(p), sample, replace=False)]
        near = np.linalg.norm(p[:, :2], axis=1) < 20
        h = -np.percentile(p[near, 2], 5) if near.sum() > 50 else 2.0  # sensor height above ground
        t0 = time.perf_counter()
        tracks = []
        for i, (x, y, yaw) in enumerate(inits):
            t = time.perf_counter()
            T = T_of(x, y, self.ground_z(x, y) + h, yaw)
            s0 = self.levels[-1].score(q @ T[:3, :3].T + T[:3, 3])
            its = []
            for lv in self.levels:
                T, n = lv.refine(q, T, iters)
                its.append(n)
            s = self.levels[-1].score(q @ T[:3, :3].T + T[:3, 3])
            tracks.append(dict(i=i, init=dict(x=x, y=y, yaw_deg=math.degrees(yaw)),
                               pose=dict(x=float(T[0, 3]), y=float(T[1, 3]), z=float(T[2, 3]),
                                         yaw_deg=math.degrees(math.atan2(T[1, 0], T[0, 0]))),
                               score0=s0, score=s, iters=its, t=time.perf_counter() - t))
        best = max(tracks, key=lambda r: r["score"])
        return dict(best=best["i"], tracks=tracks, t=time.perf_counter() - t0, sensor_h=float(h), n_sample=int(len(q)),
                    iters=iters, sample=sample, sizes=SIZES)
