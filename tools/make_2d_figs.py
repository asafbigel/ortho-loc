"""Deck figures for the 2D-refinement study: example overlay + basin chart (val only)."""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "--maps", "als,ortho"]
sys.path.insert(0, str(ROOT / "tools"))
import eval_2d as E  # noqa: E402

OUT = ROOT / "results" / "deck"
dd = json.loads((OUT / "deck_data.json").read_text())
ts = str(dd["examples"][0]["row"]["ts"])
cands = {c["ts"]: c for c in json.loads((ROOT / "results/ndt_val_allframes_cands.json").read_text())}
c = cands[ts]
E.init_globals()
fr = E.scans.load_frame(ts)
S = E.scan_forms(fr["points"], np.random.default_rng(11))
gt = c["gt"]
g = (gt["x"], gt["y"], math.radians(gt["yaw_deg"]))
o = tuple(c["fine"][0])
HALF = 35


def tf(p, pose):
    cs, sn = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([cs * p[:, 0] - sn * p[:, 1] + pose[0], sn * p[:, 0] + cs * p[:, 1] + pose[1]], -1)


def crop(D, cx, cy):
    j0, i0 = int((cx - HALF - E.X0) / E.RES), int((E.Y1 - cy - HALF) / E.RES)
    n = int(2 * HALF / E.RES)
    return np.asarray(D[i0:i0 + n, j0:j0 + n], np.float32), (E.X0 + j0 * E.RES, E.Y1 - i0 * E.RES)


fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), dpi=110)
panels = [("als", "flat", "ALS-2D map, flattened scan"), ("als", "laser", "ALS-2D map, 2D laser (one plane)"),
          ("ortho", "flat", "ortho-only map, flattened scan")]
for ax, (m, s, title) in zip(axs, panels):
    D, (x0, y1) = crop(E.M[m]["dt"], gt["x"], gt["y"])
    ax.imshow(np.minimum(D, 3), cmap="gray", extent=(x0, x0 + D.shape[1] * E.RES, y1 - D.shape[0] * E.RES, y1), vmin=0, vmax=3)
    p = S[s]
    pose, _ = E.refine_dt(E.M[m]["dt"], p, o, E.a.dt_iters)
    e0, e1 = E.err(o, gt)[0], E.err(pose, gt)[0]
    a0, a1 = tf(p, o), tf(p, pose)
    ax.scatter(a0[:, 0], a0[:, 1], s=3, c="#ff5a36", label=f"before (FFT): {e0:.2f} m")
    ax.scatter(a1[:, 0], a1[:, 1], s=3, c="#2ee66b", label=f"after dt: {e1:.2f} m")
    ax.plot(gt["x"], gt["y"], "x", c="#3aa0ff", ms=12, mew=3, label="GT")
    ax.set_xlim(gt["x"] - HALF, gt["x"] + HALF); ax.set_ylim(gt["y"] - HALF, gt["y"] + HALF)
    ax.set_title(f"{title}  ({len(p)} pts)", fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", ms=6, c="#ff5a36", label=f"before (FFT): {e0:.2f} m"),
          Line2D([], [], ls="", marker="o", ms=6, c="#2ee66b", label=f"after dt: {e1:.2f} m"),
          Line2D([], [], ls="", marker="x", ms=8, mew=2, c="#3aa0ff", label="GT sensor position")]
    ax.legend(handles=hs, loc="lower left", fontsize=8, framealpha=0.9)
fig.suptitle("Distance field (dark = on / near mapped structure) with the 2D scan before / after refinement", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "r2d_example.png"); plt.close(fig)

B = json.loads((ROOT / "results/r2d_basin.json").read_text())["summary"]
offs = [0.5, 1, 2, 3, 4]
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=110)
sty = {"als_flat_dt": ("#1f6feb", "-", "ALS-2D · flat · dt"), "als_flat_ndt": ("#1f6feb", "--", "ALS-2D · flat · 2D NDT"),
       "als_laser_dt": ("#8957e5", "-", "ALS-2D · laser · dt"), "ortho_flat_dt": ("#d29922", "-", "ortho · flat · dt"),
       "ortho_flat_ndt": ("#d29922", "--", "ortho · flat · 2D NDT")}
for k, (col, ls, lab) in sty.items():
    ax.plot(offs, [100 * B[f"{k}_b{d:g}"]["ok_1m5"] for d in offs], ls, c=col, marker="o", label=lab)
ax.set_xlabel("initial offset from GT (m), yaw ±2°"); ax.set_ylabel("% converged to < 1 m")
ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_ylim(0, 102)
fig.tight_layout(); fig.savefig(OUT / "r2d_basin.png"); plt.close(fig)
print("ok", ts)
