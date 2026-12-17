"""Deck figures explaining the distance field and the dt refinement on a real val frame (deck example 1).

dt_explain.png : map target cells -> distance field (contours + pull direction) -> per-point residuals
dt_iters.png   : 1D cross-section of the field, robust weight, and the actual Gauss-Newton trace
Writes results/deck/dt_stats.json. Uses the cached ALS-2D map from eval_2d (no training, val only).
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "--maps", "als"]
sys.path.insert(0, str(ROOT / "tools"))
import eval_2d as E  # noqa: E402

OUT = ROOT / "results" / "deck"
dd = json.loads((OUT / "deck_data.json").read_text())
ts = str(dd["examples"][0]["row"]["ts"])
c = {c["ts"]: c for c in json.loads((ROOT / "results/ndt_val_allframes_cands.json").read_text())}[ts]
E.init_globals()
D = E.M["als"]["dt"]
fr = E.scans.load_frame(ts)
P = E.scan_forms(fr["points"], np.random.default_rng(11))["flat"]
gt = c["gt"]
G = (gt["x"], gt["y"], math.radians(gt["yaw_deg"]))
O = tuple(c["fine"][0])


def tf(p, pose):
    cs, sn = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([cs * p[:, 0] - sn * p[:, 1] + pose[0], sn * p[:, 0] + cs * p[:, 1] + pose[1]], -1)


def crop(cx, cy, half):
    j0, i0 = int((cx - half - E.X0) / E.RES), int((E.Y1 - cy - half) / E.RES)
    n = int(2 * half / E.RES)
    A = np.asarray(D[i0:i0 + n, j0:j0 + n], np.float32)
    x0, y1 = E.X0 + j0 * E.RES, E.Y1 - i0 * E.RES
    return A, (x0, x0 + n * E.RES, y1 - n * E.RES, y1)


def trace(p, pose, iters):
    """eval_2d.refine_dt with a per-iteration record (same maths)."""
    x, y, th = pose
    s0, s1 = (float(v) for v in E.a.dt_sig.split(","))
    sig = np.geomspace(s0, s1, iters)
    rec = []
    for k in range(iters + 1):
        cs, sn = math.cos(th), math.sin(th)
        rx, ry = cs * p[:, 0] - sn * p[:, 1], sn * p[:, 0] + cs * p[:, 1]
        d, gx, gy = E.dt_eval(D, np.stack([rx + x, ry + y], -1))
        e, ey = E.err((x, y, th), gt)[:2]
        rec.append(dict(it=k, err=float(e), yaw_err=float(ey), mean_d=float(np.mean(np.minimum(d, 1.0))),
                        inl=float(np.mean(d < E.a.dt_gate))))
        if k == iters:
            break
        w = (d < E.a.dt_gate) / (1 + (d / sig[k]) ** 2)
        J = np.stack([gx, gy, -ry * gx + rx * gy], -1)
        Hm = (J * w[:, None]).T @ J + np.diag([1e-3, 1e-3, 1e-2]) * max(w.sum(), 1)
        dx = -np.linalg.solve(Hm, (J * (w * d)[:, None]).sum(0))
        dx[:2] = np.clip(dx[:2], -1.0, 1.0)
        dx[2] = np.clip(dx[2], -0.05, 0.05)
        x, y, th = x + dx[0], y + dx[1], th + dx[2]
        if k > 3 and abs(dx[0]) + abs(dx[1]) < 1e-3 and abs(dx[2]) < 1e-4:
            rec.append(dict(rec[-1], it=k + 1, stop=True))
            break
    return (x, y, th), rec


final, rec = trace(P, O, E.a.dt_iters)
ref, _ = E.refine_dt(D, P, O, E.a.dt_iters)
assert np.allclose(final, ref), (final, ref)

# ---------------------------------------------------------------- figure 1
HALF, ZH = 30, 9
A, ext = crop(gt["x"], gt["y"], HALF)
q0, q1 = tf(P, O), tf(P, final)
d0 = E.dt_eval(D, q0)[0]
from scipy.spatial import cKDTree
act = (d0 > 0.1) & (d0 < E.a.dt_gate)
cnt = cKDTree(q0[act]).query_ball_point(q0, 7.0, return_length=True)
ZC = q0[int(np.argmax(cnt))]
fig, axs = plt.subplots(1, 3, figsize=(17, 5.9), dpi=110)
ax = axs[0]
ax.add_patch(plt.Rectangle((ZC[0] - ZH, ZC[1] - ZH), 2 * ZH, 2 * ZH, fill=False, ec="#1f6feb", lw=2))
ax.imshow(A == 0, cmap="gray_r", extent=ext, vmin=0, vmax=1)
ax.scatter(q0[:, 0], q0[:, 1], s=2, c="#ff5a36")
ax.set_title("A. Map: marked structure (black)\n+ scan after FFT (red)", fontsize=11)
ax = axs[1]
im = ax.imshow(A, cmap="magma", extent=ext, vmin=0, vmax=5)
yy, xx = np.mgrid[ext[3] - E.RES / 2:ext[2]:-E.RES, ext[0] + E.RES / 2:ext[1]:E.RES][:, :A.shape[0], :A.shape[1]]
cs = ax.contour(xx, yy, A, levels=[0.5, 1, 2, 3], colors="w", linewidths=0.7)
ax.clabel(cs, fmt="%g m", fontsize=7)
gy_, gx_ = np.gradient(A.astype(np.float64))
s = 10
mq = (A[::s, ::s] > 0.3) & (A[::s, ::s] < 4.5)
ax.quiver(xx[::s, ::s][mq], yy[::s, ::s][mq], -gx_[::s, ::s][mq], gy_[::s, ::s][mq], color="#7ee0ff", scale=7, width=0.004)
fig.colorbar(im, ax=ax, fraction=0.046, label="distance to nearest structure (m), capped at 5")
ax.set_title("B. Distance field: value = metres to nearest black cell\narrows = downhill = toward the structure", fontsize=11)
ax = axs[2]
Z, zext = crop(ZC[0], ZC[1], ZH + 3)
_, (ri, ci) = ndimage.distance_transform_edt(Z > 0, return_indices=True)
ax.imshow(np.minimum(Z, 3), cmap="gray", extent=zext, vmin=0, vmax=3)
inz = (np.abs(q0[:, 0] - ZC[0]) < ZH) & (np.abs(q0[:, 1] - ZC[1]) < ZH)
for (px, py), dv in zip(q0[inz], d0[inz]):
    if dv < E.a.dt_gate:
        j = int((px - zext[0]) / E.RES); i = int((zext[3] - py) / E.RES)
        if 0 <= i < Z.shape[0] and 0 <= j < Z.shape[1]:
            nx, ny = zext[0] + (ci[i, j] + 0.5) * E.RES, zext[3] - (ri[i, j] + 0.5) * E.RES
            ax.plot([px, nx], [py, ny], c="#ffd33d", lw=0.9)
sc = ax.scatter(q0[inz, 0], q0[inz, 1], s=16, c=np.where(d0[inz] < E.a.dt_gate, d0[inz], np.nan), cmap="cool", vmin=0, vmax=1,
                edgecolors="none")
gate = inz & (d0 >= E.a.dt_gate)
ax.scatter(q0[gate, 0], q0[gate, 1], s=9, c="#999", marker="x", lw=0.8)
ax.set_xlim(ZC[0] - ZH, ZC[0] + ZH); ax.set_ylim(ZC[1] - ZH, ZC[1] + ZH)
fig.colorbar(sc, ax=ax, fraction=0.046, label="residual d of the point (m)")
ax.set_title("C. Zoom (18 m): each scan point reads its d;\nyellow = pull toward nearest structure; grey x = d>=1 m, ignored", fontsize=11)
for a_ in axs:
    a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "dt_explain.png"); plt.close(fig)

# ---------------------------------------------------------------- figure 2
fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), dpi=110)
ax = axs[0]
x = np.linspace(-6, 6, 601)
ax.plot(x, np.minimum(np.abs(x), E.TRUNC), c="#1f6feb", lw=2.5, label="d(x): distance to the wall")
ax.axvspan(-E.a.dt_gate, E.a.dt_gate, color="#2ee66b", alpha=0.15, label="gate: only |d|<1 m vote")
ax.axvline(0, c="k", lw=3); ax.text(0.1, 5.25, "wall", fontsize=9)
for px in (-0.7, 0.4, 2.5):
    ax.plot(px, abs(px), "o", c="#ff5a36", ms=8)
    if abs(px) < E.a.dt_gate:
        ax.annotate("", xy=(0.15 * np.sign(px), 0.15), xytext=(px, abs(px)), arrowprops=dict(arrowstyle="->", color="#ff5a36", lw=1.6))
ax.text(2.55, 2.0, "too far: no vote", fontsize=8, color="#555")
ax.set_ylim(0, 5.6); ax.set_xlabel("position across a wall (m)"); ax.set_ylabel("value in the field (m)")
ax.set_title("1D cut: a 'valley' with its floor on the wall,\ncapped at 5 m", fontsize=11); ax.legend(fontsize=8, loc="upper left")
ax = axs[1]
dd_ = np.linspace(0, 1.5, 301)
for sg, col in ((0.3, "#8957e5"), (0.15, "#d29922")):
    ax.plot(dd_, (dd_ < E.a.dt_gate) / (1 + (dd_ / sg) ** 2), c=col, lw=2, label=f"Cauchy σ={sg} m")
ax.set_xlabel("residual d (m)"); ax.set_ylabel("weight of the point")
ax.set_title("How much each point counts:\nnear = full weight; far = little; >=1 m = 0", fontsize=11); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axs[2]
it = [r["it"] for r in rec]
ax.plot(it, [r["err"] for r in rec], "o-", c="#2ee66b", label="position error vs GT (m)")
ax.plot(it, [r["mean_d"] for r in rec], "s-", c="#1f6feb", label="mean residual (m, capped at 1)")
ax.plot(it, [r["inl"] for r in rec], "^-", c="#888", label="fraction of points with d<1 m")
ax.set_xlabel("Gauss-Newton iteration"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
ax.set_title(f"This frame: {rec[0]['err']:.2f} m -> {rec[-1]['err']:.2f} m in {rec[-1]['it']} iterations", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "dt_iters.png"); plt.close(fig)

st = dict(ts=ts, n_pts=int(len(P)), err0=rec[0]["err"], err1=rec[-1]["err"], yaw0=rec[0]["yaw_err"], yaw1=rec[-1]["yaw_err"],
          iters=rec[-1]["it"], inl0=rec[0]["inl"], inl1=rec[-1]["inl"], mean_d0=rec[0]["mean_d"], mean_d1=rec[-1]["mean_d"],
          dt_mb=float(D.nbytes / 1e6), shape=list(D.shape), target_cells=int(E.M["als"]["stats"]["target_cells"]))
(OUT / "dt_stats.json").write_text(json.dumps(st, indent=1))
print(json.dumps(st))
