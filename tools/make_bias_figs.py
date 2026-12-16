"""Deck figures for the ortho-bias / offline-calibration study: results/deck/bias_field.png, bias_bars.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_relief as CR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, DK = ROOT / "results", ROOT / "results/deck"
AREA = ROOT / "data/toronto_full"
plt.rcParams.update({"font.size": 11})


def main():
    fd = dict(np.load(AREA / "map2d/ortho_shift_field.npz"))
    rows = [r for r in json.load(open(R / "bias_val.json"))["rows"] if "skip" not in r]
    gt = np.array([r["gt"][:2] for r in rows])
    f = np.array([r["fft"] for r in rows])
    good = np.hypot(*f.T) < 2
    x0, x1 = gt[:, 0].min() - 60, gt[:, 0].max() + 60
    y0, y1 = gt[:, 1].min() - 60, gt[:, 1].max() + 60

    meta = json.load(open(AREA / "ortho_cot_ortho_2020_color_8cm.json"))
    bx = meta["bbox_local"] if meta else [-1860, -540, 670, 2630]
    res = 0.125
    O = np.load(AREA / "ortho_cot_ortho_2020_color_8cm.npy", mmap_mode="r")
    k = 16
    r0, r1 = int((bx[3] - y1) / res), int((bx[3] - y0) / res)
    c0, c1 = int((x0 - bx[0]) / res), int((x1 - bx[0]) / res)
    bg = np.asarray(O[r0:r1:k, c0:c1:k])
    ext = [x0, x1, y0, y1]

    gx, gy, F = fd["x"], fd["y"], fd["F"]
    XX, YY = np.meshgrid(gx, gy)
    sel = np.isfinite(F[..., 0]) & (XX > x0) & (XX < x1) & (YY > y0) & (YY < y1)
    sc = 40
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.2))
    for a in ax:
        a.imshow(bg, extent=ext, alpha=0.55)
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
    ax[0].quiver(XX[sel], YY[sel], F[..., 0][sel], F[..., 1][sel], color="#d62728", alpha=0.25, angles="xy",
                 scale_units="xy", scale=1 / sc, width=0.002)
    ss = np.where(good)[0][::4]
    Dp = np.array([CR.field_at(fd, *(gt[i] + f[i])) for i in ss])
    ax[0].quiver(gt[ss, 0], gt[ss, 1], Dp[:, 0], Dp[:, 1], color="#d62728", angles="xy",
                 scale_units="xy", scale=1 / sc, width=0.0025)
    ax[0].set_title("Offline field D (ortho vs ALS, map only), smoothed at frame positions")
    ax[1].quiver(gt[ss, 0], gt[ss, 1], f[ss, 0], f[ss, 1], color="#1f77b4", angles="xy",
                 scale_units="xy", scale=1 / sc, width=0.0025)
    ax[1].set_title("Runtime FFT error vectors on val (FFT pose - GT, err<2 m)")
    for a in ax:
        a.quiver([x0 + 30], [y0 + 30], [1], [0], color="k", angles="xy", scale_units="xy", scale=1 / sc, width=0.004)
        a.text(x0 + 30, y0 + 45, "1 m (arrows x40)", fontsize=10)
    fig.tight_layout()
    fig.savefig(DK / "bias_field.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    C = json.load(open(R / "relief_correction.json"))["val"]
    dd = json.load(open(DK / "deck_data.json"))["summary"]
    V2 = json.load(open(R / "r2d_val.json"))["summary"]
    names = ["ortho FFT", "+ global datum\n(train GT)", "+ offline field D\n(map only)", "+ field D\n+ datum",
             "+ 2D dt vs ALS\n(runtime ~1 ms)", "+ 3D NDT vs ALS\n(runtime)"]
    ok1 = [C["fft"]["ok1"], C["datum_only"]["ok1"], C["field_only"]["ok1"], C["field_datum"]["ok1"],
           V2["als_flat_dt_o"]["ok_1m5"], dd["ndt1"]["ok_1m5"]]
    ok05 = [C["fft"]["ok05"], C["datum_only"]["ok05"], C["field_only"]["ok05"], C["field_datum"]["ok05"],
            V2["als_flat_dt_o"]["ok_05m"], dd["ndt1"]["ok_05m"]]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    xs = np.arange(len(names))
    cols = ["#999", "#bbb", "#2ca02c", "#98df8a", "#1f77b4", "#aec7e8"]
    b1 = ax.bar(xs - 0.2, [100 * v for v in ok1], 0.4, color=cols, edgecolor="k", label="<1 m, <5°")
    b2 = ax.bar(xs + 0.2, [100 * v for v in ok05], 0.4, color=cols, edgecolor="k", hatch="//", label="<0.5 m")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}", ha="center", fontsize=10)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("% of val frames"); ax.set_ylim(0, 90)
    ax.axhline(100 * (1 - 0.255), ls="--", c="r", lw=1)
    ax.text(1.5, 100 * (1 - 0.255) + 1.5, "ceiling w/o fixing gross", color="r", ha="center", fontsize=9)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(DK / "bias_bars.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
