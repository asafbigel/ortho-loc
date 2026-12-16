"""Figures for the explanatory HTML deck (val/train only; test area only as shaded ortho).

usage: make_deck_figs.py --ex TS:label [--ex ...]   -> results/deck/*.jpg|png + deck_data.json
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import bev as bevmod, match, scans  # noqa: E402
from ortholoc.frames import PREP, TorontoFrame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ex", action="append", default=[])
ap.add_argument("--ndt", default="results/ndt_val_allframes.json")
ap.add_argument("--cands", default="results/ndt_val_allframes_cands.json")
a = ap.parse_args()
OUT = ROOT / "results" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "data" / "toronto_full"
META = json.loads((D / "ortho_cot_ortho_2020_color_8cm.json").read_text())
X0, Y0, X1, Y1 = META["bbox_local"]
ORT = np.load(D / "ortho_cot_ortho_2020_color_8cm.npy", mmap_mode="r")
SEG = np.load(D / "seg_probs_0p25.npy", mmap_mode="r")
LAY = np.load(D / "layers_seg_0p25.npy", mmap_mode="r")
SEGC = np.array([[170, 170, 170], [240, 200, 60], [220, 60, 60], [40, 150, 50]], np.uint8)


def save(img, name, q=85):
    cv2.imwrite(str(OUT / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


def crop(arr, res, cx, cy, half):
    c0, r0 = int(round((cx - half - X0) / res)), int(round((Y1 - (cy + half)) / res))
    n = int(round(2 * half / res))
    return np.asarray(arr[..., r0:r0 + n, c0:c0 + n]) if arr.ndim == 3 and arr.shape[0] < 8 else np.asarray(arr[r0:r0 + n, c0:c0 + n])


def w2px(xy, cx, cy, half, res):
    return np.stack([(xy[:, 0] - (cx - half)) / res, ((cy + half) - xy[:, 1]) / res], 1)


# ---------- 1. overview ----------
def overview():
    prev = cv2.cvtColor(cv2.imread(str(D / "preview_cot_ortho_2020_color_8cm.jpg")), cv2.COLOR_BGR2RGB)
    s = 1600 / prev.shape[1]
    prev = cv2.resize(prev, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = prev.shape[:2]
    rx, ry = W / (X1 - X0), H / (Y1 - Y0)
    tf = TorontoFrame()
    yy, xx = np.mgrid[0:H, 0:W]
    loc = np.stack([X0 + (xx + .5) / rx, Y1 - (yy + .5) / ry], -1).reshape(-1, 2)
    part = tf.partition(loc, margin=0).reshape(H, W)
    sh = prev.copy()
    sh[part == 2] = (sh[part == 2] * 0.35 + np.array([60, 0, 80]) * 0.65).astype(np.uint8)
    F = scans.all_frames()
    for sp, col in ((0, (40, 120, 255)), (1, (255, 140, 0))):
        m = F["split"] == sp
        p = np.stack([(F["x"][m] - X0) * rx, (Y1 - F["y"][m]) * ry], 1).astype(np.int32)
        for q in p:
            cv2.circle(sh, tuple(q), 2, col, -1)
    save(sh, "overview.jpg", 80)
    return dict(n_train=int((F["split"] == 0).sum()), n_val=int((F["split"] == 1).sum()), km2=(X1 - X0) * (Y1 - Y0) / 1e6,
                W=META["W"], H=META["H"])


# ---------- 2. offline layers around one place ----------
def layers_fig(cx, cy, half=50):
    rgb = crop(ORT, 0.125, cx, cy, half)
    seg = crop(SEG, 0.25, cx, cy, half).astype(np.float32)
    segimg = SEGC[seg.argmax(0)]
    segimg = cv2.resize(segimg, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    lay = crop(LAY, 0.25, cx, cy, half)
    ims = [rgb, segimg]
    for c, cm in ((0, "Greens"), (1, "Reds")):
        v = lay[c]
        lo, hi = np.percentile(v, [2, 98])
        im = (plt.get_cmap(cm)(np.clip((v - lo) / (hi - lo + 1e-9), 0, 1))[..., :3] * 255).astype(np.uint8)
        ims.append(cv2.resize(im, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST))
    for i, n in enumerate(("ex_rgb.jpg", "ex_seg.jpg", "ex_free.jpg", "ex_high.jpg")):
        save(cv2.resize(ims[i], (560, 560), interpolation=cv2.INTER_AREA), n)
    # ALS-derived labels (train/val only) for the same spot
    z = np.load(ROOT / "data/toronto/als_labels_0p5.npz")
    bx0, by0, bx1, by1 = z["bbox"]
    lab = z["labels"]
    c0, r0 = int((cx - half - bx0) / 0.5), int((by1 - (cy + half)) / 0.5)
    L = lab[r0:r0 + int(2 * half / .5), c0:c0 + int(2 * half / .5)]
    img = np.zeros(L.shape + (3,), np.uint8)
    for k in range(4):
        img[L == k] = SEGC[k]
    save(cv2.resize(img, (560, 560), interpolation=cv2.INTER_NEAREST), "ex_als.jpg")


# ---------- 3. scan ----------
def scan_fig(fr, name):
    p = fr["points"]
    xyz = p[:, :3]
    h = xyz[:, 2] - bevmod.ground_height(xyz)
    fig, ax = plt.subplots(figsize=(5.6, 5.6), dpi=100)
    o = np.argsort(h)
    ax.scatter(xyz[o, 0], xyz[o, 1], c=np.clip(h[o], -0.5, 8), s=0.3, cmap="turbo", linewidths=0)
    ax.set_xlim(-40, 40); ax.set_ylim(-40, 40); ax.set_aspect("equal")
    ax.plot([0], [0], "w^", ms=9, mec="k")
    ax.set_title(f"LiDAR scan, {len(p):,} points, colour = height above ground")
    ax.set_xlabel("x [m] (sensor frame)"); ax.set_ylabel("y [m]")
    fig.tight_layout(); fig.savefig(OUT / f"{name}_scan.png"); plt.close(fig)
    B = bevmod.scan_bev(p, res=0.25, mark=False)
    img = np.full(B.shape[1:] + (3,), 255, np.uint8)
    img[B[0] > 0] = (60, 170, 60)
    img[B[1] > 0] = (210, 40, 40)
    save(cv2.resize(img, (560, 560), interpolation=cv2.INTER_NEAREST), f"{name}_bev.jpg")
    return dict(n_points=int(len(p)), free_cells=int(B[0].sum()), high_cells=int(B[1].sum()))


# ---------- 4. FFT search heatmap ----------
def search_fig(fr, c, name):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = match.MapLayers.load("seg", 0.5, dev, area="toronto_full")
    p = c["prior"]
    pr = match.Prior(p["x"], p["y"], p["radius"], math.radians(p["yaw_deg"]), math.radians(p["yaw_range_deg"]))
    r = match.search(m, fr["points"], pr, 2.0, (3.0, 1.0, 0.0), bev=bevmod.scan_bev(fr["points"], res=0.5, mark=False))
    V = r["volume"]
    best, arg = V.max(0)
    best = best.cpu().numpy()
    n = best.shape[0]
    ext = [r["x0"], r["x0"] + n * 0.5, r["y1"] - n * 0.5, r["y1"]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), dpi=100, gridspec_kw=dict(width_ratios=[1.1, 1]))
    im = ax[0].imshow(best, extent=ext, cmap="magma")
    plt.colorbar(im, ax=ax[0], fraction=0.046, label="match score (max over yaw)")
    g = c["gt"]
    ax[0].plot(p["x"], p["y"], "c+", ms=14, mew=2, label="prior centre")
    for i, q in enumerate(c["fine"]):
        ax[0].plot(q[0], q[1], "o", mfc="none", mec="w" if i else "lime", ms=10 if i else 13, mew=2, label="top-5 candidates" if i == 1 else ("chosen" if i == 0 else None))
    ax[0].plot(g["x"], g["y"], "*", color="yellow", ms=14, mec="k", label="GT (truth)")
    ax[0].legend(loc="lower left", fontsize=7, framealpha=.8)
    ax[0].set_title("Coarse FFT search, 60x60 m prior square, 0.5 m")
    ri, ci = np.unravel_index(int(np.argmax(best)), best.shape)
    yaws = np.degrees(r["yaws"].cpu().numpy())
    ax[1].plot(yaws, V[:, ri, ci].cpu().numpy(), "-o", ms=3)
    ax[1].axvline(g["yaw_deg"], color="orange", ls="--", label="GT yaw")
    ax[1].set_xlabel("yaw [deg]"); ax[1].set_ylabel("score at best position"); ax[1].legend()
    ax[1].set_title(f"Score vs yaw ({len(yaws)} angles tested)")
    fig.tight_layout(); fig.savefig(OUT / f"{name}_search.png"); plt.close(fig)
    return dict(n_yaw=len(yaws), n_pos=int(n * n), n_hyp=int(len(yaws) * n * n))


# ---------- 5. overlay before/after NDT ----------
NM = None


def ndt_pose(fr, x, y, yaw):
    global NM, LV, DTM
    if NM is None:
        spec = importlib.util.spec_from_file_location("ndt_multi", Path(
            "/home/asafb2/Documents/ChatGPT/New project/research_continuation/approved_study_20261102/final_evaluation/"
            "20261202T034702Z-nopr-global-loc-8c85fec9/ndt_multi.py"))
        NM = importlib.util.module_from_spec(spec); spec.loader.exec_module(NM)
        pts = np.concatenate([np.load(PREP / s / "map_0p30.npy") for s in ("train", "val")]).astype(np.float64)
        LV = [NM.Level(NM.build_grid(pts, s), s) for s in (3.0, 1.5)]
        cls = np.concatenate([np.load(PREP / s / "map_class.npy") for s in ("train", "val")])
        DTM = pts[cls == 2]
    p = fr["points"][:, :3].astype(np.float64)
    q = p[np.random.default_rng(11).choice(len(p), min(4000, len(p)), replace=False)]
    near = np.linalg.norm(p[:, :2], axis=1) < 20
    h = -np.percentile(p[near, 2], 5)
    d = np.hypot(DTM[:, 0] - x, DTM[:, 1] - y) < 4
    z = float(np.median(DTM[d, 2])) + h if d.any() else fr["z"]
    c_, s_ = math.cos(yaw), math.sin(yaw)
    T = np.eye(4); T[:3, :3] = [[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]; T[:3, 3] = [x, y, z]
    for lv in LV:
        T = lv.refine(q, T, 15)
    return T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0]), LV[-1].score(q @ T[:3, :3].T + T[:3, 3])


def overlay_fig(fr, poses, name, half=30):
    g = fr["gt_xy"]
    cx, cy = g
    rgb = crop(ORT, 0.125, cx, cy, half).copy()
    xyz = fr["points"][:, :3]
    h = xyz[:, 2] - bevmod.ground_height(xyz)
    hi = (h > 2) & (h < 25)
    sel = np.flatnonzero(hi)[::3]
    out = []
    for lab, (x, y, yaw) in poses:
        img = (rgb * 0.75).astype(np.uint8)
        c, s = math.cos(yaw), math.sin(yaw)
        w = xyz[sel, :2] @ np.array([[c, s], [-s, c]]) + [x, y]
        px = w2px(w, cx, cy, half, 0.125).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < rgb.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < rgb.shape[0])
        for q in px[ok]:
            cv2.circle(img, tuple(q), 1, (255, 40, 220), -1)
        gp = w2px(np.array([g]), cx, cy, half, 0.125)[0].astype(int)
        pp = w2px(np.array([[x, y]]), cx, cy, half, 0.125)[0].astype(int)
        cv2.drawMarker(img, tuple(gp), (255, 255, 0), cv2.MARKER_STAR, 26, 2)
        cv2.drawMarker(img, tuple(pp), (0, 255, 255), cv2.MARKER_CROSS, 26, 3)
        e = math.hypot(x - g[0], y - g[1])
        cv2.putText(img, f"{lab}: err {e:.2f} m", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        img = cv2.resize(img, (480, 480), interpolation=cv2.INTER_AREA)
        out.append(img)
    save(np.concatenate(out, 1), f"{name}_overlay.jpg", 82)


# ---------- 6. charts ----------
def charts():
    R = json.loads((ROOT / a.ndt).read_text())
    rows, S = R["rows"], R["summary"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    for v, lab, col in (("ortho", "ortho FFT only", "tab:orange"), ("ndt1", "ortho + NDT (1 start)", "tab:blue"),
                        ("ndt5", "ortho top-5 + NDT, best NDT score", "tab:green"), ("prior", "NDT alone from prior (control)", "tab:gray"),
                        ("gt", "NDT from GT (map/GT offset)", "k")):
        E = np.sort([r[v]["e"] for r in rows])
        ax.plot(E, np.arange(1, len(E) + 1) / len(E), label=lab, color=col, ls="--" if v in ("gt", "prior") else "-")
    ax.set_xscale("log"); ax.set_xlim(0.05, 50); ax.axvline(1, color="r", lw=.8); ax.axvline(5, color="r", lw=.8, ls=":")
    ax.set_xlabel("position error [m] (log)"); ax.set_ylabel("fraction of val frames"); ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc="lower right"); ax.set_title(f"Error CDF, all {S['n']} val frames")
    fig.tight_layout(); fig.savefig(OUT / "cdf.png"); plt.close(fig)
    return S


if __name__ == "__main__":
    data = dict(overview=overview())
    C = {c["ts"]: c for c in json.loads((ROOT / a.cands).read_text())}
    N = {r["ts"]: r for r in json.loads((ROOT / a.ndt).read_text())["rows"]}
    data["examples"] = []
    for k, spec in enumerate(a.ex):
        ts, lab = spec.split(":")
        fr = scans.load_frame(ts)
        assert fr["split"] in ("train", "val")
        c = C[ts]
        if k == 0:
            layers_fig(*fr["gt_xy"])
        name = f"ex{k}"
        info = dict(ts=ts, label=lab, **scan_fig(fr, name), **search_fig(fr, c, name))
        ox, oy, oyaw = c["fine"][0]
        nb = max((ndt_pose(fr, *f) for f in c["fine"]), key=lambda t: t[3])
        overlay_fig(fr, [("ortho", (ox, oy, oyaw)), ("top5+NDT", nb[:3]), ("GT", (*fr["gt_xy"], fr["gt_yaw"]))], name)
        info["row"] = N[ts]
        data["examples"].append(info)
    data["summary"] = charts()
    (OUT / "deck_data.json").write_text(json.dumps(data, indent=1))
    print(json.dumps({k: v for k, v in data.items() if k != "examples"}, indent=1))
