"""Who is shifted relative to whom? Per-frame offset vectors vs GT (train+val only; test never read).

For each frame (GT pose from the Boreas Applanix trajectory):
  fft      ortho FFT best pose (fine[0]) - GT
  als      ALS-2D structure (scan 'flat' + dt refinement from GT) - GT      -> GT vs ALS agreement
  ostruct  ortho-seg structure (same refiner, ortho map, from GT) - GT      -> roofs/trees in the photo
  gnd      ortho GROUND features: scan ground intensity (road paint, curbs) vs ortho grey, masked NCC,
           +-3 m around GT at 0.125 m, GT yaw                               -> photo georeferencing at ground level
           (ground is not affected by relief displacement; roofs are)
  gfft     same ground-intensity NCC but centred on the FFT pose (+-4 m, yaw FFT+{-1,0,1} deg):
           an ortho-only refinement candidate (no ALS at runtime)
Writes results/<name>.json; --viz TS writes results/deck/bias_viz_<TS>.png.
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
ap = argparse.ArgumentParser()
ap.add_argument("--cands", default="results/ndt_val_allframes_cands.json")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--name", default="bias_val")
ap.add_argument("--viz", default="")
ap.add_argument("--feat", default="exg", choices=["grey", "ngrey", "exg"])
ap.add_argument("--no_fft", action="store_true")
A = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "--maps", "als,ortho", "--scans", "flat"]
sys.path.insert(0, str(ROOT / "tools"))
import eval_2d as E  # noqa: E402

OM = json.loads((E.AREA / "ortho_cot_ortho_2020_color_8cm.json").read_text())
OX0, _, _, OY1 = OM["bbox_local"]
ORES = OM["res"]
OIMG = None
FEAT = A.feat
HALF = 30.0          # scan template half size (m)
SR_GT, SR_FFT = 3.0, 4.0


def gray_patch(cx, cy, half):
    c0, r0 = int(round((cx - half - OX0) / ORES)), int(round((OY1 - cy - half) / ORES))
    n = int(round(2 * half / ORES))
    p = np.asarray(OIMG[max(r0, 0):r0 + n, max(c0, 0):c0 + n], np.float32)
    if p.shape[:2] != (n, n):
        return None, None
    if FEAT == "grey":
        g = p.mean(2)
    elif FEAT == "ngrey":
        g = -p.mean(2)
    else:  # exg: excess green, normalised (vegetation bright, like LiDAR intensity on grass)
        g = (2 * p[..., 1] - p[..., 0] - p[..., 2]) / (p.sum(2) + 30.0) * 255
    return g, (OX0 + c0 * ORES, OY1 - r0 * ORES)


def highpass(img, mask):
    m = mask.astype(np.float32)
    k = (0, 0)
    num = cv2.GaussianBlur(img * m, k, 8)
    den = cv2.GaussianBlur(m, k, 8)
    return np.where(mask, img - num / np.maximum(den, 1e-3), 0).astype(np.float32)


def scan_ground_image(points, pose):
    """Ground-intensity raster (ORES) of the scan placed at pose, origin at pose xy (template centre)."""
    xyz = points[:, :3]
    h = xyz[:, 2] - E.bevmod.ground_height(xyz)
    r = np.linalg.norm(xyz[:, :2], axis=1)
    s = (np.abs(h) < 0.15) & (r > 3) & (r < HALF)
    q, it = xyz[s, :2], points[s, 3].astype(np.float32)
    # per-laser (elevation bin) intensity normalisation: rings have different gains
    el = np.degrees(np.arctan2(xyz[s, 2], r[s]))
    eb = np.floor(el / 0.15).astype(int)
    eb -= eb.min()
    med = np.zeros(eb.max() + 1, np.float32)
    for k in np.unique(eb):
        med[k] = np.median(it[eb == k])
    it = it / np.maximum(med[eb], 1.0)
    cs, sn = math.cos(pose[2]), math.sin(pose[2])
    w = np.stack([cs * q[:, 0] - sn * q[:, 1], sn * q[:, 0] + cs * q[:, 1]], -1)
    n = int(round(2 * HALF / ORES))
    c = np.floor((w[:, 0] + HALF) / ORES).astype(int)
    rr = np.floor((HALF - w[:, 1]) / ORES).astype(int)
    ok = (c >= 0) & (c < n) & (rr >= 0) & (rr < n)
    acc = np.zeros((n, n), np.float32)
    cnt = np.zeros((n, n), np.float32)
    np.add.at(acc, (rr[ok], c[ok]), it[ok])
    np.add.at(cnt, (rr[ok], c[ok]), 1)
    # fill tiny holes between rings at 0.125 m
    k = np.ones((3, 3), np.float32)
    acc2, cnt2 = cv2.filter2D(acc, -1, k), cv2.filter2D(cnt, -1, k)
    mask = cnt2 > 0
    img = np.where(mask, acc2 / np.maximum(cnt2, 1), 0).astype(np.float32)
    return img, mask


def ncc_search(points, pose, sr):
    """Best ground-intensity shift of the ortho relative to the scan placed at pose. Returns (dx, dy, peak, sharp)."""
    tpl, msk = scan_ground_image(points, pose)
    if msk.mean() < 0.05:
        return None
    g, _ = gray_patch(pose[0], pose[1], HALF + sr)
    if g is None:
        return None
    tpl = highpass(np.log1p(tpl), msk)
    sd = tpl[msk].std()
    if sd < 1e-6:
        return None
    tpl = np.where(msk, tpl / sd, 0).astype(np.float32)
    gh = highpass(g, np.ones_like(g, bool))
    res = cv2.matchTemplate(gh, tpl, cv2.TM_CCOEFF_NORMED, mask=msk.astype(np.float32))
    res = np.nan_to_num(res, nan=-1, posinf=-1, neginf=-1)
    i, j = np.unravel_index(np.argmax(res), res.shape)
    pk = float(res[i, j])
    # second peak outside 0.75 m
    rr = int(0.75 / ORES)
    r2 = res.copy()
    r2[max(i - rr, 0):i + rr + 1, max(j - rr, 0):j + rr + 1] = -1
    sharp = pk - float(r2.max())

    def sub(v0, v1, v2):
        d = v0 - 2 * v1 + v2
        return 0.0 if abs(d) < 1e-9 else 0.5 * (v0 - v2) / d
    di = sub(res[i - 1, j], res[i, j], res[i + 1, j]) if 0 < i < res.shape[0] - 1 else 0
    dj = sub(res[i, j - 1], res[i, j], res[i, j + 1]) if 0 < j < res.shape[1] - 1 else 0
    c0 = (res.shape[0] - 1) / 2
    dx = (j + dj - c0) * ORES
    dy = -(i + di - c0) * ORES
    return dx, dy, pk, sharp


def init():
    global OIMG
    E.init_globals()
    OIMG = np.load(E.AREA / "ortho_cot_ortho_2020_color_8cm.npy", mmap_mode="r")


def vec(pose, gt):
    return [pose[0] - gt["x"], pose[1] - gt["y"]]


def work(c):
    gt = c["gt"]
    g = (gt["x"], gt["y"], math.radians(gt["yaw_deg"]))
    try:
        fr = E.scans.load_frame(c["ts"])
    except Exception as ex:  # noqa: BLE001
        return dict(ts=c["ts"], skip=str(ex))
    S = E.scan_forms(fr["points"], np.random.default_rng(11))
    out = dict(ts=c["ts"], gt=[g[0], g[1], gt["yaw_deg"]])
    o = tuple(c["fine"][0])
    out["fft"] = vec(o, gt)
    out["fft_dyaw"] = (math.degrees(o[2]) - gt["yaw_deg"] + 180) % 360 - 180
    p = S["flat"]
    for m in ("als", "ortho"):
        pose, _ = E.refine_dt(E.M[m]["dt"], p, g, E.a.dt_iters) if len(p) >= 10 else (g, 0)
        out["als" if m == "als" else "ostruct"] = vec(pose, gt)
    r = ncc_search(fr["points"], g, SR_GT)
    out["gnd"] = None if r is None else [r[0], r[1], r[2], r[3]]
    best = None
    for dyaw in (() if A.no_fft else (-1.0, 0.0, 1.0)):
        q = (o[0], o[1], o[2] + math.radians(dyaw))
        r = ncc_search(fr["points"], q, SR_FFT)
        if r is not None and (best is None or r[2] > best[2]):
            best = (q[0] + r[0], q[1] + r[1], r[2], r[3], dyaw)
    if best is not None:
        out["gfft"] = [best[0] - gt["x"], best[1] - gt["y"], best[2], best[3], best[4]]
        out["gfft_e"] = math.hypot(out["gfft"][0], out["gfft"][1])
    out["fft_e"] = math.hypot(*out["fft"])
    return out


def viz(ts):
    init()
    cands = {c["ts"]: c for c in json.loads((ROOT / A.cands).read_text())}
    c = cands[ts]
    gt = c["gt"]
    g = (gt["x"], gt["y"], math.radians(gt["yaw_deg"]))
    fr = E.scans.load_frame(ts)
    tpl, msk = scan_ground_image(fr["points"], g)
    gp, _ = gray_patch(g[0], g[1], HALF)
    r = ncc_search(fr["points"], g, SR_GT)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6), dpi=110)
    ext = (-HALF, HALF, -HALF, HALF)
    ax[0].imshow(gp, cmap="gray", extent=ext); ax[0].set_title("orthophoto (grey) around GT")
    t = np.where(msk, np.log1p(tpl), np.nan)
    ax[1].set_facecolor("#3060a0")
    ax[1].imshow(t, cmap="gray", extent=ext, vmin=np.nanpercentile(t, 2), vmax=np.nanpercentile(t, 99))
    ax[1].set_title("scan ground intensity at GT pose")
    ax[2].imshow(gp, cmap="gray", extent=ext)
    yy, xx = np.nonzero(msk & (np.log1p(tpl) > np.nanpercentile(t, 97)))
    ax[2].scatter(-HALF + (xx + .5) * ORES, HALF - (yy + .5) * ORES, s=0.3, c="#ff3b30")
    ax[2].set_title(f"bright scan paint on ortho at GT; best shift {r[0]:+.2f},{r[1]:+.2f} m (ncc {r[2]:.2f})")
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout()
    out = ROOT / "results/deck" / f"bias_viz_{ts}.png"
    fig.savefig(out); print(out, r)


def main():
    if A.viz:
        return viz(A.viz)
    cands = json.loads((ROOT / A.cands).read_text())
    if A.n:
        cands = cands[:: max(1, len(cands) // A.n)][:A.n]
    with Pool(A.workers, initializer=init) as pool:
        rows = [r for r in pool.imap(work, cands, chunksize=4)]
    (ROOT / "results" / f"{A.name}.json").write_text(json.dumps(dict(args=vars(A), rows=rows)))
    print("wrote", len(rows))


if __name__ == "__main__":
    main()
