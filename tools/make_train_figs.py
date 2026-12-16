"""Deck figures that explain the segmentation training (train_seg.py): labels, split, batches, evaluation.
Reads only data/toronto (train+val ALS labels, ortho with test masked). Writes results/deck/tr_*.png + tr_stats.json."""
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/toronto"
OUT = ROOT / "results/deck"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
NAMES = ["ground", "low 0.4-2.5 m", "building", "tall (tree)"]
PAL = np.array([[150, 150, 150], [255, 200, 0], [220, 40, 40], [40, 160, 40]], np.uint8)
L = np.load(D / "als_labels_0p5.npz")
lab, split, ndsm = L["labels"], L["split"], L["ndsm"].astype(np.float32)
O = np.load(D / "ortho_cot_ortho_2020_color_8cm.npy", mmap_mode="r")  # 0.125 m, RGB
P = np.load(D / "seg_probs_0p25.npy", mmap_mode="r")
H2, W2 = lab.shape


def rgb(r, c, n, res=0.5):
    """ortho crop for label-grid window (r,c,n) at 0.5 m -> uint8 RGB resized to n*2."""
    f = int(res / 0.125)
    x = np.asarray(O[r * f:(r + n) * f, c * f:(c + n) * f])
    return cv2.resize(x, (2 * n, 2 * n), interpolation=cv2.INTER_AREA)


def labimg(l):
    out = np.full(l.shape + (3,), 255, np.uint8)
    m = l != 255
    out[m] = PAL[l[m]]
    return out


def pred05(r, c, n):
    p = np.asarray(P[:, 2 * r:2 * (r + n), 2 * c:2 * (c + n)], np.float32)
    return p.reshape(4, n, 2, n, 2).mean((2, 4)).argmax(0)


stats = {}
for s, nm in ((0, "train"), (1, "val")):
    m = split == s
    stats[nm] = dict(km2=round(float(m.sum() * 0.25 / 1e6), 3), frac={NAMES[i]: round(float((lab[m] == i).mean()), 3) for i in range(4)})
lab_tr = np.where(split == 0, lab, 255)
cnt = np.array([(lab_tr == i).sum() for i in range(4)], np.float64)
w = (cnt.sum() / cnt) ** 0.5
stats["class_weights"] = {NAMES[i]: round(float(v), 2) for i, v in enumerate(w / w.mean())}

# full prediction at 0.5 m (chunked) -> confusion
pred = np.zeros_like(lab)
for r in range(0, H2, 400):
    p = np.asarray(P[:, 2 * r:2 * min(r + 400, H2)], np.float32)
    n = p.shape[1] // 2
    pred[r:r + n] = p.reshape(4, n, 2, W2, 2).mean((2, 4)).argmax(0)
conf = {}
for s, nm in ((0, "train"), (1, "val")):
    m = (split == s) & (lab != 255)
    cm = np.zeros((4, 4), np.int64)
    np.add.at(cm, (lab[m], pred[m]), 1)
    conf[nm] = cm
    stats[nm]["iou"] = [round(float(cm[i, i] / (cm[i].sum() + cm[:, i].sum() - cm[i, i])), 3) for i in range(4)]
    stats[nm]["acc"] = round(float(np.trace(cm) / cm.sum()), 3)
    stats[nm]["confusion_rownorm"] = (cm / cm.sum(1, keepdims=True)).round(3).tolist()

# ---------- split map
f = 8
ov = np.asarray(O[::f, ::f]).astype(np.float32) * 0.55
spl = cv2.resize(split, (ov.shape[1], ov.shape[0]), interpolation=cv2.INTER_NEAREST)
col = np.array(ov)
col[spl == 0] = col[spl == 0] * 0.5 + np.array([40, 110, 255]) * 0.5
col[spl == 1] = col[spl == 1] * 0.5 + np.array([255, 140, 0]) * 0.5
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.imshow(col.clip(0, 255).astype(np.uint8), extent=[-1300, 360, -240, 1340])
ax.set_title("ALS label coverage: blue = train (used for training), orange = val (only for IoU)")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
fig.tight_layout(); fig.savefig(OUT / "tr_split.png", dpi=110); plt.close(fig)

# ---------- pick example windows (100 m = 200 cells) with diverse labels
def pick(s, n=200, step=60):
    best, bs = None, -1
    for r in range(0, H2 - n, step):
        for c in range(0, W2 - n, step):
            l = lab[r:r + n, c:c + n]; sp = split[r:r + n, c:c + n]
            if (sp == s).mean() < 0.6:
                continue
            fr = np.array([(l == i).mean() for i in range(4)])
            sc = min(fr[0], fr[2], fr[3])
            if sc > bs:
                best, bs = (r, c), sc
    return best
rt, ct = pick(0); rv, cv = pick(1)
stats["examples"] = dict(train=[int(rt), int(ct)], val=[int(rv), int(cv)])

# ---------- labels from ALS (train example)
n = 200
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.8))
axs[0].imshow(rgb(rt, ct, n)); axs[0].set_title("orthophoto (input)")
nd = np.where(ndsm[rt:rt + n, ct:ct + n] < -50, np.nan, ndsm[rt:rt + n, ct:ct + n])
im = axs[1].imshow(nd, cmap="viridis", vmin=0, vmax=20); axs[1].set_title("ALS height above ground (nDSM), m")
plt.colorbar(im, ax=axs[1], fraction=0.046)
axs[2].imshow(labimg(lab[rt:rt + n, ct:ct + n])); axs[2].set_title("automatic label")
for a in axs: a.set_xticks([]); a.set_yticks([])
h = [plt.Rectangle((0, 0), 1, 1, color=PAL[i] / 255) for i in range(4)] + [plt.Rectangle((0, 0), 1, 1, fc="w", ec="k")]
axs[2].legend(h, NAMES + ["no ALS (ignored)"], loc="lower left", fontsize=8, framealpha=.85)
fig.suptitle("Train area, 100 x 100 m", y=0.99); fig.tight_layout(); fig.savefig(OUT / "tr_labels.png", dpi=105); plt.close(fig)

# ---------- training batch (same sampling/augmentation as train_seg.py)
rng = np.random.default_rng(3)
rr, cc = np.nonzero(lab_tr[::8, ::8] != 255)
fig, axs = plt.subplots(2, 4, figsize=(13.5, 7))
for j in range(4):
    r2, c2 = rr[rng.integers(len(rr))] * 8, cc[rng.integers(len(cc))] * 8
    r2, c2 = rr[j * 997 % len(rr)] * 8, cc[j * 997 % len(cc)] * 8
    r0, c0 = int(np.clip(r2 - 128 + rng.integers(-32, 32), 0, H2 - 256)), int(np.clip(c2 - 128 + rng.integers(-32, 32), 0, W2 - 256))
    x = rgb(r0, c0, 256).astype(np.float32); y = lab_tr[r0:r0 + 256, c0:c0 + 256]
    k = int(rng.integers(4)); x, y = np.rot90(x, k), np.rot90(y, k)
    fl = rng.random() < .5
    if fl: x, y = x[:, ::-1], y[:, ::-1]
    g, b = rng.uniform(.8, 1.2), rng.uniform(-20, 20)
    x = (x * g + b).clip(0, 255).astype(np.uint8)
    axs[0, j].imshow(x); axs[0, j].set_title(f"rot {90*k}°{' + flip' if fl else ''}, gain {g:.2f}, {b:+.0f}", fontsize=10)
    axs[1, j].imshow(labimg(np.ascontiguousarray(y)))
    for a in axs[:, j]: a.set_xticks([]); a.set_yticks([])
axs[0, 0].set_ylabel("input 512 px = 128 m"); axs[1, 0].set_ylabel("target (white = ignored)")
fig.tight_layout(); fig.savefig(OUT / "tr_batch.png", dpi=100); plt.close(fig)

# ---------- evaluation: IoU bars + val confusion
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
xx = np.arange(4)
axs[0].bar(xx - .2, stats["train"]["iou"], .4, label=f"train (seen) acc {stats['train']['acc']:.2f}", color="#4a7bd0")
axs[0].bar(xx + .2, stats["val"]["iou"], .4, label=f"val (unseen) acc {stats['val']['acc']:.2f}", color="#f08c00")
for i in range(4):
    axs[0].text(i - .2, stats["train"]["iou"][i] + .02, f"{stats['train']['iou'][i]:.2f}", ha="center", fontsize=9)
    axs[0].text(i + .2, stats["val"]["iou"][i] + .02, f"{stats['val']['iou'][i]:.2f}", ha="center", fontsize=9)
axs[0].set_xticks(xx, NAMES); axs[0].set_ylim(0, 1.08); axs[0].set_ylabel("IoU"); axs[0].legend(loc="upper left", fontsize=9)
axs[0].set_title("IoU per class")
cmn = np.array(stats["val"]["confusion_rownorm"])
axs[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        axs[1].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="w" if cmn[i, j] > .5 else "k")
axs[1].set_xticks(xx, NAMES, rotation=15); axs[1].set_yticks(xx, NAMES)
axs[1].set_xlabel("predicted"); axs[1].set_ylabel("ALS label"); axs[1].set_title("val confusion (row = share of true class)")
fig.tight_layout(); fig.savefig(OUT / "tr_eval.png", dpi=105); plt.close(fig)

# ---------- val example: input / prediction / label / errors
pv = pred05(rv, cv, n); lv = lab[rv:rv + n, cv:cv + n]
err = np.full(lv.shape + (3,), 255, np.uint8)
m = lv != 255
err[m & (pv == lv)] = [200, 230, 200]; err[m & (pv != lv)] = [230, 30, 30]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.4))
for a, im_, t in zip(axs, [rgb(rv, cv, n), labimg(pv), labimg(lv), err],
                     ["orthophoto (val, never trained on)", "network prediction", "ALS label", "red = disagreement"]):
    a.imshow(im_); a.set_title(t); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "tr_val_example.png", dpi=100); plt.close(fig)
(OUT / "tr_stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
