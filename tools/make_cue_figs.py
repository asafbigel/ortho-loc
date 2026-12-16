"""Deck figures: what the trained segmentation net 'sees' (inference only, CPU, no training).
- tr_features.png: internal feature maps at each depth for a val crop (channel most correlated with 'building'),
  for the ImageNet-only encoder (before our training) and for the trained net.
- tr_coverage.png: labels exist only where ALS exists, the prediction covers everything.
- tr_context.png: same houses predicted with small vs large context window."""
import sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from train_seg import UNet, MEAN, STD, root, SVC

OUT = Path(__file__).resolve().parents[1] / "results/deck"
torch.set_num_threads(16)
PAL = np.array([[150, 150, 150], [255, 200, 0], [220, 40, 40], [40, 160, 40]], np.uint8)
o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
L = np.load(root / "als_labels_0p5.npz"); lab = L["labels"]

def crop25(r, c, n):  # 0.25 m px
    x = np.asarray(o[2 * r:2 * (r + n), 2 * c:2 * (c + n)])
    return cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA)

def tens(x):
    return torch.from_numpy(((x.astype(np.float32) - MEAN) / STD)).permute(2, 0, 1)[None]

def labimg(l):
    out = np.full(l.shape + (3,), 255, np.uint8); m = l != 255; out[m] = PAL[l[m]]; return out

trained = UNet(); trained.load_state_dict(torch.load(root / "seg_model.pt", map_location="cpu")); trained.eval()
before = UNet(); before.eval()  # ImageNet encoder, random decoder = the starting point of training

def feats(net, x):
    e0 = net.l0(x); e1 = net.l1(e0); e2 = net.l2(e1); e3 = net.l3(e2); e4 = net.l4(e3)
    return [e1, e2, e3, e4]

# val residential crop (0.25 m px), 512 px = 128 m
R, C, N = 2 * 480 - 56, 2 * 1500 - 56, 512
img = crop25(R, C, N); x = tens(img)
yl = lab[R // 2:R // 2 + N // 2, C // 2:C // 2 + N // 2]
bmask = cv2.resize((yl == 2).astype(np.float32), (N, N), interpolation=cv2.INTER_NEAREST)
with torch.no_grad():
    fb, ft = feats(before, x), feats(trained, x)
    pt = torch.softmax(trained(x), 1)[0].numpy(); pb = torch.softmax(before(x), 1)[0].numpy()
names = ["depth 1: 1 m/px, sees ~10 m", "depth 2: 2 m/px, ~25 m", "depth 3: 4 m/px, ~60 m", "depth 4: 8 m/px, ~130 m"]

def best_channel(f):
    f = f[0].numpy(); up = np.stack([cv2.resize(ch, (N, N)) for ch in f])
    z = (up - up.mean((1, 2), keepdims=True)) / (up.std((1, 2), keepdims=True) + 1e-6)
    corr = (z * ((bmask - bmask.mean()) / (bmask.std() + 1e-6))).mean((1, 2))
    i = int(np.argmax(corr)); return up[i], float(corr[i]), i, f.shape[0]

fig, axs = plt.subplots(2, 5, figsize=(16, 7))
for row, (fs, p, t) in enumerate([(fb, pb, "BEFORE our training (ImageNet only)"), (ft, pt, "AFTER training on ALS labels")]):
    for j, f in enumerate(fs):
        m, cr, i, nch = best_channel(f)
        axs[row, j].imshow(m, cmap="magma"); axs[row, j].set_title(f"{names[j]}\nbest of {nch} channels, corr={cr:.2f}", fontsize=9)
    axs[row, 4].imshow(p[2], cmap="Reds", vmin=0, vmax=1); axs[row, 4].set_title("output: P(building)", fontsize=10)
    axs[row, 0].set_ylabel(t, fontsize=11)
for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "tr_features.png", dpi=95); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
axs[0].imshow(img); axs[0].set_title("input (val, 128 m)")
axs[1].imshow(cv2.resize(labimg(yl), (N, N), interpolation=cv2.INTER_NEAREST)); axs[1].set_title("ALS 'answer' (not seen in training)")
axs[2].imshow(PAL[pt.argmax(0)]); axs[2].set_title("prediction")
for a in axs: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "tr_feat_ref.png", dpi=95); plt.close(fig)

# coverage: big window spanning labelled / unlabelled border in train
R2, C2, N2 = 2 * 2700, 2 * 2300, 1024
img2 = crop25(R2, C2, N2)
with torch.no_grad():
    p2 = torch.softmax(trained(tens(img2)), 1)[0].numpy().argmax(0)
l2 = lab[R2 // 2:R2 // 2 + N2 // 2, C2 // 2:C2 // 2 + N2 // 2]
fig, axs = plt.subplots(1, 3, figsize=(14, 4.9))
axs[0].imshow(img2); axs[0].set_title("orthophoto, 256 m")
axs[1].imshow(labimg(l2)); axs[1].set_title(f"labels: only where ALS flew ({(l2 != 255).mean()*100:.0f}% of window)")
pv = PAL[p2]; pv[np.asarray(img2).max(2) == 0] = 0
axs[2].imshow(pv); axs[2].set_title("prediction: everywhere")
for a in axs: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "tr_coverage.png", dpi=95); plt.close(fig)

# context: predict center 64 px with window 64/128/512 px
cx = R + 256, C + 256
fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
axs[0].imshow(crop25(cx[0] - 64, cx[1] - 64, 128)); axs[0].set_title("center 32 m (val)")
for a, w in zip(axs[1:], [128, 256, 768]):
    im = crop25(cx[0] - w // 2, cx[1] - w // 2, w)
    with torch.no_grad():
        p = torch.softmax(trained(tens(im)), 1)[0].numpy()
    s = w // 2 - 64
    a.imshow(PAL[p[:, s:s + 128, s:s + 128].argmax(0)]); a.set_title(f"window seen by the net: {w // 4} m")
for a in axs: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "tr_context.png", dpi=95); plt.close(fig)
print("ok")
