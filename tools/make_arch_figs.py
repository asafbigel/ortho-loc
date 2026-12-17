"""Architecture document figures/stats for the ortho segmentation UNet (inference only, CPU, no training).
Writes results/arch/: arch_stats.json, arch_acts.png, arch_rf.png, arch_probs.png, arch_layers.png."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from train_seg import UNet, MEAN, STD, root, SVC

OUT = Path(__file__).resolve().parents[1] / "results/arch"; OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
net = UNet(); net.load_state_dict(torch.load(root / "seg_model.pt", map_location="cpu")); net.eval()
o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
L = np.load(root / "als_labels_0p5.npz"); lab = L["labels"]
R, C, N = 2 * 480 - 56, 2 * 1500 - 56, 512  # same val residential crop as the deck (0.25 m px)
img = cv2.resize(np.asarray(o[2 * R:2 * (R + N), 2 * C:2 * (C + N)]), (N, N), interpolation=cv2.INTER_AREA)
x = torch.from_numpy(((img.astype(np.float32) - MEAN) / STD)).permute(2, 0, 1)[None]

# ---------- per-module table (shapes, params, MACs) ----------
macs = {}
def conv_hook(name):
    def h(m, i, out):
        k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
        macs[name] = macs.get(name, 0) + out.numel() * k
    return h
for n, m in net.named_modules():
    if isinstance(m, nn.Conv2d): m.register_forward_hook(conv_hook(n))
stages = [("l0", "encoder: conv1 7x7/2 + BN + ReLU"), ("l1", "encoder: maxpool 3x3/2 + layer1 (3 BasicBlocks)"),
          ("l2", "encoder: layer2 (4 BasicBlocks, first /2)"), ("l3", "encoder: layer3 (6 BasicBlocks, first /2)"),
          ("l4", "encoder: layer4 (3 BasicBlocks, first /2)"), ("d3", "decoder: up(e4)+e3 -> 2x conv3x3"),
          ("d2", "decoder: up(d3)+e2 -> 2x conv3x3"), ("d1", "decoder: up(d2)+e1 -> 2x conv3x3"),
          ("d0", "decoder: up(d1)+e0 -> 2x conv3x3"), ("head", "head: up(d0) + RGB -> conv3x3 -> 4 logits")]
shapes = {}
for n, _ in stages:
    getattr(net, n).register_forward_hook(lambda m, i, out, n=n: shapes.__setitem__(n, (list(i[0].shape), list(out.shape))))
with torch.no_grad():
    for S in (512, 1024):
        macs.clear(); shapes.clear()
        net(torch.zeros(1, 3, S, S))
        rows = []
        for n, d in stages:
            p = sum(t.numel() for t in getattr(net, n).parameters())
            mm = sum(v for k, v in macs.items() if k == n or k.startswith(n + "."))
            rows.append(dict(name=n, desc=d, in_shape=shapes[n][0], out_shape=shapes[n][1], params=p, gmacs=mm / 1e9,
                             m_per_px=0.25 * S / shapes[n][1][-1]))
        if S == 512: tab512 = rows
        else: tab1024 = rows
total_p = sum(t.numel() for t in net.parameters()); enc_p = sum(sum(t.numel() for t in getattr(net, n).parameters()) for n in ["l0", "l1", "l2", "l3", "l4"])
nconv = sum(isinstance(m, nn.Conv2d) for m in net.modules()); nbn = sum(isinstance(m, nn.BatchNorm2d) for m in net.modules())

# ---------- receptive field (gradient of centre pixel wrt input; trained weights) ----------
def rf_of(fn, S=1024):
    xi = torch.randn(1, 3, S, S, requires_grad=True)
    y = fn(xi); h, w = y.shape[-2:]
    y[0, :, h // 2, w // 2].sum().backward()
    g = xi.grad[0].abs().sum(0).numpy()
    nz = np.argwhere(g > g.max() * 1e-6)
    theo = int(max(nz[:, 0].ptp(), nz[:, 1].ptp()) + 1)
    yy, xx = np.mgrid[:S, :S]; rr = np.maximum(abs(yy - S // 2), abs(xx - S // 2))
    order = np.argsort(rr.ravel()); cum = np.cumsum(g.ravel()[order]) / g.sum()
    r90 = int(rr.ravel()[order][np.searchsorted(cum, 0.9)]); r50 = int(rr.ravel()[order][np.searchsorted(cum, 0.5)])
    return dict(extent_gt1e6_px=theo, eff50_side_px=2 * r50 + 1, eff90_side_px=2 * r90 + 1), g
def enc(k):
    def f(xi):
        e = net.l0(xi)
        for m in [net.l1, net.l2, net.l3, net.l4][:k]: e = m(e)
        return e
    return f
rf, grads = {}, {}
for k, nm in enumerate(["e0", "e1", "e2", "e3", "e4"]):
    rf[nm], grads[nm] = rf_of(enc(k))
rf["out"], grads["out"] = rf_of(net)
for v in rf.values():
    for k in list(v): v[k.replace("_px", "_m")] = round(v[k] * 0.25, 1)

# ---------- activations on the val crop ----------
acts = {}
with torch.no_grad():
    e0 = net.l0(x); e1 = net.l1(e0); e2 = net.l2(e1); e3 = net.l3(e2); e4 = net.l4(e3)
    cat = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
    d3 = net.d3(cat(e4, e3)); d2 = net.d2(cat(d3, e2)); d1 = net.d1(cat(d2, e1)); d0 = net.d0(cat(d1, e0))
    logits = net(x); prob = torch.softmax(logits, 1)[0].numpy()
acts = dict(e0=e0, e1=e1, e2=e2, e3=e3, e4=e4, d3=d3, d2=d2, d1=d1, d0=d0)
def pca_rgb(t):
    f = t[0].numpy(); c, h, w = f.shape; X = f.reshape(c, -1).T; X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X[:: max(1, len(X) // 20000)], full_matrices=False)
    Y = X @ Vt[:3].T; lo, hi = np.percentile(Y, 2, 0), np.percentile(Y, 98, 0)
    return np.clip((Y - lo) / (hi - lo + 1e-6), 0, 1).reshape(h, w, 3)
fig, axs = plt.subplots(2, 5, figsize=(17, 7.4))
axs[0, 0].imshow(img); axs[0, 0].set_title("input RGB 512x512\n0.25 m/px = 128 m", fontsize=9)
order = ["e1", "e2", "e3", "e4", "d3", "d2", "d1", "d0"]
for a, nm in zip(list(axs[0, 1:]) + list(axs[1, :4]), order):
    t = acts[nm]; a.imshow(pca_rgb(t), interpolation="nearest")
    a.set_title(f"{nm}: {t.shape[1]} ch x {t.shape[2]}x{t.shape[3]}\n{0.25 * N / t.shape[2]:g} m/px (PCA of channels)", fontsize=9)
PAL = np.array([[150, 150, 150], [255, 200, 0], [220, 40, 40], [40, 160, 40]], np.uint8)
axs[1, 4].imshow(PAL[prob.argmax(0)]); axs[1, 4].set_title("output argmax\ngrey=ground yellow=low red=bld green=tall", fontsize=9)
for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "arch_acts.png", dpi=90); plt.close(fig)

fig, axs = plt.subplots(1, 6, figsize=(18, 3.6))
yl = lab[R // 2:R // 2 + N // 2, C // 2:C // 2 + N // 2]; li = np.full(yl.shape + (3,), 255, np.uint8); m = yl != 255; li[m] = PAL[yl[m]]
axs[0].imshow(li); axs[0].set_title("ALS reference (val, unseen)", fontsize=9)
for k, nm in enumerate(["P(ground)", "P(low 0.4-2.5 m)", "P(building)", "P(tall/tree)"]):
    axs[k + 1].imshow(prob[k], cmap="viridis", vmin=0, vmax=1); axs[k + 1].set_title(nm, fontsize=9)
ent = -(prob * np.log(prob + 1e-9)).sum(0) / np.log(4)
axs[5].imshow(ent, cmap="inferno", vmin=0, vmax=1); axs[5].set_title("uncertainty (entropy / log4)", fontsize=9)
for a in axs: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "arch_probs.png", dpi=90); plt.close(fig)

fig, axs = plt.subplots(1, 6, figsize=(18, 3.4))
for a, nm in zip(axs, ["e0", "e1", "e2", "e3", "e4", "out"]):
    g = grads[nm]; c = 1024 // 2; w = 450
    a.imshow(np.log10(g[c - w:c + w, c - w:c + w] / g.max() + 1e-6), cmap="magma", vmin=-5, vmax=0)
    a.set_title(f"{nm}: non-negligible {rf[nm]['extent_gt1e6_m']} m\n90% of influence: {rf[nm]['eff90_side_m']} m", fontsize=9)
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Which input pixels influence ONE output cell (log |gradient|, 225 m window)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "arch_rf.png", dpi=90); plt.close(fig)

# ---------- parameter distribution ----------
fig, ax = plt.subplots(figsize=(9, 3.4))
names = [r["name"] for r in tab512]; ps = [r["params"] / 1e6 for r in tab512]; gm = [r["gmacs"] for r in tab1024]
ax.bar(np.arange(len(names)) - .2, ps, .4, label="params (M)"); ax.bar(np.arange(len(names)) + .2, gm, .4, label="GMACs per 1024x1024 tile")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.legend(); ax.set_title("Where the weights live vs where the compute goes")
fig.tight_layout(); fig.savefig(OUT / "arch_layers.png", dpi=90); plt.close(fig)

# ---------- timing ----------
tm = {}
with torch.no_grad():
    for S in (512, 1024):
        xi = torch.randn(1, 3, S, S); net(xi); t0 = time.time()
        for _ in range(3): net(xi)
        tm[f"cpu8_fp32_{S}_s"] = round((time.time() - t0) / 3, 3)
H, W = o.shape[0] // 2, o.shape[1] // 2
S, PAD = 1024, 128
ntiles = (len(range(0, H - S, S - 2 * PAD)) + 1) * (len(range(0, W - S, S - 2 * PAD)) + 1)
def analytic_rf():  # classic recurrence rf += (k-1)*jump over ResNet34 convs on the main path
    rf, j, out = 1, 1, {}
    def conv(k, s=1):
        nonlocal rf, j; rf += (k - 1) * j; j *= s
    conv(7, 2); out["e0"] = rf; conv(3, 2)
    for nm, nconv in [("e1", 6), ("e2", 8), ("e3", 12), ("e4", 6)]:
        for i in range(nconv): conv(3, 2 if (i == 0 and nm != "e1") else 1)
        out[nm] = rf
    return out
st = dict(receptive_field_analytic_px=analytic_rf(), total_params=total_p, encoder_params=enc_p, decoder_head_params=total_p - enc_p, n_conv=nconv, n_bn=nbn,
          table_512=tab512, table_1024=tab1024, receptive_field=rf, timing=tm,
          toronto_train_area=dict(ortho_px_0p25=[H, W], tiles_1024=ntiles, km2=round(H * W * 0.0625 / 1e6, 2)),
          gmacs_512=sum(r["gmacs"] for r in tab512), gmacs_1024=sum(r["gmacs"] for r in tab1024))
(OUT / "arch_stats.json").write_text(json.dumps(st, indent=1))
print(json.dumps({k: v for k, v in st.items() if not k.startswith("table")}, indent=1))
for r in tab1024: print(r["name"], r["in_shape"], r["out_shape"], r["params"], round(r["gmacs"], 2), r["m_per_px"])
