"""Replay of train_seg.py recipe on CPU (fp32) with snapshots, to show HOW the network learns.
Same data, sampling, augmentation, loss, optimizer and schedule as train_seg.py; does NOT write the
production model. Train labels only for the loss; val crops only for monitoring. Test is masked in the ortho.
Outputs results/train_replay/{snap_XXXX.npz, log.json}."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from train_seg import UNet, MEAN, STD, root, SVC

OUT = Path(__file__).resolve().parents[1] / "results/train_replay"
SNAPS = [0, 10, 30, 100, 250, 600, 1200, 2500]
torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(16)
o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
ortho = cv2.resize(np.ascontiguousarray(o), (o.shape[1] // 2, o.shape[0] // 2), interpolation=cv2.INTER_AREA)
H, W = ortho.shape[:2]
L = np.load(root / "als_labels_0p5.npz"); lab, split = L["labels"], L["split"]
lab_tr = np.where(split == 0, lab, 255).astype(np.uint8); lab_va = np.where(split == 1, lab, 255).astype(np.uint8)
cnt = np.array([(lab_tr == i).sum() for i in range(4)], np.float64)
cw = torch.tensor((cnt.sum() / cnt) ** 0.5 / ((cnt.sum() / cnt) ** 0.5).mean(), dtype=torch.float32)
rr, cc = np.nonzero(lab_tr[::8, ::8] != 255); centers = np.column_stack([rr * 8, cc * 8])
T = 512
# fixed monitor crops (0.25 m px): showcase train + val, and 12 random val crops for IoU
show = {"train": (5640 - 56, 5760 - 56), "val": (960 - 56, 3000 - 56)}
vr, vc = np.nonzero(lab_va[::8, ::8] != 255); mrng = np.random.default_rng(7)
mon = [(int(np.clip(2 * vr[i] * 8 - 256, 0, H - T)), int(np.clip(2 * vc[i] * 8 - 256, 0, W - T))) for i in mrng.choice(len(vr), 12, replace=False)]

def prep(r, c):
    x = (ortho[r:r + T, c:c + T].astype(np.float32) - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1)[None].contiguous(memory_format=torch.channels_last)

def monitor(net, it, log):
    net.eval(); snap = {}
    with torch.no_grad():
        for k, (r, c) in show.items():
            p = torch.softmax(net(prep(r, c)), 1)[0].numpy()
            snap[k] = p.astype(np.float16)
        cm = np.zeros((4, 4), np.int64)
        for r, c in mon:
            p = F.avg_pool2d(torch.softmax(net(prep(r, c)), 1), 2)[0].argmax(0).numpy()
            y = lab_va[r // 2:r // 2 + T // 2, c // 2:c // 2 + T // 2]; m = y != 255
            np.add.at(cm, (y[m], p[m]), 1)
    iou = [float(cm[i, i] / max(1, cm[i].sum() + cm[:, i].sum() - cm[i, i])) for i in range(4)]
    np.savez_compressed(OUT / f"snap_{it:04d}.npz", **snap, rc=np.array([show["train"], show["val"]]))
    log["snaps"].append({"it": it, "val_iou": iou, "val_acc": float(np.trace(cm) / cm.sum()), "pred_share": (cm.sum(0) / cm.sum()).tolist(), "t": time.time() - t0})
    print("snap", it, [round(v, 3) for v in iou], flush=True); net.train()

net = UNet().to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
ITERS, B = 2500, 8
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=ITERS, pct_start=0.1)
log = {"note": "CPU fp32 replay of train_seg.py recipe (orig: GPU bf16)", "loss": [], "lr": [], "snaps": []}
t0 = time.time()
for it in range(ITERS + 1):
    if it in SNAPS:
        monitor(net, it, log); (OUT / "log.json").write_text(json.dumps(log))
    if it == ITERS:
        break
    xs, ys = [], []
    for _ in range(B):
        r2, c2 = centers[rng.integers(len(centers))]
        r, c = int(np.clip(2 * r2 - T // 2 + rng.integers(-64, 64), 0, H - T)), int(np.clip(2 * c2 - T // 2 + rng.integers(-64, 64), 0, W - T))
        x = ortho[r:r + T, c:c + T].astype(np.float32); y = lab_tr[r // 2:r // 2 + T // 2, c // 2:c // 2 + T // 2]
        k = rng.integers(4); x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < .5: x, y = x[:, ::-1], y[:, ::-1]
        x = x * rng.uniform(.8, 1.2) + rng.uniform(-20, 20)
        xs.append((x - MEAN) / STD); ys.append(y)
    x = torch.from_numpy(np.ascontiguousarray(np.stack(xs))).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    y = torch.from_numpy(np.ascontiguousarray(np.stack(ys))).long()
    lo = F.avg_pool2d(net(x), 2); loss = F.cross_entropy(lo, y, weight=cw, ignore_index=255)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    log["loss"].append(float(loss)); log["lr"].append(sched.get_last_lr()[0])
    if it % 50 == 0:
        print(it, round(float(loss), 3), f"{time.time() - t0:.0f}s", flush=True); (OUT / "log.json").write_text(json.dumps(log))
torch.save(net.state_dict(), OUT / "replay_model.pt")
(OUT / "log.json").write_text(json.dumps(log)); print("done", time.time() - t0)
