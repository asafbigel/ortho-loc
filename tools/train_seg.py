"""Offline: learn ortho -> {ground, low, building, tall-veg} using ALS labels of the TRAIN split only.

Val cells are used only to report IoU. Test region is masked in the ortho and never in the labels.
Writes data/toronto/seg_model.pt, seg_probs_0p25.npy (4,H,W float16), seg_report.json.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

root = Path(__file__).resolve().parents[1] / "data" / "toronto"
SVC = "cot_ortho_2020_color_8cm"
dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)


class UNet(nn.Module):
    def __init__(self, nc=4):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1")
        self.l0 = nn.Sequential(r.conv1, r.bn1, r.relu)          # /2
        self.l1 = nn.Sequential(r.maxpool, r.layer1)             # /4  64
        self.l2, self.l3, self.l4 = r.layer2, r.layer3, r.layer4  # /8 128, /16 256, /32 512
        def up(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.d3, self.d2, self.d1, self.d0 = up(512 + 256, 256), up(256 + 128, 128), up(128 + 64, 64), up(64 + 64, 32)
        self.head = nn.Conv2d(32 + 3, nc, 3, padding=1)

    def forward(self, x):
        e0 = self.l0(x); e1 = self.l1(e0); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        def cat(a, b):
            return torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d = self.d3(cat(e4, e3)); d = self.d2(cat(d, e2)); d = self.d1(cat(d, e1)); d = self.d0(cat(d, e0))
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([d, x], 1))


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def main():
    o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
    ortho = cv2.resize(np.ascontiguousarray(o), (o.shape[1] // 2, o.shape[0] // 2), interpolation=cv2.INTER_AREA)
    H, W = ortho.shape[:2]  # 0.25 m
    L = np.load(root / "als_labels_0p5.npz")
    lab, split = L["labels"], L["split"]
    assert lab.shape == (H // 2, W // 2)
    lab_tr = np.where(split == 0, lab, 255).astype(np.uint8)
    lab_va = np.where(split == 1, lab, 255).astype(np.uint8)
    # class weights (inverse sqrt freq on train)
    cnt = np.array([(lab_tr == i).sum() for i in range(4)], np.float64)
    cw = torch.tensor((cnt.sum() / cnt) ** 0.5 / ((cnt.sum() / cnt) ** 0.5).mean(), dtype=torch.float32, device=dev)
    rr, cc = np.nonzero(lab_tr[::8, ::8] != 255)
    centers = np.column_stack([rr * 8, cc * 8])  # 0.5 m label coords
    T = 512  # px at 0.25 m = 128 m
    net = UNet().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    ITERS, B = int(sys.argv[1]) if len(sys.argv) > 1 else 2500, 8
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=ITERS, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    for it in range(ITERS):
        xs, ys = [], []
        for _ in range(B):
            r2, c2 = centers[rng.integers(len(centers))]
            r, c = int(np.clip(2 * r2 - T // 2 + rng.integers(-64, 64), 0, H - T)), int(np.clip(2 * c2 - T // 2 + rng.integers(-64, 64), 0, W - T))
            # The labels have half the image resolution. Start on an even
            # pixel so each pooled 2x2 logit cell matches its label exactly.
            r, c = r - r % 2, c - c % 2
            x = ortho[r:r + T, c:c + T].astype(np.float32)
            y = lab_tr[r // 2:r // 2 + T // 2, c // 2:c // 2 + T // 2]
            k = rng.integers(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < .5:
                x, y = x[:, ::-1], y[:, ::-1]
            x = x * rng.uniform(.8, 1.2) + rng.uniform(-20, 20)
            xs.append((x - MEAN) / STD); ys.append(y)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(xs))).permute(0, 3, 1, 2).to(dev).contiguous(memory_format=torch.channels_last)
        y = torch.from_numpy(np.ascontiguousarray(np.stack(ys))).long().to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = F.avg_pool2d(net(x).float(), 2)
            loss = F.cross_entropy(lo, y, weight=cw, ignore_index=255)
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step(); sched.step()
        if it % 250 == 0:
            print(it, float(loss), f"{time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), root / "seg_model.pt")
    # full inference with overlap
    net.eval()
    P = np.zeros((4, H, W), np.float32)
    Wt = np.zeros((H, W), np.float32)
    S, PAD = 1024, 128
    win = np.outer(np.hanning(S + 2)[1:-1], np.hanning(S + 2)[1:-1]).astype(np.float32) + 1e-3
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for r in list(range(0, H - S, S - 2 * PAD)) + [H - S]:
            for c in list(range(0, W - S, S - 2 * PAD)) + [W - S]:
                x = (ortho[r:r + S, c:c + S].astype(np.float32) - MEAN) / STD
                if not x.any():
                    continue
                x = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev).contiguous(memory_format=torch.channels_last)
                p = torch.softmax(net(x).float(), 1)[0].cpu().numpy()
                P[:, r:r + S, c:c + S] += p * win; Wt[r:r + S, c:c + S] += win
    P /= np.maximum(Wt, 1e-6)
    valid = ortho.max(2) > 0
    P[:, ~valid] = 0
    np.save(root / "seg_probs_0p25.npy", P.astype(np.float16))
    pred = P.reshape(4, H // 2, 2, W // 2, 2).mean((2, 4)).argmax(0)
    rep = {"iters": ITERS, "train_s": time.time() - t0}
    for nm, lb in [("train", lab_tr), ("val", lab_va)]:
        m = lb != 255
        iou = [float(((pred == i) & (lb == i) & m).sum() / max(1, (((pred == i) | (lb == i)) & m).sum())) for i in range(4)]
        rep[nm] = {"acc": float((pred[m] == lb[m]).mean()), "iou_ground_low_bld_tall": iou}
    print(rep)
    (root / "seg_report.json").write_text(json.dumps(rep, indent=1))
    pal = np.array([[90, 90, 90], [0, 200, 255], [40, 40, 220], [40, 160, 40]], np.uint8)
    vis = pal[pred]; vis[~valid[::2, ::2]] = 0
    cv2.imwrite(str(root / "preview_seg.jpg"), vis)


if __name__ == "__main__":
    main()
