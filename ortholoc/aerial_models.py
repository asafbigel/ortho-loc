"""Pretrained OpenEarthMap aerial segmenters (no training on Toronto/Munich): loaders + tiled inference.

OEM classes (index after the background slot 0 of the odil111 checkpoints):
  1 bareland, 2 rangeland, 3 developed space, 4 road, 5 tree, 6 water, 7 agriculture, 8 building.
Probabilities are returned as (8,H,W) in OEM_CLASSES order (background slot dropped and renormalised).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PRE = Path(__file__).resolve().parents[1] / "data" / "pretrained"
OEM_CLASSES = ("bareland", "rangeland", "developed", "road", "tree", "water", "agriculture", "building")
SEGFORMER = {
    "oem_segformer": PRE / "hf/odil111__segformer-fine-tuned-on-openearthmap/segformer_sem_seg_2024-06-05--16-54-31/"
                           "segformer_sem_seg_checkpoint_epoch35.pt",
}
KAO = PRE / "hf/kaopanboonyuen__KAO-TerraMind-A-OpenEarthMap/terramind_v1_kaoA_best.pt"


def _remap_segformer(sd):
    out = {}
    for k, v in sd.items():
        k2 = k
        k2 = re.sub(r"segformer\.encoder\.patch_embeddings\.(\d)\.", r"segformer.stages.\1.patch_embeddings.", k2)
        k2 = re.sub(r"segformer\.encoder\.layer_norm\.(\d)\.", r"segformer.stages.\1.layer_norm.", k2)
        k2 = re.sub(r"segformer\.encoder\.block\.(\d)\.(\d+)\.", r"segformer.stages.\1.blocks.\2.", k2)
        for a, b in [("layer_norm_1", "layernorm_before"), ("layer_norm_2", "layernorm_after"),
                     ("attention.self.query", "attention.q_proj"), ("attention.self.key", "attention.k_proj"),
                     ("attention.self.value", "attention.v_proj"), ("attention.output.dense", "attention.o_proj"),
                     ("attention.self.sr.", "attention.sequence_reduction.sequence_reduction."),
                     ("attention.self.layer_norm", "attention.sequence_reduction.layer_norm"),
                     ("mlp.dense1", "mlp.fc1"), ("mlp.dense2", "mlp.fc2"), ("decode_head.linear_c", "decode_head.linear_projections")]:
            k2 = k2.replace(a, b)
        out[k2] = v
    return out


class SegformerOEM(torch.nn.Module):
    """odil111 SegFormer (MiT-b2, 9 logits incl. background), ImageNet normalisation."""
    tile, gsd = 1024, 0.25

    def __init__(self, ckpt):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        cfg = SegformerConfig(num_labels=9, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768)
        self.net = SegformerForSemanticSegmentation(cfg)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        miss = self.net.load_state_dict(_remap_segformer(sd), strict=True)
        assert not miss.missing_keys and not miss.unexpected_keys
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, x):  # x (B,3,h,w) uint8-scale float
        x = (x / 255 - self.mean) / self.std
        lo = self.net(pixel_values=x).logits
        return F.interpolate(lo, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 1:]


class KaoTerraMind(torch.nn.Module):
    tile, gsd = 224, 0.25

    def __init__(self, ckpt=KAO):
        super().__init__()
        import sys
        sys.path.insert(0, str(Path(ckpt).parent))
        from kao_terramind_inference import load_model
        self.net, ck = load_model(str(ckpt), "cpu")
        mean = ck.get("mean", [87.271, 80.931, 66.667])
        std = ck.get("std", [58.767, 47.663, 42.254])
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32)[:, None, None])
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32)[:, None, None])

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build(name, device="cuda"):
    if name in SEGFORMER:
        m = SegformerOEM(SEGFORMER[name])
    elif name == "oem_kao":
        m = KaoTerraMind()
    else:
        raise KeyError(name)
    return m.to(device).eval()


@torch.no_grad()
def infer_tiled(model, img, valid=None, overlap=0.25, batch=1, device="cuda", amp=True):
    """img (H,W,3) uint8 at the model GSD -> (8,H,W) float16 probabilities; Hann-window blending."""
    H, W = img.shape[:2]
    t = model.tile
    s = max(1, int(t * (1 - overlap)))
    ys = list(range(0, max(H - t, 0) + 1, s)) + ([H - t] if H > t and (H - t) % s else [])
    xs = list(range(0, max(W - t, 0) + 1, s)) + ([W - t] if W > t and (W - t) % s else [])
    win = torch.hann_window(t + 2, periodic=False, device=device)[1:-1]
    win = (win[:, None] * win[None]).clamp_min(1e-3)
    acc = torch.zeros(8, H, W, dtype=torch.float32)
    wsum = torch.zeros(H, W, dtype=torch.float32)
    jobs = [(y, x) for y in ys for x in xs if valid is None or valid[y:y + t, x:x + t].any()]
    for i in range(0, len(jobs), batch):
        jb = jobs[i:i + batch]
        tiles = []
        for y, x in jb:
            p = np.zeros((t, t, 3), np.uint8)
            c = img[y:y + t, x:x + t]
            p[:c.shape[0], :c.shape[1]] = c
            tiles.append(p)
        xb = torch.from_numpy(np.stack(tiles)).to(device).permute(0, 3, 1, 2).float()
        with torch.autocast("cuda", enabled=amp):
            pr = model(xb).float().softmax(1) * win
        pr = pr.cpu()
        for (y, x), p in zip(jb, pr):
            h, w = min(t, H - y), min(t, W - x)
            acc[:, y:y + h, x:x + w] += p[:, :h, :w]
            wsum[y:y + h, x:x + w] += win.cpu()[:h, :w]
    return (acc / wsum.clamp_min(1e-6)).to(torch.float16).numpy()
