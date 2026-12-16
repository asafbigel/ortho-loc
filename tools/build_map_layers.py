"""Offline: ortho + segmentation probabilities -> matching layers at 0.25 / 0.5 / 1.0 m.

Layers (log-likelihood style, float32):
  L_free   = log(eps + p_ground + p_low)                     scored by scan ground returns with nothing above
  L_high   = log(eps + maxfilt(p_building, 1.5 m) + p_tall)  scored by scan returns > 2 m (walls, trees, poles)
  L_mark   = ortho white-top-hat markings on ground (0..1)   scored by high-intensity ground returns
Invalid (no ortho / test region) cells get the per-layer median (neutral).
Variant "vec": L_ground/L_high from City of Toronto building outlines instead of the learned segmentation.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

root = Path(__file__).resolve().parents[1] / "data" / (sys.argv[1] if len(sys.argv) > 1 else "toronto")
SVC = __import__("os").environ.get("ORTHO_SVC", "cot_ortho_2020_color_8cm")
EPS = 0.05


def pool(a, f):
    H, W = a.shape[-2] // f * f, a.shape[-1] // f * f
    a = a[..., :H, :W]
    return a.reshape(*a.shape[:-2], H // f, f, W // f, f).mean((-3, -1))


def main():
    P = np.load(root / "seg_probs_0p25.npy").astype(np.float32)  # (4,H,W) ground, low, bld, tall
    H, W = P.shape[1:]
    valid = P.sum(0) > 0.5
    o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
    gray = cv2.cvtColor(np.ascontiguousarray(o), cv2.COLOR_RGB2GRAY)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mark8 = np.clip((th.astype(np.float32) - 20) / 40, 0, 1)
    mark = pool(mark8, 2)  # 0.25 m
    groundish = ndimage.uniform_filter(P[0] + P[1], 5) > 0.6
    mark = mark * groundish
    variants = {"seg": (P[2], P[3])}
    if (root / "vector_layers_0p25.npz").exists():
        bv = np.load(root / "vector_layers_0p25.npz")["building"].astype(np.float32)[:H, :W]
        variants["vec"] = (bv, P[3] * (1 - bv))  # vector buildings + learned trees
    meta = {}
    for name, (pb, pt) in variants.items():
        Lg = np.log(EPS + np.clip(1 - pb - pt, 0, 1))
        Lh = np.log(EPS + np.clip(ndimage.maximum_filter(pb, 7) + pt, 0, 1))
        for res, f in [(0.25, 1), (0.5, 2), (1.0, 4)]:
            L = np.stack([pool(Lg, f), pool(Lh, f), pool(mark, f) if f == 1 else pool(mark, f) * f ** 0.5])
            v = pool(valid.astype(np.float32), f) > 0.5
            for k in range(3):
                L[k][~v] = np.median(L[k][v])
            tag = f"{name}_{str(res).replace('.', 'p')}"
            np.save(root / f"layers_{tag}.npy", L.astype(np.float32))
            np.save(root / f"layers_valid_{str(res).replace('.', 'p')}.npy", v)
            meta[tag] = dict(shape=list(L.shape), res=res)
            print(tag, L.shape, [float(L[k].mean()) for k in range(3)])
    meta["bbox_local"] = json.loads((root / f"ortho_{SVC}.json").read_text())["bbox_local"]
    (root / "layers_meta.json").write_text(json.dumps(meta, indent=1))
    vis = (np.clip(np.stack([mark, np.exp(np.load(root / "layers_seg_0p25.npy")[1]), 1 - P[2]], -1), 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(root / "preview_layers.jpg"), vis[::2, ::2])


if __name__ == "__main__":
    main()
