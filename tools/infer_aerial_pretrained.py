"""Offline: pretrained OpenEarthMap segmenter on the area orthophoto -> data/<area>/oem_probs_<model>_0p25.npy.

Usage: infer_aerial_pretrained.py <area> [model=oem_segformer]   (area = toronto_full | tum)
No training or fine-tuning: weights are used as downloaded (state hash recorded before/after).
Output (8,H,W) uint8 = round(255 * p) on the 0.25 m layer grid (same as layers_*_0p25), OEM class order
(bareland, rangeland, developed, road, tree, water, agriculture, building); report -> oem_report_<model>.json.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import aerial_models as am  # noqa: E402

AREA = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "oem_segformer"
D = ROOT / "data" / AREA
SVC = {"toronto_full": "cot_ortho_2020_color_8cm", "toronto": "cot_ortho_2020_color_8cm", "tum": "by_dop20c"}[AREA]
STRIP = 4096


def state_hash(m):
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def main():
    meta = json.loads((D / f"ortho_{SVC}.json").read_text())
    H, W = json.loads((D / "layers_meta.json").read_text())["seg_0p25"]["shape"][1:]
    o = np.load(D / f"ortho_{SVC}.npy", mmap_mode="r")
    f = meta["res"] / 0.25
    t0 = time.perf_counter()
    img = cv2.resize(np.asarray(o), (W, H), interpolation=cv2.INTER_AREA) if f != 1 else np.asarray(o)
    t_resize = time.perf_counter() - t0
    valid = img.max(2) > 0
    m = am.build(MODEL)
    h0 = state_hash(m)
    torch.cuda.reset_peak_memory_stats()
    out = np.lib.format.open_memmap(D / f"oem_probs_{MODEL}_0p25.npy", "w+", np.uint8, (8, H, W))
    pad = m.tile // 2
    t0 = time.perf_counter()
    for y0 in range(0, H, STRIP):
        a, b = max(0, y0 - pad), min(H, y0 + STRIP + pad)
        P = am.infer_tiled(m, img[a:b], valid[a:b])
        out[:, y0:min(H, y0 + STRIP)] = np.round(P[:, y0 - a:y0 - a + min(STRIP, H - y0)].astype(np.float32) * 255)
        print(AREA, MODEL, y0, H, f"{time.perf_counter() - t0:.0f}s", flush=True)
    out[:, ~valid] = 0
    out.flush()
    t_inf = time.perf_counter() - t0
    rep = dict(model=MODEL, area=AREA, grid=[H, W], gsd_m=0.25, t_resize_s=t_resize, t_infer_s=t_inf,
               km2=float(valid.sum() * 0.0625 / 1e6), s_per_km2=t_inf / max(valid.sum() * 0.0625 / 1e6, 1e-9),
               gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20, gpu=torch.cuda.get_device_name(),
               state_hash_before=h0, state_hash_after=state_hash(m), classes=am.OEM_CLASSES,
               class_frac={c: float((np.asarray(out[k][::4, ::4]) > 127).mean()) for k, c in enumerate(am.OEM_CLASSES)})
    rep["state_unchanged"] = rep["state_hash_before"] == rep["state_hash_after"]
    (D / f"oem_report_{MODEL}.json").write_text(json.dumps(rep, indent=1))
    pal = np.array([[128, 0, 0], [0, 255, 36], [148, 148, 148], [255, 255, 255], [34, 97, 38], [0, 69, 255], [75, 181, 73], [222, 31, 7]], np.uint8)
    lab = np.asarray(out[:, ::4, ::4]).argmax(0)
    cv2.imwrite(str(D / f"preview_{MODEL}.jpg"), pal[lab][:, :, ::-1])
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
