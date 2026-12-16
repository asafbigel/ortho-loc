"""Verify model provenance: the original ImageNet ResNet34 is untouched; seg_model.pt is the fine-tuned copy.

Checks
  1. sha256 of the cached torchvision file == the hash prefix torchvision embeds in its official file name
     (the same check torch.hub does with check_hash=True), and the file predates the fine-tuning run.
  2. Encoder of seg_model.pt vs the original, block by block (relative L2 change) -> shows what fine-tuning changed.
  3. A forward pass of the original encoder in eval()/no_grad on ortho crops leaves its state_dict bit-identical
     (no BN running-stat update, no gradient step) -> "exposure to data" does not modify it.
Writes results/model_provenance.json (read by the UI).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E / "tools"))
from train_seg import MEAN, STD, SVC  # noqa: E402

W = torchvision.models.ResNet34_Weights.IMAGENET1K_V1
fname = Path(W.url).name  # resnet34-b627a593.pth
orig = Path(torch.hub.get_dir()) / "checkpoints" / fname
ft = E / "data" / "toronto" / "seg_model.pt"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sd_hash(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t))


def main():
    out = {"generated": iso(time.time())}
    h = sha256(orig)
    prefix = fname.split("-")[1].split(".")[0]
    out["original"] = dict(path=str(orig), url=W.url, torchvision=torchvision.__version__, size=orig.stat().st_size, sha256=h,
                           expected_prefix=prefix, hash_ok=h.startswith(prefix), mtime=iso(orig.stat().st_mtime))
    out["finetuned"] = dict(path=str(ft), size=ft.stat().st_size, sha256=sha256(ft), mtime=iso(ft.stat().st_mtime),
                            report=json.loads((ft.parent / "seg_report.json").read_text()))
    out["original"]["older_than_finetune"] = orig.stat().st_mtime < ft.stat().st_mtime

    so = torch.load(orig, map_location="cpu")
    sf = torch.load(ft, map_location="cpu")
    # UNet encoder names -> torchvision names
    ren = {"l0.0.": "conv1.", "l0.1.": "bn1.", "l1.1.": "layer1.", "l2.": "layer2.", "l3.": "layer3.", "l4.": "layer4."}
    blocks = {}
    n_same = n_tot = 0
    for k, v in sf.items():
        for a, b in ren.items():
            if k.startswith(a):
                ko = b + k[len(a):]
                if ko not in so or not v.is_floating_point():
                    continue
                o = so[ko].float()
                d = float((v.float() - o).norm() / (o.norm() + 1e-12))
                blk = b.rstrip(".")
                blocks.setdefault(blk, []).append(d)
                n_tot += 1
                n_same += bool(torch.equal(v.float(), o))
    out["encoder_change"] = {b: dict(n_tensors=len(d), mean_rel_l2=float(np.mean(d)), max_rel_l2=float(np.max(d))) for b, d in blocks.items()}
    out["encoder_identical_tensors"] = f"{n_same}/{n_tot}"
    out["decoder_head_only_in_finetuned"] = sorted({k.split(".")[0] for k in sf if not k.startswith(("l0.", "l1.", "l2.", "l3.", "l4."))})

    # 3. exposure test: run the original network on real ortho crops (eval + no_grad, as in build_imagenet_layers.py)
    net = torchvision.models.resnet34()
    net.load_state_dict(so)
    net.eval()
    h0 = sd_hash(net.state_dict())
    o = np.load(E / "data" / "toronto_full" / f"ortho_{SVC}.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for _ in range(8):
            r, c = rng.integers(0, o.shape[0] - 512), rng.integers(0, o.shape[1] - 512)
            x = (np.asarray(o[r:r + 512, c:c + 512], np.float32) - MEAN) / STD
            net(torch.from_numpy(x).permute(2, 0, 1)[None])
    h1 = sd_hash(net.state_dict())
    out["exposure_test"] = dict(crops=8, mode="eval+no_grad", state_hash_before=h0, state_hash_after=h1, unchanged=h0 == h1,
                                file_sha256_after=sha256(orig), file_unchanged=sha256(orig) == h)
    out["ok"] = bool(out["original"]["hash_ok"] and out["exposure_test"]["unchanged"] and out["exposure_test"]["file_unchanged"])
    p = E / "results" / "model_provenance.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("ok", "encoder_identical_tensors", "encoder_change")}, indent=1))
    print("original", out["original"]["hash_ok"], out["original"]["older_than_finetune"], "exposure", out["exposure_test"]["unchanged"])
    print("->", p)


if __name__ == "__main__":
    main()
