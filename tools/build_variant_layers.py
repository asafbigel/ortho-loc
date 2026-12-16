"""Offline: extra map-layer variants for comparing the fine-tuned segmentation with untrained baselines.

  vec      buildings = City of Toronto outlines, trees = fine-tuned UNet (P_tall) outside buildings  [partly learned]
  noml     no learning at all: buildings = city outlines, no trees (the 2020 ortho is leaf-off; colour/texture rules
           mark shadows and roof edges rather than trees, so no tree term is used)
  imagenet original ImageNet ResNet34 (torchvision file, sha256-checked, eval/no_grad, never trained here):
           frozen layer1+layer2 features -> k-means (unsupervised) -> each cluster gets the mean building fraction
           of the city outlines (no ALS labels, no gradient step); k-means is fitted on TRAIN cells only; no tree term
Note: the city outline file has only ~690 buildings inside this map area, all at local y < 855 m, so the val
corridor (y 807-1142) has ~0% outline coverage -> noml is undefined there and imagenet labels come from train only.
  (seg     the fine-tuned UNet, built by build_map_layers.py; not touched here)

Only writes NEW files: data/<area>/vector_layers_0p25.npz, layers_{vec,noml,imagenet}_{0p25,0p5,1p0}.npy,
variants_meta.json and preview_<variant>.jpg. Existing layers_seg_* / layers_meta.json are left unchanged.
Fixed constants (no tuning on val/test). The test partition of the vector layers is zeroed as in build_vector_layers.py.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from scipy import ndimage

E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E))
sys.path.insert(0, str(E / "tools"))
from build_map_layers import EPS, SVC, pool  # noqa: E402
from train_seg import MEAN, STD  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--area", default="toronto_full")
ap.add_argument("--variants", default="vec,noml,imagenet")
ap.add_argument("--k", type=int, default=16, help="k-means clusters for the imagenet variant")
a = ap.parse_args()
root = E / "data" / a.area
RES = 0.25


def vector_buildings(H, W):
    p = root / "vector_layers_0p25.npz"
    if p.exists():
        return np.load(p)["building"][:H, :W].astype(np.float32)
    import pyogrio
    import shapely
    from pyproj import Transformer
    from ortholoc.frames import TorontoFrame
    fr = TorontoFrame()
    x0, y0, x1, y1 = json.loads((root / f"ortho_{SVC}.json").read_text())["bbox_local"]
    t_fwd = Transformer.from_crs(2952, 2958, always_xy=True)
    t_inv = Transformer.from_crs(2958, 2952, always_xy=True)
    cn = fr.local_to_utm(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    bx, by = t_inv.transform(cn[:, 0], cn[:, 1])
    meta, _, geom, _ = pyogrio.raw.read(E / "data" / "toronto" / "vector" / "topographic-mapping-building-outlines.gpkg",
                                        bbox=(bx.min() - 50, by.min() - 50, bx.max() + 50, by.max() + 50))
    SH = 4
    fill = np.zeros((H, W), np.uint8)
    for g in shapely.from_wkb(geom):
        if g is None:
            continue
        ext, holes = [], []
        for poly in shapely.get_parts(g):
            for xy, outer in [(shapely.get_coordinates(poly.exterior), True)] + [(shapely.get_coordinates(i), False) for i in poly.interiors]:
                ux, uy = t_fwd.transform(xy[:, 0], xy[:, 1])
                loc = fr.utm_to_local(np.column_stack([ux, uy]))
                px = np.column_stack([(loc[:, 0] - x0) / RES - 0.5, (y1 - loc[:, 1]) / RES - 0.5])
                (ext if outer else holes).append(np.round(px * (1 << SH)).astype(np.int32))
        cv2.fillPoly(fill, ext, 1, shift=SH)
        if holes:
            cv2.fillPoly(fill, holes, 0, shift=SH)
    rr = (y1 - (np.arange(H) + .5) * RES)[:, None]
    cc = (x0 + (np.arange(W) + .5) * RES)[None, :]
    test = cc * fr.axis[0] + rr * fr.axis[1] > fr.cuts[1] - fr.guard
    fill[test] = 0
    np.savez_compressed(p, res=RES, bbox=np.array([x0, y0, x1, y1]), building=fill, source="topographic-mapping-building-outlines")
    print("vector buildings", int(fill.sum()), "cells; test zeroed", int(test.sum()))
    return fill.astype(np.float32)


def sd_hash(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def imagenet_probs(ortho, valid, pb_rule, pt_rule, train):
    """Frozen ImageNet ResNet34 features + k-means; cluster -> mean rule fractions. Returns pb, pt at 0.25 m and info."""
    from sklearn.cluster import MiniBatchKMeans
    Wt = torchvision.models.ResNet34_Weights.IMAGENET1K_V1
    fpath = Path(torch.hub.get_dir()) / "checkpoints" / Path(Wt.url).name
    sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
    assert sha.startswith(fpath.stem.split("-")[1]), "ImageNet file hash mismatch"
    net = torchvision.models.resnet34()
    net.load_state_dict(torch.load(fpath, map_location="cpu"))
    net = net.to("cuda").eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    h0 = sd_hash(net.state_dict())
    H, W = ortho.shape[:2]
    F4 = np.zeros((H // 4, W // 4, 192), np.float16)  # 1 m feature map
    S, PAD = 1024, 64
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for r in list(range(0, H - S, S - 2 * PAD)) + [H - S]:
            for c in list(range(0, W - S, S - 2 * PAD)) + [W - S]:
                x = ortho[r:r + S, c:c + S]
                if not x.any():
                    continue
                x = torch.from_numpy((x.astype(np.float32) - MEAN) / STD).permute(2, 0, 1)[None].cuda()
                e1 = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
                e2 = net.layer2(e1)
                f = torch.cat([e1, torch.nn.functional.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)], 1)
                f = torch.nn.functional.normalize(f.float(), dim=1)[0].permute(1, 2, 0).cpu().numpy()
                q = PAD // 4
                r4, c4 = r // 4, c // 4
                rs = 0 if r == 0 else q
                cs = 0 if c == 0 else q
                F4[r4 + rs:r4 + S // 4, c4 + cs:c4 + S // 4] = f[rs:, cs:]
    h1 = sd_hash(net.state_dict())
    assert h0 == h1, "network state changed"
    v4 = pool(valid.astype(np.float32), 4) > 0.5
    t4 = pool(train.astype(np.float32), 4) > 0.5
    fit = v4 & t4  # k-means and cluster labels use TRAIN cells only (no val/test pixels)
    idx = np.flatnonzero(fit)
    rng = np.random.default_rng(0)
    smp = rng.choice(idx, size=min(300_000, idx.size), replace=False)
    Ff = F4.reshape(-1, 192)
    km = MiniBatchKMeans(a.k, random_state=0, batch_size=8192, n_init=3).fit(Ff[smp].astype(np.float32))
    lab = np.zeros(Ff.shape[0], np.int16)
    for i in range(0, Ff.shape[0], 2_000_000):
        lab[i:i + 2_000_000] = km.predict(Ff[i:i + 2_000_000].astype(np.float32))
    lab = lab.reshape(F4.shape[:2])
    pb4, pt4 = pool(pb_rule, 4), pool(pt_rule, 4)
    cb = np.array([pb4[fit & (lab == j)].mean() if (fit & (lab == j)).any() else 0 for j in range(a.k)], np.float32)
    ct = np.array([pt4[fit & (lab == j)].mean() if (fit & (lab == j)).any() else 0 for j in range(a.k)], np.float32)
    up = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)  # noqa: E731
    info = dict(weights=str(fpath), sha256=sha, state_hash_before=h0, state_hash_after=h1, state_unchanged=h0 == h1,
                features="layer1+layer2 (192-d, L2-normalised, 1 m)", k=a.k, fit_cells=int(fit.sum()),
                cluster_building=cb.round(3).tolist(), cluster_tree=ct.round(3).tolist())
    return np.clip(up(cb[lab]), 0, 1), np.clip(up(ct[lab]), 0, 1), info


def write(name, pb, pt, valid, ortho_gray, meta):
    Lg = np.log(EPS + np.clip(1 - pb - pt, 0, 1))
    Lh = np.log(EPS + np.clip(ndimage.maximum_filter(pb, 7) + pt, 0, 1))
    th = cv2.morphologyEx(ortho_gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mark = pool(np.clip((th.astype(np.float32) - 20) / 40, 0, 1), 2)[:pb.shape[0], :pb.shape[1]]
    mark = mark * (ndimage.uniform_filter(np.clip(1 - pb - pt, 0, 1), 5) > 0.6)
    for res, f in [(0.25, 1), (0.5, 2), (1.0, 4)]:
        L = np.stack([pool(Lg, f), pool(Lh, f), pool(mark, f) if f == 1 else pool(mark, f) * f ** 0.5])
        v = pool(valid.astype(np.float32), f) > 0.5
        for k in range(3):
            L[k][~v] = np.median(L[k][v])
        np.save(root / f"layers_{name}_{str(res).replace('.', 'p')}.npy", L.astype(np.float32))
    vis = (np.clip(np.stack([mark, np.clip(pt, 0, 1), np.clip(pb, 0, 1)], -1), 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(root / f"preview_{name}.jpg"), vis[::4, ::4])
    print(name, "written", {k: float(x.mean()) for k, x in (("pb", pb), ("pt", pt))})


def main():
    t0 = time.time()
    o = np.load(root / f"ortho_{SVC}.npy", mmap_mode="r")
    ortho = cv2.resize(np.ascontiguousarray(o), (o.shape[1] // 2, o.shape[0] // 2), interpolation=cv2.INTER_AREA)
    P = np.load(root / "seg_probs_0p25.npy", mmap_mode="r")
    H, W = P.shape[1:]
    ortho = ortho[:H, :W]
    valid = np.asarray(P.sum(0, dtype=np.float32)) > 0.5
    gray = cv2.cvtColor(np.ascontiguousarray(o), cv2.COLOR_RGB2GRAY)
    del o
    x0, y0, x1, y1 = json.loads((root / f"ortho_{SVC}.json").read_text())["bbox_local"]
    from ortholoc.frames import TorontoFrame
    fr = TorontoFrame()
    rr = (y1 - (np.arange(H) + .5) * RES)[:, None]
    cc = (x0 + (np.arange(W) + .5) * RES)[None, :]
    test = cc * fr.axis[0] + rr * fr.axis[1] > fr.cuts[1] - fr.guard
    want = a.variants.split(",")
    bv = vector_buildings(H, W)
    mp = root / "variants_meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    if "vec" in want:
        pt = P[3].astype(np.float32) * (1 - bv)
        write("vec", bv, pt, valid, gray, meta)
        meta["vec"] = dict(learned="partial", buildings="City of Toronto outlines", trees="fine-tuned UNet P_tall")
        del pt
    tr = np.zeros_like(bv)
    if "noml" in want:
        write("noml", bv, tr, valid, gray, meta)
        meta["noml"] = dict(learned=False, buildings="City of Toronto outlines", trees="none (leaf-off ortho)")
    if "imagenet" in want:
        train = cc * fr.axis[0] + rr * fr.axis[1] < fr.cuts[0] - fr.guard
        pb, pt, info = imagenet_probs(ortho, valid, bv, tr, train)
        info["fit_region"] = "train partition only"
        write("imagenet", pb, pt, valid, gray, meta)
        meta["imagenet"] = dict(learned="pretrained only (ImageNet), no training on this data", **info)
    meta["_built"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    mp.write_text(json.dumps(meta, indent=1))
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
