"""Offline: pretrained aerial segmentation / ALS labels -> semantic matching layers (new selectable variants).

Usage: build_semantic_layers.py <area> [model] [--only v1,v2,...]
  area = toronto_full | tum, model = oem_segformer (default); --only builds just the listed variants (e.g. edge maps:
  --only oemedge,segedge,alsedge) and leaves the other layer files untouched.
Inputs (read-only): oem_probs_<model>_0p25.npy (tools/infer_aerial_pretrained.py), seg_probs_0p25.npy (existing
fine-tuned seg), als_labels_0p5.npz (tools/build_oracle_layers.py), layers_seg_*.npy (markings channel reuse).
Variants written as layers_<variant>_{0p25,0p5,1p0}.npy (+ semantic_meta.json); existing files are not modified:
  oem       legacy 3-channel format (free, high, mark) with OEM building/tree instead of the fine-tuned seg
            -> config 2 "aerial model swap only", matched with the unchanged geometric scan BEV
  oemsem3   sem3 (free, building, tree) from OEM               -> configs 4 (both sides semantic)
  oemsem5   sem5 (road, sidewalk, lowveg, building, tree) from OEM
  segsem3   sem3 from the existing fine-tuned seg (building / tall)  -> config 3 "LiDAR segmentation only"
  alssem3   sem3 from ALS labels (building / tall)                  -> config 5 oracle (map side error-free)
  oemedge / segedge / alsedge   edge2 (building_edge, tree_edge): only the outline of roofs / crowns, no free channel
OEM class mapping: building <- building; tree <- tree; road <- road; sidewalk <- developed space (paved non-road);
lowveg <- rangeland + agriculture + bareland; water unused. Invalid cells get the per-channel median (neutral).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import semantic as sem  # noqa: E402
from ortholoc.aerial_models import OEM_CLASSES  # noqa: E402

ALL = ("oem", "oemsem3", "oemsem5", "oemedge", "segsem3", "segedge", "alssem3", "alsedge")
ap = argparse.ArgumentParser()
ap.add_argument("area")
ap.add_argument("model", nargs="?", default="oem_segformer")
ap.add_argument("--only", default="", help=f"comma list of variants to build (default: all of {','.join(ALL)})")
args = ap.parse_args()
AREA, MODEL = args.area, args.model
ONLY = set(args.only.split(",")) if args.only else set(ALL)
assert ONLY <= set(ALL), f"unknown variants {ONLY - set(ALL)}; known: {ALL}"
D = ROOT / "data" / AREA
EPS = sem.EPS


def pool(a, f):
    H, W = a.shape[-2] // f * f, a.shape[-1] // f * f
    a = a[..., :H, :W]
    return a.reshape(*a.shape[:-2], H // f, f, W // f, f).mean((-3, -1))


def save(name, L, valid, meta, info):
    for res, f in [(0.25, 1), (0.5, 2), (1.0, 4)]:
        Lr = np.stack([pool(L[k], f) for k in range(len(L))]) if f > 1 else L.copy()
        v = pool(valid.astype(np.float32), f) > 0.5 if f > 1 else valid
        for k in range(len(Lr)):
            if (~v).any():
                Lr[k][~v] = np.median(Lr[k][v])
        tag = f"{name}_{str(res).replace('.', 'p')}"
        np.save(D / f"layers_{tag}.npy", Lr.astype(np.float32))
        print(tag, Lr.shape, [round(float(Lr[k].mean()), 3) for k in range(len(Lr))], flush=True)
    meta[name] = info


def main():
    meta_p = D / "semantic_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    shape = np.load(D / "layers_seg_0p25.npy", mmap_mode="r").shape[1:]
    if ONLY & {"oem", "oemsem3", "oemsem5", "oemedge"}:
        O = np.load(D / f"oem_probs_{MODEL}_0p25.npy", mmap_mode="r")
        assert O.shape[1:] == shape, (O.shape, shape)
        q = {c: O[i].astype(np.float32) / 255 for i, c in enumerate(OEM_CLASSES)}
        valid_oem = sum(q.values()) > 0.5
        rep = json.loads((D / f"oem_report_{MODEL}.json").read_text())
        src = dict(aerial_model=MODEL, aerial_report=f"oem_report_{MODEL}.json", trained_on_area=False,
                   state_unchanged=rep.get("state_unchanged"))
        pb, pt = q["building"], q["tree"]

    if "oem" in ONLY:  # config 2: legacy format, aerial model swapped (geometric scan BEV unchanged)
        from scipy import ndimage
        mark = {res: np.load(D / f"layers_seg_{str(res).replace('.', 'p')}.npy", mmap_mode="r")[2] for res in (0.25, 0.5, 1.0)}
        Lg = np.log(EPS + np.clip(1 - pb - pt, 0, 1))
        Lh = np.log(EPS + np.clip(ndimage.maximum_filter(pb, 7) + pt, 0, 1))
        for res, f in [(0.25, 1), (0.5, 2), (1.0, 4)]:
            v = pool(valid_oem.astype(np.float32), f) > 0.5 if f > 1 else valid_oem
            L = np.stack([pool(Lg, f) if f > 1 else Lg, pool(Lh, f) if f > 1 else Lh])
            for k in range(2):
                if (~v).any():
                    L[k][~v] = np.median(L[k][v])
            m = np.asarray(mark[res])
            out = np.concatenate([L, m[None, :L.shape[1], :L.shape[2]]]).astype(np.float32)
            np.save(D / f"layers_oem_{str(res).replace('.', 'p')}.npy", out)
            print("oem", res, out.shape, flush=True)
        meta["oem"] = dict(chset="legacy", scan="geometric", channels=["free", "high", "mark"], **src,
                           mapping="pb=building, pt=tree; same formulas as build_map_layers.py")
        del Lg, Lh

    if "oemsem3" in ONLY:
        save("oemsem3", sem.map_channels("sem3", pb, pt), valid_oem, meta,
             dict(chset="sem3", scan="semantic", channels=list(sem.SETS["sem3"]), **src))
    if "oemsem5" in ONLY:
        gp = dict(road=q["road"], sidewalk=q["developed"], lowveg=q["rangeland"] + q["agriculture"] + q["bareland"])
        save("oemsem5", sem.map_channels("sem5", pb, pt, gp), valid_oem, meta,
             dict(chset="sem5", scan="semantic", channels=list(sem.SETS["sem5"]), **src,
                  mapping="road<-road, sidewalk<-developed, lowveg<-rangeland+agriculture+bareland"))
        del gp
    if "oemedge" in ONLY:
        save("oemedge", sem.map_channels("edge2", pb, pt), valid_oem, meta,
             dict(chset="edge2", scan="semantic", channels=list(sem.SETS["edge2"]), **src))

    if ONLY & {"segsem3", "segedge"}:
        P = np.load(D / "seg_probs_0p25.npy", mmap_mode="r")
        pb, pt, valid = P[2].astype(np.float32), P[3].astype(np.float32), np.asarray(P).sum(0) > 0.5
        info = dict(aerial_model="existing fine-tuned UNet (seg_probs_0p25)", trained_on_area=AREA != "tum")
        for v, ch in (("segsem3", "sem3"), ("segedge", "edge2")):
            if v in ONLY:
                save(v, sem.map_channels(ch, pb, pt), valid, meta, dict(chset=ch, scan="semantic", channels=list(sem.SETS[ch]), **info))

    if ONLY & {"alssem3", "alsedge"}:
        lab = np.load(D / "als_labels_0p5.npz")["labels"]
        lab25 = np.repeat(np.repeat(lab, 2, 0), 2, 1)
        if lab25.shape != shape:
            lab25 = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        lab25 = lab25[:shape[0], :shape[1]]
        pb, pt = (lab25 == 2).astype(np.float32), (lab25 == 3).astype(np.float32)
        for v, ch in (("alssem3", "sem3"), ("alsedge", "edge2")):
            if v in ONLY:
                save(v, sem.map_channels(ch, pb, pt), lab25 != 255, meta,
                     dict(chset=ch, scan="semantic", channels=list(sem.SETS[ch]), aerial_model="ALS oracle labels", oracle=True))
    meta_p.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
