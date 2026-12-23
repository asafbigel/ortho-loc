"""Semantic multi-channel BEV for Ortho-Loc (pretrained segmenters on both sides, no training on Toronto/Munich).

Channel sets (shared classes that both an aerial segmenter and a LiDAR segmenter can recognise):
  sem3 = free | building | tree
  sem5 = road | sidewalk | lowveg | building | tree      (needs an aerial model with road/paved classes, e.g. OEM)
Map side (offline, from per-class probability maps at 0.25 m): L_c = log(eps + q_c), with
  building: max-filter 1.75 m (ortho shows roofs incl. relief lean; LiDAR sees walls at the footprint edge),
  tree: max-filter 0.75 m (ortho shows crowns; LiDAR sees crown points from below + trunks inside the crown).
Scan side (online, from per-point group probabilities, ortholoc.lidar_models.GROUPS):
  per-point confidence w = 1 - H(p)/log(G) (classification uncertainty);
  cell value = max over points of w * p(channel-groups) within the channel's height band;
  points with p(dynamic) >= 0.5 are dropped (vehicles, people); poles/signs are not used;
  ground channels are cleared under building/tree cells (only open-sky ground is visible from the air);
  building = building-group points 0.5..25 m above ground (walls, facades, roofs);
  tree = vegetation points 2..25 m (crowns) + trunk points > 0.25 m.
Edge-only maps (edge2 = building_edge | tree_edge): instead of the filled roof / crown area, only its outline is
recorded, as a band = max-filter - min-filter of the class probability (building 1.75 m, tree 1.25 m wide at 0.25 m).
The scan BEV gets the same operator (3x3 cells), so a filled scan region becomes its outline while a facade line
(walls at the footprint edge) stays a line; no free/ground channel.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import bev as bevmod
from .lidar_models import GROUPS

EPS = 0.05
SETS = {"sem3": ("free", "building", "tree"), "sem5": ("road", "sidewalk", "lowveg", "building", "tree"),
        "edge2": ("building_edge", "tree_edge")}
# default weights (not tuned): ground-type channels together carry the weight of the legacy "free" channel (3)
COARSE_W = {"sem3": (3.0, 1.0, 1.0), "sem5": (1.0, 1.0, 1.0, 1.0, 1.0), "edge2": (1.0, 1.0)}
FINE_W = {"sem3": (1.0, 1.0, 1.0), "sem5": (1.0, 1.0, 1.0, 1.0, 1.0), "edge2": (1.0, 1.0)}
_gi = {g: i for i, g in enumerate(GROUPS)}
GEO_W = ((3.0, 1.0, 0.0), (1.0, 1.0, 0.0))  # legacy free|high|mark (bev.scan_bev), mark off

# Selectable map variants added by this module (layers_<name>_<res>.npy, tools/build_semantic_layers.py).
# scan = "geo" (legacy geometric scan BEV) or a channel set (semantic scan BEV from a LiDAR segmenter).
VARIANTS = {
    "oem": dict(scan="geo", learning="pretrained (OEM)", label="OEM SegFormer מאומן מראש (בלי אימון מקומי), שכבות גאומטריות"),
    "oemsem3": dict(scan="sem3", learning="pretrained (OEM + LiDAR)", label="סמנטי בשני הצדדים: OEM + LiDAR seg (פנוי|מבנה|עץ)"),
    "oemsem5": dict(scan="sem5", learning="pretrained (OEM + LiDAR)",
                    label="סמנטי בשני הצדדים: OEM + LiDAR seg (כביש|מדרכה|צמחייה נמוכה|מבנה|עץ)"),
    "segsem3": dict(scan="sem3", learning="fine-tuned map + pretrained LiDAR", label="UNet קיים + LiDAR seg (פנוי|מבנה|עץ)"),
    "oemsem53": dict(scan="sem5", parts=("oemsem5", "oemsem3"), learning="pretrained (OEM + LiDAR)",
                     label="היברידי: coarse סמנטי 5 ערוצים, fine סמנטי 3 ערוצים (OEM + LiDAR seg)"),
    "oemedge": dict(scan="edge2", learning="pretrained (OEM + LiDAR)",
                    label="מפת קצוות בלבד: קווי מתאר של גגות ועצים (OEM + LiDAR seg)"),
    "segedge": dict(scan="edge2", learning="fine-tuned map + pretrained LiDAR",
                    label="מפת קצוות בלבד: קווי מתאר של גגות ועצים (UNet קיים + LiDAR seg)"),
    "als": dict(scan="geo", learning="oracle", label="Oracle: שכבות ALS, סריקה גאומטרית"),
    "alssem3": dict(scan="sem3", learning="oracle + pretrained LiDAR", label="Oracle: שכבות ALS + LiDAR seg (פנוי|מבנה|עץ)"),
    "alsedge": dict(scan="edge2", learning="oracle + pretrained LiDAR", label="Oracle: קווי מתאר מ-ALS + LiDAR seg (קצוות בלבד)"),
}


def parts(variant):
    """(coarse, fine) map variants; a composite variant uses different layers/channels per stage."""
    return VARIANTS.get(variant, {}).get("parts", (variant, variant))


def resolve(variant, res):
    """Map variant used at resolution res (coarse stage >= 0.5 m, fine stage 0.25 m)."""
    c, f = parts(variant)
    return c if res >= 0.5 else f


def scan_kind(variant):
    return VARIANTS.get(variant, {}).get("scan", "geo")


def weights(variant):
    """(coarse, fine) channel weights for a map variant."""
    c, f = parts(variant)
    if c != variant or f != variant:
        return weights(c)[0], weights(f)[1]
    k = scan_kind(variant)
    return GEO_W if k == "geo" else (COARSE_W[k], FINE_W[k])


def edge_band(a, k):
    """Outline band of a (soft) class map: max-filter - min-filter over k x k cells (0 inside and outside the object)."""
    return np.clip(ndimage.maximum_filter(a, k) - ndimage.minimum_filter(a, k), 0, 1)


def map_channels(chset, pb, pt, ground_parts=None):
    """pb, pt: building / tree probability (H,W) float32 at 0.25 m; ground_parts: dict road/sidewalk/lowveg -> prob
    (sem5 only). Returns (C,H,W) float32 log-likelihood layers."""
    if chset == "edge2":
        return np.stack([np.log(EPS + edge_band(pb, 7)), np.log(EPS + edge_band(pt, 5))]).astype(np.float32)
    Lb = np.log(EPS + np.clip(ndimage.maximum_filter(pb, 7), 0, 1))
    Lt = np.log(EPS + np.clip(ndimage.maximum_filter(pt, 3), 0, 1))
    if chset == "sem3":
        return np.stack([np.log(EPS + np.clip(1 - pb - pt, 0, 1)), Lb, Lt]).astype(np.float32)
    g = ground_parts
    return np.stack([np.log(EPS + np.clip(g[k], 0, 1)) for k in ("road", "sidewalk", "lowveg")] + [Lb, Lt]).astype(np.float32)


def scan_bev_sem(points, probs, chset="sem3", res=0.5, r=bevmod.R_MAX, ground=None, use_conf=True):
    """points (N,4) levelled sensor frame; probs (N,G) group probabilities (float or uint8 0..255) for the same points.
    Returns (C,n,n) float32, row0 = +y (same geometry as bev.scan_bev)."""
    P = probs.astype(np.float32)
    if probs.dtype == np.uint8:
        P /= 255.0
    P /= np.maximum(P.sum(1, keepdims=True), 1e-6)
    xyz = points[:, :3]
    h = xyz[:, 2] - (bevmod.ground_height(xyz, r=r) if ground is None else ground)
    n = int(round(2 * r / res))
    c = ((xyz[:, 0] + r) / res).astype(int)
    rr = ((r - xyz[:, 1]) / res).astype(int)
    ok = (c >= 0) & (c < n) & (rr >= 0) & (rr < n) & (P[:, _gi["dynamic"]] < 0.5) & (h < 25)
    if use_conf:
        w = 1 - (-(P * np.log(np.maximum(P, 1e-6))).sum(1)) / np.log(P.shape[1])
    else:
        w = np.ones(len(P), np.float32)
    idx = rr * n + c

    def splat(mask, val):
        out = np.zeros(n * n, np.float32)
        m = ok & mask
        np.maximum.at(out, idx[m], (w[m] * val[m]).astype(np.float32))
        return out.reshape(n, n)

    G = lambda *names: P[:, [_gi[k] for k in names]].sum(1)
    gnd = h < 0.25
    bld = splat((h > 0.5), G("building"))
    tree = np.maximum(splat((h > 2.0), G("vegetation")), splat((h > 0.25), G("trunk")))
    if chset == "edge2":
        return np.stack([edge_band(bld, 3), edge_band(tree, 3)]).astype(np.float32)
    cover = np.maximum(bld, tree)
    if chset == "sem3":
        chans = [splat(gnd, G("road", "sidewalk", "terrain")) * (1 - cover), bld, tree]
    else:
        low = np.maximum(splat(gnd, G("terrain", "vegetation")), splat((h >= 0.25) & (h < 2.0), G("vegetation")))
        chans = [splat(gnd, G("road")) * (1 - cover), splat(gnd, G("sidewalk")) * (1 - cover), low * (1 - cover), bld, tree]
    return np.stack(chans).astype(np.float32)
