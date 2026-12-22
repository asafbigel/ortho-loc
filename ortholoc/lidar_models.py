"""Pretrained LiDAR semantic segmenters (no training on Toronto/Munich) -> per-point probabilities over shared groups.

Models (weights in data/pretrained, used as downloaded):
  wi_kitti   WaffleIron-48-256, SemanticKITTI (valeoai/WaffleIron)       input: intensity(0..1), xyz, radius
  wi_nusc    WaffleIron-48-384, nuScenes lidarseg                         input: intensity(0..255), xyz, radius
  losc_kitti LOSC (WaffleIron-768 from ScaLR, label-free open-vocabulary pseudo-labels), SemanticKITTI classes
Intensity modes: "native" (scan intensity rescaled to the model's training range) or "zero" (XYZ-only input: the
intensity channel is set to the constant training mean read from the model's input BatchNorm, i.e. no intensity
information -> the Munich condition; on Toronto it is an ablation).
Scans are levelled; z is shifted so the local ground sits at the training sensor height.
"""
from __future__ import annotations

import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

PRE = Path(__file__).resolve().parents[1] / "data" / "pretrained"
GROUPS = ("road", "sidewalk", "terrain", "building", "fence", "vegetation", "trunk", "pole", "dynamic")
KITTI = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist", "motorcyclist", "road", "parking",
         "sidewalk", "other-ground", "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic-sign")
NUSC = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle", "pedestrian", "traffic_cone", "trailer",
        "truck", "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
_K2G = {"road": "road", "parking": "road", "sidewalk": "sidewalk", "other-ground": "sidewalk", "building": "building",
        "fence": "fence", "vegetation": "vegetation", "trunk": "trunk", "terrain": "terrain", "pole": "pole", "traffic-sign": "pole"}
_N2G = {"barrier": "fence", "driveable_surface": "road", "other_flat": "sidewalk", "sidewalk": "sidewalk", "terrain": "terrain",
        "manmade": "building", "vegetation": "vegetation"}


def _gmap(classes, m):
    M = np.zeros((len(classes), len(GROUPS)), np.float32)
    for i, c in enumerate(classes):
        M[i, GROUPS.index(m.get(c, "dynamic"))] = 1
    return torch.from_numpy(M)


@dataclass
class Spec:
    src: str
    ckpt: str
    feat: int
    depth: int
    grids: list
    fov: tuple
    classes: tuple
    gmap: dict
    sensor_h: float
    i_scale: float  # model intensity = scan intensity (0..255) * i_scale
    layer_norm: bool = False
    i_norm: tuple | None = None  # (mean, std) applied by the dataset loader (ScaLR/LOSC)


SPECS = {
    "wi_kitti": Spec("src/WaffleIron", "waffleiron/pretrained_models/WaffleIron-48-256__kitti/ckpt_last.pth", 256, 48,
                     [[250, 250], [250, 12], [250, 12]], ((-50, -50, -3), (50, 50, 2)), KITTI, _K2G, 1.73, 1 / 255),
    "wi_nusc": Spec("src/WaffleIron", "waffleiron/pretrained_models/WaffleIron-48-384__nuscenes/ckpt_last.pth", 384, 48,
                    [[166, 166], [166, 16], [166, 16]], ((-50, -50, -5), (50, 50, 5)), NUSC, _N2G, 1.84, 1.0),
    "losc_kitti": Spec("src/LOSC/ScaLR", "losc/semantic_kitti/ckpt_last.pth", 768, 48,
                       [[256, 256], [256, 32], [256, 32]], ((-64, -64, -8), (64, 64, 8)), KITTI, _K2G, 1.73, 1 / 255, True,
                       (0.28613698, 0.14090556)),
}


def _chunked_embed_forward(self, x, neighbors, chunk=16384):
    """Same maths as waffleiron.embedding.Embedding.forward, neighbourhood branch evaluated in point chunks
    (the (C_out x N x K) tensor does not fit the shared 8 GB GPU for wide models)."""
    x = self.norm(x)
    point_emb = self.conv1(x)
    outs = []
    N = x.shape[2]
    for a in range(0, N, chunk):
        nb = neighbors[:, 1:, a:a + chunk]
        g = torch.gather(x.unsqueeze(-1).expand(-1, -1, -1, 1), 2, nb.transpose(1, 2).reshape(x.shape[0], 1, -1, 1)
                         .expand(-1, x.shape[1], -1, -1)).reshape(x.shape[0], x.shape[1], -1, nb.shape[1])
        outs.append(self.conv2(g - x[:, :, a:a + chunk].unsqueeze(-1)).max(-1)[0])
    return self.final(torch.cat((point_emb, torch.cat(outs, 2)), dim=1))


def _import_segmenter(src):
    p = str(PRE / src)
    for k in [k for k in sys.modules if k == "waffleiron" or k.startswith("waffleiron.")]:
        del sys.modules[k]
    sys.path.insert(0, p)
    try:
        mod = importlib.import_module("waffleiron")
    finally:
        sys.path.remove(p)
    return mod.Segmenter


class LidarSeg:
    def __init__(self, name, device="cuda"):
        s = self.spec = SPECS[name]
        self.name, self.dev = name, device
        Seg = _import_segmenter(s.src)
        kw = dict(input_channels=5, feat_channels=s.feat, depth=s.depth, grid_shape=s.grids, nb_class=len(s.classes))
        if s.layer_norm:
            kw["layer_norm"] = True
        net = Seg(**kw)
        if s.layer_norm:  # ScaLR/LOSC fine-tuned head: BatchNorm1d + Conv1d (finetune.py)
            net.classif = torch.nn.Sequential(torch.nn.BatchNorm1d(s.feat), torch.nn.Conv1d(s.feat, len(s.classes), 1))
        ck = torch.load(PRE / s.ckpt, map_location="cpu", weights_only=False)
        sd = ck["net"] if "net" in ck else ck
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        net.load_state_dict(sd)
        # constant fed in "zero" (XYZ-only) mode = training mean of the intensity channel, in model units
        self.i_const = float(net.embed.norm.running_mean[0])
        net.embed.forward = _chunked_embed_forward.__get__(net.embed)
        if hasattr(net, "compress"):
            net.compress()
        self.net = net.to(device).eval()
        self.G = _gmap(s.classes, s.gmap).to(device)
        self.fov = np.array(s.fov, np.float32)
        self.lut = {2: (0, 1), 1: (0, 2), 0: (1, 2)}
        self.amp = True

    @torch.no_grad()
    def __call__(self, points, ground_z, intensity="native"):
        """points (N,4) levelled sensor frame; ground_z = local ground height (m). Returns (N, len(GROUPS)) float16
        group probabilities (on device) and timing dict."""
        s = self.spec
        t0 = time.perf_counter()
        xyz = points[:, :3].astype(np.float32).copy()
        xyz[:, 2] += -ground_z - s.sensor_h
        if intensity == "native":
            it = points[:, 3:4].astype(np.float32) * s.i_scale
            if s.i_norm:
                it = (it - s.i_norm[0]) / s.i_norm[1]
        else:
            it = np.full((len(points), 1), self.i_const, np.float32)
        _, ind = np.unique((xyz - xyz.min(0)) // 0.1, axis=0, return_index=True)
        pc, pit = xyz[ind], it[ind]
        keep = np.all((pc > self.fov[0] + 1e-3) & (pc < self.fov[1] - 1e-3), 1)
        pc, pit = pc[keep], pit[keep]
        feat = np.concatenate([pit, pc, np.linalg.norm(pc, axis=1, keepdims=True)], 1).T[None].astype(np.float32)
        cells = []
        for d, g in zip([2, 1, 0], s.grids):
            dims = self.lut[d]
            res = (self.fov[1, dims] - self.fov[0, dims]) / np.array(g)
            q = ((pc[:, dims] - self.fov[0, dims]) / res).astype(int)
            q = np.minimum(q, np.array(g) - 1)
            cells.append(q[:, 0] * g[1] + q[:, 1])
        kd = cKDTree(pc)
        _, nb = kd.query(pc, k=17, workers=-1)
        _, up = kd.query(xyz, k=1, workers=-1)
        t1 = time.perf_counter()
        dev = self.dev
        f = torch.from_numpy(feat).to(dev)
        ci = torch.from_numpy(np.stack(cells)[None]).long().to(dev)
        occ = torch.ones(1, len(pc), device=dev)
        nbt = torch.from_numpy(nb.T[None]).long().to(dev)
        with torch.autocast("cuda", enabled=self.amp):
            out = self.net(f, ci, occ, nbt)
        P = torch.softmax(out[0].float().T, 1) @ self.G  # (M, groups)
        P = P[torch.from_numpy(up).to(dev)].half()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        return P, dict(t_prep=t1 - t0, t_net=t2 - t1, n_in=len(points), n_vox=len(pc))


def frame_ground(points):
    """Robust ground height near the sensor (median of the local ground grid within 10 m)."""
    from . import bev as bevmod
    g = bevmod.ground_height(points[:, :3])
    near = np.linalg.norm(points[:, :2], axis=1) < 10
    return float(np.median(g[near] if near.sum() > 100 else g))


def segment_frame(model, points, intensity="native"):
    """Run one scan through a LidarSeg model. Returns (keep idx int32 of points within the BEV square,
    group probabilities uint8 (len(keep), G), ground_z, timing dict incl. t_ground). Same format as the cache
    written by tools/cache_lidar_seg.py."""
    from . import bev as bevmod
    t0 = time.perf_counter()
    g = frame_ground(points)
    tg = time.perf_counter() - t0
    P, t = model(points, g, intensity)
    keep = np.nonzero((np.abs(points[:, 0]) < bevmod.R_MAX) & (np.abs(points[:, 1]) < bevmod.R_MAX))[0]
    Pk = (P[torch.from_numpy(keep).to(P.device)].float() * 255).round().byte().cpu().numpy()
    return keep.astype(np.int32), Pk, g, dict(t_ground=tg, **t)
