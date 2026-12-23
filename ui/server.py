"""Ortho-localisation explorer (127.0.0.1 only). Run: .venv/bin/python ui/server.py [--port 8812] [--device cuda|cpu]

Every train/val frame of the Boreas sequence is exposed (5655); test and guard-band frames are never
listed or loaded (scans.all_frames drops them, load_frame refuses them). The ortho/map may extend over the
test area (external imagery, no test LiDAR/GT); the UI shades it.

Areas (?area= on GET, "area" in POST bodies): every data/<area>/ with ui/tiles.json + layers_meta.json.
toronto / toronto_full = Boreas (train/val); tum = TUM-MLS-2016 Munich, zero-shot (Toronto-trained model, no
training/tuning on Munich; DOP20 imagery). The Boreas test protocol is unchanged.
"""
import argparse
import base64
import json
import os
import math
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ortholoc import bev as bevmod, match, ndt, scans, semantic as sem, tum  # noqa: E402
from ortholoc.frames import PREP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8812)
ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from the whole network")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--variant", default="seg")
ap.add_argument("--area", default="toronto_full" if (ROOT / "data/toronto_full/ui/tiles.json").exists() else "toronto")
A = ap.parse_args()
DEV = A.device
AREA_INFO = {
    "toronto_full": dict(label="טורונטו — כל המסלול (Boreas)", city="Toronto", kind="boreas", zero_shot=False,
                         imagery="City of Toronto ortho 2020, 8 cm"),
    "toronto": dict(label="טורונטו — אזור קטן (Boreas)", city="Toronto", kind="boreas", zero_shot=False,
                    imagery="City of Toronto ortho 2020, 8 cm"),
    "tum": dict(label="מינכן — TUM-MLS-2016 (zero-shot)", city="Munich", kind="tum", zero_shot=True,
                imagery="Bavaria DOP20 (by_dop20c, 0.2 m, CC BY 4.0)", lidar="TUM-MLS-2016, 2× Velodyne HDL-64E, ללא intensity"),
}


class Region:
    """Everything area-specific: frames/GT, tiles, bbox, loader, georeference, protected (test) polygon."""

    def __init__(self, name):
        self.name = name
        self.DATA = ROOT / "data" / name
        self.TILES = json.loads((self.DATA / "ui" / "tiles.json").read_text())
        self.LBBOX = tuple(json.loads((self.DATA / "layers_meta.json").read_text())["bbox_local"])
        self.BBOX = tuple(self.TILES.get("bbox_local", self.LBBOX))
        self.info = AREA_INFO.get(name, dict(label=name, kind="boreas", zero_shot=False))
        self.kind = self.info["kind"]
        if self.kind == "tum":
            self.FR = tum.all_frames()  # no split exists: one zero-shot evaluation pool (labelled "val")
            if os.environ.get("ORTHO_ONLY_CACHED"):  # published repo: only the scans shipped in data/tum/scans
                keep = np.array([(tum.CACHE / f"{t}.npy").exists() for t in self.FR["ts"]])
                self.FR = {k: ([t for t, m in zip(v, keep) if m] if isinstance(v, list) else v[keep]) for k, v in self.FR.items()}
            self.QSET = {"train": set(), "val": set()}
            self.load = tum.load_frame
        else:
            self.FR = scans.all_frames()  # train/val only
            self.QSET = {s: set(scans.list_queries(s)) for s in ("train", "val")}  # benchmark queries (reference.json)
            self.load = scans.load_frame
        FR = self.FR
        self.GT = {t: (float(x), float(y), float(w)) for t, x, y, w in zip(FR["ts"], FR["x"], FR["y"], FR["yaw"])}
        self.SPLIT = dict(zip(FR["ts"], (("train", "val")[int(s)] for s in FR["split"])))


AREAS = [d.name for d in sorted((ROOT / "data").iterdir()) if (d / "ui/tiles.json").exists() and (d / "layers_meta.json").exists()]
if A.area not in AREAS:
    raise SystemExit(f"--area {A.area} not built; available: {AREAS}")
REG = {}


def R(area=None) -> Region:
    a = area or A.area
    if a not in AREAS:
        raise HTTPException(400, f"unknown area {a!r}; available: {AREAS}")
    if a not in REG:
        REG[a] = Region(a)
    return REG[a]


R()

# 3D NDT refinement (Toronto ALS train+val map; cache in data/ndt_cache). Not available for zero-shot areas (no 3D map).
NDT = ndt.NDTMap(PREP, ROOT / "data" / "ndt_cache")
NDT_LOCK = threading.Lock()


def ndt_info(area=None):
    rg = R(area)
    if rg.kind != "boreas":
        return dict(available=False, reason="אין מפת ALS תלת-ממדית לאזור הזה — NDT זמין רק בטורונטו")
    if not NDT.available():
        return dict(available=False, reason="קבצי מפת ה-ALS (train+val) אינם זמינים בהתקנה הזו")
    return dict(NDT.status(), available=True, reason=None)


def ndt_run(area, ts, q, inits, preset):
    if preset not in ndt.PRESETS:
        raise HTTPException(400, f"ndt_preset must be one of {list(ndt.PRESETS)}")
    info = ndt_info(area)
    if not info["available"]:
        raise HTTPException(400, info["reason"])
    with NDT_LOCK:
        r = NDT.refine(q["points"], inits, **ndt.PRESETS[preset])
    for tr in r["tracks"]:
        p = tr["pose"]
        tr["err_m"], tr["err_deg"] = errors(ts, p["x"], p["y"], math.radians(p["yaw_deg"]), area)
        tr["init_err_m"], tr["init_err_deg"] = errors(ts, tr["init"]["x"], tr["init"]["y"], math.radians(tr["init"]["yaw_deg"]), area)
    b = r["tracks"][r["best"]]
    gz = q.get("z")
    return dict(r, preset=preset, pose=b["pose"], score=b["score"], err_m=b["err_m"], err_deg=b["err_deg"],
                ok=bool(b["err_m"] < 1 and b["err_deg"] < 5), z_err=(b["pose"]["z"] - float(gz)) if gz is not None else None)


if ndt_info(A.area)["available"]:
    threading.Thread(target=lambda: NDT.ensure(), daemon=True).start()  # ~3 s from cache
COARSE_W = (3.0, 1.0, 0.0)
FINE_W = (1.0, 1.0, 0.0)
LOCK = threading.Lock()
# compute resources (selectable per request, to study run times)
import os  # noqa: E402
DEVICES = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
NCPU = os.cpu_count() or 1
DEF_THREADS = torch.get_num_threads()


def resources():
    g = None
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        g = dict(name=pr.name, mem_gb=round(pr.total_memory / 2**30, 1))
    return dict(devices=DEVICES, default_device=DEV, gpu=g, cpu_count=NCPU, default_threads=DEF_THREADS,
                torch=torch.__version__, interop_threads=torch.get_num_interop_threads())


def use(device, threads):
    """Validate + apply device/threads (call with LOCK held). Returns the effective (device, threads)."""
    d = device or DEV
    if d not in DEVICES:
        raise HTTPException(400, f"device {d!r} not available; available: {DEVICES}")
    t = int(threads or DEF_THREADS)
    if not 1 <= t <= NCPU:
        raise HTTPException(400, f"threads must be 1..{NCPU}")
    if torch.get_num_threads() != t:
        torch.set_num_threads(t)
    return d, t


def sync(d):
    if d == "cuda":
        torch.cuda.synchronize()


VARIANT_ORDER = ("seg", "vec", "imagenet", "noml")
VARIANT_LABEL = {"seg": "UNet אחרי fine-tuning", "vec": "קווי מתאר עירוניים + עצים מה-UNet",
                 "imagenet": "ResNet34 מקורי (ImageNet) בלי אימון", "noml": "בלי למידה: קווי מתאר עירוניים בלבד"}
VARIANT_LEARN = {"seg": "fine-tuned", "vec": "partial", "imagenet": "pretrained-frozen", "noml": "none"}
VARIANT_LABEL.update({k: v["label"] for k, v in sem.VARIANTS.items()})
VARIANT_LEARN.update({k: v["learning"] for k, v in sem.VARIANTS.items()})

# ---------- LiDAR semantic segmentation (semantic variants, ortholoc.semantic) ----------
# Per-point group probabilities come from the offline cache (tools/cache_lidar_seg.py, same frames as the
# comparison) or are computed online with a pretrained model (needs the .venv-sem model code; GPU).
LIDAR_MODELS = ("losc_kitti", "wi_nusc", "wi_kitti")
_SEGM = {}
CH_COLOR = {"free": (150, 150, 150), "high": (48, 59, 255), "mark": (255, 229, 0), "building": (48, 59, 255),
            "tree": (60, 200, 60), "road": (170, 120, 90), "sidewalk": (0, 210, 255), "lowveg": (150, 255, 170),
            "building_edge": (48, 59, 255), "tree_edge": (60, 200, 60)}  # BGR


def lidar_imode(area, imode):
    """auto -> native intensity where the scans have it (Toronto), XYZ-only otherwise (Munich has no intensity)."""
    if imode in ("native", "zero"):
        return imode
    return "zero" if R(area).kind == "tum" else "native"


def lidar_probs(area, ts, q, model, imode, source="auto"):
    """-> (keep, probs uint8, ground_z, info dict with t_seg/how)."""
    if model not in LIDAR_MODELS:
        raise HTTPException(400, f"lidar_model must be one of {LIDAR_MODELS}")
    if source not in ("auto", "cache", "online"):
        raise HTTPException(400, "lidar_source must be auto | cache | online")
    im = lidar_imode(area, imode)
    d = R(area).DATA / "lidar_seg" / f"{model}__{im}"
    f = d / f"{ts}.npz"
    if source != "online" and f.exists():
        z = np.load(f)
        tj = d / "timing.json"
        tr = json.loads(tj.read_text()) if tj.exists() else {}
        row = next((r for r in tr.get("rows", []) if r["ts"] == ts), None)
        t = (row["t_ground"] + row["t_prep"] + row["t_net"]) if row else tr.get("t_total_median")
        return z["keep"], z["p"], float(z["ground_z"]), dict(how="cache", model=model, imode=im, t_seg=t)
    if source == "cache":
        raise HTTPException(404, f"no cached LiDAR segmentation for {ts} ({model}__{im}); use lidar_source=online")
    try:
        from ortholoc import lidar_models as lm
        with LOCK:
            if model not in _SEGM:
                _SEGM[model] = lm.LidarSeg(model, device="cuda")
            keep, P, g, t = lm.segment_frame(_SEGM[model], q["points"], im)
    except HTTPException:
        raise
    except Exception as e:  # model code / weights / GPU not available in this environment
        raise HTTPException(503, f"online LiDAR segmentation unavailable ({type(e).__name__}: {e}); cached frames only")
    return keep, P, g, dict(how="online", model=model, imode=im, t_seg=t["t_ground"] + t["t_prep"] + t["t_net"], **t)


def scan_bevs(area, ts, q, variant, need, model="losc_kitti", imode="auto", source="auto"):
    """{res: scan BEV} for a map variant (+ '_seg' info for semantic variants)."""
    if sem.scan_kind(variant) == "geo":
        return {res: bevmod.scan_bev(q["points"], res=res, mark=mk) for res, mk in need.items()}
    keep, P, _, info = lidar_probs(area, ts, q, model, imode, source)
    pk = q["points"][keep]
    g = bevmod.ground_height(q["points"][:, :3])[keep]  # as tools/eval_semantic.py
    out = {res: sem.scan_bev_sem(pk, P, sem.scan_kind(sem.resolve(variant, res)), res=res, ground=g) for res in need}
    out["_seg"] = info
    return out


def channel_names(variant, res=0.5):
    k = sem.scan_kind(sem.resolve(variant, res))
    return ("free", "high", "mark") if k == "geo" else sem.SETS[k]


def available_variants(area=None):
    have = {f.name[len("layers_"):-len("_0p5.npy")] for f in R(area).DATA.glob("layers_*_0p5.npy")} - {"valid"}
    have |= {v for v, d in sem.VARIANTS.items() if "parts" in d and set(d["parts"]) <= have}
    return [v for v in VARIANT_ORDER if v in have] + sorted(have - set(VARIANT_ORDER))


_OCS = {}


def outline_cov(area=None):
    """Per-frame fraction of 0.25 m cells inside city building outlines within +-40 m (computed once, lazily)."""
    rg = R(area)
    DATA, GT = rg.DATA, rg.GT
    with _LL:
        _OC = _OCS.setdefault(rg.name, {})
        if not _OC:
            p = DATA / "vector_layers_0p25.npz"
            if p.exists():
                b = np.load(p)["building"]
                x0, _, _, y1 = json.loads(next(DATA.glob("ortho_*.json")).read_text())["bbox_local"]
                for t, (x, y, _) in GT.items():
                    r, c = int((y1 - y) / 0.25), int((x - x0) / 0.25)
                    w = b[max(r - 160, 0):max(r + 160, 0), max(c - 160, 0):max(c + 160, 0)]
                    _OC[t] = float(w.mean()) if w.size else 0.0
            _OC.setdefault("_ok", p.exists())
    return _OC


def variant_info(area=None):
    rg = R(area)
    DATA, GT, SPLIT = rg.DATA, rg.GT, rg.SPLIT
    vm = json.loads((DATA / "variants_meta.json").read_text()) if (DATA / "variants_meta.json").exists() else {}
    pv = ROOT / "results" / "model_provenance.json"
    prov = json.loads(pv.read_text()) if pv.exists() else None
    out = {}
    for v in available_variants(area):
        d = dict(name=v, label=VARIANT_LABEL.get(v, v), learning=VARIANT_LEARN.get(v, "?"), meta=vm.get(v),
                 scan=sem.scan_kind(v), channels=list(channel_names(v)), channels_fine=list(channel_names(v, 0.25)),
                 weights=sem.weights(v), parts=sem.parts(v))
        if v == "seg" and prov:
            d["model"] = dict(path=prov["finetuned"]["path"], sha256=prov["finetuned"]["sha256"], mtime=prov["finetuned"]["mtime"],
                              val_iou=prov["finetuned"]["report"]["val"]["iou_ground_low_bld_tall"])
        if v == "imagenet" and prov:
            d["model"] = dict(path=prov["original"]["path"], sha256=prov["original"]["sha256"], url=prov["original"]["url"])
        out[v] = d
    oc = outline_cov(area)
    cov = {sp: round(float(np.mean([oc[t] > 0.01 for t in GT if SPLIT[t] == sp])), 3) for sp in ("train", "val")} if oc.get("_ok") else None
    segc = {p.name: json.loads((p / "timing.json").read_text()).get("t_total_median") for p in (DATA / "lidar_seg").glob("*__*")
            if (p / "timing.json").exists()} if (DATA / "lidar_seg").exists() else {}
    return dict(variants=out, provenance=prov, outline_coverage=cov, area=rg.name, zero_shot=rg.info.get("zero_shot", False),
                lidar=dict(models=list(LIDAR_MODELS), default_imode=lidar_imode(rg.name, "auto"), cached=segc))


_LC = {}
_LL = threading.Lock()


def layers(variant, res, device=None, area=None):
    """Map layers on a device. One variant per area is kept resident per device (toronto_full: ~2 GB at 0.25/0.5/1 m)."""
    d = device or DEV
    a = R(area).name
    if variant not in available_variants(a):
        raise HTTPException(400, f"unknown variant {variant!r} for area {a}; available: {available_variants(a)}")
    if d not in DEVICES:
        raise HTTPException(400, f"device {d!r} not available; available: {DEVICES}")
    base, keep = sem.resolve(variant, res), set(sem.parts(variant))
    with _LL:
        if (a, base, res, d) not in _LC:
            stale = [k for k in _LC if k[0] == a and k[3] == d and k[1] not in keep]
            for k in stale:
                del _LC[k]
            if stale and d == "cuda":
                torch.cuda.empty_cache()
            _LC[(a, base, res, d)] = match.MapLayers.load(base, res, d, area=a)
        return _LC[(a, base, res, d)]


def check(ts, area=None):
    if ts not in R(area).GT:
        raise HTTPException(403, "not a train/val frame of this area (test/guard frames are blocked by protocol)")


@lru_cache(maxsize=64)
def query(ts, area):
    check(ts, area)
    return R(area).load(ts)


@lru_cache(maxsize=64)
def bev_cached(ts, res, area, variant=None, model="losc_kitti", imode="auto", source="auto"):
    if variant is None or sem.scan_kind(variant) == "geo":
        return bevmod.scan_bev(query(ts, area)["points"], res=res, mark=FINE_W[2] != 0)
    return scan_bevs(area, ts, query(ts, area), variant, {res: False}, model, imode, source)[res]


@lru_cache(maxsize=8)
def geo(area):
    """Affine local (x east, y north) -> WGS84 (lat, lon), least-squares over the area (Toronto via EPSG:2958,
    TUM via T_ECEF_MLS). Used only for links to external viewers (Google Maps / Street View); residual reported."""
    import pyproj
    rg = R(area)
    BBOX = rg.BBOX
    gx, gy = np.meshgrid(np.linspace(BBOX[0], BBOX[2], 21), np.linspace(BBOX[1], BBOX[3], 21))
    loc = np.c_[gx.ravel(), gy.ravel()]
    if rg.kind == "tum":
        loc, lat, lon = tum.TumFrame(BBOX).geo
        crs = "TUM MLS local ENU -> ECEF -> EPSG:4326"
    else:
        from ortholoc.frames import TorontoFrame
        utm = TorontoFrame().local_to_utm(loc)
        lon, lat = pyproj.Transformer.from_crs(2958, 4326, always_xy=True).transform(utm[:, 0], utm[:, 1])
        crs = "EPSG:2958 -> EPSG:4326"
    X = np.c_[loc, np.ones(len(loc))]
    cl, *_ = np.linalg.lstsq(X, lat, rcond=None)
    cn, *_ = np.linalg.lstsq(X, lon, rcond=None)
    res_m = float(np.max(np.hypot((X @ cl - lat) * 111_320, (X @ cn - lon) * 111_320 * math.cos(math.radians(lat.mean())))))
    return dict(lat=cl.round(12).tolist(), lon=cn.round(12).tolist(), max_residual_m=round(res_m, 3), crs=crs,
                note="local x = east, y = north; compass heading = 90 - yaw_deg")


def test_polygon(area=None):
    """Test half-plane (u > cut_b - guard) clipped to the display bbox (Sutherland-Hodgman, one edge).
    TUM has no split / test area (zero-shot evaluation only): empty."""
    rg = R(area)
    if rg.kind != "boreas":
        return []
    BBOX = rg.BBOX
    from ortholoc.frames import TorontoFrame
    fr = TorontoFrame()
    ax, uc = np.asarray(fr.axis, float), float(fr.cuts[1] - fr.guard)
    x0, y0, x1, y1 = BBOX
    RECT = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    out = []
    for i in range(4):
        p, q = np.array(RECT[i]), np.array(RECT[(i + 1) % 4])
        dp, dq = p @ ax - uc, q @ ax - uc
        if dp >= 0:
            out.append(p.tolist())
        if dp * dq < 0:
            out.append((p + (q - p) * dp / (dp - dq)).tolist())
    return out

app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "ui" / "static"), name="static")
for _a in AREAS:
    app.mount(f"/tiles/{_a}", StaticFiles(directory=ROOT / "data" / _a / "ui" / "tiles"), name=f"tiles_{_a}")
app.mount("/tiles", StaticFiles(directory=R().DATA / "ui" / "tiles"), name="tiles")


@app.get("/")
def index():
    return FileResponse(ROOT / "ui" / "static" / "index.html")


@app.get("/overlay/{name}")
def overlay(name: str, area: str | None = None):
    f = R(area).DATA / "ui" / f"{name}.png"
    if not f.exists() or "/" in name:
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/meta")
def meta(area: str | None = None):
    rg = R(area)
    FR = rg.FR
    q = rg.QSET["train"] | rg.QSET["val"]
    vs = available_variants(rg.name)
    return dict(bbox=rg.BBOX, layer_bbox=rg.LBBOX, area=rg.name, area_info=rg.info, default_area=A.area,
                areas=[dict(name=a, **AREA_INFO.get(a, dict(label=a))) for a in AREAS],
                ortho_res=0.125, zmax=rg.TILES["zmax"], device=DEV, variant=A.variant if A.variant in vs else vs[0],
                frames=dict(ts=FR["ts"], x=np.round(FR["x"], 2).tolist(), y=np.round(FR["y"], 2).tolist(),
                            yaw=np.round(FR["yaw"], 4).tolist(), split=FR["split"].astype(int).tolist(),
                            q=[int(t in q) for t in FR["ts"]]),
                test_polygon=test_polygon(rg.name), variants=vs, resources=resources(), geo=geo(rg.name), ndt=ndt_info(rg.name))


@app.get("/api/variants")
def variants(area: str | None = None):
    """Map-layer variants (fine-tuned UNet vs untrained baselines) and the model-provenance check."""
    return _fin(variant_info(area))


@app.get("/api/scan/{ts}")
def scan_points(ts: str, n: int = 6000, area: str | None = None):
    """n=0 -> every point. xy float32 / cat uint8 are base64 (little-endian) to keep full scans compact."""
    rg = R(area)
    p = query(ts, rg.name)["points"]
    g = bevmod.ground_height(p[:, :3])
    h = p[:, 2] - g
    cat = np.where(h > 2.0, 2, np.where(h > 0.25, 1, np.where(p[:, 3] > 14, 3, 0)))
    rng = np.random.default_rng(0)
    # keep all high/mark points preferentially, subsample ground
    idx = np.concatenate([np.flatnonzero(cat != 0), rng.permutation(np.flatnonzero(cat == 0))])
    idx = idx[rng.permutation(len(idx))[:n]] if 0 < n < len(idx) else idx
    q = p[idx]
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    return dict(n=int(len(idx)), total=int(len(p)), xy=b64(q[:, :2].astype("<f4")), cat=b64(cat[idx].astype(np.uint8)),
                gt=rg.GT[ts], split=rg.SPLIT[ts], query=int(ts in rg.QSET[rg.SPLIT[ts]]), area=rg.name)


class PriorIn(BaseModel):
    x: float
    y: float
    radius: float = 30.0
    yaw_deg: float = 0.0
    yaw_range_deg: float = 20.0


class LocIn(BaseModel):
    ts: str
    area: str | None = None
    split: str | None = None  # ignored (derived from ts)
    prior: PriorIn
    variant: str | None = None
    coarse_res: float = 0.5
    coarse_yaw_step: float = 2.0
    fine: bool = True
    k: int = 5
    heatmap: bool = True
    device: str | None = None  # cuda | cpu (default: server --device)
    threads: int | None = None  # torch intra-op CPU threads (default: all cores)
    ndt: str | None = None  # None/off | best (NDT from the best FFT candidate) | all (from all k candidates, max NDT score)
    ndt_preset: str = "default"  # fast | default
    lidar_model: str = "losc_kitti"  # semantic variants: LiDAR segmenter (losc_kitti | wi_nusc | wi_kitti)
    lidar_intensity: str = "auto"  # auto | native | zero (XYZ-only)
    lidar_source: str = "auto"  # auto (cache, else online) | cache | online


def make_prior(p: PriorIn):
    full = p.yaw_range_deg >= 180
    return match.Prior(p.x, p.y, p.radius, math.radians(p.yaw_deg), math.pi if full else math.radians(p.yaw_range_deg))


def errors(ts, x, y, yaw, area=None):
    gx, gy, gyaw = R(area).GT[ts]
    return math.hypot(x - gx, y - gy), abs((math.degrees(yaw - gyaw) + 180) % 360 - 180)


def heat_png(V, x0, y1, res):
    M = V.max(0).values.float().cpu().numpy()
    lo, hi = np.percentile(M, 50), M.max()
    a = np.clip((M - lo) / (hi - lo + 1e-9), 0, 1)
    c = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = (np.clip(a * 1.3, 0, 1) * 200).astype(np.uint8)
    ok, buf = cv2.imencode(".png", np.dstack([c, alpha]))
    h, w = M.shape
    # cell (r,c) centred on sensor position (x0 + c*res, y1 - r*res)
    return dict(png="data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(),
                bounds=[x0 - res / 2, y1 - (h - 0.5) * res, x0 + (w - 0.5) * res, y1 + res / 2], vmin=float(lo), vmax=float(hi))


def sem_png(B, names):
    """(C,n,n) channel values in [0,1] -> PNG data URL, one colour per channel (CH_COLOR), drawn in order."""
    img = np.full(B.shape[1:] + (3,), 24, np.float32)
    for c, nm in enumerate(names):
        a = np.clip(B[c], 0, 1)[..., None]
        img = img * (1 - a) + a * np.array(CH_COLOR.get(nm, (255, 255, 255)), np.float32)
    ok, buf = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def rgb_png(free, high, mark=None):
    """Channels in [0,1] -> PNG data URL (dark background, free=grey, high=red, mark=cyan)."""
    h, w = free.shape
    img = np.full((h, w, 3), 24, np.float32)  # BGR
    img += free[..., None] * np.array([150, 150, 150], np.float32)
    img = img * (1 - high[..., None]) + high[..., None] * np.array([48, 59, 255], np.float32)
    if mark is not None:
        img = img * (1 - mark[..., None]) + mark[..., None] * np.array([255, 229, 0], np.float32)
    ok, buf = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def norm01(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


@app.get("/api/bev/{ts}")
def bev_preview(ts: str, res: float = 0.5, area: str | None = None, variant: str | None = None, lidar_model: str = "losc_kitti",
                lidar_intensity: str = "auto", lidar_source: str = "auto"):
    """Stage 1: the scan BEV exactly as the matcher sees it (sensor frame, north = +y of the sensor).
    Semantic variants: one channel per class from the LiDAR segmenter."""
    if res not in (0.25, 0.5, 1.0):
        raise HTTPException(400, "res must be 0.25, 0.5 or 1.0")
    a = R(area).name
    if variant is None or sem.scan_kind(variant) == "geo":
        B = bev_cached(ts, res, a)
        return dict(png=rgb_png(B[0], B[1], B[2] if B[2].any() else None), res=res, size_m=B.shape[-1] * res,
                    cells=dict(free=int(B[0].sum()), high=int(B[1].sum()), mark=int(B[2].sum())))
    B = bev_cached(ts, res, a, variant, lidar_model, lidar_intensity, lidar_source)
    nm = channel_names(variant, res)
    return dict(png=sem_png(B, nm), res=res, size_m=B.shape[-1] * res, channels=list(nm),
                colors={k: "#%02x%02x%02x" % CH_COLOR[k][::-1] for k in nm}, cells={k: int((B[i] > 0.05).sum()) for i, k in enumerate(nm)},
                lidar=dict(model=lidar_model, imode=lidar_imode(a, lidar_intensity)))


def map_crop_png(m, x, y, half, variant=None):
    """Stage 2: the map-layer window the FFT correlates against (free/high log-likelihood, robust-normalised;
    semantic variants: per-class probability exp(L) - eps)."""
    Mw, wx0, wy1 = m.window(x, y, half)
    M = Mw.float().cpu().numpy()
    n = M.shape[-1]
    if variant is not None and sem.scan_kind(variant) != "geo":
        png = sem_png(np.exp(M) - sem.EPS, channel_names(variant, m.res))
    else:
        png = rgb_png(norm01(M[0]), norm01(M[1]))
    return dict(png=png, bounds=[wx0, wy1 - n * m.res, wx0 + n * m.res, wy1], res=m.res)


def default_variant(area=None):
    vs = available_variants(area)
    return A.variant if A.variant in vs else vs[0]


def stages_for(L: LocIn):
    v = L.variant or default_variant(L.area)
    cw, fw = sem.weights(v)
    st = [(layers(v, L.coarse_res, L.device, L.area), L.coarse_yaw_step, cw)]
    if L.fine:
        st.append((layers(v, 0.25, L.device, L.area), 0.5, fw))
    return st


def prep(ts, L: LocIn):
    """CPU part (disk + BEV), safe to run in worker threads."""
    need = match.need_bevs(stages_for(L))  # (may load map layers: not part of the per-scan time)
    t = time.perf_counter()
    q = R(L.area).load(ts)
    v = L.variant or default_variant(L.area)
    bevs = scan_bevs(R(L.area).name, ts, q, v, need, L.lidar_model, L.lidar_intensity, L.lidar_source)
    seg = bevs.pop("_seg", None)
    t_prep = time.perf_counter() - t
    if seg:  # cached segmentation: count its recorded time; online: already inside t_prep
        q = dict(q, seg=seg)
        if seg["how"] == "cache" and seg.get("t_seg"):
            t_prep += seg["t_seg"]
    return q, bevs, t_prep


def run_loc(L: LocIn, q=None, bevs=None, t_prep=None):
    if q is None or bevs is None:
        check(L.ts, L.area)
        q, bevs, t_prep = prep(L.ts, L)
    stages = stages_for(L)
    with LOCK:
        dev, nth = use(L.device, L.threads)
        sync(dev)
        t = time.perf_counter()
        r = match.localize(q["points"], make_prior(L.prior), stages, k=L.k, rank="sum", alpha=1.0, bevs=bevs)
        sync(dev)
        dt = time.perf_counter() - t
    x, y, yaw = r["pose"]
    GT = R(L.area).GT
    e, ey = errors(L.ts, x, y, yaw, L.area)
    c0 = r["coarse"]
    # coarse peak of each refined candidate (localize keeps the coarse score; peaks() is deterministic)
    coarse_pk = {round(p[3], 6): p for p in match.peaks(c0, k=L.k)} if L.heatmap else {}
    out = dict(variant=L.variant or default_variant(L.area), area=R(L.area).name, pose=dict(x=x, y=y, yaw_deg=math.degrees(yaw)), score=r["score"], margin=r["margin"], err_m=e, err_deg=ey,
               ok=bool(e < 1 and ey < 5), t_s=dt + (t_prep or 0.0), t_match=dt, t_prep=t_prep, device=dev, threads=nth,
               n_points=int(len(q["points"])), times=r["times"], lidar_seg=q.get("seg"), channels=list(channel_names(L.variant or default_variant(L.area))),
               candidates=[dict(x=c[0], y=c[1], yaw_deg=math.degrees(c[2]), score=c[3], coarse_score=c[4],
                                err_m=errors(L.ts, c[0], c[1], c[2], L.area)[0], err_deg=errors(L.ts, c[0], c[1], c[2], L.area)[1],
                                coarse=(lambda p: p and dict(x=p[0], y=p[1], yaw_deg=math.degrees(p[2])))(coarse_pk.get(round(c[4], 6))))
                           for c in r["candidates"]])
    if L.heatmap:
        Vv = c0["volume"]
        out["prior"] = L.prior.model_dump()
        out["gt"] = dict(zip(("x", "y", "yaw_deg"), (GT[L.ts][0], GT[L.ts][1], math.degrees(GT[L.ts][2]))))
        out["grid"] = dict(res=c0["res"], nx=int(Vv.shape[2]), ny=int(Vv.shape[1]), nyaw=int(Vv.shape[0]),
                           yaw_step=L.coarse_yaw_step, cx=c0["x0"] + (Vv.shape[2] - 1) * c0["res"] / 2,
                           cy=c0["y1"] - (Vv.shape[1] - 1) * c0["res"] / 2, n_points=c0["n_points"],
                           fine=L.fine, fine_res=0.25 if L.fine else None)
        out["map_crop"] = map_crop_png(stages_for(L)[0][0], L.prior.x, L.prior.y, L.prior.radius + bevmod.R_MAX, L.variant or default_variant(L.area))
        out["heat"] = heat_png(c0["volume"], c0["x0"], c0["y1"], c0["res"])
        # yaw profile at the coarse cell nearest the estimate
        ci = int(round((x - c0["x0"]) / c0["res"])); ri = int(round((c0["y1"] - y) / c0["res"]))
        if 0 <= ri < Vv.shape[1] and 0 <= ci < Vv.shape[2]:
            out["yaw_profile"] = dict(yaw_deg=[math.degrees(float(a)) for a in c0["yaws"]], score=Vv[:, ri, ci].float().cpu().tolist())
    if L.ndt and L.ndt != "off":
        if L.ndt not in ("best", "all"):
            raise HTTPException(400, "ndt must be off | best | all")
        cs = r["candidates"][:1] if L.ndt == "best" else r["candidates"]
        out["ndt"] = dict(ndt_run(L.area, L.ts, q, [tuple(map(float, c[:3])) for c in cs], L.ndt_preset), mode=L.ndt)
    return out


@app.post("/api/localize")
def localize(L: LocIn):
    return _fin(run_loc(L))


class NdtIn(BaseModel):
    ts: str
    area: str | None = None
    x: float
    y: float
    yaw_deg: float
    ndt_preset: str = "default"


@app.get("/api/ndt")
def ndt_status(area: str | None = None):
    return _fin(ndt_info(area))


@app.post("/api/ndt")
def ndt_from_pose(N: NdtIn):
    """NDT alone from a given pose (e.g. the purple marker after dragging)."""
    check(N.ts, N.area)
    q = R(N.area).load(N.ts)
    return _fin(dict(ndt_run(N.area, N.ts, q, [(N.x, N.y, math.radians(N.yaw_deg))], N.ndt_preset), mode="pose"))


class ScoreIn(BaseModel):
    ts: str
    area: str | None = None
    split: str | None = None
    x: float
    y: float
    yaw_deg: float
    variant: str | None = None
    res: float = 0.25
    device: str | None = None
    threads: int | None = None
    lidar_model: str = "losc_kitti"
    lidar_intensity: str = "auto"
    lidar_source: str = "auto"


@app.post("/api/score")
def score(S: ScoreIn):
    """Score of one pose with the fine-stage weights (same normalisation as search), per channel."""
    v = S.variant or default_variant(S.area)
    m = layers(v, S.res, S.device, S.area)
    B0 = bev_cached(S.ts, S.res, R(S.area).name, v if sem.scan_kind(v) != "geo" else None, S.lidar_model, S.lidar_intensity, S.lidar_source)
    with LOCK:
        dev, nth = use(S.device, S.threads)
        t = time.perf_counter()
        B = torch.from_numpy(B0).to(dev)
        B = B * (1000.0 / B.flatten(1).sum(1).clamp_min(20))[:, None, None]
        Br = match.rotate_bev(B, torch.tensor([math.radians(S.yaw_deg)], device=dev, dtype=B.dtype))[0]
        n = Br.shape[-1]
        Mw, _, _ = m.window(S.x, S.y, n * S.res / 2)
        Mw = Mw[:, :n, :n]
        per = (Br * Mw).flatten(1).sum(1).cpu().numpy()
        dt = time.perf_counter() - t
    w = np.array(sem.weights(sem.resolve(v, S.res))[1])
    e, ey = errors(S.ts, S.x, S.y, math.radians(S.yaw_deg), S.area)
    nm = channel_names(v, S.res)
    return dict(score=float((per * w).sum()), per_channel={k: float(per[i]) for i, k in enumerate(nm)}, channels=list(nm),
                err_m=e, err_deg=ey, t_s=dt, device=dev, threads=nth)


class BatchIn(BaseModel):
    area: str | None = None
    split: str = "val"  # pool: train | val | all (tum: every scan is in "val" = the zero-shot pool)
    queries_only: bool = False  # only the benchmark queries (reference.json) instead of every frame
    n: int = 20
    every: bool = False  # run every frame of the pool once (in order) instead of n random draws
    ts: str | None = None  # fixed scan, else random scans
    pos_err: float = 20.0
    radius: float = 30.0
    yaw_err: float = 15.0
    yaw_range: float = 20.0
    seed: int = 0
    coarse_res: float = 0.5
    variant: str | None = None
    variants: list[str] | None = None  # compare several map variants on the same frames and priors
    device: str | None = None
    threads: int | None = None
    devices: list[str] | None = None  # compare devices on the same frames and priors
    threads_sweep: list[int] | None = None  # CPU runs: one run per thread count
    workers: int = 6  # disk+BEV prefetch threads (overlap with matching)
    ndt: str | None = None  # off | best | all: final pose = NDT; FFT-only errors kept in fft_err_m/fft_err_deg
    ndt_preset: str = "default"
    lidar_model: str = "losc_kitti"
    lidar_intensity: str = "auto"
    lidar_source: str = "auto"


def _fin(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _fin(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_fin(x) for x in v]
    return v


def summarize(rows, t0):
    E = np.array([r["err_m"] for r in rows])
    T = np.array([r["t_s"] for r in rows]); TM = np.array([r.get("t_match", r["t_s"]) for r in rows]); TP = np.array([r.get("t_prep") or 0.0 for r in rows])
    summ = dict(n=len(rows), ok_1m5=int(sum(r["ok"] for r in rows)), ok_2m5=int(sum(r["err_m"] < 2 and r["err_deg"] < 5 for r in rows)),
                gross=int((E > 5).sum()), median_err_m=float(np.median(E)), median_t_s=float(np.median([r["t_s"] for r in rows])),
                wall_s=time.perf_counter() - t0, median_t_match=float(np.median(TM)), p90_t_match=float(np.percentile(TM, 90)),
                median_t_prep=float(np.median(TP)), p90_t_s=float(np.percentile(T, 90)))
    summ["fps"] = summ["n"] / max(summ["wall_s"], 1e-9)
    TS = [r["t_seg"] for r in rows if r.get("t_seg") is not None]
    if TS:
        summ["median_t_seg"] = float(np.median(TS))
    if rows and "fft_err_m" in rows[0]:
        FE = np.array([r["fft_err_m"] for r in rows])
        summ.update(fft_ok_1m5=int(sum(r["fft_err_m"] < 1 and r["fft_err_deg"] < 5 for r in rows)), fft_median_err_m=float(np.median(FE)),
                    fft_gross=int((FE > 5).sum()), median_t_ndt=float(np.median([r["t_ndt"] for r in rows])),
                    p90_t_ndt=float(np.percentile([r["t_ndt"] for r in rows], 90)))
    summ["flat"] = int(sum(isinstance(r["margin"], float) and abs(r["margin"]) < 1e-6 for r in rows))
    summ["nonfinite"] = int(sum(any(isinstance(r[k], float) and not math.isfinite(r[k]) for k in ("err_m", "margin")) for r in rows))
    return summ


@app.post("/api/batch")
def batch(B: BatchIn):
    rg = R(B.area)
    FR, GT, SPLIT, QSET = rg.FR, rg.GT, rg.SPLIT, rg.QSET
    rng = np.random.default_rng(B.seed)
    keys = [t for t in FR["ts"] if (B.split == "all" or SPLIT[t] == B.split) and (not B.queries_only or t in QSET[SPLIT[t]])]
    if B.ts:
        check(B.ts, rg.name)
    if not keys and not B.ts:
        raise HTTPException(400, "empty pool")
    vs = B.variants or [B.variant or default_variant(rg.name)]
    for v in vs:
        if v not in available_variants(rg.name):
            raise HTTPException(400, f"unknown variant {v!r}")
    ds = B.devices or [B.device or DEV]
    for d in ds:
        if d not in DEVICES:
            raise HTTPException(400, f"device {d!r} not available; available: {DEVICES}")
    sweep = sorted(set(B.threads_sweep or [B.threads or DEF_THREADS]))
    if any(not 1 <= t <= NCPU for t in sweep) or not 1 <= B.workers <= 32:
        raise HTTPException(400, f"threads must be 1..{NCPU}, workers 1..32")
    # threads only matter for CPU compute; GPU runs once with the first/explicit thread count
    nd = B.ndt if B.ndt and B.ndt != "off" else None
    if nd:
        if nd not in ("best", "all"):
            raise HTTPException(400, "ndt must be off | best | all")
        info = ndt_info(rg.name)
        if not info["available"]:
            raise HTTPException(400, info["reason"])
    configs = [(v, d, t) for v in vs for d in ds for t in (sweep if d == "cpu" else [B.threads or DEF_THREADS])]
    if len(configs) > 24:
        raise HTTPException(400, f"too many configurations ({len(configs)} > 24)")
    order = keys if (B.every and not B.ts) else [B.ts or keys[int(rng.integers(len(keys)))] for _ in range(min(B.n, 6000))]
    priors = []  # drawn once, so every variant sees exactly the same frames and priors
    for ts in order:
        gx, gy, gyaw = GT[ts]
        dx, dy = rng.uniform(-B.pos_err, B.pos_err, 2)
        dyaw = rng.uniform(-B.yaw_err, B.yaw_err)
        priors.append(PriorIn(x=gx + dx, y=gy + dy, radius=B.radius, yaw_deg=math.degrees(gyaw) + dyaw, yaw_range_deg=B.yaw_range))
    runs = []
    oc = outline_cov(rg.name)
    for v, d, nth in configs:
        rows = []
        mk = lambda ts, pr=PriorIn(x=0, y=0), hm=False, nd=None: LocIn(ts=ts, area=rg.name, prior=pr, coarse_res=B.coarse_res, variant=v, heatmap=hm, device=d, threads=nth,
                                                                     ndt=nd, ndt_preset=B.ndt_preset, lidar_model=B.lidar_model,
                                                                     lidar_intensity=B.lidar_intensity, lidar_source=B.lidar_source)
        t_load = time.perf_counter()
        stages_for(mk(order[0]))  # load map layers on this device (not timed per scan)
        t_load = time.perf_counter() - t_load
        run_loc(mk(order[0], priors[0], nd=nd))  # warm-up (kernels / allocator), not counted
        t0 = time.perf_counter()
        # disk loading of upcoming scans runs in worker threads while the device localizes the current one
        pool = ThreadPoolExecutor(max_workers=B.workers)
        fut = {}
        AHEAD = 12

        def get(i):
            for j in range(i, min(i + AHEAD, len(order))):
                if j not in fut:
                    fut[j] = pool.submit(prep, order[j], mk(order[j]))
            return fut.pop(i).result()
        for i, ts in enumerate(order):
            q, bevs, t_prep = get(i)
            gx, gy, gyaw = GT[ts]
            pr = priors[i]
            # per-scan cost = disk+BEV (t_prep, done in parallel worker threads) + matching (t_match)
            r = run_loc(mk(ts, pr, nd=nd), q, bevs, t_prep)
            row = dict(i=i, ts=ts, split=SPLIT[ts], variant=v, device=d, threads=nth, prior=pr.model_dump(), gt=dict(x=gx, y=gy, yaw_deg=math.degrees(gyaw)),
                       pose=r["pose"], err_m=r["err_m"], err_deg=r["err_deg"], ok=r["ok"], margin=r["margin"], t_s=r["t_s"],
                       t_match=r["t_match"], t_prep=r["t_prep"], outline=round(oc.get(ts, 0.0), 4),
                       t_seg=(r.get("lidar_seg") or {}).get("t_seg"))
            if nd:  # final = NDT; keep the FFT-only result next to it
                n_ = r["ndt"]
                row.update(fft_pose=r["pose"], fft_err_m=r["err_m"], fft_err_deg=r["err_deg"], pose=n_["pose"], err_m=n_["err_m"],
                           err_deg=n_["err_deg"], ok=n_["ok"], t_ndt=n_["t"], t_s=r["t_s"] + n_["t"])
            rows.append(row)
        pool.shutdown(wait=False, cancel_futures=True)
        summ = dict(summarize(rows, t0), variant=v, device=d, threads=nth, workers=B.workers, t_load_layers=t_load,
                    outline_covered=int(sum(r["outline"] > 0.01 for r in rows)))
        runs.append(dict(variant=v, device=d, threads=nth, rows=rows, summary=summ))
    with LOCK:
        use(None, None)  # restore default threads
    return _fin(dict(rows=runs[0]["rows"], summary=runs[0]["summary"], runs=runs, params=B.model_dump(), resources=resources()))


if __name__ == "__main__":
    for res in (0.25, 0.5, 1.0):
        layers(default_variant(), res)
    uvicorn.run(app, host=A.host, port=A.port, log_level="warning")
