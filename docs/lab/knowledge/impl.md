# Ortho-Loc implementations (ours)

ROOT = /home/asafb2/projects/research-lab/experiments/ortho_loc (full path list: ROOT/INDEX.md)

| Impl | Location | Notes |
|---|---|---|
| Runtime matcher | ROOT/ortholoc/{bev.py,match.py} | `scan_bev(points,res)` → (3,n,n) free/high/mark; `MapLayers.load(dir, variant, device)`, `localize(...)` stages (res, yaw_step, weights), FFT via torch (GPU or CPU, `--threads`) |
| Frames / loaders | ROOT/ortholoc/{frames.py,scans.py,tum.py} | Toronto local frame + splits (test masked); raw Boreas re-read with intensity; TUM per-scan |
| NDT-3D refine | ROOT/ortholoc/ndt.py | own NumPy multi-res NDT (3 → 1.5 m), same definition as approved-study `ndt_multi.py`; caches in ROOT/data/ndt_cache |
| 2D refiners | ROOT/tools/eval_2d.py | `build_map` (als/ortho 2D maps + DT), `scan_forms` (flat / laser 440 rays), `refine_dt`, `refine_ndt` (2D) |
| Segmentation | ROOT/tools/{train_seg.py,infer_seg.py,build_als_labels.py} | UNet-ResNet34 (torchvision ImageNet weights), 4 classes |
| Map layers | ROOT/tools/{build_map_layers.py,build_variant_layers.py,build_vector_layers.py} | variants seg/vec/imagenet/noml |
| UI | ROOT/ui/{server.py,run.sh,static/} | FastAPI + Leaflet, 127.0.0.1:8812; areas toronto_full, tum; batch, variants, GPU/CPU, NDT/2D refine, Street View |
| Public mirror | https://github.com/asafbigel/ortho-loc (local `~/projects/ortho-loc-publish`) | code + Munich demo only; no Boreas data |

- Venv: ROOT/.venv (python 3.12; torch/torchvision cu128, cv2, pyogrio). It reuses `~/projects/ground-to-airborne-lidar/.venv` site-packages via `.pth`. The system python lacks cv2.
- Weights: ROOT/data/toronto/seg_model.pt, 94 MB, sha256 `045d5c81a004a3f92246bddc6644c00f07db82897e93eb50a5e800d482cab6ca`. Train-only labels. Provenance: ROOT/results/model_provenance.json (`tools/verify_models.py`).
- Git: ROOT is **untracked** in research-lab (data ~25 GB gitignored).
- Hardware used: RTX 5060 8 GB (shared, often ~4 GB used by other services). Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and per-frame map crops on GPU (see tools/rank_analysis.py).
- Known issues:
  - CPU bf16 backward is unsupported (training on CPU must be fp32).
  - CPU×20 threads is slower than ×8 (oversubscription; unverified).
  - `cv2.warpAffine` dst→src needs WARP_INVERSE_MAP.

## CLI entry points (run from ROOT with .venv/bin/python)
- `tools/eval_loc.py --split val --variant seg --pos-err 20 --radius 30 --yaw-err 15 --yaw-range 20 --coarse 0.5,2,3,1,0 --fine 0.25,0.5,1,1,0 --rank sum --k 5 --device cuda --name <run>`: the 24 val / 256 train *prepared* queries (`--n 0` = all; `--area toronto_full` for the big map). Defaults differ from the tuned config, so pass coarse/fine/rank explicitly.
- **All 1779/969 frames** (the headline numbers): UI batch over the whole pool (`/api/batch`, area toronto_full) → `results/full_val_allframes_p20r30.json`, `train_src_p20r30.json`. `tools/eval_ndt.py`/`rank_analysis.py` re-use those priors and candidates.
- `tools/eval_ndt.py …` (FFT → NDT-3D), `tools/eval_2d.py …` (FFT → 2D dt/NDT; `--basin` for the convergence basin)
- `tools/threshold_curve.py`, `tools/rank_analysis.py` + `rank_summary.py`, `tools/check_bias.py`, `tools/check_relief.py`
- Offline rebuild: `build_ortho_local.py` → `build_als_labels.py` → `train_seg.py` → `infer_seg.py` → `build_map_layers.py`
- UI: `ui/run.sh` (add `--host 0.0.0.0` for LAN)
