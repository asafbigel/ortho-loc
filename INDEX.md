# Ortho-Loc: index of everything (one-stop)

Root: `~/projects/research-lab/experiments/ortho_loc/` (below, paths are relative to it unless absolute).
Summary in Hebrew: [SUMMARY_HE.md](SUMMARY_HE.md) · detailed README: [README_HE.md](README_HE.md) · skill: `~/projects/research-lab/skills/ortho-loc/SKILL.md` · knowledge pack: `~/projects/research-lab/knowledge/algorithms/ortho-loc/`.
Python: `.venv/bin/python` (py3.12; torch, torchvision, cv2 via `.pth` into `~/projects/ground-to-airborne-lidar/.venv`). Status: not committed to git (`git status` shows `experiments/ortho_loc/` untracked; `data/` is large and must stay out of git).

## Code
| Path | Role |
|---|---|
| `ortholoc/frames.py` | Toronto frame (UTM↔local), splits, `PREP`/`BOREAS`/`TOR` paths, bboxes |
| `ortholoc/scans.py` | `load_query(split, ts)` raw Boreas re-read with intensity + motion compensation |
| `ortholoc/tum.py` | Munich TUM-MLS loader (per-scan aligned dataset + frames.json) |
| `ortholoc/bev.py` | scan → BEV channels free/high/mark (R_MAX 40 m) |
| `ortholoc/match.py` | `MapLayers`, FFT correlation over yaw, `peaks` (NMS), `localize` (coarse→fine) |
| `ortholoc/ndt.py` | NDT-3D refine wrapper (ndt_multi), 2D dt / 2D-NDT refiners |
| `tools/download_toronto_ortho.py`, `build_ortho_local.py`, `check_alignment.py` | get ortho, warp to local frame, georef check |
| `tools/build_als_labels.py`, `train_seg.py`, `infer_seg.py`, `verify_models.py` | labels from ALS, UNet training, tiled inference, weights provenance |
| `tools/build_map_layers.py`, `build_variant_layers.py`, `build_vector_layers.py` | log-likelihood layers (seg/vec/imagenet/noml) |
| `tools/eval_loc.py`, `eval_ndt.py`, `eval_2d.py` | evaluation harnesses (FFT / +NDT / 2D refine) |
| `tools/check_bias.py`, `check_relief.py` | bias & relief study → shift field D (C-0152) |
| `tools/threshold_curve.py`, `rank_analysis.py`, `rank_summary.py` | success-vs-threshold, rank of GT in failures |
| `tools/download_dop20.py` | Munich DOP20 orthophoto |
| `tools/build_ui_assets.py`, `export_static_demo.py` | UI tiles, static GitHub-Pages demo |
| `tools/make_*_figs.py`, `build_deck_html.py`, `build_arch_doc.py`, `train_replay.py` | figures, deck, architecture doc |
| `ui/server.py`, `ui/run.sh`, `ui/static/{index.html,app.js,explorer.js,style.css}` | FastAPI+Leaflet UI, port 8812 (`ui/run.sh [--host 0.0.0.0]`) |

## Data (generated, gitignored; ~25 GB)
| Path | Content |
|---|---|
| `data/toronto/` (10 GB) | corridor: ortho `ortho_cot_ortho_2020_color_8cm.npy` (0.125 m), `als_labels_0p5.npz`, **`seg_model.pt`** (94 MB, sha256 `045d5c81a004a3f92246bddc6644c00f07db82897e93eb50a5e800d482cab6ca`), `seg_probs_0p25.npy`, `layers_{seg,vec}_{0p25,0p5,1p0}.npy`, `vector_layers_0p25.npz`, `scans/` cache, `seg_report.json` |
| `data/toronto_full/` (14 GB) | full route + ~1 km margin (25360×20240 px): ortho, seg probs, `layers_{seg,vec,imagenet,noml}_*`, `map2d/{als,ortho,orthob}.npz` (2D maps + distance fields), `map2d/ortho_shift_field.npz` (field D), `relief_cache.npz` |
| `data/tum/` (1.4 GB) | Munich: DOP20 `ortho_by_dop20c.npy`, seg probs, layers, `frames.json`, `scans/` |
| `data/ndt_cache/` | NDT grids |
| `runs_local/` | raw run logs/JSON |

## Source datasets (read-only)
- Boreas prepared Toronto (train/val maps, queries, reference): `/home/asafb2/Documents/ChatGPT/New project/research_continuation/approved_study_20261102/run/prepared/{train,val}/` (`PREP` in frames.py). **test is masked — never read.**
- Boreas raw: `~/datasets/BOREAS_PREPARED_2020-11-26/` (RAW_SEQUENCE/lidar, metadata/lidar_poses_original.csv).
- Motion-compensation code: `…/submission_audit_20261208/delivery/live/ground-to-airborne-lidar/src/lidar_study/boreas_prepare.py`.
- Toronto ortho 2020 (City of Toronto, OGL-Toronto) and vector topography: raw in `data/toronto/raw`, `data/toronto/vector`.
- Munich: `~/datasets/TUM_ALIGNED_DATASET_PER_SCAN`, `~/datasets/TUM_ALIGNED_BENCHMARK_V1/frames.json`, DOP20 (Bavaria open data) in `data/tum/raw`.

## Results (`results/`)
| File | What |
|---|---|
| `full_val_allframes_p20r30.json`, `train_src_p20r30.json`, `final_*` | FFT baseline (C-0146) |
| `variants_val_allframes_p20r30_seed0.json`, `val_{seg,vec}_p20r30.json`, `model_provenance.json` | model variants (C-0148) |
| `ndt_val_allframes.json`, `ndt_train_cal.json`, `ndt_t_*.json`, `ndt_val_fast.json` | NDT-3D refine (C-0149) |
| `r2d_val.json`, `r2d_train.json`, `r2d_basin.json`, `r2d_timing.json`, `r2d_tune.json` | 2D refine (C-0150) |
| `bias_*.json`, `relief_buildings.json`, `relief_correction.json` | bias / shift field (C-0147, C-0152) |
| `threshold_curve.json`, `rank_{val,train,summary}.json` | threshold curve, GT rank in failures |
| `resources_val_n40_seed1_seg.json` | GPU/CPU timing |
| `zeroshot_tum_vs_toronto_n400_seed1.json`, `tum_overlay_*.jpg` | Munich zero-shot |
| `seg_report.json` (in data/toronto), `train_replay/` | training metrics, replay |
| `presentation_ortho_loc.html` (36 slides), `architecture_seg_unet.html`, `report_ortho_loc.html`, `deck/`, `arch/` | documents |

## Lab records
- Hypothesis **H-0017** (`bin/lab hyp list`). Claims **C-0146, C-0147, C-0148, C-0149, C-0150, C-0152** (preliminary): `bin/lab claim list | grep -E "C-014[6-9]|C-015[02]"`.
- Work cards (`~/WORKSPACE-INDEX/work/items/`) + logs (`~/projects/research-lab/docs/ai-work/`):
  `20261216T075005Z-ortho-loc-1558718f` (main study) · `20261216T155500Z-ortho-loc-munich-145dbf7d` (Munich + UI) · `20261216T163500Z-ortho-loc-github-145dbf7d` (public repo) · `20261217T085613Z-ortho-deck-distance-1558718f` (deck) · `20261217T093500Z-ortho-loc-skill-1558718f` (this summary/skill).
- RESEARCH_MAP §11 row: Ortho-Loc UI (port 8812).

## Public / offline
- Public repo (all code + docs + Munich demo + `docs/lab/` records; no Boreas data/weights/test; full sync 2026-12-17, card `20261217T101500Z-ortho-loc-github-sync-d058e199`): https://github.com/asafbigel/ortho-loc · local clone `~/projects/ortho-loc-publish` · static demo https://asafbigel.github.io/ortho-loc/
- Offline copies: `~/offline-sync/research-lab/ortho-loc/`

- [20261221T123816Z-ortho-restart-bag-01a2989a](docs/ai-work/20261221T123816Z-ortho-restart-bag-01a2989a.md) · הפעלה מחדש וטעינת ROS מקומית
