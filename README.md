# Ortho-Loc — localising a ground LiDAR scan on an aerial photo

**Live demo (static, precomputed): https://asafbigel.github.io/ortho-loc/**  
**Live explorer with a real server:** open this repo in GitHub Codespaces (button below), it starts automatically on port 8812.

[![Open in Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/asafbigel/ortho-loc?quickstart=1)

Pipeline: offline UNet segmentation of the aerial image (free / high / mark layers) → run-time FFT matcher over (x, y, yaw) inside a prior (GPU ≈ 18 ms) → optional NDT / 2D refinement.
The explorer shows every stage (scan BEV, map layers, coarse heatmap, candidates, refinement, score and error vs GT). The heatmap and score grid are always centred on the **hypothesis (prior)**, not on the GT.

## What is in this repo
| path | content |
|---|---|
| `ortholoc/`, `tools/`, `ui/` | code (matcher, BEV, NDT / 2D refiners, segmentation tools, evaluation, figures, explorer server + Leaflet client). `ortholoc/boreas_traj.py` vendors the Boreas trajectory/motion-compensation class so the repo is self-contained |
| `README_HE.md` | full documentation (Hebrew): results, UI guide, model variants, resources, Street View, zero-shot Munich |
| `SUMMARY_HE.md`, `INDEX.md` | full Hebrew summary of the algorithm/experiments/results; index of every file, dataset path, result and lab record |
| `results/` | all result JSONs, figures, the 36-slide Hebrew presentation (`presentation_ortho_loc.html`), the segmentation-UNet architecture doc (`architecture_seg_unet.html`), report, `deck/`, `arch/`, `train_replay/` |
| `runs_local/` | raw run outputs/logs |
| `docs/lab/` | research-lab records: knowledge pack (card / impl / open questions), agent skill, claims C-0146…C-0152 + hypothesis H-0017, work cards and logs of every Ortho-Loc session, paper metadata |
| `data/tum/` | Munich area: map layers, tiles, georeference, **16 scans** (the live demo works on these) |
| `site/` | static demo published by GitHub Pages (16 scans per area × 5×5 prior grid, precomputed with `tools/export_static_demo.py`) |

## Two ways to try it online
1. **Static demo (Pages)** – instant, no server. Pick area (Toronto / Munich) and one of 16 scans, drag the hypothesis: it snaps to the nearest precomputed grid point (10 m step around GT) and shows that point's heatmap, candidates and error. Batch, live score and model/resource switches need a server.
2. **Codespaces** – `./run_live.sh` runs the real FastAPI server on CPU (≈0.6 s per localisation) for the Munich area: free dragging, any prior/radius/yaw range, Street View, etc.

Locally: `pip install -r requirements-live.txt && ./run_live.sh` → http://127.0.0.1:8812/?area=tum

## What is NOT published
- Boreas (Toronto) LiDAR scans, the trained Toronto model weights (94 MB) and the Toronto test split. The Toronto part of the static demo contains only precomputed val outputs; the held-out test region is never exposed.
- Raw TUM point clouds (only 16 pre-cropped scans).

## Data, licences and caveats
- Munich imagery: Bavaria DOP20 (© Bayerische Vermessungsverwaltung, CC BY 4.0). Toronto imagery: City of Toronto 2020 (Open Government Licence – Toronto).
- TUM-MLS-2016 LiDAR (CC BY-NC-SA 4.0 upstream): only 16 derived, cropped scans, for non-commercial research use. Boreas: see the Boreas dataset terms.
- **Munich is zero-shot**: the Toronto-trained model was applied without any training/tuning on Munich; it generalises poorly (<1 m: 3 % vs 44.5 % in Toronto) and the TUM ground truth is grade C (INS georeference), so numbers are exploratory – see `README_HE.md`.
- Street View is opened via Google Maps links/embed (needs internet; Google terms apply).
