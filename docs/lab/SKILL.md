---
name: ortho-loc
description: Ortho-Loc (aerial orthophoto UNet segmentation → FFT BEV correlation over yaw → optional shift-field / 2D distance-field / NDT refine) expert knowledge for localizing Boreas/TUM ground LiDAR scans against aerial imagery; use for its pipeline, parameters, results (Toronto val/train, Munich zero-shot), code/data locations and open research directions.
---
# Ortho-Loc expert
Load first: `knowledge/algorithms/ortho-loc/card.md`. On demand: `impl.md` (code, venv, weights sha256, CLI), `open_questions.md`.
Full Hebrew summary with all tables: `experiments/ortho_loc/SUMMARY_HE.md`. Every path in one place: `experiments/ortho_loc/INDEX.md`. Detailed log/README: `experiments/ortho_loc/README_HE.md`.

## Use when
- Questions about localizing a ground scan on an aerial photo, the ortho segmentation, the FFT matcher, its refiners or the Ortho-Loc UI (port 8812).
- Planning new Ortho-Loc experiments (gross failures, Munich generalization, large search windows, confidence).

## Pitfalls
- Train/val only. Test is masked in the ortho and must never be read (lab rule 6).
- Success = <1 m/5° vs Boreas GT. GT ≈ ALS up to a datum of about (+0.37, −0.07) m. Sub-metre FFT error comes from the ortho's own warp (C-0152), not the matcher.
- Refiners (D, dt-2D, NDT) do not fix gross (~22%). At 3–4 m all methods are about 76% val.
- Do not pick among candidates by NDT/dt cost: it hurt on train (C-0149/C-0150).
- `noml` and `imagenet` variants give 0%. `noml` has no coverage in val, so that result is meaningless.
- Munich GT is grade-C INS, with yaw from the driving direction. Zero-shot results there are preliminary, with no claim.
- The GPU is shared (8 GB). Crop maps per frame and use expandable_segments.
- `experiments/ortho_loc` is untracked in git, and `data/` is about 25 GB.

## Commands
- `bin/lab claim list | grep -E "C-014[6-9]|C-015[02]"` · `bin/lab hyp list` (H-0017) · `bin/lab paper show aerial-imagery-lidar-loc --page 3`
- `cd experiments/ortho_loc && .venv/bin/python tools/eval_loc.py --split val …` (tuned flags in impl.md; all-frames runs go via UI batch)
- UI: `experiments/ortho_loc/ui/run.sh` → http://127.0.0.1:8812
