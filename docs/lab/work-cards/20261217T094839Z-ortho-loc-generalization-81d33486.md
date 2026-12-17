# Ortho-Loc: generalization (Munich + diagnosis) and large search windows (≥100 m)

- **ID:** 20261217T094839Z-ortho-loc-generalization-81d33486
- **Status:** in_progress
- **Owner:** Copilot App / 81d33486
- **Started:** 2026-12-17T09:48:39Z
- **Updated:** 2026-12-17T09:48:39Z
- **Areas:** /home/asafb2/projects/research-lab/experiments/ortho_loc
- **Local log:** [log](/home/asafb2/projects/research-lab/docs/ai-work/20261217T094839Z-ortho-loc-generalization-81d33486.md)

## Goal and scope
User request: "Now run tests on Munich and show how well our training generalizes. Also test it on other data. Use the GPU so it's as fast as possible. Also test larger tiles, 100 m and more, to understand how far it locks on."
User decision (ask_user): **no downloads**, local data only. That means Munich (TUM-MLS-2016 + DOP20) and Toronto val/train. No test.

## Plan
1. New tool `tools/eval_window.py` (GPU): memory-efficient FFT search for large windows (running max over yaw), peaks, fine stage, sum ranking.
2. Search-radius sweep from 30 m up to the whole map, on Toronto val and Munich.
3. Munich diagnosis: Bavaria ALS labels in the TUM frame → seg IoU + oracle (ALS) layers. This tells whether the failure is the training or the matcher/ortho.
4. Summary, README/SUMMARY/knowledge updates, proposed claims, offline copy.

## Progress
- 2026-12-17T09:48Z: card opened.

## Active jobs
None.

- 2026-12-17 live job: `experiments/ortho_loc/tools/run_window_sweeps.sh` (async, this session) → `runs_local/window_sweeps.log`, `runs_local/win_*.json`; ~2.5 h on GPU. Oracle IoU done (Munich mIoU 0.31 vs Toronto val 0.48).
