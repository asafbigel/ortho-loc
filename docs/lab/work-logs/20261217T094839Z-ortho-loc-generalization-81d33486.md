# Log: 20261217T094839Z-ortho-loc-generalization-81d33486
Central card: [card](/home/asafb2/WORKSPACE-INDEX/work/items/20261217T094839Z-ortho-loc-generalization-81d33486.md)

- 2026-12-17T09:48Z: start. Read the ortho-loc card and impl, plus the previous zero-shot result (results/zeroshot_tum_vs_toronto_n400_seed1.json: Munich 3% / 81% gross). The user chose no downloads.

## 2026-12-17 — oracle layers + window evaluator
- `tools/build_oracle_layers.py` ran: Munich seg-vs-ALS IoU ground/low/bldg/tall = 0.42/0.05/0.43/0.35 (mIoU 0.31, structure 0.56, best shift ≤1 m); Toronto val 0.635/0.108/0.549/0.639 (mIoU 0.48), train mIoU 0.74 — reproduces earlier numbers. Outputs `data/<area>/{seg_vs_als_iou.json,layers_als_*.npy,preview_als_labels.jpg}`.
- `tools/eval_window.py`: memory-bounded GPU sweep (map on CPU, window to GPU, running max over yaw). `--check` asserts coarse best == match.search at R≤50 (passed, n=10).
- Live job: `tools/run_window_sweeps.sh` → `runs_local/window_sweeps.log`, outputs `runs_local/win_*.json`.
