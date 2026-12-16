"""Summarise results/rank_<split>.json: rank of the true pose among candidates when the top-1 is wrong."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
out = {}
for split in ("val", "train"):
    R = json.loads((ROOT / f"results/rank_{split}.json").read_text())["rows"]
    ok = np.array([np.hypot(*r["top"][0][:2]) < 2 and r["top"][0][2] < 5 for r in R])
    F = [r for r, o in zip(R, ok) if not o]
    def dist(key, rows, bins=(1, 2, 3, 5, 10, 30, 200)):
        v = [r[key] for r in rows]
        d = {}
        prev = 0
        for b in bins:
            d[f"{prev + 1}-{b}" if b - prev > 1 else str(b)] = round(100 * sum(1 for x in v if x is not None and prev < x <= b) / len(v), 1)
            prev = b
        d["none"] = round(100 * sum(1 for x in v if x is None) / len(v), 1)
        return d
    gap = [(r["s_best"] - r["s_gt1m"]) / abs(r["s_best"]) for r in F if r["s_gt1m"] is not None]
    gap_ok = [(r["s_best"] - r["s_gt1m"]) / abs(r["s_best"]) for r, o in zip(R, ok) if o and r["s_gt1m"] is not None]
    top1 = np.array([[np.hypot(*r["top"][0][:2]), r["top"][0][2]] for r in F])
    o = dict(n=len(R), top1_ok=round(100 * ok.mean(), 1), n_fail=len(F),
             gt_in_window_fail=round(100 * np.mean([r["gt_in_window"] for r in F]), 1),
             fin_rank_fail=dist("fin_rank", F), n_fin_median=float(np.median([r["n_fin"] for r in R])),
             peak3_rank_fail=dist("peak3_rank", F), n_peaks3_median=float(np.median([r["n_peaks3"] for r in R])),
             cell_rank_fail_pct=[round(float(x), 1) for x in np.percentile([100 * r["cell_rank"] / r["n_cells"] for r in F if r["cell_rank"]], [25, 50, 75])],
             cell_rank_ok_pct=[round(float(x), 2) for x in np.percentile([100 * r["cell_rank"] / r["n_cells"] for r, k in zip(R, ok) if k and r["cell_rank"]], [25, 50, 75])],
             rel_gap_fail_median=round(float(np.median(gap)), 3), rel_gap_ok_median=round(float(np.median(gap_ok)), 3),
             fail_top1_err_m_med=round(float(np.median(top1[:, 0])), 1), fail_top1_yaw_med=round(float(np.median(top1[:, 1])), 1),
             topk_oracle={str(k): round(100 * np.mean([o or (r["fin_rank"] is not None and r["fin_rank"] <= k) for r, o in zip(R, ok)]), 1) for k in (1, 2, 3, 5, 10, 30)},
             peak3_oracle={str(k): round(100 * np.mean([o or (r["peak3_rank"] is not None and r["peak3_rank"] <= k) for r, o in zip(R, ok)]), 1) for k in (1, 3, 5, 10, 30, 100, 200)})
    out[split] = o
(ROOT / "results/rank_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
