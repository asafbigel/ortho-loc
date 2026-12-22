"""Markdown tables from runs_local/sem_*.json (eval_semantic outputs)."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "runs_local"
def load(names):
    S = {}
    for n in names:
        p = R / f"{n}.json"
        if p.exists():
            S.update(json.loads(p.read_text())["summary"])
    return S
def pct(x): return "–" if x is None else f"{100*x:.1f}%"
def f2(x, u=""): return "–" if x is None else f"{x:.2f}{u}"
def table(S, title):
    print(f"\n#### {title}\n")
    print("| config | ok<1m/5° | ok<2m | gross>5m | median err | top5 | t_seg | t_match | GPU seg MB | GPU match MB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, v in S.items():
        print(f"| {k} | {pct(v['ok_1m5'])} | {pct(v['ok_2m5'])} | {pct(v['gross_gt5m'])} | {f2(v['median_err_m'],' m')} | "
              f"{pct(v.get('gt_in_top5'))} | {f2(v.get('t_seg_s'),' s')} | {f2(v.get('t_match_s'),' s')} | "
              f"{v.get('gpu_peak_seg_mb',0):.0f} | {v.get('gpu_peak_match_mb',0):.0f} |")
table(load(["sem_tum_n400", "sem_tum_n400_hybrid"]), "Munich (TUM) n=400, zero-shot, XYZ-only")
table(load(["sem_tor_val_n500_losc", "sem_tor_val_n500_all"]), "Toronto val n=500")
