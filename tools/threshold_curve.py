"""Success rate vs position threshold (yaw<5 deg / <10 deg) for FFT, offline field correction, 3D NDT, 2D dt. Val/train only."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import check_relief as CR

ROOT = Path(__file__).resolve().parents[1]
TH = [0.5, 1, 2, 3, 4, 5, 10]
ld = lambda n: {r["ts"]: r for r in json.loads((ROOT / f"results/{n}.json").read_text())["rows"] if "skip" not in r}
wrap = lambda a: abs((a + 180) % 360 - 180)
fd = dict(np.load(ROOT / "data/toronto_full/map2d/ortho_shift_field.npz"))
out = {}
for split, nb, nn, nr in (("val", "bias_val", "ndt_val_allframes", "r2d_val"), ("train", "bias_train", "ndt_train_cal", "r2d_train")):
    B, N, R = ld(nb), ld(nn), ld(nr)
    E = {}
    f = {t: np.array(r["fft"]) for t, r in B.items()}
    E["fft"] = {t: (np.hypot(*v), wrap(B[t]["fft_dyaw"])) for t, v in f.items()}
    def corr(t):
        D = CR.field_at(fd, *(np.array(B[t]["gt"][:2]) + f[t]))
        return f[t] - (D if D is not None else 0)
    E["fft+field"] = {t: (np.hypot(*corr(t)), wrap(B[t]["fft_dyaw"])) for t in B}
    E["ndt3d"] = {t: (r["ndt1"]["e"], wrap(r["ndt1"]["ey"])) for t, r in N.items() if "ndt1" in r}
    E["dt2d"] = {t: (r["als_flat_dt_o"]["e"], wrap(r["als_flat_dt_o"]["ey"])) for t, r in R.items() if "als_flat_dt_o" in r}
    res = {}
    for k, d in E.items():
        e = np.array([v[0] for v in d.values()]); y = np.array([v[1] for v in d.values()])
        res[k] = dict(n=len(e), y5={str(th): round(100 * float(((e < th) & (y < 5)).mean()), 1) for th in TH},
                      y10={str(th): round(100 * float(((e < th) & (y < 10)).mean()), 1) for th in TH},
                      pos_only={str(th): round(100 * float((e < th).mean()), 1) for th in TH})
    out[split] = res
(ROOT / "results/threshold_curve.json").write_text(json.dumps(out, indent=1))
for s, res in out.items():
    print("==", s)
    for m in ("y5", "y10", "pos_only"):
        print(" ", m, "  ".join(f"{th:>5}" for th in TH))
        for k, v in res.items():
            print(f"   {k:10s} n={v['n']:4d}", "  ".join(f"{v[m][str(th)]:5.1f}" for th in TH))
