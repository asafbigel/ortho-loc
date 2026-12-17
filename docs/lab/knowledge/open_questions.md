# Ortho-Loc open questions

All under hypothesis **H-0017** unless noted. Before starting one, run `bin/lab query "<topic>"` and `bin/lab claim list --outcome negative`. If a question is new, register it with `bin/lab hyp add --study R3`.

## Gross failures (biggest lever)
1. **Multi-hypothesis / tracking.** The GT is a coarse local peak in 56% of failures, and the oracle top-3 gives 86% val / 94% train (results/rank_summary.json).
   - Does a PF or MHT over top-3 peaks along the drive recover most of the 22% gross?
   - pf-lab (`~/projects/lidar-pf-lab`) is a candidate host.
2. **Confidence without ALS.** The FFT margin fails. The NDT-vs-ALS score works (AUC 0.93) but needs ALS.
   - Can a map-only score (dt cost on the ortho map, peak shape, top-1/top-3 ratio) flag failures?
3. **Why yaw ≈ 20° errors along streets?** Street-canyon symmetry. Would a wider yaw step at coarse, or adding a mark/curb channel, break it?

## Generalization
4. **Munich zero-shot failure** (3% <1 m, 81% gross, even with the prior at GT). Diagnose in stages:
   - (a) seg quality vs Munich ALS / CityGML;
   - (b) DOP20 is not true-ortho → building lean; test with Bavaria TrueDOP / DSM;
   - (c) yaw from driving direction and grade-C INS GT;
   - (d) 2016 scan vs newer photo.
   Then try a small fine-tune on Munich train.
5. **Stronger / generic segmenter** (SegFormer, SAM-based, OSM-supervised) to reduce the val IoU gap and the Munich shift.
   - No ALS labels would be needed if OSM or building footprints suffice.
6. **Other data:** WHU / CS-Wild-Places / other cities in `~/WORKSPACE-INDEX` (not inspected yet).

## Search scale (pending user request)
7. **Large windows (≥100 m … global).**
   - How do <1 m, <2 m and gross change with prior radius 50/100/200 m and full yaw?
   - How do memory and time scale on the GPU (FFT size ∝ window)?
   - Earlier datapoint: prior 40 m/360° on 24 val queries still 9/24 at <1 m.

## Precision
8. **Offline calibration without ALS.** The D field needs ALS. Can it come from a few GNSS-RTK drives, or from self-consistency across drives?
9. **Curb / road-edge class** in the segmentation for lateral precision; markings failed because of grass intensity (C-0148).
10. **Ortho-only refinement** fails (48.5%). Would a wall-footprint estimate (roof edge shifted by the predicted lean) fix it?

## Engineering
11. CPU-only runtime below 100 ms: fewer yaws, 1 m coarse, single precision FFT sizes, a C++ path.
12. Commit `experiments/ortho_loc` code (not data) to research-lab git, with model sha256.
