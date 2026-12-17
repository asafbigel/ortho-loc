---
algo: ortho-loc
aliases: [Ortho-Loc, "orthophoto localization", "aerial-image LiDAR localization", "ortho FFT BEV matching", ortho_loc]
family: hybrid (learned offline map + classical runtime matcher)
papers: {related: [aerial-imagery-lidar-loc], ours: experiments/ortho_loc/SUMMARY_HE.md}
status: draft
updated: 2026-12-17
---
# Ortho-Loc: ground LiDAR scan → aerial orthophoto (3DoF)
## In one paragraph
Ortho-Loc localizes a single ground LiDAR scan (x, y, yaw; roll/pitch from IMU) against an **aerial RGB orthophoto** instead of an ALS point cloud. Offline, a UNet-ResNet34 segments the photo into P(ground/low/building/tall) and converts it to two log-likelihood layers (L_free, L_high) at 1/0.5/0.25 m. At runtime, the scan becomes a 2-channel BEV (free ground / high structure, r=40 m) and is matched by **FFT cross-correlation over all yaws in the prior**: coarse 0.5 m/2°, then top-5 refined at 0.25 m/0.5°. Optional cheap refiners: an offline ortho **shift field D** (≈0 ms), a 2D distance-field Gauss-Newton refine against a 2D ALS map (2.3 ms), or NDT-3D (144 ms). It is our own design (lab study H-0017); the closest literature is Vora et al. 2020, who match LiDAR ground reflectivity to grayscale aerial imagery with NMI over 3DoF inside a tracking loop [lit: paper:aerial-imagery-lidar-loc:p3]. Ortho-Loc is single-shot (no tracking) and uses geometry classes, not reflectivity.

## Core idea and math
- Map layers: `L_free = log(0.05 + clip(1 − p_bld − p_tall))`, `L_high = log(0.05 + clip(maxfilt7(p_bld) + p_tall))`. Invalid cells get the median. [ours: C-0146]
- Scan BEV channels S_c are normalized so Σ = 1000. The score of pose (t, θ) is `Σ_c w_c · Σ_u S_c^θ(u) · L_c(u + t)`: a correlation, computed for all t at once by FFT for each θ. Weights are (free, high, mark) = (3, 1, 0) coarse and (1, 1, 0) fine. Final rank = coarse + fine score.
- 2D refine (C-0150): truncated distance field d(x) to "structure" cells (5 m cap, 0.25 m, float16). Minimize Σ ρ_Cauchy(d(R_θ p + t)) by Gauss-Newton with bilinear d and ∇d, σ 0.3 → 0.15 m, gate 1 m, 15 iterations. This is a likelihood field (Thrun) [unverified: no paper page in corpus].
- Shift field D (C-0152): ortho-vs-ALS structure offset in 60 m windows on a 20 m grid. It is added to the FFT pose.

## Architecture / pipeline
OFFLINE (GPU, minutes): ortho warp to local frame → ALS-derived labels (train only) → UNet fine-tune (2500 steps, 318 s) → tiled inference (Hann) → layers (18 s) → [D field, 2D map + DT].
RUNTIME (per scan): level (IMU) → BEV (14–27 ms) → FFT coarse (≈307k hypotheses for 60×60 m × 21 yaws) → NMS 8 m, top-5 → fine (25×25×13 each) → [D / dt-2D / NDT].
Learned: only the segmentation. Everything at runtime is classical and deterministic.

## Parameters that matter
| param | effect | ours | source |
|---|---|---|---|
| prior pos / yaw | search size; gross rate | ±20 m / ±15° (radius 30, range ±20°) | C-0146 |
| coarse res / yaw step | speed vs basin | 0.5 m / 2° (1 m same accuracy) | C-0146/C-0148 |
| weights free:high | gross vs precision | coarse 3:1, fine 1:1; mark 0 | C-0148 |
| top-K, NMS | recall of the true peak | K=5, NMS 8 m (GT in top-3 coarse peaks 86% val) | rank_summary.json |
| dt σ / gate / iters | basin vs precision | 0.3→0.15 m / 1 m / 15 | C-0150 |
| map for refine | precision ceiling | ALS-2D ≫ ortho-only | C-0150 |

## Assumptions & failure modes
- [ours: C-0146] Gross failures (>5 m) are about 22% on val and cluster by drive segment (11/16/38%). Typical failure: yaw about 20° off, slid along the street. The FFT margin is **not** a confidence signal.
- [ours: C-0147, C-0152] Sub-metre bias comes from the ortho's own smooth local warp (r 0.84 per frame), not from building height. GT ≈ ALS up to datum (+0.37, −0.07) m.
- [ours: C-0148] Road-marking intensity channel hurts (grass is bright). City vector layers have coverage holes and add no gain. ImageNet-frozen features give 0%: **fine-tuning is essential**.
- [ours: C-0150] Ortho-only 2D map cannot refine (roof edges ≠ walls). No refiner fixes gross. Picking among 5 candidates by NDT or dt cost hurts (cf. C-0035).
- Munich zero-shot (TUM-MLS + DOP20): 3% <1 m, 81% gross, even with the prior at GT, i.e. a domain shift. Systematic yaw −2.5…−4°. GT is grade-C INS [preliminary, results/zeroshot_tum_vs_toronto_n400_seed1.json; no claim yet].
- Segmentation overfits: val IoU 0.63/0.11/0.55/0.63 vs train 0.89/0.33/0.96/0.79. Train area is industrial, val residential.

## Our experience (val = 1779 frames, success <1 m/5°)
- FFT only: 44.5% (<2 m 74.5%, gross 21.9%, median 1.10 m), 12 ms GPU / 357 ms CPU×1. train 74.7%. [ours: C-0146]
- + D field: 70.2%. + dt-2D (ALS-2D): 75.8%. + NDT-3D: 73.5%. At a 3–4 m threshold all are about 76% (train about 91%). [ours: C-0149, C-0150, C-0152; results/threshold_curve.json]
- NDT score as confidence: AUC 0.93; a train threshold keeps 86% of val at 13.7% gross. [ours: C-0149]
- Oracle over top-3 coarse peaks: 86% val / 94% train, so tracking or a PF is the obvious next lever. [results/rank_summary.json]
- split_exposure: train/val only. Test masked in ortho and never read.

## Implementations we have → impl.md
## Open questions → open_questions.md (top 3)
1. Can multi-hypothesis tracking or a PF over top-3 peaks recover the 22% gross? [hyp: H-0017]
2. Why does Munich fail (seg domain shift vs DOP20 not true-ortho vs yaw/GT)? Does a small fine-tune fix it?
3. How far does single-shot FFT hold as the search window grows (≥100 m, global)?
