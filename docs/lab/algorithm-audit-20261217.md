# Algorithm correctness audit — 2026-12-17

Reviewed baseline: `d36d815efc189c0a3fa57bcb6b3b3d36b1596077`. Scope: static review of FFT/BEV, NDT,
2D refinement, map layers, segmentation, data loaders, evaluation and
server scoring. This is a partial audit, not a certification or a rerun
of the published experiments.

## Proposed changes

- Rotation: bilinear grid sampling does not preserve discrete mass; for
  a constant negative layer the original implementation can prefer a yaw
  solely because it loses mass. A synthetic 160x160 single-cell example
  produced masses 1000.008, 953.335, 936.091, 1000.008 at 0, 22.5,
  45, 90 degrees respectively. Rescale nonempty rotated channels to the
  original mass after interpolation (retaining the sparse-channel cap).
  Assumes the intended circular scan support; it does not reconstruct
  clipped square-corner content. This affects every scoring caller,
  including window sweeps and server single-pose scoring.
- Single-stage rank=sum counted the same coarse score twice; use it once.
- Window-sweep priors: the code sampled independent unit draws per radius,
  contradicting the nested-prior comment. Share the draw across radii
  per frame; prior yaw is then identical as well.
- Training: odd image crop starts misalign 2x2 pooled logits and the
  half-resolution labels by half a label cell. Snap starts to even indices.
- 3D NDT: empty voxel levels should return no support rather than indexing
  an empty array; refinement leaves the initial transform unchanged.

## What is supported

Direct synthetic CPU reproduction of the original FFT expression versus
direct cross-correlation on random 2-channel data gave maximum absolute
difference 9.54e-6. The valid FFT crop and the positive-yaw convention
are consistent with the stated north-up coordinate frame. This is not a
complete end-to-end map/scan alignment test. The 3D NDT update is a
positive-semidefinite weighted Gauss-Newton approximation, not the exact
Newton Hessian; its gradient and rotation convention look consistent.
The 2D distance-field Jacobian is consistent with the world coordinate
convention, subject to independent finite-difference tests.

## Open findings / merge gates

1. **Re-run all affected benchmarks before trusting headline numbers.**
   Rotation changes scoring, window sweeps change priors, crop alignment
   requires retraining. Existing static JSON/site artifacts are baseline
   outputs, not outputs of this patch. Do not silently mix generations.
2. **Invalid map coverage and confidence:** neutral-filled cells contribute
   to the score without an explicit observed-support constraint. An
   all-zero or weak BEV, uniform map, or partial overlap may yield a
   plausible-looking pose without evidence. Add coverage gating and a
   no-localization result; calibrate on independent data.
3. **NMS:** equality to max-pooling admits all tied plateau cells, including
   neighboring cells within the claimed suppression radius. Design a
   shared deterministic suppression rule for match.py and eval_window.py
   and re-evaluate candidate recall.
4. **Prior semantics:** the square prior is quantized to the map grid;
   fine refinement can leave the coarse prior; search_many includes both
   endpoints on a full circle unlike search. Define whether the prior is
   a hard constraint and cover off-grid, zero-range and full-circle cases.
5. **Boreas reproducibility:** scans.py::raw_scan imports read_scan from
   lidar_study.boreas_prepare unconditionally even though the vendored
   fallback only implements Trajectory. Verify the exact binary format
   and filtering with upstream before vendoring the missing reader.
   Toronto data and weights are intentionally not published, so a fresh
   clone cannot reproduce these runs.
6. **Split isolation:** train labels use a DTM constructed from train+val
   ground, and train crops can include val imagery (although val labels
   are ignored). Strict inductive train-only evaluation needs separate
   DTM construction and spatial input guards. Val was also used for
   tuning, so report it as development performance, not a held-out test.
   No held-out test was accessed in this audit.
7. **Munich:** yaw is derived from driving direction and the scan is already
   INS-georeferenced. This is a useful exploratory map-alignment benchmark,
   not independent high-accuracy sensor pose ground truth. Separate
   domain shift, map registration, and pose-reference uncertainty.
8. **2D/3D refiners:** ALS-assisted refinements have a different map
   modality from ortho-only matching. Keep their results separately
   labeled. Check empty 2D grids and gated-out points, step acceptance,
   numeric Jacobians, convergence and observability.
9. **CI:** baseline has Pages deployment only. Run the added CPU synthetic
   tests with `python -m unittest discover -s tests -v`. Require real
   Munich smoke tests, direct FFT parity, synthetic pose recovery,
   independent evaluation and UI checks before merge/release.

## Verification status

Independent synthetic reproductions of the original scoring behavior and
FFT expression were executed on CPU. The actual repository checkout,
training, GPU timings, UI and real datasets were not executed in this
audit environment. Regression tests are added for execution on a checkout;
no claim is made that the entire suite or the full benchmark has passed.
