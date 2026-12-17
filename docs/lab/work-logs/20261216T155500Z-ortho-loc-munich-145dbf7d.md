# Ortho-Loc — אזור מינכן/TUM (zero-shot)

- Status: in_progress · Owner: Copilot / 145dbf7d · Card: /home/asafb2/WORKSPACE-INDEX/work/items/20261216T155500Z-ortho-loc-munich-145dbf7d.md
- 2026-12-16T15:55Z: נפתח. המטרה היא בחירת אזור בממשק והרצת TUM בלי אימון. DOP20 (CC BY 4.0) נכלל באישור ההורדות המקורי של המשימה.

## 2026-12-16T16:04Z — done
- Munich (TUM-MLS-2016 + DOP20) added as a zero-shot area in the UI (`?area=tum`), using the Toronto model as is, with no training.
- Results in `results/zeroshot_tum_vs_toronto_n400_seed1.json` (sha256 20aceaa9…):
  - TUM: <1m 3%, median 9.5 m.
  - Toronto: 44.5%, median 1.07 m.
  - An oracle prior does not help on TUM, which points to a map/score domain shift rather than search.
- CDP check: the TUM and Toronto pages load with 0 JS errors, and Toronto still shows the test polygon.
- README section updated; offline copy made.
- Open, not tested: the yaw bias of −2.5…−4°. Hypothesis: DOP relief displacement.
