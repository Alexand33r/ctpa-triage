# Results: clot localization on CAD-PE

Design: `docs/decisions/0005-clot-localization.md`. This is localization on scans that
all contain emboli (two scans have empty reference masks), not triage. Values are the
mean and standard deviation over the 5 test folds. No scan is published here.

| Method | Sensitivity at 1 FP/scan | Sensitivity at 2 FP/scan | Sensitivity at 4 FP/scan | Dice of detected clots |
|---|---|---|---|---|
| 3D U-Net (5 folds) | 0.52 ± 0.11 | 0.56 ± 0.11 | 0.62 ± 0.08 | 0.14 ± 0.07 |
| Intensity rule (5 folds) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |

## Failure analysis: 3D U-Net

Clots found at the score threshold that allows 2 false positives per scan (pooled over all folds, 317 clots).

| Group | Found | Clots | Sensitivity |
|---|---|---|---|
| small (below 165 mm3) | 30 | 106 | 0.28 |
| medium (165 to 1,003 mm3) | 40 | 105 | 0.38 |
| large (above 1,003 mm3) | 99 | 106 | 0.93 |
| central | 115 | 160 | 0.72 |
| peripheral | 54 | 157 | 0.34 |

## Failure analysis: Intensity rule

Clots found at the score threshold that allows 2 false positives per scan (pooled over all folds, 317 clots).

| Group | Found | Clots | Sensitivity |
|---|---|---|---|
| small (below 165 mm3) | 0 | 106 | 0.00 |
| medium (165 to 1,003 mm3) | 0 | 105 | 0.00 |
| large (above 1,003 mm3) | 0 | 106 | 0.00 |
| central | 0 | 160 | 0.00 |
| peripheral | 0 | 157 | 0.00 |

## Reading the numbers

- Detection rule: a marked clot counts as found when a candidate overlaps it by at least one
  voxel, on the 1.5 mm model grid. Five of the 317 clots vanished in resampling and count as
  missed. Two scans have empty reference masks and can only add false positives.
- The U-Net finds about half of the clots at one false positive per scan, and almost all large
  ones (0.93) but few small ones (0.28). Peripheral clots are found far less often (0.34) than
  central ones (0.72).
- The Dice of detected clots is low (0.14): the model marks where a clot is, but its outlines
  are loose. Treat it as a locator, not a measurement tool.
- The intensity rule finds nothing at two or fewer false positives per scan. It raises many
  candidates per scan (every contrast-filled heart chamber boundary looks like a defect), so no
  score threshold gives it a usable operating point. It is a floor, not a competitor.
- Trained on about 55 scans per fold, scored on held-out scans of each fold. The weights of
  every fold's model are published on a GitHub Release with CAD-PE attribution.
