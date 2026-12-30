# Results: clot localization on CAD-PE

Design: `docs/decisions/0005-clot-localization.md`. This is localization on scans that
almost all contain emboli (89 of 91; two have empty reference masks), not triage.
Values are the mean and standard deviation over the 5 test folds. No scan is shown here.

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
