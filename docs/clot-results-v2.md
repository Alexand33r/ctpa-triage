# Results: clot localization on CAD-PE

Design: `docs/decisions/0005-clot-localization.md`. This is localization on scans that
almost all contain emboli (89 of 91; two have empty reference masks), not triage.
The mean and sample standard deviation are over the 5 test folds. No scan is shown here.

## FROC curve values (not an operating point)

Each value is read off a fold's own FROC curve, so it flatters the model:
curve value, threshold chosen on the test fold.
The operating-point section below is the result to quote.

| Method | Sensitivity at 1 FP/scan | Sensitivity at 2 FP/scan | Sensitivity at 4 FP/scan | Dice of detected clots | Dice, missed counted as 0 |
|---|---|---|---|---|---|
| 3D U-Net (5 folds) | 0.48 ± 0.12 | 0.53 ± 0.13 | 0.61 ± 0.11 | 0.35 ± 0.04 | 0.24 ± 0.04 |
| Intensity rule (5 folds) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.01 ± 0.00 |

Dice of detected clots is computed over the clots the model touches at logit 0 only.
The last column counts every marked clot, with 0 for a clot not detected.

## Operating point and failure analysis: 3D U-Net

Each fold's threshold is set on that model's own validation scans to allow 1 false positive per scan there, then applied to its test scans. Found 144 of 317 marked clots with 113 false alarms over 91 scans (1.24 per scan). A clot is found when any candidate overlaps it by at least one voxel of the 1.5 mm grid. A false alarm is a candidate that overlaps no marked clot.
Stricter rule: 139 of 317 clots are found when one candidate must cover at least 10% of the clot's voxels.

| Group | Found | Clots | Sensitivity |
|---|---|---|---|
| small (below 165 mm3) | 21 | 106 | 0.20 |
| medium (165 to 1,003 mm3) | 33 | 105 | 0.31 |
| large (above 1,003 mm3) | 90 | 106 | 0.85 |
| near the chest centre | 104 | 160 | 0.65 |
| far from the chest centre | 40 | 157 | 0.25 |

## Operating point: Intensity rule

No validation results exist for this method, so no operating point is reported.
