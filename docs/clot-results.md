# Results: clot localization on CAD-PE

Design: `docs/decisions/0005-clot-localization.md`. This is localization on scans that
almost all contain emboli (89 of 91; two have empty reference masks), not triage.
No scan is shown here. These are the results of model version 1.

## Correction (2026-12-30)
This page first reported sensitivity 0.52 at 1 false positive per scan. In that number each
fold's score threshold was chosen on the same test fold it was scored on, which flatters the
result. The honest version sets each fold's threshold on the other four folds and counts what
is actually observed:

| Method | Clots found | Sensitivity | False alarms per scan observed |
|---|---|---|---|
| 3D U-Net v1 (5 folds pooled) | 95 of 317 | 0.30 | 1.08 (98 alarms on 91 scans) |

Across folds the false alarms ranged from 0.00 to 2.61 per scan, because the five models have
different score scales. The intensity rule finds 0 clots. Command: the saved results in
`results/model/fold*.json` re-scored with thresholds from the other folds
(`ctpa_triage.clot.froc.threshold_at`). A corrected model (version 2, new output layer) is in
training; its numbers will replace these once its test folds are scored.

## Failure analysis: 3D U-Net

Clots found at the operating point above (thresholds from the other folds, pooled over all folds, 317 clots).

| Group | Found | Clots | Sensitivity |
|---|---|---|---|
| small (below 165 mm3) | 15 | 106 | 0.14 |
| medium (165 to 1,003 mm3) | 19 | 105 | 0.18 |
| large (above 1,003 mm3) | 61 | 106 | 0.58 |
| central | 70 | 160 | 0.44 |
| peripheral | 25 | 157 | 0.16 |

## Failure analysis: Intensity rule

Clots found at the operating point above (thresholds from the other folds, pooled over all folds, 317 clots).

| Group | Found | Clots | Sensitivity |
|---|---|---|---|
| small (below 165 mm3) | 0 | 106 | 0.00 |
| medium (165 to 1,003 mm3) | 0 | 105 | 0.00 |
| large (above 1,003 mm3) | 0 | 106 | 0.00 |
| central | 0 | 160 | 0.00 |
| peripheral | 0 | 157 | 0.00 |
