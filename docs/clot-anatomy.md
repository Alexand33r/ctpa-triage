# Results: anatomy filter

Protocol: `docs/decisions/0005-clot-localization.md`, addendum written before any result.
Each fold's setting and threshold were chosen on that model's own validation scans. The
primary metric is the sensitivity per marked clot at 1 false positive per scan read off
the test fold's FROC curve; old is the unfiltered model. The operating point lists clots
found and false alarms per scan actually observed at the validation threshold.

| Fold | Setting | Old at 1 FP | New at 1 FP | Difference |
|---|---|---|---|---|
| 0 | margin 3 mm, weight 0 | 0.576 | 0.610 | +0.034 |
| 1 | margin 0 mm, weight 0 | 0.614 | 0.659 | +0.045 |
| 2 | margin 0 mm, weight 0 | 0.370 | 0.426 | +0.056 |
| 3 | margin 18 mm, weight 0.5 | 0.475 | 0.475 | +0.000 |
| 4 | margin 6 mm, weight 0 | 0.340 | 0.340 | +0.000 |

Mean paired difference at 1 FP per scan: +0.027; 3 of 5 folds improve.
- At 1 FP per scan: old 0.475, new 0.502.
- At 2 FP per scan: old 0.532, new 0.567.
- At 4 FP per scan: old 0.610, new 0.645.
- Operating point (old): found 144 of 317 clots, 1.25 false alarms per scan on average over folds.
- Operating point (new): found 155 of 317 clots, 1.19 false alarms per scan on average over folds.
- Dice of detected clots: old 0.346, new 0.346.
