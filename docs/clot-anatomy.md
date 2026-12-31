# Results: anatomy filter

Protocol: `docs/decisions/0005-clot-localization.md`, addendum written before any result.
Each fold's setting and threshold were chosen on that model's own validation scans. The
primary metric is the sensitivity per marked clot at 1 false positive per scan read off
the test fold's FROC curve; old is the unfiltered model. The operating point lists clots
found and false alarms per scan actually observed at the validation threshold.

| Fold | Setting | Old at 1 FP | New at 1 FP | Difference |
|---|---|---|---|---|
| 0 | margin 18 mm, weight 0.5 | 0.492 | 0.492 | +0.000 |
| 1 | margin 0 mm, weight 0 | 0.636 | 0.705 | +0.068 |
| 2 | margin 18 mm, weight 0 | 0.370 | 0.370 | +0.000 |
| 3 | margin 6 mm, weight 0 | 0.458 | 0.475 | +0.017 |
| 4 | margin 18 mm, weight 0.5 | 0.383 | 0.383 | +0.000 |

Mean paired difference at 1 FP per scan: +0.017; 2 of 5 folds improve.
- At 1 FP per scan: old 0.468, new 0.485.
- At 2 FP per scan: old 0.550, new 0.553.
- At 4 FP per scan: old 0.607, new 0.616.
- Operating point (old): found 144 of 317 clots, 1.17 false alarms per scan on average over folds.
- Operating point (new): found 153 of 317 clots, 1.10 false alarms per scan on average over folds.
- Dice of detected clots: old 0.356, new 0.356.
