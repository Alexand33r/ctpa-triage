# Results: clot localization on CAD-PE (v1, superseded)

Design: `docs/decisions/0005-clot-localization.md`. This is localization on scans that
almost all contain emboli (89 of 91; scans 002 and 031 have empty reference masks), not triage.
No scan is shown here. These are the v1 results. v1 had a defective output layer (ADR 0005
addendum), so a corrected model, v2, was trained. It has not been evaluated when this page was
written, and no v2 number appears here. v1 and v2 test results have been, or will be, seen, so
any later result is development, not a blind test.

## Operating point (the result to quote)

v1 finds **95 of 317** reference clots at **1.08 false alarms per scan** (98 false alarms over
91 scans). Each fold's score threshold came from the other four folds, never from the fold it is
judged on. The same threshold is applied to its test scans; false alarms per scan range from 0.00
to 2.61 between folds, so the rate moves a lot from fold to fold.

| Group | Found | Clots | Sensitivity |
|---|---|---|---|
| small (below 165 mm3) | 15 | 106 | 0.14 |
| medium (165 to 1,003 mm3) | 19 | 105 | 0.18 |
| large (above 1,003 mm3) | 61 | 106 | 0.58 |
| near the chest centre | 70 | 160 | 0.44 |
| far from the chest centre | 25 | 157 | 0.16 |

- "Found" means that any model region overlaps the reference clot by at least one voxel of the
  1.5 mm grid. A "false alarm" is a model region that overlaps no reference clot. It may be a flow
  artefact, a lymph node, motion, or an embolus the annotators missed; the reference marks are
  not guaranteed complete.
- Size groups are tertiles of the volumes of these 317 clots, not clinical size classes.
- "Near" and "far from the chest centre" use the clot centroid's distance from the centre of the
  lung crop (within half of the crop's half-extent). It is not an anatomical definition of central
  and peripheral (hilar versus subsegmental) emboli.
- 6 of the 317 clots are lost when the scan is resampled to 1.5 mm; they count as missed.

## FROC curve values (not an operating point)

Each value is read off a fold's own FROC curve, so the score threshold is effectively chosen on
the test fold: curve value, threshold chosen on the test fold. These values flatter the model
and are the numbers earlier versions of the README led with. Mean and sample standard deviation
over the 5 test folds:

| Method | Sensitivity at 1 FP/scan | at 2 FP/scan | at 4 FP/scan | Dice of detected clots | Dice, missed clots count as 0 |
|---|---|---|---|---|---|
| 3D U-Net v1 | 0.52 ± 0.13 | 0.56 ± 0.12 | 0.62 ± 0.09 | 0.14 ± 0.08 | 0.06 ± 0.04 |
| Intensity rule | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.01 ± 0.00 |

Dice of detected clots covers only clots the model touches at probability 0.5 (logit 0); the last
column divides by all marked clots. The intensity rule is a weak baseline: it finds nothing.

## Not comparable with the CAD-PE challenge

The challenge paper (Gonzalez et al., arXiv 2003.13440) reports 70% at 1 and 75% at 2 false
positives per scan for its best submissions on a 20-scan evaluation set. Our numbers come from
cross-validation on all 91 scans and a different threshold rule, so they must not be put side by
side.

## What was not computed for v1

The stricter hit rule (one candidate covering at least 10% of a clot's voxels) needs the saved
logits. v1 saved probabilities from the defective head, so it is reported for v2 only.

Corrections: an earlier version of this page gave 0.52 at 1 false positive per scan and 99 of 106
large clots. Both used a score threshold set on the test folds (and the large-clot figure a pooled
threshold at 2 false alarms per scan). The numbers above replace them.
