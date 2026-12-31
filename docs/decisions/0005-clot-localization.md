# 5. Clot localization on CAD-PE

Date: 2026-12-29

## Status

Accepted

## Context

RSPECT terms forbid publishing models trained on it. CAD-PE is licensed under Creative Commons
Attribution and ships a radiologist mask of every embolus, so a model trained on it may be shown
publicly. This step builds a 3D clot segmentation model on CAD-PE and evaluates it as clot
detection. It is localization, not triage: the CAD-PE scans are selected for PE, so the task has
no negative cases to rank. Two of the 91 reference masks are empty (scans 002 and 031); they are
kept as clot-free scans and can only produce false positives. The 89 other scans hold 317 labelled
clots, one label per clot instance (each label is a single 26-connected component).

## Decisions

1. Data. All 91 scans are used. Image and mask pair by file name (`001` with `0001RefStd`, `e0032`
   with `e0032RefStd`) and agree in shape and spacing. The spec v3 transform produces the lung
   crop. The clot labels get the same z crop, square window and in-plane resize, then image and
   labels are resampled to a 1.5 mm isotropic model grid. A clot is a label instance. Labels are
   downsampled by area averaging with a threshold of 0.5 times the smallest zoom factor, so small
   clots survive; a clot that still vanishes is recorded as lost and counts as missed.
2. Folds. 5-fold cross-validation at scan level (CAD-PE has one scan per patient), seed 42: the
   scan ids are sorted, shuffled with the seed and dealt round robin. The folds are written once
   to `<data_dir>/cadpe/derived/folds.json` and never recomputed. For fold k, fold k is the test
   set, fold (k+1) mod 5 is the validation set that selects the epoch, and the rest train.
3. Model. MONAI 3D U-Net (5 levels, 16 to 256 channels, 2 residual units per level), one input
   channel (the HU window -150 to 450 scaled to 0 to 1), one output logit. Loss: Dice plus binary
   cross entropy. Training on 96 x 96 x 96 patches, half centred on a clot voxel, with flips and
   small intensity jitter; AdamW, cosine schedule, trained on Apple MPS with a checkpoint every
   epoch and resume. Inference: sliding window with 50% overlap over the whole lung crop.
   Runs are tracked with MLflow in a local file store under the data directory.
4. Candidates. Voxels above probability 0.2 are grouped into 26-connected components of at
   least 3 voxels. A candidate's score is its maximum probability.
5. Detection rule. A reference clot is detected when any candidate overlaps it by at least one
   voxel. Several candidates on one clot count once and add no false positive. A candidate that
   overlaps no reference clot is a false positive. Evaluation is on the model grid.
6. Metrics. Sensitivity per clot at 1, 2 and 4 false positives per scan (FROC, in the style of the
   CAD-PE challenge), and Dice of detected clots against the union of the candidates that
   overlap them. Each fold gives its own value; the report is the mean and the standard deviation
   over the 5 folds, plus a pooled FROC curve.
7. Baseline. An intensity rule: voxels of soft-tissue density (0 to 150 HU) that lie inside
   contrast-filled vessels (smoothed density above 180 HU, closed by a ball of 3 voxels), inside
   the lung crop. It has no training and is scored on the same folds.
8. Failure analysis. Sensitivity by clot volume tertile (in the source scan, in mm3) and by
   location: a clot is central when its centroid lies within half of the lung crop's half-extent
   of the crop centre (normalised Euclidean distance below 0.5), else peripheral. Missed and
   false positive examples in words and rendered images.
9. Weights. Fold weights stay under the data directory and are published on a GitHub Release,
   never in git, with attribution to CAD-PE.

## Licenses checked on 2026-12-29

| Item | License | Where checked |
|---|---|---|
| CAD-PE data | Creative Commons Attribution | IEEE DataPort page |
| MONAI 1.6 (code) | Apache-2.0 | PyPI metadata |
| MLflow 3 (code) | Apache-2.0 | PyPI metadata |
| PyTorch | BSD-style | PyPI metadata |
| niivue (3D viewer) | BSD-2-Clause | npm registry and repository |
| nnU-Net v2 (code) | Apache-2.0 | PyPI metadata |
| TotalSegmentator (code) | Apache-2.0 | PyPI metadata |

## Consequences

- The result is localization on scans that all contain emboli. It says nothing about how often
  the model raises false alarms on scans without PE beyond the two clot-free masks.
- At 1.5 mm, the smallest peripheral clots may be lost to resampling; this is counted.
- The model is trained on few scans (about 55 per fold). A modest number is expected.
- CAD-PE and RSPECT are separate: nothing trained on CAD-PE is evaluated on RSPECT, and the
  RSPECT triage result is shown only as a chart.

## Addendum 2026-12-30: demo operating point, vessel tree and the nnU-Net comparison

- Operating point. The demo shows the model at 1 false positive per scan. For each shown scan
  the score threshold is the one that gives 1 false positive per scan on the pooled results of
  the other four folds, so the scan's own fold plays no part in choosing it. Candidates below it
  are not drawn and not counted in the findings.
- Vessel tree. The demo adds pulmonary arteries and veins from TotalSegmentator's `lung_vessels`
  task. Correction 2026-12-30: an earlier version of this addendum credited Zenodo record
  7064718 with CC BY 4.0. That record is the old Task 258 model (`lung_vessels_LEGACY`, no
  artery/vein split) and is not what the demo uses. The demo uses the current task, which loads
  Dataset117 (`lung_airways_arteries_veins_282subj`) and the 3 mm `total` model
  (`Dataset297`) for cropping, downloaded from the GitHub release `v2.5.0-weights`
  (seen in the package source and the run log). The README lists the task under "Openly
  available for any usage (Apache-2.0 license)"; the repository license is Apache-2.0 (GitHub
  API). No separate weights license is stated, so the credit says Apache-2.0 as the README does.
  Papers to cite, as the README asks: Wasserthal et al., Radiology: Artificial Intelligence
  2023 (doi 10.1148/ryai.230024); the lung-vessel dataset paper (Scientific Data,
  doi 10.1038/s41597-025-06074-6) and arXiv 2404.03010. It runs from a separate environment on the 1.5 mm crops
  and is used for display only: the clot model never sees it.
- nnU-Net comparison: not run. The default nnU-Net v2 `3d_fullres` plan for these scans (patch
  112 x 160 x 128, batch 2, 32 to 320 channels) was benchmarked on Apple MPS at about 9.5 s per
  training iteration, forward and backward. Even 2,500 iterations per fold on five folds would
  take about 33 hours, and the default 250-epoch trainer 25 times that. A shrunken network would
  no longer be nnU-Net. The comparison needs a CUDA machine and is left open; the U-Net result
  stands alone. Small and peripheral clots remain the weak spot (0.28 and 0.34).

## Addendum 2026-12-30 (protocol written before any result): anatomy filter

Hypothesis. A pulmonary embolus can only sit inside a pulmonary artery, so model candidates far
from every lung artery are false alarms. Down-weighting them should raise the sensitivity at
1 false positive per scan without retraining.

Rule, fixed here. For each model candidate (connected component above 0.2, as in decision 4)
take the smallest distance in mm from any of its voxels to the lung-artery mask, using a
Euclidean distance transform on the 1.5 mm grid. The artery mask is TotalSegmentator's
`lung_arteries` from the `lung_vessels` task, run once on all 91 scans. A clot can make the
artery segmentation stop early, so a candidate within a margin M of the mask keeps its score.
A candidate farther than M gets its score multiplied by a weight w. Nothing else changes:
same folds, same candidate and Dice code, same FROC code, no retraining.

Parameters and how they are chosen. M in {0, 3, 6, 9, 12, 18} mm and w in {0, 0.25, 0.5}
(18 settings; M = 0 with w = 1 would be the unfiltered baseline and is reported as such). For
test fold k, the setting is the one with the highest sensitivity at 1 false positive per scan
on the pooled results of the other four folds only (ties: the larger M, then the larger w, so
the weaker filter wins). Fold k's own scans take no part in the choice.

Primary metric. Sensitivity at 1 false positive per scan, per test fold, computed exactly as in
`docs/clot-results.md`. Reported: the old and new value per fold, the paired per-fold
difference, its mean and the number of folds that improve. Secondary: sensitivity at 2 and 4,
Dice, and the small and peripheral subgroups. The filter is kept only if the mean paired
difference in the primary metric is positive. If it is not, the result is reported anyway in one
paragraph and the demo keeps the unfiltered model. No other tuning is allowed.

## Addendum 2026-12-30 (second review): broken output layer, honest operating point, v2

Defect. `UNet(out_channels=1, num_res_units=2)` from MONAI ends in a transposed convolution
(32 to 1 channel), an instance norm over that single channel, a PReLU and a 1-to-1 residual
convolution. Loading `fold0/best.pt` and `fold3/best.pt` shows a negative PReLU slope (-0.47,
-0.48) and 27 of 27 negative final-convolution weights. The output therefore has a ceiling near
the final bias: for a uniform input the maximum probability is 0.52 (fold 0) and 0.53 (fold 3).
This matches the v1 results: no clot in any fold scores above 0.54, and hits and false alarms
lie together around 0.50 to 0.53. The model could not express confidence, ranking was poor and
the operating point moved a lot between folds.

What was already seen. The v1 test results (sensitivity 0.52, 0.56, 0.62 at 1, 2, 4 false
positives per scan) were looked at before this fix. The retraining is a bug fix, not a blind
experiment, and v1 is kept (weights, predictions, results) as the record. v2 is reported next to
it, whatever it shows.

Fix, one change only. `ClotNet`: the same MONAI U-Net (channels 16 to 256, two residual units,
same patch, folds, loss, seed 42, schedule) with `out_channels` = 16 instead of 1, followed by a
plain 1x1x1 convolution to one logit with no norm and no activation. The bias starts at the
log-odds of 0.01 (clot voxels are rare). A regression test fits one synthetic patch and requires
a probability above 0.95 inside and below 0.05 outside; the v1 head cannot do it.

Training protocol. One fold is trained first and checked on its own validation scans: scores
must now spread over the range 0 to 1. Then all five. A longer schedule is allowed only if the
validation curve is still rising at the last epoch; this is decided on validation, with one rule
for all folds.

Operating point, corrected. In v1 the headline took each fold's threshold from the pooled
results of the other four test folds, which mixes five models with five score scales. For model
k, the threshold now comes from model k's own validation scans (fold k+1, which never updates
its weights and is not its test fold): the lowest score with at most 1 false positive per scan
there. The page and film quote the whole-number clots found and the false alarms per scan
actually observed on the test folds at that threshold. The FROC curve is shown as a curve,
labelled as such. Honest numbers replace 0.52 (which set each fold's threshold on its own test
fold; with thresholds from other folds v1 finds 95 of 317 clots at 1.08 false alarms per scan,
and 61 of 106 large clots).

Anatomy filter, amended before any result exists. It runs on v2 only, never on v1. For test
fold k the setting (M, w) and the score threshold are chosen on model k's own validation scans
(same 18 settings, same selection and tie rules), not on the other four folds. Everything else
in the protocol above stands.

## Addendum 2026-12-30 (third review): scores are logits, not probabilities

Written before any v2 test result was produced or read.

**Defect.** The v2 model is confident, so probabilities saturate. Measured on fold 0 with its 18
validation scans (44 clots): in float32, 22 clots and 8 false alarms score exactly 1.0; saved as
float16, 27 clots and 32 false alarms do. The threshold for 1 false positive per scan then sits
above 1.0 in the saved files and finds 0 of 44, while float32 finds 25 of 44. The headline,
the anatomy filter and the demo export would have disagreed.

**Fix.** `predict` returns the raw logit. The saved volumes (`pred-v2/**.npz`, key `logit`, float16)
hold logits. A candidate's score is its maximum logit. The candidate rule keeps probability 0.2,
now written as logit -1.386, and the Dice rule keeps probability 0.5, which is logit 0. The
sigmoid is monotonic, so ranking, FROC and every rule are the same except that ties are gone.
No other score (mean, sum) is used: that would be tuning.

**Anatomy filter.** Its weight multiplied a probability. On logits the equivalent is to multiply
the odds, that is to add the log of the weight to the logit (weight 0 removes the candidate).
The candidate set and the 18 settings are unchanged. This is recorded before the filter has been run.

**Check.** A test keeps logits 12, 15 and 20 as three different scores after a float16 save and
load, and another test asserts that found/missed in the exported findings equals the headline rule
for the same scan and threshold. v1 files keep their probability volumes and are not re-read.

## Addendum 2026-12-30 (fourth, after the AI reviews): evaluation code fixes and orientation

Written before any v2 test result was produced or read. Three AI reviewers (a sceptical chest
radiologist, an ML scientist and a data engineer; no clinician took part) read the code and
documents. Changes that touch evaluation:

- **No numeric change to the protocol.** The FROC code used the sentinel `1.0 + 1e-9` as "above
  every score", which was right for probabilities but wrong for logits (scores above 1) and let
  `threshold_at` raise when nothing qualifies. The sentinel is now the largest finite score plus
  one, and minus infinity (anatomy weight 0) is handled. Candidate rule, ranking, ties and
  thresholds are unchanged.
- **Spread** over folds is the sample standard deviation (n - 1), not the population one.
- **Report.** Failure tables and the headline use each fold's own validation threshold at 1 false
  positive per scan (never a pooled test threshold) and quote whole numbers plus the false alarms
  observed. FROC values are labelled "curve value, threshold chosen on the test fold". Per-fold
  curves are not interpolated beyond the false alarm rate the fold reaches.
- **Extra rows, read-only.** Dice over all marked clots with 0 for undetected ones, and a
  stricter hit rule (one candidate must cover at least 10% of the clot's voxels), computed from
  the saved logits. They do not replace the primary rule (any overlap of one voxel on the 1.5 mm
  grid).
- **Orientation.** All 182 CAD-PE NRRD files are `left-posterior-superior` with positive,
  axis-aligned directions; the reader now refuses anything else. NIfTI affines are
  right-anterior-superior, so exported volumes use `diag(-1.5, -1.5, 1.5)`. Before this the
  viewer's left/right and front/back labels were mirrored. Metrics are unaffected: no metric
  reads an affine. TotalSegmentator ran on the crop written with an identity affine (same array,
  same grid); artery masks are now checked to have the crop's shape and 1.5 mm voxels.

## Addendum 2026-12-30 (fifth): v3 pilots, protocol

Written before any v3 training. v1 and v2 test results have been seen, so v3 is development, not
a blind test; every v3 number says so.

**Causes found.** (1) `sample_patch` centres a foreground patch on a random clot voxel, so large
clots dominate the patches (82% of foreground patches in fold 1's training scans land on large
clots, 6% on small ones below 165 mm3); choosing a random clot first and then a voxel inside it
gives 53% and 22%. This fits v1's sensitivity of 0.93 for large against 0.28 for small clots.
(2) Training is short (3,500 steps of batch 2) and the cosine schedule takes the learning rate
to zero at the end, so a flat curve does not show convergence. Already tried and not repeated:
averaging predictions over flips gave no gain on fold 0's validation scans (25 of 44 either way).

**Pilots**, folds 0 and 1 only, judged only on their own validation scans (folds 1 and 2), never
on test folds. Everything else (architecture, patch, loss, optimiser, seed 42, folds, candidate
rule, scoring) is unchanged from v2.
- A: clot-balanced sampling (`sampling="clot"`: pick a marked clot uniformly, then a voxel of it),
  35 epochs of 100 iterations, as v2.
- B: A with four times the epochs (140).
- v2 is the reference: its own validation results, `results-v2/model-val`.

**Metric.** Sensitivity per marked clot at 1, 2 and 4 false positives per scan, read from the
FROC curve of each fold's validation scans, averaged over the three false positive rates and the
two folds. Take the best of v2, A and B. A pilot replaces v2 only if it wins by at least 0.03.
If neither does, stop, write one paragraph and keep v2. Validation scans choose the epoch (Dice),
so all three arms are equally flattered; the comparison is paired on the same scans. One seed per
arm: the 0.03 margin is a rule, not a significance test, and the report says so.

**If a pilot wins:** train all five folds, evaluate once on the test folds with the same
protocol (thresholds from each model's own validation scans), publish next to v1 and v2
whatever it shows, release `clot-weights-v3`. FUMPE (35 scans) is used only if its figshare item
shows CC BY or CC0; otherwise it is skipped. No model work after v3.

## Addendum 2026-12-31 (sixth): pilot results, v3 = pilot A

Judged only on the validation scans of folds 0 and 1 (folds 1 and 2), mean sensitivity at 1, 2
and 4 false positives per scan over both folds (curve values, one seed per arm):

| Arm | Fold 0 (1, 2, 4 FP) | Fold 1 (1, 2, 4 FP) | Mean |
|---|---|---|---|
| v2 | 0.568, 0.614, 0.705 | 0.407, 0.500, 0.574 | 0.561 |
| A: clot-balanced sampling, 35 epochs | 0.591, 0.659, 0.705 | 0.500, 0.556, 0.611 | 0.604 |
| B: A with 140 epochs | 0.568, 0.636, 0.682 | 0.370, 0.426, 0.519 | 0.534 |

A beats v2 by 0.042, above the 0.03 margin, and B is worse than both (higher validation Dice,
0.39 to 0.40, but fewer clots found at the same false alarm rates). Rule applied as written: A
replaces v2. B is dropped; longer training does not help detection here. This is one seed on
36 scans, so the margin is a rule, not a significance test. Folds 2 to 4 are now trained with
the same settings (version directory `v3a`, called v3 in text) and the test folds are scored
once with thresholds from each model's own validation scans. v1 and v2 test results were seen
before, so this is development, not a blind test. FUMPE was not used (licence not confirmed).

## Addendum 2026-12-31 (seventh): v3 test result, and rotated vessel inputs

**v3 on the test folds** (all five folds, thresholds from each model's own validation scans, 1
false positive per scan there; scored once): 144 of 317 marked clots with 106 false alarms over
91 scans (1.16 per scan), against 144 of 317 at 1.24 for v2. Under the stricter 10% coverage
rule: 134 against 139. By size, small 24 of 106 (v2 21), medium 26 of 105 (v2 33), large 94 of
106 (v2 90). **There is no real gain over v2 on the test folds**: the validation margin of 0.042
did not carry over. v3 is published as the final model because the rule was fixed before the
result, not because it is better. Model work ends here.

**Vessel inputs were rotated.** `vessels.write_hu_crop` wrote the crops TotalSegmentator reads
with an identity affine, so all 91 scans were segmented turned 180 degrees in-plane (x and y
reversed). The crop now uses the same affine as the exports (`CROP_AFFINE`, tested against the
NRRD orientation). All 91 scans are segmented again before the anatomy filter is scored for v3;
the old masks are kept in `vessels-rotated/`. The earlier anatomy result for v2
(`docs/clot-anatomy.md` history) used the rotated masks and is replaced.
