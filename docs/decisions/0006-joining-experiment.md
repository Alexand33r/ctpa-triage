# 6. Zero-shot triage test: the CAD-PE clot model on the RSPECT test studies

Date: 2026-12-31

## Status

Accepted. Written before any RSPECT study was scored by the clot model.

## Question

The two halves of the project never meet: RSPECT asks whether a study has a PE (frozen
embeddings, AUROC 0.65), CAD-PE asks where the clot is. 89 of 91 CAD-PE scans have a clot, so
the clot model's false alarms on scans without PE are unknown. Running the final clot model
(v3, `v3a`) on the RSPECT test studies answers both and is an external test on other hospitals.

## Decisions

1. **Zero-shot.** No training, tuning, calibration or threshold choice on RSPECT. The weights
   come from CAD-PE only.
2. **Task, split, exclusions, bootstrap** exactly as ADR 0004: any PE against negative or
   indeterminate, the 70/15/15 study split, `non_chest` excluded, 1,073 test studies, 1,000
   resamples of studies, seed 42.
3. **Input.** The stored spec v3 crop, resampled to 1.5 mm by the same function that prepares
   the CAD-PE scans. Stored volumes are int16 HU clipped like the CAD-PE crops, slices ascend
   toward the head (sorted along the slice normal; flipped series were corrected at ingestion),
   rows run toward the patient's back and columns toward the patient's left, as in the CAD-PE
   files. The code checks HU range and spacing for every study.
4. **Study score.** For each of the five fold models, the highest candidate logit (candidate
   rule unchanged: probability above 0.2, at least 3 voxels). A model with no candidate gives
   the floor, logit of 0.2. The study score is the mean over the five models.
5. **False alarms.** For each model, the number of candidates at or above that model's own
   CAD-PE operating threshold (1 false positive per scan on its validation scans), averaged
   over the five models; reported per scan on PE-negative test studies.
6. **Metrics.** AUROC, AUPRC, specificity at 0.90 sensitivity, each with a 95% percentile
   interval. The paired difference in AUROC to the ADR 0004 baseline (B2), same resamples; the
   baseline's per-study scores are recomputed from its saved embeddings and fixed setting and
   must reproduce its published AUROC. Brier is not computed: a logit is not a probability.
   Breakdown: the critical and non-critical positive groups (sensitivity at the threshold of
   0.90 sensitivity on test, a description and not
   a chosen operating point, and AUROC against all negatives) and slice-thickness bins.
7. **Order.** Pipeline and timing are tested on 20 validation studies first. The test studies
   are scored once, resumably, and the result file locks them. The test split was already
   scored once for the baseline.
8. **Publication.** Aggregates only: no RSPECT image and no per-study score or id. The result
   is reported whatever it is.
