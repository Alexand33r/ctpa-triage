# Model card: pulmonary embolus localization (3D U-Net)

Research use only. Not a medical device and not for diagnosis or patient care. The reviews of
this project's code and documents were done by AI systems; no clinician reviewed, approved or
validated anything here (`docs/ai-review-2026-12-30.md`).

## Intended use and out of scope
Intended: to study, on one open dataset, how well a 3D network points at filling defects in
CT pulmonary angiograms, and to show the engineering around it. Out of scope: diagnosis, deciding
whether a person has a pulmonary embolism, triage or worklist ordering, any use on patients, scans
that are not contrast-enhanced arterial-phase CTPA (the model has only seen CAD-PE style scans),
children, and any scanner or protocol not represented in CAD-PE. This is localization, not triage:
89 of the 91 training scans contain clots, so false alarm rates on scans without a clot are
unknown.

## What a clot is here
A pulmonary embolus is a filling defect in a pulmonary artery on CTPA. The reference masks
mark such defects. Acute and chronic emboli are not distinguished. The CAD-PE challenge paper
(Gonzalez et al., arXiv 2003.13440) says the 91 scans "were annotated by at least one radiologist
by segmenting all pulmonary emboli visible on the study". Who marked which scan, how many readers
and whether they agreed is not documented in it, so this repository says "reference marks" and
does not claim an expert consensus. The marks may miss emboli; a model region that overlaps none
is called a false alarm, but it can be a flow artefact, a lymph node, motion, or an embolus the
annotators missed.

## Model
MONAI 3D U-Net (5 levels, 16 to 256 channels, 2 residual units) followed by a 1x1x1 convolution
to one logit (class `ClotNet`, v2). Five models, one per cross-validation fold. Input: the lung
crop of the spec v3 transform resampled to 1.5 mm isotropic, windowed from -150 to 450 HU.
Output: one logit per voxel, grouped into candidates above probability 0.2 (logit -1.386); a
candidate's score is its maximum logit.

v1 used the bare MONAI U-Net with one output channel. Its output layer had a defect that capped
the probability near 0.52 (ADR 0005 addendum). The v1 weights do not load in the current code,
whose model class differs (checked 2026-12-30), and the GitHub Release `clot-weights-v1` is
marked superseded.

## Training data
CAD-PE (91 CT pulmonary angiograms with radiologist-marked clot masks), CC BY 4.0, DOI
10.21227/9bw7-6823. 91 scans, one scan per patient is assumed from the dataset description and
was not verified; if a patient had two scans, the cross-validation folds could leak. Per fold:
54 or 55 scans train, 18 choose the epoch and the threshold (validation), 18 or 19 are held out
(test). The folds are in `docs/folds.json` (sha256 in `docs/data.md`). Scans 002 and 031 have empty masks.
Nothing from RSPECT or INSPECT was used. The challenge's own 20 evaluation scans are among the
91, so these results cannot be compared with the challenge table.

## Results
`docs/clot-results.md` has the v1 result: 95 of 317 reference clots found at 1.08 false alarms
per scan, with the threshold of each fold taken from other folds. The v2 model is trained and
has not been evaluated when this card was written; this card will be updated from the result
files. Large clots are found more often than small ones. Outlines overlap the reference loosely
(Dice 0.14 over the clots touched).

## Operating point in the demo
The live demo was built from v1. It shows model regions at a threshold set on the other four
folds. The v2 page will use each model's own validation scans instead (ADR 0005 addendum).

## Limits
- 89 of 91 scans have clots, so false alarm rates on scans without PE are unknown and this is not
  a test for pulmonary embolism.
- One dataset, no external validation. The scanner and protocol mix of CAD-PE is not documented
  in this repository.
- Resampling to 1.5 mm loses the smallest clots; 6 of 317 vanished and count as missed.
- Outlines are loose. The model locates candidates; it does not measure clots.
- "Near" and "far from the chest centre" are distances from the centre of the lung crop, not
  hilar versus subsegmental location. Size groups are tertiles of this dataset.
- Not bit-reproducible: training on Apple MPS is not deterministic across runs or machines.
  The weights are released instead.
- The vessel tree in the demo comes from TotalSegmentator, which was not validated on CTPA scans
  with filling defects. A clot can make an artery segmentation stop early.
- No viewer finding in this repository is a clinical statement.
- A comparison with nnU-Net was not run: its default plan costs about 9.5 s per iteration on
  Apple MPS (ADR 0005 addendum).

## Weights
`clot-weights-v1` (superseded, defective head, does not load in current code). v2 weights will be
published on a new Release after evaluation. Load with `ctpa_triage.clot.train.load_model` and
the default `TrainConfig`. CAD-PE attribution is required.

## Licenses
Code Apache-2.0. CAD-PE data CC BY 4.0. Third-party components are listed in `THIRD_PARTY.md`.

## Demo vessel tree
The demo shows the pulmonary arteries and veins of three scans, computed with TotalSegmentator's
`lung_vessels` task (listed by the TotalSegmentator README as openly available for any usage under
Apache-2.0; its weights, Dataset117 and the 3 mm `total` model used for cropping, were downloaded
from the project's GitHub release `v2.5.0-weights`; the README states no separate weights license).
Cite: Wasserthal et al., Radiology: AI 2023, doi 10.1148/ryai.230024; doi
10.1038/s41597-025-06074-6; arXiv 2404.03010. It runs from a separate environment on the 1.5 mm
crops and is not part of the clot model. The findings panel counts clots near and far from the
chest centre from the masks and is labelled research only. Exported NIfTI files use the
orientation of the source scans (left-posterior-superior converted to the NIfTI affine);
see the fourth ADR 0005 addendum.
