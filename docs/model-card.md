# Model card: pulmonary embolus localization (3D U-Net)

Research use only. Not a medical device and not for diagnosis or patient care.

## Model
MONAI 3D U-Net (5 levels, 16 to 256 channels, 2 residual units), one input channel, one output
logit. Five models, one per cross-validation fold. Input: the lung crop of the spec v3
transform resampled to 1.5 mm isotropic, windowed from -150 to 450 HU. Output: a clot
probability per voxel, grouped into candidates above 0.2.

## Training data
CAD-PE (91 CT pulmonary angiograms with radiologist clot masks), Creative Commons Attribution,
DOI 10.21227/9bw7-6823. About 55 scans per fold for training, 18 for choosing the epoch, 18
held out. Scans 002 and 031 have empty masks. Nothing from RSPECT or INSPECT was used.

## Results
5-fold cross-validation, mean and spread over folds (`docs/clot-results.md`): sensitivity per
clot 0.52 ± 0.11 at 1 false positive per scan, 0.56 ± 0.11 at 2 and 0.62 ± 0.08 at 4.
Large clots are found far more often than small ones, central more often than peripheral.
The outline overlap (Dice) of detected clots is low, 0.14 ± 0.07.

## Operating point in the demo
The demo shows model regions at the score threshold that allows 1 false positive per scan, set
on the other four folds (about 0.51). The numbers on the page are therefore lower than the
all-candidates view an earlier version showed.

## Limits
- Every scan has emboli, so false alarm rates on scans without PE are unknown.
- One scanner family mix from one dataset; no external validation.
- Resampling to 1.5 mm loses the smallest clots; five of 317 vanished.
- Outlines are loose. The model locates candidates; it does not measure clots.
- No viewer finding in this repository is a clinical statement.
- A comparison with nnU-Net was not run: its default plan costs about 9.5 s per iteration on
  Apple MPS (ADR 0005 addendum).

## Weights
Published on the GitHub Release `clot-weights-v1` with CAD-PE attribution. Load with
`ctpa_triage.clot.train.load_model` and the default `TrainConfig`.

## Licenses
Code Apache-2.0. CAD-PE data CC BY. MONAI, MLflow, PyTorch, nibabel and the niivue viewer
(BSD-2-Clause) are open source; see ADR 0005.

## Demo vessel tree
The demo shows the pulmonary arteries and veins of three scans, computed with TotalSegmentator's
`lung_vessels` task (listed by the TotalSegmentator README as openly available for any usage under Apache-2.0; its
weights, Dataset117 and the 3 mm `total` model used for cropping, were downloaded from the
project's GitHub release `v2.5.0-weights`; the README states no separate weights license).
Cite: Wasserthal et al., Radiology: AI 2023, doi 10.1148/ryai.230024; doi
10.1038/s41597-025-06074-6; arXiv 2404.03010. It runs from a separate environment on the 1.5 mm crops and is not
part of the clot model. The demo findings count central and peripheral clots from the masks
(centroid within half of the lung crop's half-extent of its centre) and are labelled research only.
