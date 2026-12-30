# CTPA Triage

Worklist prioritisation for pulmonary embolism (PE) on CT pulmonary angiography: a reproducible
data pipeline for 7,161 CT studies and an honest first model result.

Research use only. Not a medical device and not for diagnosis or patient care.

**Clot localization (version 1, corrected).** A 3D U-Net trained on CAD-PE found 95 of 317
radiologist-marked clots (0.30) while raising 1.08 false alarms per scan (5-fold cross-validation,
each model's score threshold set on the other four folds; large clots 61 of 106, small 15 of 106).
An earlier version of this page said 0.52 at 1 false alarm per scan: that threshold was set on the
same scans it was scored on, so the number was too good. The model also had a defective output
layer; a corrected model (version 2) is in training and will replace these numbers. This is
localization on scans that almost all contain clots (89 of 91), not triage.
[Live 3D demo](https://alexand33r.github.io/ctpa-triage/demo/) ·
[results](docs/clot-results.md) · [model card](docs/model-card.md) ·
[ADR 0005](docs/decisions/0005-clot-localization.md)

## Problem

A radiologist reads CTPA studies in the order they arrive. A PE found late is a patient who waited.
A triage model that moves likely PE to the top of the worklist could shorten that wait, but only
if it is evaluated carefully: across sites, scanners and slice thicknesses, and with the
indeterminate cases handled on purpose. This project builds the foundation for that evaluation
on the public RSNA-STR PE CT dataset (RSPECT) and reports a baseline.

## Architecture

```mermaid
flowchart LR
    A[RSPECT zip archive<br/>read by HTTP range requests] --> B[Ingest runner<br/>resumable, quarantines bad studies]
    B --> C[Preprocessing<br/>HU, resample, lung mask crop]
    C --> D[(Zarr v3 store<br/>one array per study)]
    D --> E[Slabs<br/>16 per study, PE window]
    E --> F[Frozen DINOv2-small]
    F --> G[Pooled embedding<br/>768 values]
    G --> H[Logistic regression<br/>tuned on validation]
    I[Study metadata] --> J[Metadata-only probe<br/>shortcut check]
    H --> K[One-time test scoring<br/>bootstrap CIs]
    J --> K
```

## Pipeline facts

- 7,279 training studies in a 533 GB archive were read in place; no full download.
- 7,161 studies were preprocessed and stored (163.68 GB); 118 were quarantined for slice geometry
  and kept out of the data on purpose.
- Every stored study has a voxel checksum, and `ingest validate` re-checks the whole store.
- The ingest run resumes after a kill and publishes each study atomically.
- 3 studies that do not show a chest are flagged and excluded from evaluation.

## Baseline result

Task: any PE against no PE, with indeterminate counted as not positive. Study-level split of
70/15/15, stratified, seed 42. The test split of 1,073 studies was scored once.

| Model | AUROC (95% CI) | AUPRC (95% CI) |
|---|---|---|
| Prevalence prior | 0.50 | 0.30 (0.28 to 0.33) |
| Metadata only (shortcut check) | 0.54 (0.51 to 0.57) | 0.34 (0.30 to 0.38) |
| Frozen DINOv2 embeddings + logistic regression | 0.65 (0.62 to 0.68) | 0.45 (0.39 to 0.51) |

The result is modest, and that is the point: a frozen natural-image encoder carries some PE
signal that site and scanner metadata does not explain, and it is far from clinical use. Full
tables with the failure breakdown by mask status, slice thickness and kernel are in
[docs/results.md](docs/results.md).

## Visual demo

[The live demo](https://alexand33r.github.io/ctpa-triage/demo/) walks three openly licensed CAD-PE studies through
every preprocessing stage (raw slice, value clip, lung mask, body fill, crop, final image) and
shows the aggregate results as charts. It leads with a 3D viewer of three held-out CAD-PE scans:
pulmonary vessel tree (TotalSegmentator), radiologist clots and model clots at 1 false positive
per scan. It contains no RSPECT image and no RSPECT prediction. The source is
`docs/demo/index.html`. Rebuild it with `ctpa-triage clot export` and `ctpa-triage demo build`;
`ctpa-triage demo video` and `ctpa-triage demo video3d` render walkthrough mp4s under the data
directory. Demo images: CAD-PE, CC BY, DOI 10.21227/9bw7-6823.

## Key decisions

- [ADR 0001](docs/decisions/0001-pe-triage-over-multi-abnormality.md): PE triage on CTPA over multi-abnormality chest CT.
- [ADR 0002](docs/decisions/0002-volume-representation-and-ingestion.md): volume representation and ingestion.
- [ADR 0003](docs/decisions/0003-store-layout-and-ingestion-runner.md): store layout and the ingestion runner.
- [ADR 0004](docs/decisions/0004-embedding-baseline.md): the frozen-embedding baseline and its evaluation rules.

## Limitations

- The baseline is a floor. Specificity at 0.90 sensitivity is about 0.21.
- Sixteen axial slabs can miss small emboli, and pooling treats all slabs alike.
- Labels come from a single reader on the training portion.
- No external validation yet; the Stanford INSPECT dataset is planned for that.
- RSPECT terms forbid publishing data, derived data and trained weights, so none are included.

## How to run

```sh
make setup && make check
ctpa-triage ingest plan && ctpa-triage ingest run --subset all   # needs the archive URL, see docs/ingestion.md
ctpa-triage eval split
ctpa-triage eval embed
ctpa-triage eval test --report docs/results.md
ctpa-triage clot prepare && ctpa-triage clot train --fold 0   # folds 0 to 4, needs CAD-PE
ctpa-triage clot evaluate --method model && ctpa-triage clot report
```

Settings come from `CTPA_ARCHIVE_URL` and `CTPA_DATA_DIR` in a `.env` file. The ingestion
runbook is in [docs/ingestion.md](docs/ingestion.md) and the data facts are in
[docs/data.md](docs/data.md).

## Status

Ingestion, the embedding baseline, clot localization with a 3D demo and videos are done. The nnU-Net comparison needs a CUDA machine (ADR 0005 addendum). Next candidates: a stronger encoder or a 3D model,
abstention on indeterminate studies, and external validation.

## Acknowledgements

This research used data provided by the Stanford Center for Artificial Intelligence in Medicine and Imaging (AIMI). AIMI curated a publicly available imaging data repository containing clinical imaging and data from Stanford Health Care, the Stanford Children's Hospital, the University Healthcare Alliance and Packard Children's Health Alliance clinics provisioned for research use by the Stanford Medicine Research Data Repository (STARR).

RSPECT is used under the RSNA MIRA non-commercial license; see `docs/data.md`.
