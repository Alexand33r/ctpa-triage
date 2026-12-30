# CTPA Triage

A data pipeline for 7,161 CT pulmonary angiography (CTPA) studies, a baseline that predicts
pulmonary embolism (PE) from a frozen image encoder, and a 3D model that localizes clots. A
research project, built and reviewed by one engineer and AI tools.

Research use only. Not a medical device and not for diagnosis or patient care. No clinician
reviewed or validated this project.

What exists, in plain words:

1. **Data pipeline (RSPECT).** Streaming ingestion, validation, quarantine and versioned
   preprocessing for 7,161 studies.
2. **RSPECT baseline.** Frozen DINOv2 embeddings and logistic regression predict "any PE" with
   AUROC 0.65 (95% CI 0.62 to 0.68). That is a floor, not a usable triage tool.
3. **Clot localization (CAD-PE, 91 scans).** A 3D U-Net that marks where a clot may be. It is
   localization, not triage: 89 of the 91 scans contain clots, so it says nothing about whether a
   scan has a PE. The first model (v1) found **95 of 317** reference clots at **1.08 false
   alarms per scan**, with each fold's threshold taken from other folds (large clots 61 of 106,
   small 15 of 106). An earlier version of this page led with 0.52 sensitivity at one false alarm
   per scan; that threshold had been set on the test folds themselves, so it was too high, and v1
   also had a defective output layer. A corrected model (v2) is trained and being evaluated; its
   result will replace these numbers.

[Live 3D demo](https://alexand33r.github.io/ctpa-triage/demo/) (built from v1) ·
[results](docs/clot-results.md) · [model card](docs/model-card.md) ·
[ADR 0005](docs/decisions/0005-clot-localization.md) ·
[AI review of this project](docs/ai-review-2026-12-30.md) · [claims register](docs/claims.md)

## Motivation

Reading CTPA is time-critical work, and prioritizing studies in a worklist is a natural
application. This project does not show that it helps: it builds the data foundation and
measures how far simple models get on public data, with failures reported.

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

- 7,279 training studies (491.6 GB compressed; 533 GB for the whole archive including the test
  portion) were read in place with HTTP range requests; there was no full download.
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

The result is modest: a frozen natural-image encoder carries some signal that metadata alone
does not (AUROC 0.65 against 0.54), which does not prove the signal is PE, and it is far from
clinical use. The split is by study; RSPECT is documented as one study per patient, an
assumption this repository cannot verify (there is no patient id in the archive). Full
tables with the failure breakdown by mask status, slice thickness and kernel are in
[docs/results.md](docs/results.md).

## Visual demo

[The live demo](https://alexand33r.github.io/ctpa-triage/demo/) walks three openly licensed CAD-PE studies through
every preprocessing stage (raw slice, value clip, lung mask, body fill, crop, final image) and
shows the aggregate results as charts. It leads with a 3D viewer of three held-out CAD-PE scans:
pulmonary vessel tree (TotalSegmentator), reference clots and model clots at the v1 operating
point. It contains no RSPECT image and no RSPECT prediction. The source is
`docs/demo/index.html`. Rebuild it with `ctpa-triage clot export` and `ctpa-triage demo build`;
`ctpa-triage demo video` and `ctpa-triage demo film` render walkthrough mp4s under the data
directory. Demo images: CAD-PE, CC BY 4.0, DOI 10.21227/9bw7-6823. Third-party licenses: `THIRD_PARTY.md`.

## Key decisions

- [ADR 0001](docs/decisions/0001-pe-triage-over-multi-abnormality.md): PE triage on CTPA over multi-abnormality chest CT.
- [ADR 0002](docs/decisions/0002-volume-representation-and-ingestion.md): volume representation and ingestion.
- [ADR 0003](docs/decisions/0003-store-layout-and-ingestion-runner.md): store layout and the ingestion runner.
- [ADR 0004](docs/decisions/0004-embedding-baseline.md): the frozen-embedding baseline and its evaluation rules.
- [ADR 0005](docs/decisions/0005-clot-localization.md): clot localization, folds, thresholds and the dated addenda that corrected it.

## Limitations

- The RSPECT baseline is a floor. Specificity at 0.90 sensitivity is about 0.21.
- Sixteen axial slabs per study might miss small emboli; this is a design risk (ADR 0004), not a
  measurement.
- RSPECT labels come from a single reader on the training portion.
- No external validation yet; the Stanford INSPECT dataset is planned for that.
- The clot model is trained and evaluated on one dataset of 91 scans, expects contrast-enhanced
  arterial-phase CTPA and is not validated on anything else. "Found" means a model region touches
  a reference clot by one voxel of the 1.5 mm grid; outlines are loose (Dice 0.14 over the clots
  touched). A "false alarm" can be a real embolus the annotators missed. The reference marks of
  CAD-PE come from at least one radiologist per scan (Gonzalez et al.); who marked which scan is
  not documented.
- "Near" and "far from the chest centre" are distances from the centre of the lung crop, not
  anatomical central versus peripheral emboli. Size groups are tertiles of this dataset.
- Training is not bit-reproducible (Apple MPS); weights are released instead. The v1 weights do
  not load in the current code.
- The vessel tree comes from TotalSegmentator, which was not validated on CTPA with filling
  defects.
- RSPECT terms forbid publishing data, derived data and trained weights (see `docs/data.md`),
  so none are included.

## Reproduce

Hardware used: one Apple Silicon Mac (MPS, no CUDA), 163.7 GB of free disk for the RSPECT store,
about 14 GB for the CAD-PE scans. Python 3.12 and `uv`.

1. `make setup && make check` (runs lint, mypy strict and tests with 100% coverage).
2. Data access. RSPECT: metadata from the RSNA-STR challenge and the archive URL (needs the
   MIRA terms, `docs/data.md`) in `.env` as `CTPA_ARCHIVE_URL` and `CTPA_DATA_DIR`. CAD-PE:
   download from IEEE DataPort (DOI 10.21227/9bw7-6823) so that `images/NNN.nrrd` and
   `rs/0NNNRefStd.nrrd` sit under `<data_dir>/cadpe/`. Derived files go to `<data_dir>/cadpe/derived/`.
3. RSPECT pipeline and baseline (days for the full ingest): `ingest plan`, `ingest run --subset all`,
   `ingest validate`, then `eval split`, `eval embed`, `eval test --report docs/results.md`.
4. TotalSegmentator in its own environment at `<data_dir>/tools/ts` (`pip install TotalSegmentator`;
   version 2.18.0 was used); `clot vessels` (several hours for 91 scans).
5. Clot model, in this order: `clot prepare`; `clot train --fold K` for K in 0 to 4 (about 2 h per
   fold on the Mac); `clot evaluate --method model --split val`; `clot evaluate --method model`
   (test); `clot evaluate --method rule`; `clot anatomy`; `clot report`; `clot export`; `demo build`.
   The validation step must come before test: thresholds come from it.
6. `docs/folds.json` holds the folds (case ids only; sha256 in `docs/data.md`). Copy it to
   `<data_dir>/cadpe/derived/folds.json` before `clot prepare` to get the same folds; otherwise
   `clot prepare` writes new ones with seed 42.

Results differ slightly between runs and machines because GPU-class training is not
deterministic.

## Commands

```sh
make setup && make check
ctpa-triage clot prepare && ctpa-triage clot train --fold 0   # folds 0 to 4, needs CAD-PE
ctpa-triage clot evaluate --method model --split val && ctpa-triage clot evaluate --method model
ctpa-triage clot report
```

Settings come from `CTPA_ARCHIVE_URL` and `CTPA_DATA_DIR` in a `.env` file. The ingestion
runbook is in [docs/ingestion.md](docs/ingestion.md) and the data facts are in
[docs/data.md](docs/data.md).

## Status

Ingestion, the embedding baseline, the v1 clot localization model and its demo are done. v1 is
superseded by a corrected model (v2) whose evaluation, and then the film and page, follow. The
nnU-Net comparison needs a CUDA machine (ADR 0005 addendum).

## Skills shown, tied to files

Data engineering: `src/ctpa_triage/ingest/` (streaming, checksums, resume), Zarr and Parquet
(`pyproject.toml`). Data quality: `preprocessing/`, quarantine and the z-flip fix (ADR 0002).
Machine learning: `src/ctpa_triage/clot/` (PyTorch, MONAI, MLflow). Evaluation: cross-validation,
FROC and the baselines (`clot/froc.py`, `eval/`). Software: pytest at 100% coverage, ruff, mypy
and GitHub Actions CI (`.github/workflows/ci.yml`).

## Acknowledgements

This research used data provided by the Stanford Center for Artificial Intelligence in Medicine and Imaging (AIMI). AIMI curated a publicly available imaging data repository containing clinical imaging and data from Stanford Health Care, the Stanford Children's Hospital, the University Healthcare Alliance and Packard Children's Health Alliance clinics provisioned for research use by the Stanford Medicine Research Data Repository (STARR).

RSPECT is used under the RSNA MIRA non-commercial license; see `docs/data.md`.
