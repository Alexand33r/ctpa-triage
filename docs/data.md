# Data

Measurement date: 2026-11-08. All counts below were computed from the metadata files and the
persisted archive index on that date; none required downloading image data beyond the three
studies used for the throughput measurement in section 3.

## 1. Overview

| Dataset | Role | Status |
|---|---|---|
| RSPECT (RSNA-STR Pulmonary Embolism CT) | Primary: training and internal test | Metadata and archive index in hand; images read in place by range requests |
| INSPECT (Stanford AIMI) | External validation | Metadata in hand; scans are streamed at evaluation time and never stored |
| CAD-PE | Clot localization training and evaluation; every image in the demo (CC BY 4.0) | 91 volumes held locally; 3 shown in the demo |

## 2. RSPECT

### Access route

RSPECT is obtained through the RSNA MIRA dataset page, https://mira.rsna.org/dataset/2, under the
RSNA MIRA non-commercial license. The archive is a single zip file that is read in place with HTTP
range requests. Its location is configured outside the repository and is not recorded in this
document.

### License summary and consequences

The license permits personal, non-commercial research use. It prohibits distributing or
reproducing any portion of the dataset, creating derivative works, using the data for diagnosis or
patient care, re-identifying individuals, and sharing the download link (clause 5).

Consequences for this project:

- No RSPECT images appear in the public demo.
- No preprocessed RSPECT data is published.
- No model weights trained on RSPECT are published without written permission from RSNA.
- QC sheets are derived images. They stay under the data directory and are never committed,
  shared or placed in a synced folder.

### Archive layout and counts

The archive holds `train/`, `test/` and three top-level CSV files (`train.csv`, `test.csv`,
`sample_submission.csv`). Image paths have the form `<split>/<study>/<series>/<instance>.dcm`.
Every image entry is deflate-compressed.

| | train | test |
|---|---|---|
| Studies | 7,279 | 650 |
| Series (one per study) | 7,279 | 650 |
| Images | 1,790,594 | 146,853 |
| Images per study, min / median / max | 63 / 234 / 1,083 | 87 / 229 / 407 |
| Compressed size | 491.59 GB | 41.61 GB |
| Uncompressed size | 903.0 GB | 77.11 GB |
| Median compressed size per study | 64.4 MB | 63.8 MB |

The central directory lists 1,953,310 entries: 1,937,447 images, 15,860 directory entries and the 3
CSV files. The sum of compressed entry sizes of the whole archive, test portion included, is 533.22 GB; the train rows alone are 491.59 GB compressed (903.0 GB uncompressed). `train.csv` covers all 7,279 training
studies in the archive, and `test.csv` lists all 650 test studies.

### Label definitions

`train.csv` has one row per image (1,790,594 rows, 7,279 studies). Only `pe_present_on_image` is
image-level: it varies within 2,211 studies. The other 13 label columns are constant within every
study and are therefore study-level labels.

The exam-level state is one of three mutually exclusive values:

| State | Definition | Studies |
|---|---|---|
| Negative | `negative_exam_for_pe` = 1 | 4,911 |
| Indeterminate | `negative_exam_for_pe` = 0 and `indeterminate` = 1 | 157 |
| Positive | `negative_exam_for_pe` = 0 and `indeterminate` = 0 | 2,211 |

A study is positive exactly when at least one of its images has `pe_present_on_image` = 1 (2,211
studies; the 157 indeterminate studies have no positive image). Positive images number 96,540, or
5.39% of all images and 17.79% of the images in positive studies.

Sub-labels are populated only in positive studies, with these exceptions: `qa_motion` (63) and
`qa_contrast` (122) occur only in indeterminate studies; `true_filling_defect_not_pe` occurs in 34
negative and 23 positive studies; `flow_artifact` occurs in 16 indeterminate, 212 negative and 67
positive studies.

| Positive-study sub-label | Studies |
|---|---|
| `rv_lv_ratio_gte_1` | 940 |
| `rv_lv_ratio_lt_1` | 1,271 |
| `central_pe` | 401 |
| `leftsided_pe` | 1,544 |
| `rightsided_pe` | 1,875 |
| `chronic_pe` only | 292 |
| `acute_and_chronic_pe` | 145 |
| Neither chronic flag | 1,774 |

`rv_lv_ratio_gte_1` and `rv_lv_ratio_lt_1` are mutually exclusive and exhaustive within positive
studies. `chronic_pe` and `acute_and_chronic_pe` are never set together. Both laterality flags are
set in 1,212 positive studies and neither in 4.

Rates over the 7,279 training studies:

| Group | Studies | Share of all studies | Share of positives |
|---|---|---|---|
| Positive | 2,211 | 30.38% | 100% |
| Critical tier: positive with `rv_lv_ratio_gte_1` or `central_pe` | 1,056 | 14.51% | 47.76% |
| Indeterminate | 157 | 2.16% | n/a |

Within the critical tier, 940 studies have `rv_lv_ratio_gte_1`, 401 have `central_pe` and 285 have
both.

### Curation facts from the literature

- Studies come from 5 countries: Australia, Brazil, Canada, Turkey and the United States.
- Two institutions contributed 60.2% and 28.7% of the positive training studies (Colak et al.
  2023).
- Each study contains one series. One study per patient is the dataset's documented design as
  recorded earlier in this file; it is an assumption here, not verified: the archive has no
  patient identifier.
- The training portion was annotated by a single reader. The test portion was read by three
  readers, but its labels are not in the archive.

### DICOM de-identification findings

The DICOM headers contain no `Manufacturer` or institution tags. Vendor private creators (GE)
remain in 1 of the 3 headers inspected.

### Split unit

Splits are made at study level. If each study is a different patient (an assumption, see above;
there is no patient id to check it), this is a patient-level split. If a patient had two studies,
the train and test splits could share a patient.

## 3. RSPECT storage and streaming

The entries of each study are contiguous in the archive: ordered by byte offset, the 1,937,447
image entries form 7,929 runs for 7,929 distinct studies (7,279 train and 650 test). Byte ranges
for a study are therefore computed from a persisted central-directory index
(`zip_index.parquet`, 1,953,310 rows with the columns `filename`, `header_offset`,
`compress_type`, `compress_size` and `file_size`), which avoids reading the central directory at
run time. Reading the central directory once cost 253,306,703 bytes.

Two read methods were measured on 2026-11-08 from a home connection in Vienna. Method a performs
one `remotezip` read per entry. Method b performs one HTTP range request over the study's
contiguous byte span, parses the local headers and inflates the entries with `zlib`. MB is 10^6
bytes, and bytes are the requested range lengths excluding HTTP overhead. Studies were chosen by
compressed size at the 10th percentile, median and 90th percentile; the first method run on each
study is noted.

| Study | Files | Compressed bytes | Uncompressed | First method | Method | Bytes | Seconds | MB/s | Requests |
|---|---|---|---|---|---|---|---|---|---|
| p10 | 184 | 49,342,371 | 96.6 MB | a | a | 49,361,875 | 299.42 | 0.16 | 184 |
| p10 | | | | | b | 49,361,875 | 7.52 | 6.56 | 1 |
| median | 232 | 64,391,008 | 121.9 MB | b | b | 64,415,600 | 11.77 | 5.47 | 1 |
| median | | | | | a | 64,415,600 | 380.46 | 0.17 | 232 |
| p90 | 274 | 85,509,045 | 143.9 MB | a | a | 85,538,089 | 479.95 | 0.18 | 274 |
| p90 | | | | | b | 85,538,089 | 12.10 | 7.07 | 1 |

Methods a and b produced byte-identical files for all three studies, and in method b every entry's
CRC32 from its local header matched. Method a is latency-bound, with one request per entry; method
b was 30 to 45 times faster. Total transfer for the whole measurement was 671,375,841 bytes in 699
range requests, including the 253,306,703 bytes for the central directory.

Scope: `train/` is used. `test/` is skipped because its labels are not in the archive. Derived data
is stored privately, outside the repository, in a format decided in ADR 0002.

### Derived store

Ingestion writes one directory per study under `<data_dir>/rspect/derived/store/studies/`, named
by study id. It holds the preprocessed lung crop as a sharded Zarr v3 array of int16 HU, its
attributes (spec hashes, spacing, mask status, `voxels_sha256`) and a run record. No raw DICOM is
stored: the source bytes are discarded after conversion. The representation is decided in
`docs/decisions/0002-volume-representation-and-ingestion.md`, and the store layout and the
ingestion runner in `docs/decisions/0003-store-layout-and-ingestion-runner.md`.

`store/manifest.parquet` holds one row per study with the source geometry, the crop, the QC flags,
the spec hashes and the integrity hash. It is a rebuildable snapshot, not an authority.

Two commands read the store without changing it. `ctpa-triage ingest validate` checks the studies,
their voxel hashes and the manifest. `ctpa-triage ingest qc` writes a visual QC sheet of
selected lung crops. Both are described in the README.

The full run under preprocessing spec v3 stored 7,161 done studies and quarantined 118, all for
`slice_geometry`. The stored size is 163,679,170,069 bytes (163.68 GB). The mask statuses of the
done studies are `ok` 6,854, `narrow` 195, `short_extent` 55 and `implausible_volume` 57. The
manifest column `non_chest` marks 3 studies that do not show a chest (s0707, s5011 and s5031). It
is a label, and those studies stay in the store.

## CAD-PE (clot localization and demo images)

CAD-PE is distributed through IEEE DataPort (DOI 10.21227/9bw7-6823, https://ieee-dataport.org/open-access/cad-pe).
The dataset page states the license as Creative Commons Attribution (checked 2026-12-28; the
page names no version). Attribution is required and is on the demo page. The files are NRRD
volumes and are stored under `<data_dir>/cadpe/`, never in git. Three studies (001, 003 and 005)
are run through the unchanged spec v3 transform to make the images of `docs/demo/`. No model
trained on RSPECT is run on CAD-PE and no prediction is shown, because serving such a model needs
RSNA permission.

## 4. INSPECT

### Source and terms

INSPECT is distributed by Stanford AIMI through Redivis (DOI 10.71718/aqrb-et67). The data use
agreement permits non-commercial use only, prohibits derivative works and prohibits sharing the
download link. The release used here is dated 2025-06-11.

### Files and join keys

| File | Rows | Key columns |
|---|---|---|
| `labels` | 23,248 | `impression_id` |
| `splits` | 23,248 | `impression_id`, `person_id`, `split` |
| `study_mapping` | 23,248 | `impression_id`, `person_id`, `image_id`, `provenance` |
| `study_metadata` | 23,248 | `impression_id` |
| `series_metadata` | 108,092 | `image_id` |
| `impressions` | 23,248 | Radiology report text; only row count and column names read |

`impression_id` joins `labels`, `splits`, `study_mapping` and `study_metadata`. `image_id` joins
`study_mapping` to `series_metadata`. `person_id` identifies the patient.

### Data quality findings

- `labels` contains 12 `impression_id` values that appear twice (23,248 rows, 23,236 unique). The
  duplicated rows agree on `pe_positive` in all 12 cases. Labels are deduplicated on
  `impression_id` before any use.
- 12 rows in `splits` have no label after deduplication: 11 in train and 1 in test.
- 15 of the 23,248 `image_id` values in `study_mapping` have no row in `series_metadata`: 4 in
  the labelled test split, 11 in train and none in valid.
- `series_metadata` has 964 fully duplicated rows.
- `SliceThickness` is null in 22,901 of 108,092 rows and `Manufacturer` in 5,137.

### What a `series_metadata` row represents

A row is not a slice and not an image volume. There are 108,092 rows for 23,233 `image_id` values,
with 1 to 41 rows per `image_id` (median 5). `num_slices` varies within an `image_id` for 18,191 of
the 23,233, and the number of rows equals `num_slices` for only 118 of them. `num_slices` has a
median of 202 and a maximum of 2,109, and 32,311 rows have `num_slices` = 1. Every `image_id` has at
least one row with `num_slices` of 50 or more (1 to 24 such rows).

`ImagePositionPatient` varies between the rows of an `image_id` (x and y for 18,113 `image_id`
values, z for 18,219), as do `InstanceNumber` (18,217), `SliceThickness` (18,164) and
`PixelSpacing` (18,108). `Manufacturer` varies within an `image_id` in 25 cases. The table has no
series identifier column. The pattern is consistent with one row per series (or per instance group)
of an `image_id`, with header values taken from a single instance of that group. This reading is
inferred from the aggregates above and was not confirmed against DICOM headers.

Convention used in this project: where one value per study is needed, the row with the largest
`num_slices` represents the study.

### Label semantics

`pe_positive` is identical to `pe_positive_nlp` in all 23,248 rows of this release. Per the INSPECT
paper, labels were curated from radiology reports, not from image review. The label file also
holds `pe_acute`, `pe_subsegmentalonly`, mortality, readmission and pulmonary hypertension
outcomes, and time-to-event columns; this project uses `pe_positive`.

### Split sizes and prevalence

Counts are after deduplicating labels and excluding the 12 unlabelled split rows.

| Split | Studies | PE-positive | Prevalence |
|---|---|---|---|
| train | 18,934 | 3,919 | 20.70% |
| valid | 1,089 | 188 | 17.26% |
| test | 3,213 | 577 | 17.96% |

### Provenance and RSPECT overlap

`provenance` takes three values: `INSPECT`, `radfusion` and `rsna`. Counts of labelled studies:

| Provenance | train | valid | test |
|---|---|---|---|
| INSPECT | 17,584 | 1,089 | 3,213 |
| radfusion | 772 | 0 | 0 |
| rsna | 578 | 0 | 0 |

The 578 `rsna` studies belong to 545 persons. Stanford is an RSPECT contributing site, so the
`rsna` value is treated as marking studies that overlap with RSPECT; this reading of the label was
not verified against RSPECT identifiers. No person has studies in more than one split.

Exclusion rule for external validation: exclude every study of any `person_id` that has at least
one study with `provenance` = `rsna`. Effect on each evaluation split:

| Split | Labelled studies | Excluded by (a) `provenance` = `rsna` | Excluded by (b) person has an `rsna` study | Remaining | PE-positive remaining |
|---|---|---|---|---|---|
| valid | 1,089 | 0 | 0 | 1,089 | 188 |
| test | 3,213 | 0 | 0 | 3,213 | 577 |

All `rsna` studies and all persons with an `rsna` study are in the train split, so the rule removes
nothing from valid or test in this release. The rule remains the project policy for any other
release or split assignment of INSPECT.

### Scanner and slice thickness of the test split

Each study is described by its largest series (see the convention above). The test split has 3,213
labelled studies, 4 of which have no `series_metadata` row.

| Manufacturer | Studies |
|---|---|
| Siemens | 1,632 |
| GE Medical Systems | 451 |
| Toshiba | 427 |
| Not recorded | 703 |

Slice thickness of the largest series, over the 3,209 studies with metadata: median 1.0 mm,
interquartile range 0.75 to 1.0 mm, 10th to 90th percentile 0.62 to 1.25 mm.

| Slice thickness | Studies |
|---|---|
| 1 mm or less | 2,728 |
| above 1 to 1.5 mm | 471 |
| above 1.5 to 2 mm | 1 |
| above 2 to 3 mm | 8 |
| above 3 to 5 mm | 1 |
| above 5 mm | 0 |

The median largest series has 454 slices (10th to 90th percentile 277 to 881).

### Evaluation mode

Each scan is streamed, passed through the model and discarded. Only predictions are persisted. No
INSPECT image is written to disk.

## 5. Known limitations

- RSPECT contains no site or vendor information, although the contribution of positive training
  studies is strongly imbalanced between two institutions (60.2% and 28.7%). Site effects cannot
  be measured or corrected from the archive.
- RSPECT labels in the training portion are single-reader. The internal test set is held out from
  this portion and has single-reader labels as well. The triple-read test portion has no labels in
  the archive.
- INSPECT labels are derived from radiology reports, not from image review.
- Prevalence differs between datasets: 30.38% positive in RSPECT training (indeterminate studies
  counted as not positive) against 17.96% in the INSPECT test split.
- RSPECT slice thickness is measured from the manifest of the spec v3 store (7,161 done studies):
  the median is 1.25 mm, 4.3% of the studies are at 1.0 mm or less (305 of 7,161) and 43 studies
  are above 2.0 mm. 85% of INSPECT test studies have a largest series of 1 mm or less. The two
  measures are not identical: one is the slice thickness of each study, the other the thickness of
  the largest series. The shift between the datasets is quantified. Its effect on a model is not
  assessed here.
- `series_metadata` has no series identifier, and 22% of INSPECT test studies have no recorded
  manufacturer; scanner-level analysis of INSPECT is therefore partial.
- Streaming throughput was measured once, on three studies, from a home connection in Vienna, and
  will differ on other networks. The full run was network-bound: it took days on networks other
  than the home connection (see "Addendum: full run" in
  `docs/decisions/0002-volume-representation-and-ingestion.md`).

## 6. References

- Colak E, et al. The RSNA Pulmonary Embolism CT Dataset. Radiology: Artificial Intelligence,
  2021. doi:10.1148/ryai.2021200254
- RSNA-PED dataset card. doi:10.1148/atlas.1763165061264
- Colak E, et al. Augmentation of the RSNA Pulmonary Embolism CT Dataset with Bounding Box
  Annotations and Anatomic Localization of Pulmonary Emboli. Radiology: Artificial Intelligence,
  2023. doi:10.1148/ryai.230001
- Huang S-C, et al. INSPECT: A Multimodal Dataset for Pulmonary Embolism Diagnosis and Prognosis.
  NeurIPS Datasets and Benchmarks, 2023. arXiv:2311.10798
- INSPECT dataset. doi:10.71718/aqrb-et67

### Acknowledgement

This research used data provided by the Stanford Center for Artificial Intelligence in Medicine and
Imaging (AIMI). AIMI curated a publicly available imaging data repository containing clinical
imaging and data from Stanford Health Care, the Stanford Children's Hospital, the University
Healthcare Alliance and Packard Children's Health Alliance clinics provisioned for research use by
the Stanford Medicine Research Data Repository (STARR).

### CAD-PE reference marks and folds

The CAD-PE challenge paper (Gonzalez et al., arXiv 2003.13440) says the 91 scans were annotated
by at least one radiologist who segmented all visible pulmonary emboli. Who marked which scan is
not documented, so the repository says "reference marks". One scan per patient is assumed and
not verified. Scans 002 and 031 have empty masks, so 89 of 91 contain clots; 317 clots in total,
6 of them lost when resampled to 1.5 mm. The cross-validation folds (case ids only, seed 42) are in
`docs/folds.json` (JSON content identical to the file on disk, plus a final newline); sha256 `e4c8b3a8fd4b2cf05213a5b2f7b0aafaa2c79adbef7d580e4e552bac1095c437`.
All 182 image and mask files are `left-posterior-superior` NRRD volumes with positive,
axis-aligned directions (checked 2026-12-30).
