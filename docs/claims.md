# Claims register

Every factual sentence and number used in the README, the demo page (`src/ctpa_triage/demo/page.py`,
`content.py`, `charts.py`), the film captions (`src/ctpa_triage/demo/film.py`), the model card and the
results files. A claim with no source is removed. Nothing here says that a doctor or any other
person reviewed or approved the project. The independent reviews planned for this register are AI
reviews.

Written 2026-12-30 against branch `feat/anatomy-filter` (4d2a9ed). v2 training was still running, so
no v2 result exists.

## Status words

- verified: the source was opened or the number recomputed from the saved result files.
- withdrawn: the claim is false or misleading as published. A correction is needed.
- pending v2: it is a model number; it must be recomputed from the v2 result files before any use.
- fix wording: the fact is true, the sentence is not (wrong scope, wrong number, overstated).
- unsourced - remove: no source exists. Delete the sentence.

## Unsourced sentences: removed (2026-12-30, after the AI reviews)

All seven were removed or reworded; none remains in README, model card or `docs/`.

1. U1, U2 (README "Problem": worklist delay and benefit of triage): replaced by a "Motivation"
   paragraph that makes no factual claim about wait times.
2. U3 (arteries, veins, airways): now sourced to NHLBI (blood flow and lungs pages) in
   `docs/medical-sources.md`; "airways carry air" is dropped from the layer text.
3. U4 ("One scanner family mix"): removed; the model card says the scanner and protocol mix of
   CAD-PE is not documented here.
4. U5 ("Sixteen axial slabs can miss small emboli"): reworded as a design risk, not a measurement.
5. U6 ("A blocked lung artery needs urgent treatment"): kept in the film only with the NHS link in
   `docs/medical-sources.md`.
6. C84 ("Minutes count"): removed everywhere (grep found no occurrence in source or docs).

Fixed in the same pass: C1 to C6 and C9 (README, `docs/clot-results.md`, model card now lead with
95 of 317 at 1.08 false alarms per scan; the old figures are named as withdrawn), C25 (6 of 317
clots lost, counted from the prepared files: e0032, e0119, e0169, e0367, e0505, e0778), C26
(89 of 91), C50/C51 (491.6 GB compressed for the train rows, 533 GB for the whole archive including
test), C58 ("a lung-coverage audit flagged 103 scans under an earlier version, none under the
final one"), C32 and the RSPECT one-study-per-patient statement (an assumption, not verified).
Still open: the live page `docs/demo/index.html` and the film still show v1 text until they are
rebuilt from the final model; C38 (release checked: it exists and is now marked superseded; the
v1 weights do not load in current code); C42 (the CAD-PE paper abstract gives 75% at 2 and 70% at
1 false positives per scan on its 20-scan evaluation set, checked 2026-12-30).

## Result files used

- v1 model results: `~/data/ctpa-triage/cadpe/derived/results/model/fold{0..4}.json`; rule baseline
  `.../results/rule/fold{0..4}.json`; folds `.../derived/folds.json` (fold sizes 19, 18, 18, 18, 18).
- v2 validation results exist only for fold 0 (`.../results-v2/model-val/fold0.json`). No v2 test result.
- RSPECT baseline: `docs/results.md`, ADR 0004, produced by `ctpa-triage eval test --report docs/results.md`.
- Ingestion facts: `docs/data.md` and ADR 0002 (spec v3 full run).
- Recompute used for this register (read only): `load_results`, `compute`, `threshold_at`, `summarize`
  from `ctpa_triage.clot` on the v1 files. Results:
  - Threshold from the other four folds, 1 false positive per scan target: 95 of 317 clots, 98 false
    alarms over 91 scans (1.08 per scan). Small 15 of 106, medium 19 of 105, large 61 of 106, central 70
    of 160, peripheral 25 of 157.
  - Threshold set on each fold's own test scans (withdrawn): 160 of 317 clots at 1.00 per scan.
  - One pooled threshold at 2 per scan: 169 of 317; small 30, medium 40, large 99, central 115,
    peripheral 54. These are the numbers in `docs/clot-results.md`.
  - FROC per fold, mean and sd over 5 folds: 0.52 (0.11), 0.56 (0.11), 0.62 (0.08) at 1, 2, 4 per scan;
    mean Dice of detected clots 0.14 (0.07). The mean of per-fold sensitivities is a curve value with a
    threshold chosen on the same fold, which is why it must not be called an operating-point result.
  - Intensity rule: 0 of 317 at any setting; Dice 0.03 (0.01).
  - Scans without a reference clot: 002 and 031, so 89 of 91 contain clots.
  (Spread over folds in the new report is the sample standard deviation, so the sd values in
  rows C1 to C5 are slightly larger: 0.52 ± 0.13, 0.56 ± 0.12, 0.62 ± 0.09, Dice 0.14 ± 0.08.)

## Register

### Clot model: headline and results (README, `docs/clot-results.md`, model card, page, film)

| id | claim | where used | source | status |
|---|---|---|---|---|
| C1 | "finds about half of radiologist-marked clots at one false alarm per scan (5-fold cross-validation, sensitivity 0.52 ± 0.11" | README top; model card Results; `docs/clot-results.md` table | v1 result files via `summarize`: per-fold FROC value at 1 FP, mean 0.52, sd 0.11. The threshold is read from each fold's own test scans. Honest value: 95 of 317 (0.30) at 1.08 per scan, thresholds from other folds (ADR 0005 addendum, `headline.compute` with `threshold_at` on the other folds) | withdrawn. Lead with 95 of 317 at 1.08 false alarms per scan, say why it changed and that a corrected model (v2) is in training |
| C2 | "0.56 ± 0.11 at 2 and 0.62 ± 0.08 at 4" false positives per scan | model card; `docs/clot-results.md` | same as C1, same flaw | withdrawn |
| C3 | "0.93 for large clots, 0.28 for small" | README top | 99 of 106 and 30 of 106 at one pooled threshold of 2 false alarms per scan (`clot-results.md`). Mixes a 2 per scan setting with a 1 per scan sentence | withdrawn. Honest v1: large 61 of 106 (0.58), small 15 of 106 (0.14) at 1.08 per scan |
| C4 | "Dice of detected clots 0.14 ± 0.07"; Intensity rule 0.03 ± 0.01 | `clot-results.md`; model card | v1 result files, `summarize` mean_dice per fold. Dice is of detected clots only (found clots), so it is biased high | verified as computed; fix wording to say "of the clots found" |
| C5 | Table: 3D U-Net 0.52/0.56/0.62; intensity rule 0.00 at 1, 2, 4 | `clot-results.md` | v1 results, recomputed | verified as FROC values; withdrawn as operating-point claim (see C1). Rule row is verified: 0 of 317 |
| C6 | Failure tables "at the score threshold that allows 2 false positives per scan (pooled over all folds, 317 clots)": small 30/106, medium 40/105, large 99/106, central 115/160, peripheral 54/157 | `clot-results.md` | recomputed with one pooled threshold across five models with five score scales. The pooled threshold uses all test folds | withdrawn. Replace with threshold from other folds (small 15/106, medium 19/105, large 61/106, central 70/160, peripheral 25/157 at 1.08 per scan) |
| C7 | "Large clots: 61 of 106, not 99 of 106" (honest v1) | ADR 0005 addendum | recomputed here | verified |
| C8 | "with thresholds from other folds v1 finds 95 of 317 clots at 1.08 false alarms per scan" | ADR 0005 addendum | recomputed here: 95 of 317; 98 false alarms over 91 scans | verified |
| C9 | "The demo shows model regions at the score threshold that allows 1 false positive per scan, set on the other four folds (about 0.51)" | model card | v1 thresholds from other folds. 1.08 per scan observed, not 1.0. The 0.51 is a v1 score, meaningless for v2 | fix wording; pending v2 (threshold now comes from each model's own validation fold) |
| C10 | "The numbers on the page are therefore lower than the all-candidates view an earlier version showed." | model card | history (PR #39); no number given | fix wording: delete or give the numbers |
| C11 | "The model found X of 317 clots the doctors marked, with Y false alarms per scan." | page lead (`headline_text`) | generated from the result files at build time (`ctpa-triage demo build`) | pending v2 (generated, so correct once built from v2 files) |
| C12 | "It found A of B of the largest clots" / "only A of B of the smallest" | page | generated by `headline_text` | pending v2 |
| C13 | Centre vs edge sentence ("found N of M times") | page | generated | pending v2 |
| C14 | "Allowing more false alarms finds more clots. The marked point is the setting used here" | page FROC card | FROC mean curve over folds (`headline.compute`) | pending v2 |
| C15 | "These are whole counts of the 317 clots marked in CAD-PE, over 91 scans. Each model was judged on scans it never saw." | page results | `folds.json` (91 cases), result files; ADR 0005 item 2. 91 scans includes two with no clot | verified (counts); pending v2 for the model |
| C16 | "the model's threshold was set on its own validation scans, never on the scans it is judged on" | page results | true for the v2 design (ADR 0005 addendum). False for all v1 text | pending v2 |
| C17 | "Found N of 317 marked clots, ..." (film shot 8, dot grid) | film | `head.found`, generated | pending v2 |
| C18 | Dot grid: one dot per marked clot, found or missed, 317 | page, film | `ClotOutcome` list from results | pending v2 |
| C19 | Film "Doctor marked N of N" counters and per-scan "A doctor marked N clots in this scan." | film shots 4 | findings.json from `clot export`, including lost clots (`reference_clots`) | pending v2 (per-scan found/missed changes with the model) |
| C20 | Film shot 6: "Only X ml. The model missed it." | film | the volume of the median-size missed clot in the featured scan, generated | pending v2 |
| C21 | "89 of 91 scans contain clots" / "Scans 002 and 031 have empty masks." | README, `clot-results.md`, model card, page limits | recomputed here: cases 002 and 031 have no reference clot | verified |
| C22 | "This is localization on scans that almost all contain clots, not triage." | README, results, ADR 0005 | ADR 0005 context | verified |
| C23 | "Not a test for whether someone has a pulmonary embolism"; "False alarm rates on scans without PE are unknown." | page limits, model card | follows from C21 | verified |
| C24 | "Small clots are hard." / "The outlines are loose: the model locates clots, it does not measure them." / "One dataset, no external validation." | page limits, film shot 6, model card | small vs large from C3; Dice 0.14 from C4; single dataset from ADR 0005 | pending v2 for the numbers behind it; the sentence stands if v2 keeps the pattern |
| C25 | "Resampling to 1.5 mm loses the smallest clots; five of 317 vanished." | model card Limits | `lost_clots` in `prep-v1/*.npz` meta sums to 6, not 5 (counted here) | fix wording: 6 clots lost (verify the count after the v2 prep) |
| C26 | "Every scan has emboli" | model card Limits | false, 2 of 91 have none | withdrawn. Replace with "89 of 91" |
| C27 | "Outlines are loose" and "No viewer finding in this repository is a clinical statement." | model card | C4; policy statement | verified |
| C28 | "A comparison with nnU-Net was not run: ... about 9.5 s per iteration on Apple MPS" | model card, README Status, ADR 0005 | ADR 0005 addendum (benchmark of the default 3d_fullres plan) | verified (as stated in the ADR; no log file kept for this register) |
| C29 | "A simple intensity rule serves as a baseline" and it finds 0 | page "How it was built", results | ADR 0005 decision, `clot evaluate --method rule`, 0 of 317 | verified. Note: a rule that finds nothing is a weak baseline; say so |
| C30 | "Cross-validation keeps the test honest." | film shot 7 caption | no source. True only if thresholds also come from other data (not so for v1) | fix wording / pending v2. Remove if v2 is not clean |
| C31 | "every scan shown here was held out when its model was trained" | page "How it was built" | ADR 0005 item 2 (5 folds, one model per fold, test fold is the model's own) | verified. Note: v1 and v2 test results have been seen, so any v3 is development, not a blind test |
| C32 | "5-fold cross-validation at scan level (one scan per patient), seed 42" | page engineers, ADR 0005 | ADR 0005 item 2; `folds.json` | verified. One scan per patient is stated by the dataset notes in ADR 0005; no separate source checked |
| C33 | "Per-clot sensitivity at set false alarm rates (FROC), as in the CAD-PE challenge" | page engineers | ADR 0005; CAD-PE challenge paper arXiv 2003.13440 | verified. CAD-PE challenge numbers (0.70 at 1, 0.75 at 2) are on a 20-scan test set: never quote next to ours without saying they are not comparable |
| C34 | "about 55 scans per fold for training, 18 for choosing the epoch, 18 held out" | model card Training data | ADR 0005 item 2 and `folds.json` (fold sizes 19, 18, 18, 18, 18; with 91 scans: 91 - 18 - 18 = 55) | verified (fold 0 has 19 test scans, so 54 train) |
| C35 | "MONAI 3D U-Net (5 levels, 16 to 256 channels, 2 residual units), one input channel, one output logit." | model card | ADR 0005 item 3. For v1 the output head was defective (ADR 0005 addendum: ceiling near 0.52 probability). The "one output logit" is the v2 `ClotNet` design | pending v2. State that v1 had the defect |
| C36 | "windowed from -150 to 450 HU", "resampled to 1.5 mm isotropic" | model card | ADR 0005 items 1 and 3 | verified |
| C37 | "grouped into candidates above 0.2" (probability), ranked by maximum logit | model card | ADR 0005 item 4 and third addendum (logits) | verified; the addendum text should be echoed in the model card |
| C38 | "Weights published on the GitHub Release `clot-weights-v1`" | model card | release tag; not re-checked here | needs check (`gh release view clot-weights-v1`). v1 weights have the head defect |
| C39 | "Large clots are found far more often than small ones, central more often than peripheral." | model card | C3, C6 (70/160 vs 25/157 central vs peripheral) | verified for v1; pending v2 |
| C40 | "central and peripheral clots from the masks (centroid within half of the lung crop's half-extent of its centre)" | model card; findings panel | `clot/export.py`, `clot/headline.py` central rule | verified in code (definition, not a medical standard). Say it is this project's definition |
| C41 | Size groups "small (below 165 mm3), medium (165 to 1,003 mm3), large (above 1,003 mm3)" | `clot-results.md` | tertiles of the 317 clot volumes (`headline.compute`, percentiles 33.3 and 66.7) | verified. They are tertiles of this dataset, not clinical size classes |
| C42 | "The CAD-PE challenge paper reports a best 0.70 at 1 and 0.75 at 2 false positives per scan" | not yet in public text | CLAUDE.md Review 3 cites arXiv 2003.13440 | needs source check before any use |

### Anatomy filter and vessel tree

| id | claim | where used | source | status |
|---|---|---|---|---|
| C43 | "pulmonary vessel tree (TotalSegmentator)" arteries and veins computed with `lung_vessels` | README visual demo, model card, page, film | ADR 0005 (TotalSegmentator, `vessels/` output, ts.log) | verified for the existence of the output; see C44 for the credit |
| C44 | TotalSegmentator "listed by the README as openly available for any usage under Apache-2.0"; weights from the GitHub release `v2.5.0-weights`; "the README states no separate weights license" | model card; ADR 0005 addendum | ADR 0005 addendum (README and GitHub API checked 2026-12-30); Zenodo 7064718 is the old Task 258 model, not what the demo uses | verified in the ADR; re-open the README at release time because licences can change |
| C45 | Citations: Wasserthal et al., Radiology: AI 2023, doi 10.1148/ryai.230024; doi 10.1038/s41597-025-06074-6; arXiv 2404.03010 | model card | TotalSegmentator README citation request | verified by the ADR; the page and film should carry the same credit (check) |
| C46 | "Anatomy filter ... a clot can only sit in a lung artery" | ADR 0005 addendum, not on the page | protocol; no result exists | pending v2. No claim about benefit until the paired per-fold differences exist |

### RSPECT pipeline and triage baseline (README, `docs/results.md`, page, film shot 7)

| id | claim | where used | source | status |
|---|---|---|---|---|
| C50 | "7,279 training studies in a 533 GB archive were read in place; no full download." | README Pipeline facts | `docs/data.md`: sum of compressed entry sizes 533.22 GB (all 7,279 train studies plus test), compressed size of the train rows 491.59 GB | fix wording: the two sizes differ by what they count. Use one definition, and use the same in README and film |
| C51 | "a 492 GB archive" | film shot 7 caption, page "Scans arrive" | `docs/data.md` line 50: train compressed 491.59 GB | verified for the train portion; inconsistent with C50 |
| C52 | "7,161 studies were preprocessed and stored (163.68 GB); 118 were quarantined" | README, page, film | `docs/data.md` line 175; ADR 0002 spec v3 item 7 (7,161 done, 118 quarantined, 163,679,170,069 bytes) | verified |
| C53 | "118 quarantined, all because the slice geometry was inconsistent" (`slice_geometry`) | page | `docs/data.md`; ADR 0002 | verified |
| C54 | "Every stored study has a voxel checksum, and `ingest validate` re-checks the whole store." | README | ADR 0003; ADR 0002 item 7 ("ingest validate: exit 0, 7,161 current studies, 0 defects") | verified |
| C55 | "The ingest run resumes after a kill and publishes each study atomically." | README | ADR 0003 (atomic publish), ADR 0002 (run that resumed 2026-12-03) | verified |
| C56 | "3 studies that do not show a chest are flagged and excluded from evaluation." | README | `docs/data.md` (s0707, s5011, s5031), ADR 0002 | verified |
| C57 | "43 upside-down scans were found and turned back" | page, film shot 7 | ADR 0002 spec v3 (43 z-flip list); `docs/data.md` | verified |
| C58 | "the 103 scans with an erased lung in an earlier version were fixed: none remain" | page | ADR 0002: "103 suspects in the v2 store under the audit metric, 0 in v3" | fix wording: "103 suspects under an audit metric, none in v3". "Erased lung" is the audit's name for it |
| C59 | "Bad scans are caught: 118 rejected, upside-down ones turned." | film | C52, C57 | verified |
| C60 | Mask statuses ok 6,854, narrow 195, short_extent 55, implausible_volume 57 | page charts (`MASK_STATUS`) | `docs/data.md` line 177; ADR 0002 | verified |
| C61 | "Streaming ingestion ... raw files are never stored" | page | ADR 0003 (stream and discard) | verified |
| C62 | "Versioned, hashed preprocessing; Zarr store and Parquet manifest" | page, film | ADR 0002/0003, `preprocessing/` | verified |
| C63 | "Labels come from a single reader on the training portion." | README Limitations | `docs/data.md` lines 113 and 321 | verified |
| C64 | "RSPECT terms forbid publishing data, derived data and trained weights, so none are included." | README Limitations | ADR 0005 context ("terms forbid publishing models trained on it"); `docs/data.md` | verified for models; for "derived data" the exact clause is not quoted in the repo: add the clause or soften |
| C65 | "Studies: train 5,011 (1,523 positive), val 1,074 (326), test 1,073 (326)", split 70/15/15 stratified, seed 42 | `results.md`, README | ADR 0004; `docs/results.md` split table (results of `ctpa-triage eval split`) | verified against the report; 1,073 test studies scored once |
| C66 | RSPECT baseline AUROC 0.50, 0.54 (0.51 to 0.57), 0.65 (0.62 to 0.68); AUPRC 0.30 (0.28 to 0.33), 0.34 (0.30 to 0.38), 0.45 (0.39 to 0.51) | README table, `results.md`, page (`BASELINE_AUROC`) | `docs/results.md`, ADR 0004, `ctpa-triage eval test --report docs/results.md` | verified against the report. The result was scored once, so no tuning on test |
| C67 | "Specificity at 0.90 sensitivity is about 0.21." | README Limitations | `docs/results.md` B2 0.21 (0.16 to 0.28) | verified |
| C68 | "a frozen natural-image encoder carries some PE signal that site and scanner metadata does not explain" | README | B2 0.65 against B1 0.54 | verified as a reading of C66; it is not proof that the signal is PE |
| C69 | Architecture: 16 slabs, frozen DINOv2-small, 768 values, logistic regression tuned on validation | README mermaid | ADR 0004 items 3, 4, 6 | verified |
| C70 | "indeterminate counted as not positive" | README | `docs/data.md`, ADR 0004 | verified |
| C71 | "Failure breakdown by mask status, slice thickness and kernel" | README | `docs/results.md` | verified |
| C72 | "RSPECT is used under the RSNA MIRA non-commercial license" | README | `docs/data.md` | verified (as recorded; the licence text itself is not in the repo) |
| C73 | "No external validation yet; the Stanford INSPECT dataset is planned" | README | `docs/data.md` | verified as intent. Not a result |
| C74 | Stanford AIMI acknowledgement paragraph | README | wording required by the INSPECT terms (`docs/data.md`) | verified |
| C75 | "Sixteen axial slabs ... per study, PE window" | README | ADR 0004 | verified |

### Film (`film.py`) and music

| id | claim | where used | source | status |
|---|---|---|---|---|
| C80 | "Somewhere in these images is a blood clot." then "Here it is, marked by a doctor." | film shot 1 | framing sentence; the clot is the reference mask of CAD-PE | verified (the mark is a CAD-PE reference, not a live doctor) |
| C81 | "Slice N of M" | film shot 1 | scan header (real count) | verified, generated |
| C82 | "A clot blocks blood flow to part of the lung." | film shot 2 | NHS "Pulmonary embolism", https://www.nhs.uk/conditions/pulmonary-embolism/ (blood clot that blocks a blood vessel in the lungs) | verified (the film caption paraphrases "part of the lung", which the page does not say) |
| C83 | "A blocked lung artery needs urgent treatment." | film shot 2 | NHS pages in `docs/medical-sources.md` (urgent treatment) | verified |
| C84 | "Minutes count" | an earlier storyboard; `docs/medical-sources.md` says it was dropped | no source | unsourced - remove (make sure it is gone from film.py and page.py; grep found no occurrence) |
| C85 | "Illustration, not a real scan." and "Illustration: a CAD-PE slice turned upside down." | film | labelled illustrations | verified |
| C86 | Shot 5 "The AI reads the whole 3D scan. Then it shows what it found. Here is one clot it found, on the CT slice." | film | describes what the pipeline does (`clot predict`) | verified |
| C87 | Shot 7 stages, fields and RSPECT/CAD-PE labels | film (`STAGES`) | `HOW_BUILT` in content.py; ADR 0002, 0003, 0005 | verified. "7,161 studies, one at a time" refers to RSPECT only. "3D U-Net in PyTorch and MONAI" refers to CAD-PE only |
| C88 | "Tests, a model card and a web demo make it usable." and "tests at 100% coverage" | film, page | `pyproject.toml` pytest `--cov` and CLAUDE.md rule; `make check` | verified only after a green `make check` on the release commit |
| C89 | "Example images: CAD-PE" labels | film, page | CAD-PE CC BY 4.0, DOI 10.21227/9bw7-6823, `docs/data.md` | verified. "License CC BY" and the DOI are as recorded in `docs/data.md`; "CC BY 4.0" is quoted in ADR 0005 |
| C90 | "Music: Waiting II by Kistol (CC0)"; 98.4 s, -19.1 LUFS, normalised to -20 LUFS | end card, `docs/music.md` | https://opengameart.org/content/waiting-ii (checked 2026-12-30) | verified in `docs/music.md`. Alexander dislikes this track; the whole claim is replaced when a new track is chosen |
| C91 | The film is "up to 110 s", "12 words on screen at once" | CLAUDE.md design rules | design target, not a claim in public text | not public |
| C92 | "Research use only. Not a medical device." | film end card, README, model card | policy | verified |

### Page ("How it was built"), model card licences, preprocessing captions

| id | claim | where used | source | status |
|---|---|---|---|---|
| C100 | "The code has tests at 100% coverage, continuous integration, a model card and released weights." | page "You can click it" | CI config, `pyproject.toml` | verified when CI is green; "released weights" holds for v1 only (see C38) |
| C101 | "This page is a static site with no tracker and no outside request." | page | grep of `docs/demo/index.html`: only hyperlinks to GitHub and ieee-dataport, no loaded resource | verified for links; the built page must be rechecked after the rebuild |
| C102 | "A 3D U-Net (PyTorch and MONAI) ... trained on the 91 CAD-PE scans, not on the RSPECT studies, and every training run is tracked." | page | ADR 0005; MLflow in `pyproject.toml` | verified |
| C103 | Skills line (data engineering, ML, MLOps, tools) | end card, README top | `pyproject.toml` dependencies: httpx, mlflow, monai, nibabel, numpy, pandas, pillow, pyarrow, pydantic, pydicom, python-gdcm, pyvista, scikit-learn, scipy, torch, transformers, typer, zarr; dev: mypy, pytest, ruff, pre-commit, commitizen | verified for these. Do not name a tool outside this list. TotalSegmentator and niivue are used from a separate environment and as a vendored file, so they are not in `pyproject.toml` |
| C104 | Preprocessing captions 1 to 7 (raw slice, clip to -1024 to 1023 HU, find lungs, fill body, crop with 15 mm margin, resize to 384 by 384, radiologist marking) | page (`STAGES`) | ADR 0002 spec v3; `preprocessing/transform.py` | verified against the spec; values should be rechecked against `transform.py` constants at release |
| C105 | "The blue-green area is where a radiologist marked a blood clot ... real ground truth from the dataset, not a model prediction." | page | CAD-PE reference masks (`rs/*RefStd.nrrd`) | verified. Colours must match the final colour system; check "blue-green" |
| C106 | "Demo images ... resampled and cropped by this project's preprocessing." | page attribution | `content.py` ATTRIBUTION | verified |
| C107 | Licences: Code Apache-2.0; MONAI, MLflow Apache-2.0; PyTorch BSD-style; niivue BSD-2-Clause | model card, ADR 0005 | ADR 0005 licence table (PyPI and npm metadata) | verified |
| C108 | "Next candidates: a stronger encoder or a 3D model, abstention on indeterminate studies, and external validation." | README Status | plans only | not a claim; remove "Next" if the project closes after v3 (CLAUDE.md: no model work after v3) |
| C109 | "NHS: severe breathing difficulty means calling 999 or going to A&E; hospital treatment starts with an anticoagulant injection." | `docs/medical-sources.md` | NHS pages quoted there, checked 2026-12-30 | verified |
| C110 | "A CT scan of the lung arteries (CTPA) is used to find the clot." | `docs/medical-sources.md` | https://www.nhs.uk/conditions/pulmonary-embolism/diagnosis/ | verified |

## Open items for the next edit of this register

1. Replace C1 to C6 and C9 in README, `clot-results.md`, model card, page and the live `docs/demo/index.html`
   with the honest v1 result. Name the cause (thresholds set on the test folds, and the defective v1
   output head) and say that a corrected model is in training. This is the correction PR.
2. Delete U1 to U6. Fix C25, C26, C50/C51 and C58.
3. After v2 evaluation: regenerate every row marked pending v2 from the result files, never by hand.
4. Check C38 (release exists), C42 (paper numbers) and the exact RSPECT clause behind C64.
5. The reviewing subagents (radiologist, ML scientist, data engineer) are AI reviews. Do not write that
   a doctor approved or validated anything.
