# CTPA Triage

Pulmonary embolism worklist prioritization on CT pulmonary angiography, with abstention and external validation.

Status: Under active development.

Ingestion: 7,161 of 7,279 RSPECT studies preprocessed under spec v3 (163.68 GB), 118 quarantined; no model results yet.

Research use only. Not a medical device and not for diagnosis or patient care.

## Development

```sh
make setup
make check
```

## Ingestion

Ingestion copies the selected RSPECT studies from the remote archive into a local Zarr store under `<data_dir>/rspect/derived/store/`, preprocessing each one on the way. It resumes where it stopped, so a run can be repeated until everything is done. The design is in `docs/decisions/0003-store-layout-and-ingestion-runner.md`.

### Prerequisites

- A `.env` file (or environment) that sets `CTPA_ARCHIVE_URL` and `CTPA_DATA_DIR`. `CTPA_FETCH_CONCURRENCY` is optional.
- The RSPECT metadata under `<data_dir>/rspect/metadata/`.
- A stage-1 selection, written by `ctpa-triage ingest plan`. Run it first.

### Run stage 1

```sh
ctpa-triage ingest plan
ctpa-triage ingest run --subset stage1
```

Options of `ctpa-triage ingest run`:

| Option | Default | Meaning |
|---|---|---|
| `--subset [stage1\|all]` | `stage1` | Which studies to ingest. The full run must be asked for. |
| `--study-id s####` | none | Repeatable. Adds a study by id to stage 1. Cannot be combined with `--subset all`. |
| `--store-spec [int16]` | `int16` | Stored voxel format. |
| `--workers N` | `fetch_concurrency + 1` | Worker processes, 1 to 8. |
| `--retry-quarantined [transient\|all\|none]` | `transient` | Which quarantined studies a rerun retries. `all` follows a code fix. |
| `--limit N` | none | Process at most N pending studies. |
| `--max-outage MINUTES` | 30 | How long a source outage may last before the run aborts. |
| `--min-free-gb N` | 20 | Free disk space required at the start and before each study. |

With `--study-id` the manifest covers exactly the stage-1 studies plus the given ones, and the projection in the store summary is not representative.

The manifest column `non_chest` marks the studies that do not show a chest. It is a label, not a filter, and it comes from a packaged list that is not part of the preprocessing spec, so changing that list needs no re-ingest.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Complete, nothing quarantined. |
| 1 | Settings or inputs invalid. |
| 2 | Usage error. |
| 3 | Complete, at least one study quarantined. |
| 4 | Aborted by the circuit breaker or a contract violation. Also an unexpected error in the run. |
| 5 | Lock held by another runner, disk below the floor, or a write error. |
| 130 | Interrupted. |

Each run writes one log file, `run-<UTC timestamp>.log`, under `store/logs/`. It logs studies by study id only. Warnings and errors also go to stderr.

Every 30 seconds one progress line goes to stderr: `progress: done N | quarantined N | pending N | X MB/s | ETA H:MM:SS`. `done` includes studies published by earlier runs. The rate behind the ETA counts only studies finished during this run, and the ETA is `unknown` until one has finished. The ETA counts every pending study of the subset, so with `--limit` it overstates the time. When the run ends, a store summary follows on stderr: counts per state and per quarantine reason, mask status per label group, stored bytes, and the projection to 7,279 studies.

A Ctrl-C during startup takes effect only after the preflight, because the index and labels load first.

### Validate the store

```sh
ctpa-triage ingest validate > validation-report.txt
```

The command reads the store only. It never reads the archive, the index, `train.csv` or the selection, and it changes nothing in the store. It takes the store lock, so it cannot run while `ingest run` holds it, and a run cannot start while it validates.

It checks:

- Every directory under `store/studies/`. `zarr.json` must parse and carry the spec hashes, and the shard file must exist. `run.json` must be a JSON object. The attributes must agree with the directory name, the store spec, the mask status, and the stored shape and dtype. For a current study they must also carry `patient_position` (a string or null), `instance_direction` (-1, 0 or 1), and `inplane_rot180` and `z_flipped` (booleans). The voxels must decode, and their sha256 must equal `voxels_sha256`. This last check is the only one that finds a shard damaged by a power loss.
- Every quarantine record under `store/quarantine/`.
- `store/manifest.parquet` against the studies on disk. Its findings are reported on stdout and are never defects, because the manifest is a snapshot that every run rebuilds at its start and exit. After a kill it is legitimately out of date.

Defects:

| Defect | Meaning |
|---|---|
| `metadata_unreadable` | `zarr.json` is missing, unreadable, or lacks the spec hashes. |
| `shard_missing` | The shard file `volume.zarr/c/0/0/0` is missing. |
| `run_record_invalid` | `run.json` is missing or not a JSON object. |
| `attributes_invalid` | An attribute, the shape or the dtype is inconsistent. |
| `voxels_unreadable` | The voxels do not decode. |
| `voxels_mismatch` | The voxels decode, but their sha256 differs from `voxels_sha256`. |
| `record_invalid` | A quarantine record is unreadable or names another study. |
| `z_flip_mismatch` | A current study disagrees with the packaged list of studies whose z axis ingestion reverses: `z_flipped` differs from the list, or a listed study is not HFS with convolution kernel `B`, or an unlisted one is. |

These findings are counted but are not defects, and they keep exit code 0:

- stale studies, made with another spec and redone by the next run;
- quarantine records shadowed by a published study, deleted by the next run;
- leftovers in `store/tmp/`, wiped by the next run;
- the manifest state, `ok`, `missing` or `unreadable` (it cannot be read with the expected schema), rebuilt by the next run;
- studies the manifest is out of date for: a done row disagrees with the study on disk, or the row of a current study without defects is not done. The next run rebuilds the manifest. The count is 0 unless the state is `ok`;
- published studies outside the manifest, which lie outside the last run's subset;
- unexpected entries, which are counted but never named;
- studies on the z-flip list that are not current. On a store that holds only part of the dataset, such as stage 1, most of the 43 listed studies are counted here.

stderr gets one progress line every 30 seconds, `validate: N of M studies checked`. Then it gets one line per defective study, `<study_id>: <defect>, <defect>`. stdout holds counts only, with no study ids or study keys, so it can be redirected into a report file.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | No defects. |
| 1 | Settings invalid, or no store at the data directory. |
| 2 | Usage error. |
| 3 | At least one defect. |
| 4 | Unexpected error. |
| 5 | Another process holds the store lock. |

### Visual QC

```sh
ctpa-triage ingest qc
ctpa-triage ingest qc --mask-status short_extent --mask-status implausible_volume
ctpa-triage ingest qc --study-id s0279 --study-id s1759
```

The command writes a static HTML sheet of the stage-1 lung crops to `<data_dir>/rspect/derived/qc/stage1-<UTC timestamp>/`, and prints that path relative to the data directory. The repeatable option `--mask-status` (`no_component`, `narrow`, `short_extent`, `implausible_volume` or `ok`) replaces the stage-1 selection with the done studies of any stage that have one of the given mask statuses, for example to look at every `short_extent` study of the full run. The sheet then goes to `<data_dir>/rspect/derived/qc/mask-<statuses sorted, joined by "-">-<UTC timestamp>/`, and its title says which statuses it shows. A selection that matches no study writes an empty page and reports 0 studies. The repeatable option `--study-id` (`s` and four digits, otherwise exit 2) selects the done studies with those ids, in any stage, and cannot be combined with `--mask-status` (exit 2). The sheet then goes to `<data_dir>/rspect/derived/qc/ids-<n>-<UTC timestamp>/`, with n the number of distinct ids, and its title is `QC sheet: selected studies (<n>)`. An id that is not done or not in the manifest gets a line `<study_id>: not found` on stderr. The exit code stays as below unless every id is missing, which exits 1. It reads the store only, takes the store lock, and fails if the output directory already exists.

The sheet covers every study that is done and in stage 1. Each study gets one tile, `tiles/<study_id>.png`: the axial, coronal and sagittal views through the middle of the stored volume in the lung window (level -600 HU, width 1500 HU), side by side. The side views are resampled along z to the physical aspect ratio, with superior at the top. `index.html` groups the studies by mask status (`no_component`, `narrow`, `short_extent`, `implausible_volume`, `ok`) and then by label group, and shows study id, group, mask status, stored slices, lung volume (ml) and lung z-extent (mm) under each tile. The header shows the generation time (UTC), the spec hash and the store spec hash. Open it in a browser. Look at the non-`ok` sections first.

A study whose volume cannot be read gets a placeholder instead of a tile. stdout has the counts per section. stderr has one line per unreadable study, `<study_id>: unreadable`.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Every study rendered. |
| 1 | Settings invalid, no store or manifest, the output directory exists, or every `--study-id` is not found. |
| 2 | Usage error. |
| 3 | At least one unreadable study. |
| 4 | Unexpected error. |
| 5 | Another process holds the store lock. |

QC sheets are derived images. They stay under the data directory and are never committed, shared or placed in a synced folder.

### Repair the store

1. Make sure no `ctpa-triage ingest run` is active.
2. Delete `store/studies/<study_id>` for each study reported with `voxels_mismatch`, `voxels_unreadable` or `attributes_invalid`.
3. Rerun `ctpa-triage ingest run` with the same subset. It refetches the deleted studies.
4. Run `ctpa-triage ingest validate` again.

A partial delete is safe: the runner redoes any study directory that is not a complete study.

Deleting a study does not fix `z_flip_mismatch` when the z-flip list is wrong: the runner would rebuild it against the same list. Change the list file and `z_flip_list_sha256` in `preprocessing/spec.py` together. That changes the spec hash and rebuilds every study.

### Manual kill-and-resume procedure

Run this once with the stage-1 run, and record the outcome in the ADR 0002 addendum.

1. Start `caffeinate -i ctpa-triage ingest run --subset stage1`.
2. After about 50 done studies, `kill -9` the parent process.
3. Check that `store/tmp/` holds only leftovers and `store/studies/` only complete directories.
4. Rerun the same command to completion. Check that earlier studies were skipped and that the exit code is 0 or 3.
5. Repeat steps 1 to 4 once with a single Ctrl-C instead of `kill -9`, and once with Wi-Fi off for 2 minutes.
6. Run `ctpa-triage ingest validate` over the store and record the outcome in the ADR 0002 addendum.

## Acknowledgements

This research used data provided by the Stanford Center for Artificial Intelligence in Medicine and Imaging (AIMI). AIMI curated a publicly available imaging data repository containing clinical imaging and data from Stanford Health Care, the Stanford Children's Hospital, the University Healthcare Alliance and Packard Children's Health Alliance clinics provisioned for research use by the Stanford Medicine Research Data Repository (STARR).

RSPECT is used under the RSNA MIRA non-commercial license; see `docs/data.md`.
