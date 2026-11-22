# CTPA Triage

Pulmonary embolism worklist prioritization on CT pulmonary angiography, with abstention and external validation.

Status: Under active development.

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
| `--store-spec [int16]` | `int16` | Stored voxel format. |
| `--workers N` | `fetch_concurrency + 1` | Worker processes, 1 to 8. |
| `--retry-quarantined [transient\|all\|none]` | `transient` | Which quarantined studies a rerun retries. `all` follows a code fix. |
| `--limit N` | none | Process at most N pending studies. |
| `--max-outage MINUTES` | 30 | How long a source outage may last before the run aborts. |
| `--min-free-gb N` | 20 | Free disk space required at the start and before each study. |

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

### Manual kill-and-resume procedure

Run this once with the stage-1 run, and record the outcome in the ADR 0002 addendum.

1. Start `caffeinate -i ctpa-triage ingest run --subset stage1`.
2. After about 50 done studies, `kill -9` the parent process.
3. Check that `store/tmp/` holds only leftovers and `store/studies/` only complete directories.
4. Rerun the same command to completion. Check that earlier studies were skipped and that the exit code is 0 or 3.
5. Repeat steps 1 to 4 once with a single Ctrl-C instead of `kill -9`, and once with Wi-Fi off for 2 minutes.
6. Run the validation command (added in a later task) over the store and record the outcome in the ADR 0002 addendum.
