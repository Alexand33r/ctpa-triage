# 3. Store layout and ingestion runner

Date: 2026-11-17

## Status

Accepted

## Context

ADR 0002 decided what is stored per study. This record decides the on-disk layout of the store
and the runner that fills it. The runner joins the merged ingest code (`fetch_span`,
`iter_entries`, `build_volume`) to `preprocess_volume` and writes a private store plus a manifest.
It has to survive an unattended run of about 12 hours on one Mac with 16 GB of memory, resume
after a kill, and never leave a half-published study.

A design and risk review preceded this record. It verified the following by running code outside
the repository (zarr 3.4.2, numcodecs 0.17.1, scipy 1.18.1, httpx 0.28.1, Python 3.12):

- `zarr.create_array` with `chunks`, `shards` and a `BloscCodec` (zstd, bitshuffle) works in Zarr
  v3 format. Sharding and blosc combine, and the array is exactly two files on disk: `zarr.json`
  and `c/0/0/0`.
- The shard shape must be a multiple of the inner chunk shape. A shard larger than the array is
  accepted. The store spec always passes the shuffle explicitly.
- Writing the same data twice gives byte-identical files. The array reads back correctly after
  its directory is renamed.
- Flipping one byte in the shard file reads back without an error and with wrong voxels. Only the
  shard index carries a checksum.
- `scipy.ndimage` `zoom`, `label`, `binary_closing` and `binary_fill_holes`, and `zlib` inflate,
  release the GIL.
- httpx logs the full request URL at INFO on the `httpx` logger. `Timeout(60, connect=10)` gives
  read, write and pool timeouts of 60 s each, per operation.

What was not verified is listed under "Unverified assumptions to confirm during implementation".

## Decisions

1. Store layout and codec. Each study is one Zarr v3 array with chunk shape `(8, 384, 384)` and
   shard shape `(ceil(n/8)*8, 384, 384)` for `n` stored slices. The codec is blosc with zstd,
   clevel 5, bitshuffle and blocksize 0. There is no per-chunk checksum codec. The dependency
   floor is `zarr>=3.4.2`. The layout under `<data_dir>/rspect/derived/` is:

   ```
   stage1_selection.parquet                (existing)
   store/
     LOCK                                  flock, one runner at a time
     studies/<study_id>/volume.zarr/       zarr.json, c/0/0/0
     studies/<study_id>/run.json           timings and run telemetry
     quarantine/<study_id>.json
     tmp/                                  same filesystem, wiped at startup
     manifest.parquet                      rebuildable snapshot
     logs/run-<UTC>.log
   ```

   - Directories are named by `study_id`: `s` plus the zero-padded rank of the study in the
     output of `compute_study_spans` (archive offset order over all train studies). The study
     key lives only in the array attributes and the manifest.
   - Array attributes hold only deterministic fields: `schema_version`, `study_key`, `study_id`,
     `spec_hash`, `store_spec_hash`, the store spec, `voxels_sha256`, mask status, crop fields,
     output spacings, the three lung measurements, the `StudyGeometry` fields, `entry_count` and
     `compressed_bytes`. Timings go in `run.json`. Labels are joined when the manifest is built.
   - A frozen `StoreSpec` holds `version`, `dtype`, `chunk_slices`, `cname`, `clevel`, `shuffle`,
     `window_level` and `window_width`. `store_spec_hash` is a truncated sha256 of its canonical
     JSON. It lives in a new `ctpa_triage/store/` package, not under `ingest/`.
   - `StoreSpec` carries the dtype, but only the int16 spec (HU, no window) is built in PR 5a.
     The uint8 spec and its quantiser are added only if the stage-1 projection exceeds 200 GB,
     per the dtype rule of ADR 0002.
   - The slice chunk size belongs to `StoreSpec`, not to `PreprocessSpec`.

   Reason: one chunk is 2.36 MB of int16, so a slab reader gets a few chunks per sample and a
   study has about 30 index entries. The value 8 is not measured; changing it later is a local
   re-encode, not a refetch. `OSError` messages quote paths, so a study key in a path would leak
   into logs. Deterministic attributes keep `volume.zarr/` byte-comparable between runs, and a
   label fix does not touch stored arrays. `spec_hash` identifies voxel values; chunking and
   codec are a lossless representation of them, so a layout change must not change `spec_hash`
   and trigger a refetch. Later readers need the store spec without importing ingest.

2. Publish protocol. A study is published by one directory rename:

   1. The worker writes `tmp/<study_id>.<run_id>/volume.zarr` and `run.json`.
   2. Every file is flushed with `os.fsync`, then the directory, then its parent, before each
      rename.
   3. The parent process renames `tmp/<study_id>.<run_id>` to `studies/<study_id>` and fsyncs
      `studies/`.
   4. The parent deletes any `quarantine/<study_id>.json`.

   Done means: `studies/<study_id>/volume.zarr/zarr.json` exists at the final path with
   `spec_hash` and `store_spec_hash` equal to the run's. Nothing else counts. Only the parent
   renames. Nothing tidies `tmp/` on exit; only startup does, under the lock.

   The guarantee is safety against `kill -9` and process death: after either, every study is
   fully published or absent. No power-loss guarantee is claimed, and `F_FULLFSYNC` is not used.

   Reason: one atomic step publishes voxels and record together, so they cannot disagree.
   Crash-only cleanup means a `kill -9` and a clean exit take the same path.

3. Manifest. Per-study records are the truth and `manifest.parquet` is a derived snapshot. A
   done study's record is its `zarr.json` attributes plus `run.json`. A quarantined study's
   record is one JSON file. The runner rebuilds `manifest.parquet` at startup and at every exit
   (temp file, `os.fsync`, `os.replace`). The schema is an explicit `pa.schema`, never inferred.
   Enums are strings validated against `StrEnum`s in code. Rows cover every selected study,
   including pending ones.

   | Group | Columns |
   |---|---|
   | Identity | `study_key` string, `study_id` string, `study_index` int32, `state` string (`done`, `quarantined`, `pending`) |
   | Failure | `quarantine_reason` string, `failed_stage` string (`fetch`, `unzip`, `decode`, `preprocess`, `store`), `error_type` string, `error_message` string, `study_attempts` int8 |
   | Labels | `group` string, `negative_exam_for_pe`, `indeterminate`, `rv_lv_ratio_gte_1`, `central_pe` bool, `size_tercile` int8, `in_stage1` bool |
   | Source | `entry_count` int32, `compressed_bytes` int64, `fetched_bytes` int64, `crc_verified_entries` int32 |
   | Geometry | `source_slice_count`, `source_rows`, `source_columns` int32; `source_row_spacing_mm`, `source_column_spacing_mm`, `slice_thickness_mm`, `z_spacing_median_mm`, `z_spacing_min_mm`, `z_spacing_max_mm`, `kvp` float64; `image_orientation` list of 6 float64; `convolution_kernel` string; `bits_stored`, `pixel_representation` int8; `transfer_syntax_uid`, `transfer_syntax_name` string |
   | Crop and QC | `mask_status` string (`ok`, `no_component`, `narrow`, `short_extent`, `implausible_volume`), `is_fallback` bool, `crop_z_start`, `crop_z_stop`, `crop_y_start`, `crop_x_start`, `crop_side_px` int32, `output_row_spacing_mm`, `output_column_spacing_mm`, `output_z_spacing_mm`, `lung_volume_ml`, `lung_width_mm`, `lung_extent_z_mm` float64 |
   | Specs | `spec_hash`, `store_spec_hash`, `store_dtype` string, `chunk_slices` int16 |
   | Shape and size | `stored_slices`, `stored_rows`, `stored_columns` int32, `uncompressed_bytes`, `stored_bytes` int64 |
   | Integrity | `voxels_sha256` string: sha256 of the stored-dtype array as C-order little-endian bytes |
   | Timings | `fetch_seconds`, `unzip_seconds`, `decode_seconds`, `preprocess_seconds`, `store_seconds`, `total_seconds` float64, `worker_peak_rss_bytes` int64, `completed_at` timestamp[us, UTC], `run_id`, `package_version`, `zarr_version` string |

   The mask statuses are QC flags on done studies, never quarantine (ADR 0002 decision 3).
   For `unexpected_error` the `error_message` column holds the exception class name only.

   Reason: rewriting one Parquet file per study leaves two sources of truth that disagree after
   a crash between the study rename and the manifest rewrite. The integrity value is over
   decoded voxels because a damaged shard decodes without error, and it survives a re-encode.

4. Resume semantics. Resume never reads `manifest.parquet`. It scans the directories.

   - Startup takes the lock, deletes everything under `tmp/`, then scans.
   - Done with matching hashes: skip.
   - Done with a mismatching hash: redo. The new study is built in `tmp/`, the old directory is
     renamed into `tmp/`, the new one is renamed in, and the old one is deleted.
   - Quarantined: governed by `--retry-quarantined` (decision 5). Done wins over a record.
   - The runner recomputes spans from the index and aborts if the selection file disagrees.

   Reason: replacing a non-empty directory is not atomic, so the redo case needs two renames. A
   crash between them leaves the study absent, which is "not done", never half.

5. Error taxonomy. Every class in `ingest/errors.py` below `IngestError` has one outcome.

   | Error | Outcome | Quarantine reason | Retried on default rerun |
   |---|---|---|---|
   | `UnsupportedCompressionError`, `NonContiguousStudyError`, `InconsistentLabelsError`, `ConflictingLabelsError`, `StudySetMismatchError`, `InsufficientCandidatesError` | Run abort before any fetch, exit 1 | none | Fails again until inputs are fixed |
   | `RangeResponseError` | Breaker rule 1; isolated cases quarantine | `range_response` | Yes |
   | `RetriesExhaustedError` | Breaker rule 2; requeued up to 2 times in the run, then quarantine | `fetch_retries_exhausted` | Yes |
   | `ShortBodyError` | Cannot escape `fetch_span`; if it does, treated as `RetriesExhaustedError` | `fetch_retries_exhausted` | Yes |
   | `LocalHeaderError` | Quarantine | `zip_local_header` | Yes |
   | `CrcMismatchError` | Quarantine | `zip_crc_mismatch` | Yes |
   | `InflatedSizeError` | Quarantine | `zip_inflate` | Yes |
   | `DicomParseError` | Quarantine | `dicom_parse` | No |
   | `UnsupportedPixelEncodingError` | Quarantine | `pixel_encoding` | No |
   | `InconsistentSliceGeometryError` | Quarantine | `slice_geometry` | No |
   | `HuRangeError` | Quarantine | `hu_range` | No |
   | Exception from `preprocess_volume` | Quarantine | `preprocess_error` | No |
   | Output breaks the contract (shape, dtype, `spec_hash`) | Run abort, exit 4: a code bug | none | n/a |
   | Worker process dies (segfault, OOM kill) | Slot rebuilt, study retried once, then quarantine; more than 3 crashes abort the run, exit 4 | `worker_crash` | No |
   | `OSError` on store write, or disk below `--min-free-gb` | Run abort, exit 5 | none | n/a |
   | Any other exception in a worker | Quarantine, class name only | `unexpected_error` | No |

   `--retry-quarantined transient` (the default) reruns the "Yes" rows. `all` also reruns the
   "No" rows, which is what follows a code fix. `none` reruns nothing.

   Reason: a damaged span is cheap to refetch, so the zip reasons are retried. A decode or
   geometry failure is a property of the study or the code, so refetching does not help.

6. Circuit breaker. A preflight fetch of the first 4 bytes of the archive (expects
   `PK\x03\x04`) runs before any study. Three rules run in the parent:

   1. Source-fatal. 3 consecutive `RangeResponseError` with no successful fetch between them:
      abort, exit 4. Their quarantine records are held in memory until a fetch succeeds and are
      discarded on abort.
   2. Source-transient. 4 consecutive `RetriesExhaustedError`: stop dispatching, pause for a
      fixed 60 s, then probe one study. Success resumes and requeues the held studies. Failure
      pauses for another 60 s. There is no doubling. Abort with exit 4 after `--max-outage`
      (default 30 minutes).
   3. Systematic. 8 consecutive quarantines of any other reason with no done study between, or
      more than 20% quarantined after 50 finished: abort, exit 4. These records are kept.

   Reason: a dead URL aborts, an outage pauses and a bad study quarantines; three failures need
   three responses. Discarding held records means a dead URL quarantines nothing. A fixed pause
   is simpler to test than a doubling one, and at most 30 probes fit in the default window.

7. Runner concurrency and memory. One worker process per slot runs the whole pipeline for one
   study: fetch, unzip, decode, preprocess, encode, hash and write to `tmp/`. The parent only
   schedules, publishes, runs the breaker and writes records.

   - Each slot is its own `ProcessPoolExecutor(max_workers=1, max_tasks_per_child=200)` with the
     spawn context.
   - Each worker creates one `httpx.Client` with `build_client` in its initializer. The archive
     URL is passed through `initargs`, never in task arguments. No client is shared.
   - Workers = `fetch_concurrency + 1`, capped at 8. Each worker fetches, and there is no
     cross-process fetch semaphore, so peak connections can reach the worker count: 5 with the
     default `fetch_concurrency=4`. This stays inside the 4 to 8 range measured in ADR 0002.
   - Backpressure is the slot count. The parent submits a study only when a slot frees.
   - Each worker calls `configure_blosc()` in its initializer, which disables blosc threads;
     `write_volume` refuses to write otherwise.
   - The worker drops the span after `build_volume` and the `HuVolume` after `preprocess_volume`.

   Memory per in-flight study. All figures are estimates for 250 slices, with C = 65 MB
   compressed and U = 131 MB of int16 input:

   | Stage | Live copies | Estimated peak |
   |---|---|---|
   | Imports | pandas, pydicom, scipy, zarr | about 0.2 GB |
   | Fetch | the span; twice until the copy is removed in 5-pre | C to 2C, 65 to 130 MB |
   | Unzip and parse | span plus every dataset's `PixelData` | C + U, 196 MB |
   | Decode | span, shrinking datasets, filling `voxels` | C + U, 196 MB |
   | Preprocess | input U, output 74 MB, internals unknown | 0.4 to 1.0 GB |
   | Encode and write | output 74 MB plus the encoded shard | about 150 MB |

   Estimated peak is 0.8 to 1.3 GB per worker, so 4 to 6.5 GB for 5 workers. A 1,083-slice study
   scales that by about 4.3. The setting for 16 GB is `fetch_concurrency=4` with 5 workers. 8
   workers are allowed only after stage 1 shows the maximum `worker_peak_rss_bytes` times 8
   below 10 GB.

   Wall time, estimated from the 11.3 MB/s that ADR 0002 measured at 4 connections: about 20
   minutes for stage 1 (200 studies, about 13.5 GB) and 12 to 13 hours for the full run with
   retries. A fetch takes an estimated 23 s per connection and CPU work 2 to 5.5 s per study.

   Reason: pydicom parsing holds the GIL and GDCM is unverified, so processes make the design
   independent of which library releases it, and they contain a native crash. With one executor
   per slot, the parent knows which study was in a pool that broke. A connection idles while its
   worker does CPU work, so one extra worker keeps about four connections busy on average. A
   semaphore would add cross-process state for a difference of one connection.

8. Signals.

   - Workers ignore SIGINT in their initializer, because Ctrl-C reaches the whole process group.
   - First SIGINT or SIGTERM: stop submitting, let in-flight studies finish and publish (about
     30 s, estimated), write the manifest, exit 130.
   - Second SIGINT: kill the workers, discard in-flight work, rebuild the manifest from disk,
     exit 130. `tmp/` is cleaned at the next start.

   Reason: only the parent renames, so no signal can leave a half-published study.

9. CLI. The command is `ctpa-triage ingest run`.

   | Option | Default | Meaning |
   |---|---|---|
   | `--subset [stage1\|all]` | `stage1` | The full run must be asked for |
   | `--store-spec [int16]` | `int16` | `uint8` becomes a choice only if the dtype rule selects it |
   | `--workers N` | `fetch_concurrency + 1` | At most 8. `fetch_concurrency` itself stays in `Settings` |
   | `--retry-quarantined [transient\|all\|none]` | `transient` | See decision 5 |
   | `--limit N` | none | Process at most N pending studies |
   | `--max-outage MINUTES` | 30 | Breaker rule 2 |
   | `--min-free-gb N` | 20 | Checked at start and before each submit |

   Exit codes: 0 complete with nothing quarantined; 1 settings or inputs invalid (existing
   convention); 2 usage error; 3 complete with at least one study quarantined; 4 breaker or
   contract abort; 5 lock held, disk floor or write error; 130 interrupted.

10. Logging policy.

    - One stderr line every 30 s: done, quarantined, pending, MB/s, ETA. No progress bar.
    - One log file per run at INFO under `store/logs/`. Workers log through a `QueueHandler`.
    - The `httpx` and `httpcore` loggers are set to WARNING.
    - Studies are identified in logs by `study_id` only.
    - `IngestError` messages are logged as they are; their contract excludes identifiers. Other
      exceptions are logged as class name plus file, line and function per frame, never the
      message, which may quote dataset values.
    - The final summary gives counts per state and per quarantine reason, mask status by label
      group, stored bytes and the projection to 7,279 studies.

    Reason: at INFO httpx writes the full request URL, and the license forbids sharing it.

## Amendments to ADR 0002

Three statements in ADR 0002 are corrected here. ADR 0002 changes only through its dated addenda (stage 1, spec v3).

1. Decision 5 says the shard covers the whole study. That is only possible with shard shape
   `(ceil(n/8)*8, 384, 384)`, not `(n, 384, 384)`, because the shard shape must be a multiple of
   the chunk shape. A 250-slice study has a 256-slice shard.
2. Decision 5 says the slice-group size is fixed in the versioned spec. The spec meant is the
   store spec (`StoreSpec`, `store_spec_hash`), not the preprocessing spec.
3. Decision 2 says slices are sorted by the z component of `ImagePositionPatient`. The code
   sorts by its projection onto the slice normal (`_sorted_by_normal` in `ingest/volume.py`).
   The code is the better rule and the ADR text follows it.

## Ingest hardening in 5-pre

Six defects in the merged code that would hurt a 12 hour run are fixed first, in PR 5-pre.

1. Retry budget. `MAX_ATTEMPTS` is 3 and the jittered backoff is at most 1 s and then 2 s, so a
   two-minute network drop fails every in-flight study. Fix: 6 attempts, base 2 s, cap 60 s, and
   honour `Retry-After` on 429 and 503.
2. Resumed range. A retry in `fetch_span` restarts the span at byte 0. Fix: keep the received
   bytes across attempts and request from `start + len(body)`.
3. Whole-response deadline. `READ_TIMEOUT_SECONDS` applies per read, so a trickling connection
   never times out and removes one slot for the rest of the run. Fix: a monotonic deadline in
   the `iter_raw` loop (for example 120 s plus the span length at 0.25 MB/s), raising
   `_RetryableError`.
4. Orientation (review finding 5). Orientation is checked for consistency but never recorded,
   so a prone, feet-first or tilted study cannot be found afterwards. Fix: one orientation field
   with the six `ImageOrientationPatient` values in `StudyGeometry` and the manifest. No pixel
   change.
5. Decode exceptions (review finding 6). `_decode` catches only `RuntimeError` and `ValueError`
   around `pixel_array`; any other type escapes with a message that may quote dataset values.
   Fix: catch `Exception` there, as `_read_slice` does for `dcmread`.
6. Copies (review finding 7). `bytes(body)` doubles the span at the end of every fetch. Fix:
   preallocate `bytearray(expected)`, fill it in place and return it without copying.

Review finding 4, the `httpx` logger level, goes to 5d, where logging is first configured.
Review finding 8, study key extraction (`str.split` over 1.79 million rows) and passing each
worker only its own study's rows, goes to 5c.

## Test strategy

- Automatic kill-and-resume. `publish` and the manifest writer take an injectable fault hook,
  called at each step: shard written, attributes written, `run.json` written, after fsync, old
  directory moved aside (redo case), after the final rename, before the quarantine record is
  deleted, manifest temp file written. For each step a test raises there, reruns and compares
  with an uninterrupted run: every file under `studies/*/volume.zarr` byte-equal, deterministic
  manifest columns equal, `tmp/` empty.
- One real-process variant. A subprocess runs the runner against the local `RangeServer` with a
  hook that calls `os._exit(137)`. No test hook is read from the environment in production code.
- Quarantine per reason. One synthetic study per quarantine row of decision 5, on the existing
  `zip_archive`, `range_server` and `dicom_slice` fixtures; asserts reason, stage, no publish.
- Circuit breaker. A pure state-machine unit test per rule, plus an integration test with status
  403 injected for every request: exit 4 and zero quarantine records.
- Idempotent rerun. A second run fetches only the preflight and leaves every file byte-equal.
- Log hygiene. The log output of a run with failures has neither the server URL nor a study key.
- Pytest constraint. With `--import-mode=importlib` and spawn, test-module functions cannot be
  pickled into workers. The runner takes an executor factory: logic tests run in-process,
  process tests use the real `preprocess_volume`.

Manual procedure for stage 1, written in 5d and executed with the stage-1 run:

1. Start `caffeinate -i ctpa-triage ingest run --subset stage1`.
2. After about 50 done studies, `kill -9` the parent.
3. Check that `tmp/` holds only leftovers and `studies/` only complete directories.
4. Rerun to completion. Check that earlier studies were skipped and the exit code is 0 or 3.
5. Repeat once with a single Ctrl-C and once with Wi-Fi off for 2 minutes.
6. Run the validation command over the result and record the outcome in the ADR 0002 addendum.

## Implementation plan

One PR would be about 1,000 source lines plus tests, so the work is split into five.

| PR | Scope | Done when | Model |
|---|---|---|---|
| 5-pre | Review findings 1, 2, 3, 5, 6 and 7 in `ingest/fetch.py` and `ingest/volume.py` | Existing tests pass; new tests for the deadline, the resumed range and the longer backoff | sonnet: small, exactly specified edits |
| 5a | `store/spec.py`, `store/volume_store.py`; adds `zarr>=3.4.2`; int16 spec only | Write, read, sha256, publish, redo swap and scan tested; on-disk layout asserted as two files | sonnet: the API is pinned by the review |
| 5b | `ingest/outcome.py` (reasons, classification table), `ingest/breaker.py`, `ingest/manifest.py` | Every error class maps to a row of decision 5; schema round-trips with all-null columns; breaker rules unit-tested | sonnet: pure functions and tables |
| 5c | `ingest/worker.py`, `ingest/runner.py`; review finding 8 | The whole test strategy except the CLI tests passes | opus in plan mode: processes, signals and crash attribution across files |
| 5d | `cli.py` `ingest run`, logging setup with review finding 4, README section with the manual procedure | Exit codes and log hygiene tested through `CliRunner` | sonnet: thin layer over 5c |

Verification for every PR: `uv run ruff check`, `uv run ruff format --check`, `uv run mypy`,
`uv run pytest`, then `git diff --stat` before any commit.

## Unverified assumptions to confirm during implementation

None of the following was verified. Each is confirmed in the PR that first depends on it.

- That `create_array(shards=...)` exists before zarr 3.4.2. Only 3.4.2 was run.
- Whether python-gdcm or pydicom release the GIL.
- Which `scipy.ndimage` functions preprocessing calls, and its peak memory.
- That zarr reads only the needed byte ranges for one slice group.
- Blosc byte-determinism across thread counts or library versions. Only one configuration ran.
- That `preprocess_volume` is bit-deterministic. The byte-identical resume test depends on it.
- httpx `Client` thread safety, `os.fsync` on files and directories on macOS (no power-loss
  guarantee depends on it), `flock` release on process death, and
  `ProcessPoolExecutor(max_tasks_per_child=...)` under spawn. All from memory of documentation.
- Any pyarrow API, including the list type used for `image_orientation`.
- Whether the archive URL expires or redirects.
- The index memory figures behind review finding 8, which are estimates.

The review also listed passing a multiprocessing semaphore through `initargs`. It no longer
applies, because decision 7 has no semaphore.

## Errata from implementation

1. `BloscCodec` does not default to no shuffle. The zarr documentation says it chooses per dtype,
   and the store spec always passes the shuffle explicitly.
2. zarr skips chunks equal to the fill value by default, so `write_volume` sets
   `write_empty_chunks` to True to keep the two-file layout for any volume.
3. Blosc output is byte-deterministic only with threads disabled. With threads it differed even
   between two runs at the same thread count. `configure_blosc()` disables them and
   `write_volume` refuses to write otherwise.
4. `blocksize` is a `StoreSpec` field, so every codec parameter is covered by `store_spec_hash`.

## Amendments from task 6

1. Resume. A published directory that is not a complete study is redone through the replace path
   of decision 4. That covers a `zarr.json` that is missing or unreadable, missing hashes, or a
   missing shard file. Before, the run aborted with exit 4. `scan_studies` now stats the shard and
   never reads it.

   Reason: a damaged directory is "not done", like an absent one. The replace path already moves
   the old directory aside, so no extra cleanup is needed.

2. Validation. `ctpa-triage ingest validate` reads the store only and takes the store lock.
   - Defects per study: `metadata_unreadable`, `shard_missing`, `run_record_invalid`,
     `attributes_invalid`, `voxels_unreadable`, `voxels_mismatch` (sha256 of the decoded voxels),
     `record_invalid` and `manifest_mismatch`. Store-level defects: `manifest_missing` and
     `manifest_unreadable`.
   - Counts that are not defects: stale studies, quarantine records shadowed by a published study,
     leftovers in `tmp/`, published studies outside the manifest, and unexpected entries. A
     killed quarantine record write leaves its temporary file in `quarantine/`, and validate
     counts it as an unexpected entry.
   - Exit codes: 0 no defects; 1 settings invalid or no store; 2 usage; 3 at least one defect;
     4 unexpected error; 5 lock held.
   - Repair is manual: with no run active, delete the defective study directories, then rerun
     `ingest run` with the same subset.
   - An `--evict` option was rejected.

   Reason: validation is the only check of `voxels_sha256`, and a damaged shard decodes without
   an error (Consequences). `--evict` would add a destructive flag for a case that follows only
   a power loss.

## Amendments from stage 1

1. Mask status. `mask_status` gains `implausible_volume` (lung volume outside 500 to 10,000 ml),
   which triggers the fallback crop.

   Reason: stage-1 QC found masks of 1.6 ml, 27.7 ml and 12,969 ml marked `ok`, one of which
   cropped away most of the lungs.

2. Validation. `ctpa-triage ingest validate` reports manifest findings as counts, not defects: the
   manifest state (`ok`, `missing` or `unreadable`) and the number of studies the manifest is out
   of date for. `manifest_mismatch`, `manifest_missing`, `manifest_unreadable` and the
   store-level defects are removed.

   Reason: the manifest is a snapshot that a kill leaves out of date, and the next run rebuilds it
   (decision 3).

## Amendments from spec v3

1. Quarantine reason. `unsupported_orientation` joins the reasons of decision 5. It is not in
   `RETRIED_BY_DEFAULT`, so `--retry-quarantined transient` leaves it quarantined, and it is
   retried only under `--retry-quarantined all`. `none` never retries it.

   Reason: the orientation is a property of the source headers, so a rerun cannot change it. Only
   a code fix that accepts the orientation justifies a retry.

2. Manifest columns. The manifest gains `patient_position` (string, null when the header is
   missing), `instance_direction` (int8: 1, -1 or 0), `inplane_rot180` (bool), `z_flipped` (bool)
   and `non_chest` (bool). The first four are also attributes of the study in the store. `non_chest`
   is only in the manifest, read from the packaged list.

   Reason: they record the facts that decide the orientation corrections, so the lists can be
   audited against the headers without reading the studies.

3. Validate defect. `z_flip_mismatch` is a defect of a current study. It is reported when
   `z_flipped` differs from membership of the packaged z-flip list, or when a study that is
   PatientPosition HFS with convolution kernel `B` differs from that membership. Stale studies
   are not checked. The report also counts the listed studies that are not current.

   Reason: a wrong or incomplete list would otherwise leave studies upside down with no signal.

4. Explicit study ids. `ingest run --study-id s####` is repeatable and adds that study to stage 1.
   It is rejected with `--subset all`. An id that is not in the archive raises
   `UnknownStudyIdError`, and the run exits 1 before any fetch and before the manifest is written.
   With it, the manifest covers the stage-1 studies plus the given ones.

   Reason: the pilot of spec v3 needed the 43 listed studies and the E studies outside stage 1
   without ingesting the whole store.

## Consequences

- A chunk or codec change is a local re-encode under a new `store_spec_hash`. Only a
  preprocessing change costs a refetch.
- `manifest.parquet` is never authoritative. A reader during a run sees the startup snapshot.
- After a power loss a study can count as done and still be damaged. A damaged shard decodes
  without error, so only rechecking `voxels_sha256` in the validation command catches it.
- "Byte-identical" holds for one zarr and blosc version, and for deterministic preprocessing.
- Peak connections are 5 by default, one more than the default of 4 in ADR 0002 decision 7.
- If the dtype rule selects uint8, a further PR adds the spec and the quantiser to the store
  package, and its shuffle setting is decided by re-encoding the stage-1 store locally.
- The memory gate for 8 workers rests on stage 1, which may not contain the largest study.

## Rejected alternatives

- `zarr>=3.0` as the floor. Rejected because only 3.4.2 was run.
- One slice per chunk, or chunks split in-plane. Rejected because a full-volume read would need
  about 250 decode dispatches, and no reader wants part of a slice.
- A per-chunk crc32c codec. Rejected because it is unverified here and adds a read-time cost
  for every later consumer. `voxels_sha256` plus validation covers silent corruption.
- Study keys as directory names. Rejected because `OSError` messages quote paths.
- Chunk size in `PreprocessSpec`. Rejected because a layout change would then change
  `spec_hash` and force a refetch, inference would carry a storage setting it never uses, and
  an int16 and a uint8 store of the same transform would have different `spec_hash` values.
- Rewriting one Parquet manifest per study. Rejected because a crash between the study rename
  and the manifest rewrite leaves two sources of truth that disagree.
- Fetch threads feeding a CPU process pool. Rejected because it needs a pickle of about 65 MB
  per study and a bounded queue.
- One shared process pool. Rejected because it cannot attribute a crash to a study.
- A cross-process fetch semaphore. Rejected because it adds shared state to save one connection.
- Doubling the pause in breaker rule 2. Rejected because a fixed pause is simpler to test.
- `F_FULLFSYNC`. Rejected because the guarantee covers process death only.
- Building the uint8 spec and quantiser now. Rejected because the rule may never select it.
- One PR for all of task 5. Rejected because of its size and its four mixed concerns.
