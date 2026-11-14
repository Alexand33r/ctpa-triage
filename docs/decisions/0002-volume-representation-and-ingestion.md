# 2. Volume representation and ingestion

Date: 2026-11-14

## Status

Accepted

## Context

RSPECT is read in place from a remote archive by HTTP range requests (see `docs/data.md`). The
license forbids publishing preprocessed data, so derived data is private, and it has to fit on one
machine. This record decides what is stored per study, how it is produced and where. It covers
data representation and ingestion only. The model architecture is decided in a later ADR.

The measurements below were taken on 2026-11-14 from a home connection in Vienna. MB is 10^6
bytes. Every total for the full training set is a projection from a sample, not a measurement.

Geometry, measured on 12 studies sampled at the p10, p50 and p90 compressed sizes:

- All 12 studies are 512 x 512. In-plane spacing ranges from 0.49 to 0.83 mm.
- Slice thickness is 1.25 mm in all 12. Z-spacing is 1.25 mm in 11 studies and 0.80 mm in 1
  (overlapping reconstruction). No study has irregular z-spacing.
- Pixel encodings differ: 9 studies are 16-bit signed with a padding floor of -3024 HU, and 3 are
  12-bit unsigned. 1 of the 12 uses a JPEG Lossless transfer syntax.

Candidate representations, as medians over the same 12 studies. int16 candidates were compressed
with blosc2 zstd bitshuffle and the uint8 candidate with zstd level 3. Each total is a projection
of the median size per slice to 1,790,594 slices:

| Candidate | Median per study | Projected total |
|---|---|---|
| Full frame, int16 | 52.8 MB | about 396 GB |
| Lung crop resized to 384 x 384, int16 | 31.9 MB | about 252 GB |
| The same crop as uint8 in the PE window | 16.3 MB | about 125 GB |
| Full frame resized to 256 x 256, int16 (1.31 mm per pixel) | 13.9 MB | about 106 GB |

On these 12 studies, blosc2 bitshuffle beat zstd level 3 by 14 to 17% on int16 and was slightly
worse on uint8.

The lung box in that measurement was too loose: it spanned the full frame width and every slice.
It was also resized without preserving aspect ratio. The two 384 x 384 figures are therefore upper
bounds.

Per-study CPU cost on the same 12 studies: inflate took 0.13 to 0.36 s and DICOM parsing about
0.1 s (1.43 s for the JPEG Lossless study), against 7 to 22 s of fetch. Ingestion is
network-bound.

Parallel throughput, from one run per concurrency level:

| Concurrent requests | Aggregate MB/s | Projected hours for train/ |
|---|---|---|
| 1 | 6.62 | 20.6 |
| 4 | 11.30 | 12.1 |
| 8 | 13.45 | 10.2 |
| 16 | 7.54 | 18.1 |

There were zero errors and zero retries. The levels ran in increasing order, so time-of-day drift
is confounded with concurrency.

Constraints:

- The only machine is one personal Mac with about 470 GB free.
- Azure for Students does not include GPU virtual machines (Microsoft Q&A answers, checked
  2026-11-14).
- The archive is hosted in AWS.

## Decision

1. Representation. The stored volume keeps near-native in-plane resolution and per-slice access.

   Reason: slice-based and patch-based models both remain possible, so the storage decision does
   not preempt the architecture decision, which is made in a later ADR.

2. Preprocessing spec v1. The transform is deterministic and has these steps, in order:

   - Sort slices by the z component of `ImagePositionPatient`.
   - Convert to HU.
   - Clip to [-1024, 1023].
   - Compute a 3D lung mask from air inside the body, excluding components that touch the frame
     border.
   - Take a square in-plane crop around the lungs with a margin, preserving aspect ratio. Any part
     of the crop box outside the frame is padded with -1024.
   - Crop z to the lung extent.
   - Set voxels outside the body to -1024.
   - Resize in-plane to 384 x 384.

   There is no z-resampling. Output spacing is stored per study and is not normalized. The
   margin, the interpolation and the mask thresholds are fixed in the versioned spec during M2 and
   are covered by the spec hash.

   Reason: the 12-study measurement showed a loose box and a distorted aspect ratio, and both are
   corrected here. Excluding border-touching air removes the air around the patient, and a square
   crop keeps the pixel aspect ratio. A hashed, versioned spec makes every stored array traceable
   to the exact transform that produced it.

3. Mask failure. A lung-mask failure never excludes a study. A failed or implausible mask triggers
   a centered full-frame fallback crop and a QC flag in the manifest.

   Reason: mask failure is expected to be more frequent in studies with consolidation, effusion
   or collapse, because these reduce aerated lung. This was not measured. Excluding such studies
   would risk biasing evaluation toward healthier lungs.

4. Windowing. Windowing is applied at training and inference time while the stored dtype is
   int16.

   Reason: the window stays a model-side choice and the lung range is kept on disk.

5. Storage. Each study is one sharded Zarr v3 array, with the shard covering the whole study and
   chunks holding groups of slices, compressed with the blosc codec (zstd, bitshuffle). The
   slice-group size is fixed in the versioned spec. One Parquet manifest row per study holds the
   spec hash, the CRC verification result, the source geometry (pixel spacing, slice thickness,
   z-spacing, bits stored, transfer syntax name, KVP), the crop box, the output spacing and the QC
   flags. The manifest and all arrays live outside the repository.

   Stage 1 stores int16. The dtype of the full run follows one rule: int16 if the stage-1
   projection for 7,279 studies is at most 200 GB, otherwise uint8 with window level 100 and
   width 700.

   Reason: the zarr-python 3 documentation describes sharding as a Zarr v3 feature without an
   experimental marking. Shards are the unit of writing and chunks the unit of reading, which
   matches one writer per study and random access to slice groups. The blosc codec supports zstd
   with bitshuffle. The documentation shows sharding and the blosc codec separately, not combined
   in one example, and does not state the on-disk file layout of a single-shard array, so stage 1
   confirms both. The sizes in the Context section were measured with python-blosc2 and are
   indicative for this format. Stage 1 measures the real size. The 200 GB rule keeps the derived
   data within the free disk space with room for everything else.

6. Ingestion. Ingestion is a streaming transform: fetch one byte span per study, verify every
   CRC32, convert, write, and discard the source bytes. It is idempotent and resumable, keyed by
   study and spec hash. Raw DICOM is never stored. A spec change means a rerun, projected at
   about 12 hours.

   Reason: the train/ archive is 491.59 GB compressed (`docs/data.md`), which exceeds the roughly
   470 GB of free disk, so the source cannot be kept next to the derived data. A rerun costs time,
   not money.

7. Location and concurrency. Ingestion runs on the home machine with 4 concurrent range requests
   by default. The value is configurable up to a maximum of 8.

   Reason: 4 is the lower setting at which the single run was clearly faster than 1. The gain
   from 4 to 8 was 19% in a single run and is not established, and 16 was slower than 8 in that
   run. Fewer connections also put less load on a single public source.

8. Stage-1 subset. Stage 1 ingests 200 studies drawn with seed 42: 60 negative, 30 indeterminate,
   50 positive non-critical and 60 critical, balanced over compressed-size terciles. Critical
   follows the definition in `docs/data.md`: positive with `rv_lv_ratio_gte_1` or `central_pe`.

   Reason: the subset validates the pipeline on every label group and study size and measures the
   stored size. It is not proportional, so it is not used for prevalence or performance
   estimates.

9. Configuration. Settings are read with pydantic-settings, using the `CTPA_` prefix and a `.env`
   file that is never committed. The archive URL is a `SecretStr` and appears in no committed
   file. Data paths live outside the repository.

   Reason: the license forbids sharing the download link, and no data belongs in the repository.

## Alternatives considered

- 256 x 256 full frame. Rejected because at 1.31 mm per pixel an artery of 2 to 3 mm diameter,
  the assumed subsegmental range, spans about 2 px.
- Full-frame storage. Rejected because of its size, about 396 GB projected.
- Resampling to a fixed physical spacing. Rejected because in-plane spacing varies from 0.49 to
  0.83 mm at 512 x 512, so the field of view varies between studies, and a fixed grid either clips
  large patients or pads small ones. Spacing is recorded instead.
- uint8 as the default. Rejected because it fixes the window at ingestion and discards the lung
  range. It remains the fallback of the dtype rule.
- Ingestion on Azure. Rejected because it is not co-located with the source, and the derived data
  would have to be downloaded again. The expected cloud cost of the chosen route is 0 EUR.

## Consequences

- One preprocessing module is shared by ingestion and inference, so a single implementation
  defines the model input.
- M2 needs a JPEG Lossless decoder and a compressed-syntax test fixture.
- The lung crop needs visual QC on stage 1 before the full run.
- If the dtype rule selects uint8, the window is fixed at ingestion and the lung range is lost.
- Training compute is undecided and deferred to the M4 ADR.
- The RSPECT slice-thickness limitation in `docs/data.md` is closed by the manifest in M2.
