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

## Addendum: stage 1 (2026-11-26)

Corrections to decisions 2, 5 and the mask rule are recorded in ADR 0003 ("Amendments to
ADR 0002", "Amendments from stage 1") and are not repeated here.

1. Dtype. Stage 1 under preprocessing spec v2 stored 4,385,385,210 bytes for 196 done studies.
   The projection for 7,279 studies is 162,863,361,957 bytes (about 163 GB), under the 200 GB
   threshold of decision 5, so the full run stores int16.

2. Spec v2. Decision 3 calls for a fallback on an implausible mask, and spec v1 had no numeric
   rule for it. Spec v2 sets `mask_status` to `implausible_volume` for a lung volume outside 500
   to 10,000 ml, which takes the fallback crop. This changes the spec hash, so all stage-1 studies
   were rebuilt.

   Reason: under v1, s2304 (27.7 ml, marked `ok`) had a failed crop. Under v2 it takes the
   fallback and passes QC (verdict A: both lungs complete). s0923 (1.6 ml) and s6924 (12,969 ml)
   are also `implausible_volume`, with acceptable crops.

3. Mask outcomes under spec v2, for the 196 done studies:

   | Label group | `ok` | `narrow` | `implausible_volume` |
   |---|---|---|---|
   | negative | 53 | 2 | 2 |
   | indeterminate | 28 | 0 | 1 |
   | positive_non_critical | 48 | 2 | 0 |
   | critical | 59 | 1 | 0 |
   | total | 188 | 5 | 3 |

   No study is `no_component` or `short_extent`. All 5 `narrow` fallback crops are correct. Three
   of them (s1531, s6207, s6455) are diseased lungs. This supports the reason given in decision 3,
   which was stated as unmeasured.

4. Slice geometry quarantine. 4 of 200 studies are quarantined as `slice_geometry`. In-plane
   `PixelSpacing` differs between slices of one series by 0.213 mm (s0580), 0.234 mm (s1437),
   0.066 mm (s2236) and 0.156 mm (s5557), against a tolerance of 0.0001 mm. The tolerance and the
   quarantine are kept. The expected cost is about 2%, about 146 of 7,279 studies. This is
   revisited if the full-run quarantine rate exceeds 3% or is skewed across label groups.

   Reason: the differences are 66 to 234 times the roughly 0.001 mm that rounding could explain,
   so the slices have a different field of view. Accepting them would silently mix geometries in
   one array.

5. Slice thickness. s3509 has slices of about 2.65 mm, against 1.25 mm in all 12 studies measured
   in Context. The distribution is measured from the manifest after the full run, as stated in
   Consequences.

6. Resume tests. The manual procedure of ADR 0003 was run on stage 1 under spec v1:

   - `kill -9` of the parent.
   - A single Ctrl-C: exit 130.
   - A double Ctrl-C: exit 130, no hang.
   - Wi-Fi off for 2 minutes: the run paused and resumed, with no abort.

   Validate after the run reported 0 defects. Validate after the v2 rebuild reported 196 current
   studies, 0 defects and manifest `ok`.

7. Throughput. The measured aggregate was about 13 MB/s on the home connection and 0.5 MB/s on a
   congested one. The v2 rebuild of 200 studies took about 29 minutes. The full-run estimate is
   about 10.5 h on the home connection, against the 12 h assumed in decision 6. The full run is
   done on the home connection only.

## Addendum: spec v3 (2026-12-14)

Spec v3 fixes erased lungs and upside-down volumes, rotates one study in-plane and adds source
facts to the manifest. The spec `version` is `v3`, so every study of the
earlier spec is stale and is redone by the next run.

1. Body hull fill. The body hull of a slice is the largest component above -500 HU, with its holes
   filled, and the stored keep mask is the union of its row spans and its column spans, plus the
   lung mask. Voxels outside the keep mask are set to `fill_hu`. The intersection of the two spans
   was rejected.

   Reason: an opening in the body outline on one side breaks the span along one axis only. The
   intersection still loses the lung there and the union keeps it through the other axis. On a
   synthetic 2D phantom the share of lung erased was:

   | Case | v2 | Intersection | Union |
   |---|---|---|---|
   | Anterior gap 40 mm | 50% | 22% | 0% |
   | Lateral gap 40 mm | 50% | 15% | 0% |
   | Lung cut by the frame | 44% | 41% | 0% |

   All three cases failed against the v2 code before the fix. The lung mask does not depend on
   the body hull, so `mask_status` and the crop are unchanged by it.

2. z-flip list. 43 RSPECT studies are stored upside down along z. They are the studies with
   PatientPosition HFS and ConvolutionKernel exactly `B`. A blinded visual sample graded 38 of 38
   HFS studies with kernel B upside down, and 0 of 40 kernel B studies with FFS, plus 5 of 5
   earlier HFS studies with kernel B. The fix is an explicit packaged list of the 43 ids, not a
   header rule. The sha256 of the list is pinned in the spec as `z_flip_list_sha256`, so a change
   to the list changes the spec hash and redoes every study. The worker reverses z after
   `preprocess_volume`. The transform is equivariant to reversing z, and a unit test asserts that
   reversing the output equals reversing the input.

   Reason: a header rule could flip a study that is not inverted. The cause of the inversion is
   not known, so the rule is a verified correlate and the list is the authority.

3. In-plane rotation. An `ImageOrientationPatient` of `[-1, 0, 0, 0, -1, 0]` is rotated 180
   degrees in-plane before masking and is recorded as `inplane_rot180`. Any other orientation
   that differs from the standard one by more than `orientation_atol` (0.05) is quarantined as
   `unsupported_orientation`. One study is rotated: s5598, the only study with PatientPosition
   FFP.

4. `non_chest`. 3 studies (from `study_lists/rspect_non_chest.txt`) do not show a chest. This is a
   label in the manifest, not a filter: the studies stay in the store. The list is not pinned in
   the spec, so a change to it does not change the spec hash and needs no re-ingest.

5. Pilot. The pilot ran 254 studies: stage 1 (200 studies) plus 54 further ids. The 54 are
   exactly the 43 listed studies, s5598 and the 10 studies with erased lungs in v2 (43 + 1 + 10).
   250 were done and 4 were quarantined as `slice_geometry`, with 0 `unsupported_orientation`.
   The invariant gate, the flip gate and the size gate passed. The v3 to v2 stored-bytes ratio
   was 1.005, which projects to 163.6 GB.

   The voxel gate as first written compared v3 with v2 outside a 2 px band around exactly -1024
   and failed. The resize is linear (`interpolation_order` 1), and it blends the fill edge with
   its neighbours over several pixels, so values next to the fill are no longer exactly -1024. The
   diagnosis over 53 studies found 0 voxels that are -1024 in v3 and not in v2, and 99.97% of the
   differing voxels within 2 px of a v2 fill voxel. v3 keeps a superset of the v2 fill, and the
   differences are at or next to it. This was accepted as the gate.

   The independent cut-lung detector failed calibration, scoring 0.0000 for all six positives and
   1.0000 for the negative s7009, and was replaced by the metric of the 2026-12-06 store audit.
   That metric reproduced all 12 of its calibration rows on the v2 copies before it was used.

6. Erased lungs. Of the 10 studies, 9 have a v3 erased slice fraction of 0.000. s3733 went from
   0.289 to 0.025 (750.9 ml to 9.3 ml, 6 components inside the body), below the 0.10 threshold of
   the audit. This is accepted as a residual.

7. Full rebuild. The full run rebuilt the store in place: 7,161 done and 118 quarantined, all
   `slice_geometry` and the same studies as v2. The stored bytes are 163,679,170,069 (163.68 GB),
   under the 200 GB threshold of decision 5. The mask statuses of the done studies are `ok` 6,854,
   `narrow` 195, `short_extent` 55 and `implausible_volume` 57. The post-rebuild checks gave:

   - `ingest validate`: exit 0, 7,161 current studies, 0 stale, 0 defects.
   - Invariant: `mask_status`, the crop fields and the three lung measures equal to v2 for 7,160
     studies (s5598 excepted, because the rotation changes its crop), 0 differences.
   - Labels: `z_flipped` True for exactly the 43 listed studies, `non_chest` True for exactly the
     3 listed studies.
   - Erased lungs: 103 suspects in the v2 store under the audit metric, 0 in v3.
   - Residual inversion: a sample of 100 done studies outside the list and outside the earlier
     samples, drawn with seed 42, was graded visually by Alexander on 2026-12-14 from the QC
     sheet `ids-100-20261214T183849Z`. 0 were flipped and 0 were unsure. The record is
     `post-rebuild-v3-ud-visual.md`.

   Reason: the list rests on the header correlate (HFS with kernel B, graded 38 of 38 and 5 of 5)
   and on the blinded sample of FFS studies with kernel B. 0 of 100 bounds the per-study
   inversion rate among the other done studies at about 3% (95%, rule of three). It does not
   prove the list complete.

## Addendum: full run (2026-12-16)

The facts of the full run that the stage-1 and spec v3 addenda do not record. The counts, bytes,
mask statuses and post-rebuild checks of the spec v3 store are in the spec v3 addendum.

1. Quarantine by label group. 118 of 7,279 studies are quarantined, all as `slice_geometry`, a
   rate of 1.62%.

   | Label group | Total | Done | Quarantined | Rate |
   |---|---|---|---|---|
   | negative | 4,911 | 4,832 | 79 | 1.61% |
   | indeterminate | 157 | 153 | 4 | 2.55% |
   | positive_non_critical | 1,155 | 1,134 | 21 | 1.82% |
   | critical | 1,056 | 1,042 | 14 | 1.33% |
   | total | 7,279 | 7,161 | 118 | 1.62% |

   A chi-square test of independence between label group and quarantine gives 1.71 with 3 degrees
   of freedom (p = 0.64). The rate is under 3% and not skewed across groups, so the condition for
   revisiting the tolerance in stage-1 item 4 is not met, and the tolerance of 0.0001 mm and the
   quarantine stay. The same 118 studies are quarantined under spec v3 (spec v3 item 7).

   Reason: the quarantine removes 1.62% of the studies without favouring a label group, so it does
   not bias prevalence or the comparison between groups.

2. `short_extent`. This mask status first appeared in the full run, and stage 1 had none. 55 done
   studies have it: negative 46, indeterminate 0, positive_non_critical 4 and critical 5. Their
   lung z-extent is 10.0 to 58.8 mm (median 41.2 mm), against a minimum of 71.2 mm for `ok`. Visual
   QC of all 55 tiles on 2026-12-06, under spec v2, found that every one covers the chest. The
   fallback crop is kept.

   Four of them (s0629, s1079, s1630 and s5441) had erased lung slabs under v2. These are covered
   by the spec v3 fix (spec v3 items 1 and 7).

   Reason: the lung mask fails on these studies, not the scan, so the fallback crop of decision 3
   is the right outcome. `short_extent` is 84% negative (46 of 55), so the status may act as a
   shortcut feature in evaluation.

3. Throughput. Decision 6 projected about 12 hours for a rerun, and stage-1 item 7 projected about
   10.5 hours and said the full run is done on the home connection only. That did not hold: the
   v2 full run took several days on other networks. The rate below is the sum of `fetched_bytes`
   divided by the time between the first and the last `completed_at` of a run. It leaves out the
   first study's own duration and any idle gaps, so it is not a measured transfer rate.

   | Run (UTC start) | Spec | Studies | Fetched bytes | First to last completed (UTC) | MB/s |
   |---|---|---|---|---|---|
   | 20261126T125915Z | v2, stage 1 | 196 | 12,828,649,834 | 2026-11-26 12:59:36 to 13:28:05 | 7.50 |
   | 20261127T082739Z | v2, full | 36 | 2,506,784,642 | 2026-11-27 08:30:00 to 08:58:55 | 1.44 |
   | 20261128T213316Z | v2, full | 5,380 | 355,454,162,437 | 2026-11-28 21:35:04 to 2026-12-01 11:15:18 | 1.60 |
   | 20261203T002548Z | v2, full | 1,549 | 103,867,923,784 | 2026-12-03 00:27:45 to 16:28:55 | 1.80 |
   | 20261210T080808Z | v3, pilot | 250 | 16,761,589,728 | 2026-12-10 08:10:33 to 09:35:30 | 3.29 |
   | 20261212T140238Z | v3, rebuild | 6,911 | 457,895,930,969 | 2026-12-12 14:04:32 to 2026-12-14 14:00:35 | 2.65 |

   The v2 rows are from the aggregates report of 2026-12-04, because the manifest now carries the
   run ids of spec v3. The v3 rows are from the current manifest. A run counts only the done
   studies it published that the manifest still attributes to it.

   Reason: a rerun costs time, not money, so decision 6 stands. The time estimate holds only on the
   home connection.

4. Outage abort. The first full run (20261128T213316Z) aborted on 2026-12-01 with exit 4. At
   12:25:59 the fourth consecutive study failed at the fetch stage with `fetch_retries_exhausted`,
   each after 6 attempts that all ended in `ConnectError`, and breaker rule 2 of ADR 0003 started
   an outage. Dispatch paused for 60 s and then probed the source with one study (19 probes, among
   them s5680), and every probe failed the same way. At 12:56:00, 30 minutes after the outage
   began, the breaker aborted with `abort_outage`, which matches the default `--max-outage` of 30
   minutes. The run ended with 5,612 done, 88 quarantined and 1,579 pending.

   The studies that failed were s5675 to s5682. Each was requeued, not quarantined, and s5680 has
   no quarantine record. The next run (20261203T002548Z) resumed from the store, published s5680
   on 2026-12-03 and ended with exit 3, 7,161 done, 118 quarantined and 0 pending. Validate
   reported 7,161 current studies and 0 defects.

   Reason: this is the behaviour decision 6 of ADR 0003 describes. An outage pauses and probes for
   the whole window, a source that stays down aborts, and no study is lost to it.
