# 4. Frozen-embedding baseline for study-level PE detection

Date: 2026-12-21

## Status

Accepted

## Context

The ingestion pipeline stores 7,161 preprocessed lung crops. Before any model is trained, one
honest result is needed: how well does a frozen, general-purpose 2D image encoder, pooled over a
study and followed by a linear classifier, separate PE from no PE? The result is a floor for later
work and a check that no metadata shortcut explains it.

## Decisions

1. Task. Positive is any PE: groups `positive_non_critical` and `critical`. Negative is
   `negative` and `indeterminate`, as in `docs/data.md`. The 3 studies flagged `non_chest` are
   excluded from the split, from training and from every metric.

2. Split. Study level, 70/15/15 for train, validation and test, stratified by the four label
   groups, seed 42. Study level is effectively patient level (`docs/data.md`, "Split unit"). The
   split is computed once from the manifest and written to `<data_dir>/rspect/derived/eval/
   split.parquet`. A later run reads that file and refuses to recompute it. The test split is
   locked: it is scored once by `eval test`, which refuses to run again once its result file
   exists. Hyperparameters are tuned on validation only.

3. Encoder. DINOv2 ViT-S/14 (`facebook/dinov2-small`), frozen, weights under Apache-2.0 (checked
   on the model card on 2026-12-21). The code runs through `transformers`, and the weights come
   from the Hugging Face cache outside the repository. The study embedding is the CLS token of
   the final layer; patch tokens are not used.

4. Slabs. 16 slab centres, evenly spaced over the stored slices of each study. A slab is the mean
   of the slices within 4 mm of its centre (an 8 mm slab, at least one slice), so thickness in
   millimetres is the same for 0.625 mm and 1.25 mm studies. The slab is windowed with level 100 HU and width
   700 HU (a common CTPA mediastinal window that shows contrast-filled vessels and filling
   defects), scaled to 0 to 1, resized from 384 to 224 pixels with bilinear interpolation,
   repeated to 3 channels and normalised with the ImageNet mean and standard deviation that the
   encoder was trained with.

5. Pooling. The 16 slab embeddings of a study are pooled by their mean and their maximum and
   concatenated, giving 768 values per study. Embeddings are stored as float16 in
   `<data_dir>/rspect/derived/eval/embeddings-v1.parquet` next to the study id. They are never
   committed.

6. Models, all scored on the same test studies.
   - B0: the training prevalence as a constant score. It sets the floor and is expected to give
     AUROC 0.5.
   - B1: logistic regression on metadata only: `mask_status`, convolution kernel, slice
     thickness bin and patient position, one-hot encoded. If B1 is far above B0, the embeddings
     result has to be read against it.
   - B2: logistic regression with an L2 penalty on the standardised embeddings. The penalty
     strength is chosen from a fixed grid by validation AUROC. B1 uses the same grid and rule.

7. Metrics. On test: AUROC, AUPRC, specificity at 0.90 sensitivity and Brier score, each with a
   95% percentile bootstrap interval from 1,000 resamples of studies, seed 42. The 0.90
   sensitivity threshold is chosen on validation scores and applied to test. Failure breakdown
   by `mask_status`, slice-thickness bin (up to 1.0 mm, above 1.0 up to 2.5 mm, above 2.5 mm) and
   kernel (the 8 most common in train, others pooled): studies, positives, sensitivity and
   specificity at that threshold, and AUROC where both classes are present.

8. Outputs. `docs/results.md` holds aggregates only. No images, no embeddings, no per-study
   scores and no study ids are published.

## Consequences

- A modest result is the expected outcome. A frozen natural-image encoder on 16 axial slabs can
  miss small emboli that fill a few slices. The number is a floor, not a claim.
- Slab-level mean and maximum pooling treats every slab alike. Attention over slabs or a 3D
  encoder is later work.
- The slice-thickness bin and the kernel in B1 come from the manifest and are site proxies. B1
  therefore measures how much a site shortcut can explain.
- The embedding file is tied to this design. Changing the window, slab count or encoder gives a
  new file name through the design hash recorded in its metadata.
