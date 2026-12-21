# Results: frozen-embedding baseline

Design: `docs/decisions/0004-embedding-baseline.md`. Aggregates only; no images,
embeddings, per-study scores or study ids are published.

## Split

| Split | Studies | PE-positive |
|---|---|---|
| train | 5011 | 1523 |
| val | 1074 | 326 |
| test | 1073 | 326 |

## Test metrics

Point estimate with a 95% bootstrap interval over test studies.

| Model | AUROC | AUPRC | Specificity at 0.90 sensitivity | Brier |
|---|---|---|---|---|
| B0 prevalence prior | 0.50 (0.50 to 0.50) | 0.30 (0.28 to 0.33) | 0.00 (0.00 to 0.00) | 0.21 (0.20 to 0.22) |
| B1 metadata only | 0.54 (0.51 to 0.57) | 0.34 (0.30 to 0.38) | 0.01 (0.00 to 0.02) | 0.21 (0.20 to 0.22) |
| B2 embeddings, logistic regression | 0.65 (0.62 to 0.68) | 0.45 (0.39 to 0.51) | 0.21 (0.16 to 0.28) | 0.20 (0.19 to 0.21) |

## Failure breakdown (B2)

Threshold: B2 score at 0.90 sensitivity on validation.

### Mask status

| Subgroup | Studies | Positives | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|---|
| implausible_volume | 6 | 2 | 0.50 | 0.50 | 0.75 |
| narrow | 28 | 10 | 0.70 | 0.67 | 0.70 |
| ok | 1032 | 313 | 0.91 | 0.18 | 0.65 |
| short_extent | 7 | 1 | 1.00 | 0.50 | 1.00 |

### Slice thickness

| Subgroup | Studies | Positives | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|---|
| <=1.0 mm | 50 | 13 | 0.92 | 0.30 | 0.69 |
| >1.0 to 2.5 mm | 1015 | 309 | 0.90 | 0.20 | 0.65 |
| >2.5 mm | 8 | 4 | 0.75 | 0.00 | 0.62 |

### Convolution kernel

| Subgroup | Studies | Positives | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|---|
| B | 258 | 71 | 0.87 | 0.22 | 0.62 |
| B30f | 25 | 14 | 0.79 | 0.18 | 0.68 |
| Bv40f/3 | 4 | 1 | 1.00 | 0.00 | 1.00 |
| CHST | 6 | 2 | 1.00 | 0.00 | 0.88 |
| FC08-H | 29 | 12 | 0.92 | 0.35 | 0.74 |
| SOFT | 10 | 0 | n/a | 0.30 | n/a |
| STANDARD | 731 | 220 | 0.91 | 0.19 | 0.65 |
| STANDARD2 | 1 | 1 | 1.00 | n/a | n/a |
| other | 9 | 5 | 1.00 | 0.25 | 0.60 |

## Reading the numbers

- The embedding probe (B2) reaches an AUROC of 0.65, clearly above the prevalence prior and the
  metadata-only probe (B1, 0.54). The site-proxy shortcut explains little; the signal comes from
  the images.
- The result is modest. At 0.90 sensitivity the specificity is 0.21, which is not usable as a
  worklist filter. A frozen natural-image encoder on 16 axial slabs is a floor, not a claim.
- Subgroup rows with fewer than about 30 studies carry no conclusion.
- The test split was scored once. Hyperparameters were chosen on validation only.
