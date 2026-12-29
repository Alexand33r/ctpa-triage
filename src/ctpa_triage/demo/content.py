"""Captions and published aggregates shown on the demo page and in the video."""

STAGES: tuple[tuple[str, str, str], ...] = (
    (
        "raw",
        "1. Raw slice",
        "One slice as the scanner stored it, in Hounsfield units, shown over the full value range. "
        "The scanner table and the air around the patient are still there.",
    ),
    (
        "hu_clip",
        "2. Clip the values",
        "Values are limited to the range -1024 to 1023 HU, so padding values and metal cannot "
        "distort anything downstream.",
    ),
    (
        "lung_mask",
        "3. Find the lungs",
        "Air inside the chest (red) is found in three dimensions and joined into the lungs. Air "
        "outside the body is discarded.",
    ),
    (
        "body_fill",
        "4. Keep the body",
        "The body outline is filled and everything outside it, including the scanner table, "
        "becomes black. The lungs always stay.",
    ),
    (
        "square_crop",
        "5. Crop around the lungs",
        "A square window (yellow) is placed around the lungs with a 15 mm margin. Slices above and "
        "below the lungs are dropped as well.",
    ),
    (
        "final",
        "6. Final image",
        "The slice is resized to 384 by 384 pixels. This is what is stored and what a model sees.",
    ),
    (
        "clots",
        "7. Radiologist clot marking",
        "The blue-green area is where a radiologist marked a blood clot (pulmonary embolus) in "
        "this scan. It is real ground truth from the dataset, not a model prediction.",
    ),
)

# Aggregates of the RSPECT full run (docs/data.md) and the test baseline (docs/results.md).
RUN_OUTCOME = (("Stored", 7161), ("Quarantined", 118))
MASK_STATUS = (("ok", 6854), ("narrow", 195), ("short_extent", 55), ("implausible_volume", 57))
BASELINE_AUROC = (
    ("Prevalence prior", 0.50, 0.50, 0.50),
    ("Metadata only", 0.54, 0.51, 0.57),
    ("Frozen embeddings + logistic regression", 0.65, 0.62, 0.68),
)
TEST_STUDIES = 1073
ATTRIBUTION = (
    "Demo images come from the CAD-PE dataset, licensed under Creative Commons Attribution "
    "(CC BY), https://ieee-dataport.org/open-access/cad-pe, DOI 10.21227/9bw7-6823. "
    "The images were resampled and cropped by this project's preprocessing."
)

# Localization results on CAD-PE (docs/clot-results.md): mean over the 5 test folds.
LOCALIZATION = (
    ("1 false positive per scan", 0.52),
    ("2 false positives per scan", 0.56),
    ("4 false positives per scan", 0.62),
)
LOCALIZATION_RULE = 0.00
CLOT_GROUPS = (
    ("Large clots", 0.93),
    ("Central clots", 0.72),
    ("Medium clots", 0.38),
    ("Peripheral clots", 0.34),
    ("Small clots", 0.28),
)
