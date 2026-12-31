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

REPO = "https://github.com/Alexand33r/ctpa-triage/blob/main/"

# "How it was built" as rows of stage keys: the two branches and where they meet.
BRANCHES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("RSPECT: is there a clot?", ("arrive", "checked", "cleaned", "probe")),
    ("CAD-PE: where is it?", ("marks", "cleaned", "network", "map")),
    ("Where the two meet", ("joint",)),
    ("For everyone", ("click",)),
)

# Stages of "How it was built": key, title, field, dataset, plain words, the main
# design decision and the code or ADR that holds it. Counts are the published run facts
# (docs/data.md, ADR 0002, ADR 0005).
HOW_BUILT: tuple[tuple[str, str, str, str, str, str, str, str], ...] = (
    (
        "arrive",
        "Scans arrive",
        "Data engineering",
        "RSPECT",
        "One study at a time is streamed from a 492 GB (compressed) archive. Each file is "
        "checked against its checksum, a failed run resumes where it stopped, and the raw files "
        "are never stored.",
        "Decision: stream and discard, so a laptop can process an archive larger than its disk.",
        "ADR 0003: store layout and runner",
        "docs/decisions/0003-store-layout-and-ingestion-runner.md",
    ),
    (
        "checked",
        "Checked",
        "Data quality",
        "RSPECT",
        "Every study is validated. 118 were rejected into quarantine, all because the slice "
        "geometry was inconsistent. 43 upside-down scans were found and turned back. "
        "A lung-coverage audit flagged 103 scans under an earlier version of the preprocessing; "
        "under the final one it flags none.",
        "Decision: reject and record the reason instead of guessing, so nothing silent reaches "
        "a model.",
        "ADR 0002: volume representation and ingestion",
        "docs/decisions/0002-volume-representation-and-ingestion.md",
    ),
    (
        "cleaned",
        "Cleaned and cropped",
        "Data engineering",
        "RSPECT and CAD-PE",
        "Each scan is clipped to a safe value range, the lungs are found, the body outline is "
        "filled and the image is cropped around the lungs. The result is saved in a Zarr store "
        "with a Parquet table of facts about every study. The preprocessing is versioned and "
        "hashed, and the same code prepares both datasets.",
        "Decision: one versioned preprocessing, never edited for a single dataset.",
        "preprocessing code",
        "src/ctpa_triage/preprocessing/transform.py",
    ),
    (
        "probe",
        "Yes or no baseline",
        "Data science",
        "RSPECT",
        "A frozen, pretrained image encoder turns slabs of each scan into numbers, and a linear "
        "model says whether the scan shows a pulmonary embolism. The test split was locked until "
        "the end.",
        "Decision: a simple, honest baseline first, with a check that metadata alone cannot "
        "do the job.",
        "ADR 0004: embedding baseline",
        "docs/decisions/0004-embedding-baseline.md",
    ),
    (
        "marks",
        "Marked scans",
        "Data quality",
        "CAD-PE",
        "91 openly licensed CT scans with clot masks drawn by radiologists, at least one per "
        "scan. 89 of them contain clots.",
        "Decision: keep a second, open dataset for everything that is shown.",
        "data notes",
        "docs/data.md",
    ),
    (
        "network",
        "3D neural network",
        "Machine learning",
        "CAD-PE",
        "A 3D U-Net (PyTorch and MONAI) looks at small blocks of the cleaned lung and marks "
        "every voxel it thinks is clot. It was trained on the 91 CAD-PE scans, not on the RSPECT "
        "studies, and every training run is tracked.",
        "Decision: 5-fold cross-validation with one scan per patient, so every scan shown here "
        "was held out when its model was trained.",
        "ADR 0005: clot localization",
        "docs/decisions/0005-clot-localization.md",
    ),
    (
        "map",
        "Clot map",
        "Data science",
        "CAD-PE",
        "The voxel marks are grouped into candidate clots and scored. A vessel filter lowers "
        "or drops marks far from the lung arteries, and was kept because it helped on average. "
        "The threshold of each "
        "model is set on that model's own validation scans, never on the scans it is judged on. "
        "A simple intensity rule serves as a baseline, and failures are broken down by clot size "
        "and position.",
        "Decision: report found clots and false alarms per scan, the way CAD-PE judges "
        "detectors, and show the misses.",
        "clot results",
        "docs/clot-results.md",
    ),
    (
        "joint",
        "Clot model on RSPECT",
        "Machine learning",
        "RSPECT and CAD-PE",
        "Here the two branches meet. The clot model, trained only on CAD-PE, scores the RSPECT "
        "test studies. Nothing is trained or tuned on them, and only totals are published.",
        "Decision: write the protocol before any score and score the test studies once.",
        "ADR 0006: joining experiment",
        "docs/decisions/0006-joining-experiment.md",
    ),
    (
        "click",
        "You can click it",
        "Software",
        "CAD-PE",
        "The code has tests at 100% coverage, continuous integration, a model card and "
        "released weights. This page is a static site with no tracker and no outside request.",
        "Decision: show only openly licensed images, and publish aggregates only for RSPECT.",
        "model card",
        "docs/model-card.md",
    ),
)

LIMITS = (
    "Small clots are hard.",
    "The outlines are loose: the model locates clots, it does not measure them.",
    "89 of the 91 scans contain clots, so this is not a test for whether someone has a "
    "pulmonary embolism.",
    "One dataset, no external validation.",
)
# Replaces the last limit once the clot model has been tried on RSPECT.
LIMIT_AFTER_JOINT = (
    "Clot locations are checked on one dataset only; elsewhere only yes or no was tested."
)
