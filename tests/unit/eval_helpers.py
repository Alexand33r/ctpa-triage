"""Synthetic manifests, stores and encoders shared by the eval tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ctpa_triage.eval.layout import EvalLayout
from ctpa_triage.store.spec import INT16_SPEC
from ctpa_triage.store.volume_store import StoreLayout, configure_blosc, write_volume

GROUP_COUNTS = {
    "negative": 60,
    "indeterminate": 10,
    "positive_non_critical": 20,
    "critical": 30,
}
KERNELS = ["B30f", "B31f", "STANDARD", "LUNG"]


def synthetic_manifest() -> pd.DataFrame:
    """Return a manifest of 120 done studies, one quarantined study and 2 non-chest studies."""
    rows = []
    for group, count in GROUP_COUNTS.items():
        for _ in range(count):
            rows.append({"group": group})
    frame = pd.DataFrame(rows)
    count = len(frame)
    frame["study_id"] = [f"s{index:04d}" for index in range(count)]
    frame["state"] = "done"
    frame["non_chest"] = False
    frame.loc[[0, 1], "non_chest"] = True
    frame["mask_status"] = np.where(np.arange(count) % 7 == 0, "narrow", "ok")
    frame["convolution_kernel"] = [KERNELS[index % 4] for index in range(count)]
    frame["slice_thickness_mm"] = [(1.0, 1.25, 3.0, np.nan)[index % 4] for index in range(count)]
    frame["patient_position"] = np.where(np.arange(count) % 5 == 0, "HFS", "FFS")
    frame["output_z_spacing_mm"] = 1.25
    extra = pd.DataFrame(
        [
            {
                "study_id": f"s{count:04d}",
                "state": "quarantined",
                "group": "negative",
                "non_chest": False,
            }
        ]
    )
    return pd.concat([frame, extra], ignore_index=True)


def fake_encoder(batch: torch.Tensor) -> torch.Tensor:
    """Return 384 values per slab: the slab mean of each channel tiled, plus a ramp."""
    base = batch.mean(dim=(1, 2, 3)).unsqueeze(1)
    return base + torch.linspace(0, 1, 384).unsqueeze(0)


def write_store(data_dir: Path, manifest: pd.DataFrame, positives_bright: bool = True) -> None:
    """Write the manifest and a tiny store; positive studies get brighter slices."""
    configure_blosc()
    eval_layout = EvalLayout.at(data_dir)
    eval_layout.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(eval_layout.manifest_path)
    store = StoreLayout.at(data_dir)
    rng = np.random.default_rng(0)
    for row in manifest[manifest["state"] == "done"].itertuples():
        directory = store.studies_dir / str(row.study_id)
        directory.mkdir(parents=True)
        bright = positives_bright and row.group in {"critical", "positive_non_critical"}
        base = 200 if bright else -200
        voxels = (base + rng.integers(-50, 50, size=(24, 16, 16))).astype(np.int16)
        write_volume(directory, voxels, INT16_SPEC, {"spec_hash": "x"})
