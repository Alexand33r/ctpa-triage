"""Synthetic CAD-PE style cases shared by the clot tests."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ctpa_triage.clot.data import PreparedCase, save_prepared
from ctpa_triage.clot.train import TrainConfig

TINY = TrainConfig(
    channels=(4, 8),
    patch=16,
    batch_size=2,
    iterations_per_epoch=2,
    epochs=2,
    validate_every=1,
    overlap=0.25,
)


def synthetic_case(case_id: str, clots: int = 2, seed: int = 0) -> PreparedCase:
    """A 32 cube with a bright vessel and ``clots`` dark blobs inside it, labels 1..clots."""
    rng = np.random.default_rng(seed)
    image = rng.normal(-700, 30, size=(32, 32, 32)).astype(np.float32)
    image[:, 10:22, 10:22] = 300.0
    labels = np.zeros((32, 32, 32), dtype=np.uint8)
    for index in range(clots):
        z = 6 + index * 12
        image[z : z + 4, 14:18, 14:18] = 60.0
        labels[z : z + 4, 14:18, 14:18] = index + 1
    volumes = {index + 1: 100.0 * (index + 1) for index in range(clots)}
    return PreparedCase(case_id, image.astype(np.int16), labels, 1.5, volumes, [], "ok")


def write_prepared(directory: Path, case_ids: list[str]) -> None:
    for index, case_id in enumerate(case_ids):
        save_prepared(synthetic_case(case_id, clots=index % 3, seed=index), directory)


def labels_with_clots(
    shape: tuple[int, int, int], *boxes: tuple[int, tuple[slice, ...]]
) -> NDArray[np.uint8]:
    out = np.zeros(shape, dtype=np.uint8)
    for label, where in boxes:
        out[where] = label
    return out
