"""Slab extraction and pooled study embeddings (ADR 0004, decisions 3 to 5)."""

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as torch_f
from numpy.typing import NDArray
from transformers import AutoModel

from ctpa_triage.store.volume_store import StoreLayout, read_volume

MODEL_NAME = "facebook/dinov2-small"
# Hugging Face commit of the model repository (the newest on 2026-12-30, Apache-2.0).
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SLAB_COUNT = 16
SLAB_HALF_WIDTH_MM = 4.0
WINDOW_LEVEL_HU = 100.0
WINDOW_WIDTH_HU = 700.0
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EMBEDDING_DIM = 384
BATCH_SLABS = 64
CHECKPOINT_EVERY = 250

Encoder = Callable[[torch.Tensor], torch.Tensor]
"""Maps a float batch ``(n, 3, 224, 224)`` to embeddings ``(n, EMBEDDING_DIM)``."""


def pick_device() -> torch.device:
    """Return the Apple MPS device when available, else the CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_encoder(device: torch.device) -> Encoder:
    """Load the frozen DINOv2 encoder; the weights come from the Hugging Face cache."""
    model = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    def encode(batch: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            hidden: torch.Tensor = model(pixel_values=batch.to(device)).last_hidden_state
        return hidden[:, 0].float().cpu()

    return encode


def extract_slabs(voxels: NDArray[np.int16], z_spacing_mm: float) -> NDArray[np.float32]:
    """Return ``SLAB_COUNT`` windowed slabs of shape ``(SLAB_COUNT, rows, columns)`` in 0 to 1.

    Centres are the midpoints of ``SLAB_COUNT`` equal bins over the slices. A slab is the mean of
    the slices within ``SLAB_HALF_WIDTH_MM`` of its centre, and at least the centre slice.
    """
    count = voxels.shape[0]
    half = int(SLAB_HALF_WIDTH_MM / z_spacing_mm)
    low = WINDOW_LEVEL_HU - WINDOW_WIDTH_HU / 2
    slabs = np.empty((SLAB_COUNT, *voxels.shape[1:]), dtype=np.float32)
    for index in range(SLAB_COUNT):
        centre = min(count - 1, int((index + 0.5) * count / SLAB_COUNT))
        part = voxels[max(0, centre - half) : centre + half + 1]
        slabs[index] = part.mean(axis=0, dtype=np.float32)
    return np.clip((slabs - low) / WINDOW_WIDTH_HU, 0.0, 1.0)


def to_batch(slabs: NDArray[np.float32]) -> torch.Tensor:
    """Resize slabs to the encoder input, repeat to 3 channels and normalise."""
    tensor = torch.from_numpy(slabs).unsqueeze(1)
    tensor = torch_f.interpolate(
        tensor, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", antialias=True
    )
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tensor.expand(-1, 3, -1, -1) - mean) / std


def pool(slab_embeddings: torch.Tensor) -> NDArray[np.float16]:
    """Concatenate the mean and the maximum over slabs into one float16 vector."""
    pooled = torch.cat([slab_embeddings.mean(dim=0), slab_embeddings.amax(dim=0)])
    return pooled.numpy().astype(np.float16)


def embed_study(
    voxels: NDArray[np.int16], z_spacing_mm: float, encoder: Encoder
) -> NDArray[np.float16]:
    """Return the pooled embedding of one study."""
    batch = to_batch(extract_slabs(voxels, z_spacing_mm))
    parts = [
        encoder(batch[start : start + BATCH_SLABS]) for start in range(0, len(batch), BATCH_SLABS)
    ]
    return pool(torch.cat(parts))


def _save(rows: dict[str, NDArray[np.float16]], path: Path) -> None:
    frame = pd.DataFrame(
        {"study_id": list(rows), "embedding": [row.tolist() for row in rows.values()]}
    )
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def load_embeddings(path: Path) -> dict[str, NDArray[np.float16]]:
    """Read saved embeddings, or an empty mapping when ``path`` does not exist."""
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path)
    return {
        str(study_id): np.asarray(vector, dtype=np.float16)
        for study_id, vector in zip(frame["study_id"], frame["embedding"], strict=True)
    }


def embed_store(
    layout: StoreLayout,
    studies: Iterable[tuple[str, float]],
    encoder: Encoder,
    path: Path,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Embed every ``(study_id, z_spacing_mm)`` not yet in ``path`` and return the new count.

    The file is rewritten atomically every ``CHECKPOINT_EVERY`` studies, so an interrupted run
    resumes where it stopped.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_embeddings(path)
    todo = [(study_id, spacing) for study_id, spacing in studies if study_id not in rows]
    for done, (study_id, spacing) in enumerate(todo, start=1):
        volume = read_volume(layout.studies_dir / study_id)
        rows[study_id] = embed_study(volume.voxels, spacing, encoder)
        if done % CHECKPOINT_EVERY == 0:
            _save(rows, path)
        if progress is not None:
            progress(done, len(todo))
    if todo:
        _save(rows, path)
    return len(todo)
