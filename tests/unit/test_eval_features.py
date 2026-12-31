from pathlib import Path

import numpy as np
import pytest
import torch
from eval_helpers import fake_encoder, synthetic_manifest, write_store
from transformers import AutoModel, Dinov2Config, Dinov2Model

from ctpa_triage.eval import features
from ctpa_triage.eval.features import (
    INPUT_SIZE,
    SLAB_COUNT,
    embed_store,
    embed_study,
    extract_slabs,
    load_embeddings,
    load_encoder,
    pick_device,
    pool,
    to_batch,
)
from ctpa_triage.eval.layout import EvalLayout
from ctpa_triage.store.volume_store import StoreLayout


def test_slabs_are_windowed_and_cover_the_study() -> None:
    voxels = np.zeros((32, 8, 8), dtype=np.int16)
    voxels[:, 0, 0] = -1000
    voxels[:, 1, 1] = 1000
    voxels[:, 2, 2] = 100
    slabs = extract_slabs(voxels, 1.25)
    assert slabs.shape == (SLAB_COUNT, 8, 8)
    assert slabs.min() == 0.0
    assert slabs.max() == 1.0
    assert slabs[0, 2, 2] == pytest.approx(0.5)


def test_slab_averages_neighbouring_slices() -> None:
    voxels = np.zeros((16, 2, 2), dtype=np.int16)
    voxels[:, :, :] = np.arange(16, dtype=np.int16).reshape(16, 1, 1) * 10 - 250
    thin = extract_slabs(voxels, 1.25)
    thick = extract_slabs(voxels, 8.0)
    assert thin.shape == thick.shape
    assert not np.allclose(thin, thick)


def test_short_study_still_gives_all_slabs() -> None:
    assert extract_slabs(np.zeros((3, 4, 4), dtype=np.int16), 1.25).shape[0] == SLAB_COUNT


def test_batch_shape_and_normalisation() -> None:
    batch = to_batch(np.full((SLAB_COUNT, 8, 8), 0.5, dtype=np.float32))
    assert batch.shape == (SLAB_COUNT, 3, INPUT_SIZE, INPUT_SIZE)
    assert batch[0, 0, 0, 0].item() == pytest.approx((0.5 - 0.485) / 0.229, abs=1e-4)


def test_pool_concatenates_mean_and_max() -> None:
    vector = pool(torch.tensor([[1.0, 2.0], [3.0, 0.0]]))
    assert vector.dtype == np.float16
    assert vector.tolist() == [2.0, 1.0, 3.0, 2.0]


def test_embed_study_batches_slabs() -> None:
    voxels = np.zeros((20, 8, 8), dtype=np.int16)
    assert embed_study(voxels, 1.25, fake_encoder).shape == (768,)


def test_embed_store_resumes_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = synthetic_manifest()
    write_store(tmp_path, manifest)
    monkeypatch.setattr(features, "CHECKPOINT_EVERY", 2)
    path = EvalLayout.at(tmp_path).embeddings_path
    layout = StoreLayout.at(tmp_path)
    seen: list[tuple[int, int]] = []
    studies = [("s0002", 1.25), ("s0003", 1.25), ("s0004", 1.25)]
    assert embed_store(layout, studies, fake_encoder, path, lambda d, t: seen.append((d, t))) == 3
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert embed_store(layout, studies, fake_encoder, path) == 0
    assert embed_store(layout, [*studies, ("s0005", 1.25)], fake_encoder, path) == 1
    rows = load_embeddings(path)
    assert sorted(rows) == ["s0002", "s0003", "s0004", "s0005"]
    assert rows["s0002"].dtype == np.float16


def test_missing_embeddings_file_is_empty(tmp_path: Path) -> None:
    assert load_embeddings(tmp_path / "none.parquet") == {}


def test_device_is_mps_or_cpu() -> None:
    assert pick_device().type in {"mps", "cpu"}


def test_pick_device_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device().type == "cpu"


def test_load_encoder_freezes_and_returns_cls(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Dinov2Config(
        hidden_size=384,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=INPUT_SIZE,
        patch_size=14,
    )
    model = Dinov2Model(config)
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda _name, revision=None: model)
    encoder = load_encoder(torch.device("cpu"))
    assert all(not parameter.requires_grad for parameter in model.parameters())
    out = encoder(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE))
    assert out.shape == (2, 384)
