"""3D U-Net training, resume and sliding-window inference (ADR 0005, decision 3)."""

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import mlflow
import numpy as np
import torch
from monai.inferers.utils import sliding_window_inference
from monai.losses.dice import DiceCELoss
from monai.networks.nets.unet import UNet
from numpy.typing import NDArray

from ctpa_triage.clot.data import PreparedCase

WINDOW_HU = (-150.0, 450.0)
BEST_NAME = "best.pt"
LAST_NAME = "last.pt"


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters of one fold's training."""

    channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    patch: int = 96
    batch_size: int = 2
    iterations_per_epoch: int = 100
    epochs: int = 35
    learning_rate: float = 1e-3
    foreground_fraction: float = 0.5
    sampling: str = "voxel"
    validate_every: int = 5
    seed: int = 42
    overlap: float = 0.5


HEAD_PRIOR = 0.01


class ClotNet(torch.nn.Module):
    """MONAI 3D U-Net whose decoder output feeds a plain 1x1x1 convolution to one logit.

    The decoder ends in a multi-channel feature map (with its own norm and activation). The
    last layer is a bare linear map with no norm or activation, so the logit can take any value.
    Its bias starts at the log-odds of the rare clot class (ADR 0005, addendum on the output
    layer).
    """

    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        strides = (2,) * (len(config.channels) - 1)
        self.backbone = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=config.channels[0],
            channels=config.channels,
            strides=strides,
            num_res_units=2,
        )
        self.head = torch.nn.Conv3d(config.channels[0], 1, kernel_size=1)
        torch.nn.init.constant_(
            cast(torch.Tensor, self.head.bias), math.log(HEAD_PRIOR / (1.0 - HEAD_PRIOR))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per voxel."""
        return cast(torch.Tensor, self.head(self.backbone(x)))


def build_model(config: TrainConfig) -> torch.nn.Module:
    """Return the clot network with one input channel and one output logit."""
    return ClotNet(config)


def normalise(image: NDArray[np.int16]) -> NDArray[np.float32]:
    """Window HU to 0..1."""
    low, high = WINDOW_HU
    scaled = (image.astype(np.float32) - low) / (high - low)
    return np.asarray(np.clip(scaled, 0.0, 1.0), dtype=np.float32)


def sample_patch(
    image: NDArray[np.float32],
    labels: NDArray[np.uint8],
    size: int,
    rng: np.random.Generator,
    foreground_fraction: float,
    sampling: str = "voxel",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Cut a ``size`` cube, centred on a clot voxel with probability ``foreground_fraction``.

    With ``sampling="voxel"`` the centre is a random clot voxel, so large clots dominate. With
    ``sampling="clot"`` a marked clot is picked uniformly first and then a voxel inside it.

    Cubes reaching outside the volume are padded with 0 for the image and the label.
    """
    shape = np.array(image.shape)
    clot = np.argwhere(labels > 0)
    if len(clot) and rng.random() < foreground_fraction:
        if sampling == "clot":
            ids = np.unique(labels[labels > 0])
            chosen = np.argwhere(labels == ids[rng.integers(len(ids))])
            centre = chosen[rng.integers(len(chosen))]
        else:
            centre = clot[rng.integers(len(clot))]
    else:
        centre = np.array([rng.integers(0, extent) for extent in shape])
    start = centre - size // 2
    patch_image = np.zeros((size,) * 3, dtype=np.float32)
    patch_label = np.zeros((size,) * 3, dtype=np.float32)
    source = tuple(slice(max(s, 0), min(s + size, e)) for s, e in zip(start, shape, strict=True))
    target = tuple(
        slice(max(s, 0) - s, max(s, 0) - s + (min(s + size, e) - max(s, 0)))
        for s, e in zip(start, shape, strict=True)
    )
    patch_image[target] = image[source]
    patch_label[target] = labels[source] > 0
    for axis in range(3):
        if rng.random() < 0.5:
            patch_image = np.flip(patch_image, axis=axis)
            patch_label = np.flip(patch_label, axis=axis)
    jitter = 1.0 + rng.uniform(-0.1, 0.1)
    shift = rng.uniform(-0.05, 0.05)
    patch_image = np.clip(patch_image * jitter + shift, 0.0, 1.0)
    return np.ascontiguousarray(patch_image), np.ascontiguousarray(patch_label)


def predict(
    model: torch.nn.Module,
    image: NDArray[np.int16],
    device: torch.device,
    patch: int,
    overlap: float,
) -> NDArray[np.float32]:
    """Return the clot logit of a whole volume by sliding-window inference."""
    model.eval()
    tensor = torch.from_numpy(normalise(image))[None, None].to(device)
    with torch.inference_mode():
        logits = cast(
            torch.Tensor,
            sliding_window_inference(
                tensor,
                (patch,) * 3,
                sw_batch_size=2,
                predictor=model,
                overlap=overlap,
                mode="gaussian",
            ),
        )
    return np.asarray(logits[0, 0].float().cpu().numpy(), dtype=np.float32)


def validation_dice(
    model: torch.nn.Module,
    cases: Sequence[PreparedCase],
    device: torch.device,
    config: TrainConfig,
) -> float:
    """Return the mean Dice over scans that contain clots, with logits thresholded at 0.

    Voxels above logit 0 (probability 0.5) form the prediction and every marked clot voxel the
    truth; it is a hard Dice of the whole mask, not a soft Dice and not per clot. Scans without
    a clot are skipped.
    """
    scores = []
    for case in cases:
        truth = case.labels > 0
        if not truth.any():
            continue
        found = predict(model, case.image, device, config.patch, config.overlap) > 0.0
        scores.append(2.0 * (found & truth).sum() / (found.sum() + truth.sum()))
    return float(np.mean(scores)) if scores else 0.0


def train_fold(
    train: Sequence[PreparedCase],
    val: Sequence[PreparedCase],
    config: TrainConfig,
    directory: Path,
    device: torch.device,
    log: Callable[[str], None] = lambda _line: None,
    run_name: str = "fold",
) -> Path:
    """Train one fold with a checkpoint every epoch; resumes from ``last.pt``.

    Returns the path of the best checkpoint, chosen by validation Dice.
    """
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model = build_model(config).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)
    loss_fn = DiceCELoss(sigmoid=True)
    images = [normalise(case.image) for case in train]
    start, best = 0, -1.0
    last = directory / LAST_NAME
    if last.is_file():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        start, best = int(state["epoch"]), float(state["best"])
    mlflow.set_tracking_uri(f"sqlite:///{directory.parents[1] / 'mlflow.db'}")
    mlflow.set_experiment("clot-localization")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) for k, v in asdict(config).items()})
        for epoch in range(start, config.epochs):
            rng = np.random.default_rng(config.seed + epoch)
            model.train()
            total, began = 0.0, time.monotonic()
            for _ in range(config.iterations_per_epoch):
                picks = rng.integers(0, len(train), config.batch_size)
                batch = [
                    sample_patch(
                        images[i],
                        train[i].labels,
                        config.patch,
                        rng,
                        config.foreground_fraction,
                        config.sampling,
                    )
                    for i in picks
                ]
                x = torch.from_numpy(np.stack([b[0] for b in batch]))[:, None].to(device)
                y = torch.from_numpy(np.stack([b[1] for b in batch]))[:, None].to(device)
                optimiser.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimiser.step()
                total += float(loss.item())
            scheduler.step()
            mean_loss = total / config.iterations_per_epoch
            mlflow.log_metric("train_loss", mean_loss, step=epoch + 1)
            seconds = time.monotonic() - began
            line = f"epoch {epoch + 1}/{config.epochs} loss {mean_loss:.4f} {seconds:.0f}s"
            if (epoch + 1) % config.validate_every == 0 or epoch + 1 == config.epochs:
                dice = validation_dice(model, val, device, config)
                mlflow.log_metric("val_dice", dice, step=epoch + 1)
                line += f" val_dice {dice:.4f}"
                if dice > best:
                    best = dice
                    torch.save(model.state_dict(), directory / BEST_NAME)
            log(line)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "best": best,
                },
                last,
            )
    (directory / "config.json").write_text(json.dumps(asdict(config), indent=1))
    return directory / BEST_NAME


def load_model(path: Path, config: TrainConfig, device: torch.device) -> torch.nn.Module:
    """Load a saved state dict into a fresh model, set to evaluation mode."""
    model = build_model(config).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()
