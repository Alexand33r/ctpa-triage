"""The versioned, hashed parameter set of the preprocessing transform (ADR 0002, decision 2).

Every value is provisional until the stage-1 visual QC. Any change to a value must change the spec
hash, so that every stored array stays traceable to the exact transform that produced it.
"""

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

_INT16_MIN = int(np.iinfo(np.int16).min)
_INT16_MAX = int(np.iinfo(np.int16).max)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class PreprocessSpec:
    """Every parameter of the preprocessing transform.

    HU values are Hounsfield units, ``*_mm`` values millimetres. The values are provisional until
    the stage-1 visual QC, and any change must change the hash returned by ``spec_hash``.

    ``z_flip_list_sha256`` is the sha256 of the list of RSPECT studies whose z axis ingestion
    reverses. The transform itself does not use it. It is part of the spec so that a changed list
    changes the hash.
    """

    version: str = "v3"
    hu_min: int = -1024
    hu_max: int = 1023
    fill_hu: int = -1024
    mask_decimation: int = 2
    air_threshold_hu: int = -320
    body_threshold_hu: int = -500
    min_component_fraction: float = 0.10
    min_slice_area_fraction: float = 0.05
    margin_xy_mm: float = 15.0
    margin_z_mm: float = 10.0
    min_lung_width_mm: float = 200.0
    min_lung_extent_z_mm: float = 60.0
    output_size: int = 384
    interpolation_order: int = 1
    min_lung_volume_ml: float = 500.0
    max_lung_volume_ml: float = 10000.0
    orientation_atol: float = 0.05
    z_flip_list_sha256: str = "d775910041f47a98a42e5cf063ece9ca48b2d4dd2b045b7f175717a2e8b1880b"

    def __post_init__(self) -> None:
        """Reject inconsistent values with a ValueError that names the field."""
        if not self.hu_min < self.hu_max:
            raise ValueError(f"hu_min ({self.hu_min}) must be below hu_max ({self.hu_max})")
        if self.hu_min < _INT16_MIN:
            raise ValueError(f"hu_min must be at least {_INT16_MIN}, got {self.hu_min}")
        if self.hu_max > _INT16_MAX:
            raise ValueError(f"hu_max must be at most {_INT16_MAX}, got {self.hu_max}")
        if not self.hu_min <= self.fill_hu <= self.hu_max:
            raise ValueError(
                f"fill_hu ({self.fill_hu}) must be within [hu_min, hu_max] "
                f"([{self.hu_min}, {self.hu_max}])"
            )
        if self.mask_decimation < 1:
            raise ValueError(f"mask_decimation must be at least 1, got {self.mask_decimation}")
        if self.output_size < 1:
            raise ValueError(f"output_size must be at least 1, got {self.output_size}")
        if not 0 <= self.interpolation_order <= 5:
            raise ValueError(f"interpolation_order must be in 0..5, got {self.interpolation_order}")
        for name in ("min_component_fraction", "min_slice_area_fraction"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1], got {value}")
        for name in ("margin_xy_mm", "margin_z_mm", "min_lung_width_mm", "min_lung_extent_z_mm"):
            value = getattr(self, name)
            if not value >= 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if not 0 < self.min_lung_volume_ml < self.max_lung_volume_ml:
            raise ValueError(
                f"min_lung_volume_ml ({self.min_lung_volume_ml}) and max_lung_volume_ml "
                f"({self.max_lung_volume_ml}) must satisfy 0 < min < max"
            )
        if not 0 < self.orientation_atol < 1:
            raise ValueError(f"orientation_atol must be in (0, 1), got {self.orientation_atol}")
        if _SHA256_HEX.fullmatch(self.z_flip_list_sha256) is None:
            raise ValueError("z_flip_list_sha256 must be 64 lowercase hex characters")


def spec_hash(spec: PreprocessSpec) -> str:
    """Return the sha256 hex digest of the spec's canonical JSON form.

    The JSON has sorted keys and no whitespace, so the digest does not depend on field order.
    Any change to a value changes the digest.
    """
    canonical = json.dumps(dataclasses.asdict(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


DEFAULT_SPEC = PreprocessSpec()
"""Spec v3. Provisional until the stage-1 visual QC; any change must change its hash."""
