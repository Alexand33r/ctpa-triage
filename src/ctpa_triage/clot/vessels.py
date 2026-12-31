"""Run TotalSegmentator's ``lung_vessels`` task on every prepared scan, resumable.

TotalSegmentator (Apache-2.0) lives in its own environment; this module only writes the HU
crops it reads and calls its command line, skipping scans whose arteries already exist.
"""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ctpa_triage.clot.data import CROP_AFFINE, load_prepared

_NIFTI: Any = nib.Nifti1Image


class VesselError(Exception):
    """TotalSegmentator failed or cannot be started."""


def write_hu_crop(prep_dir: Path, case_id: str, path: Path) -> None:
    """Write the 1.5 mm HU crop of a scan as NIfTI, the input TotalSegmentator reads."""
    image = np.transpose(load_prepared(prep_dir, case_id).image, (2, 1, 0)).astype(np.int16)
    nib.save(_NIFTI(image, CROP_AFFINE), path)


def segment_all(
    prep_dir: Path,
    vessels_dir: Path,
    executable: Path,
    log: Callable[[str], None] = lambda _line: None,
    device: str | None = None,
) -> int:
    """Segment every prepared scan without arteries yet; return how many were run.

    Raises:
        VesselError: the executable cannot start or exits with an error.
    """
    vessels_dir.mkdir(parents=True, exist_ok=True)
    ran = 0
    for archive in sorted(prep_dir.glob("*.npz")):
        case_id = archive.stem
        output = vessels_dir / f"seg_{case_id}"
        if (output / "lung_arteries.nii.gz").is_file():
            continue
        crop = vessels_dir / f"{case_id}_hu.nii.gz"
        write_hu_crop(prep_dir, case_id, crop)
        command = [str(executable), "-i", str(crop), "-o", str(output), "-ta", "lung_vessels"]
        if device is not None:
            command += ["-d", device]
        try:
            done = subprocess.run(command, capture_output=True, check=False)
        except OSError as error:
            raise VesselError(f"cannot start TotalSegmentator ({type(error).__name__})") from None
        if done.returncode != 0:
            raise VesselError(f"{case_id}: TotalSegmentator exited with code {done.returncode}")
        ran += 1
        log(f"{case_id}: segmented")
    return ran
