"""The intensity-rule baseline: soft-tissue density inside contrast-filled vessels (ADR 0005)."""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.clot.froc import Candidates

SMOOTH_SIGMA = 1.0
BRIGHT_HU = 180.0
CLOSING_ITERATIONS = 3
DEFECT_HU = (0.0, 150.0)
MIN_VOXELS = 3
SCORE_VOLUME = 200.0


def rule_candidates(image: NDArray[np.int16]) -> Candidates:
    """Find filling-defect candidates in a HU volume on the model grid.

    Contrast-filled vessels are voxels whose smoothed density is above ``BRIGHT_HU``. They are
    closed in 3D and their axial holes are filled. Voxels of density ``DEFECT_HU`` inside that
    region and not bright are defects. Components of at least ``MIN_VOXELS`` are candidates, scored
    by their volume (saturating at ``SCORE_VOLUME`` voxels).
    """
    hu = image.astype(np.float32)
    bright = ndimage.gaussian_filter(hu, SMOOTH_SIGMA) > BRIGHT_HU
    closed = ndimage.binary_closing(bright, iterations=CLOSING_ITERATIONS)
    filled = np.stack([ndimage.binary_fill_holes(plane) for plane in closed])
    defect = filled & ~bright & (hu >= DEFECT_HU[0]) & (hu <= DEFECT_HU[1])
    labels, count = ndimage.label(defect, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = np.flatnonzero(sizes >= MIN_VOXELS)
    keep = keep[keep > 0]
    remap = np.zeros(count + 1, dtype=np.int32)
    remap[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    scores = np.minimum(1.0, sizes[keep] / SCORE_VOLUME).astype(np.float64)
    return Candidates(remap[labels], scores)
