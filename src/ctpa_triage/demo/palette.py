"""The one colour system of the video, the web viewer, the charts and the README.

Vessels and airways are muted so the clots are the only bright things. Clots are coloured by
outcome with Okabe-Ito colours that stay apart under the common kinds of colour blindness, and
each outcome also has a non-colour cue (solid, solid with a ring, hollow outline).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Rgb = tuple[int, int, int]


@dataclass(frozen=True)
class Layer:
    """One drawn layer: its key, colour, plain-words label and what it is."""

    key: str
    color: Rgb
    label: str
    explanation: str
    cue: str


LUNGS = Layer("lungs", (110, 118, 132), "Lungs", "the two lungs, drawn as a faint outline", "shell")
AIRWAYS = Layer(
    "airways", (84, 92, 106), "Airways", "the windpipe and its branches carry air", "shell"
)
ARTERIES = Layer(
    "arteries",
    (84, 114, 160),
    "Lung arteries",
    "carry blood from the heart to the lungs",
    "muted blue",
)
VEINS = Layer(
    "veins",
    (132, 100, 142),
    "Lung veins",
    "carry blood back from the lungs to the heart",
    "muted mauve",
)
FOUND = Layer(
    "found",
    (40, 220, 160),
    "Doctor marked it and the model found it",
    "a marked clot the model flagged",
    "solid",
)
MISSED = Layer(
    "missed",
    (200, 78, 0),
    "Doctor marked it, the model missed it",
    "a marked clot the model did not flag",
    "solid with a ring",
)
FALSE_ALARM = Layer(
    "false_alarm",
    (255, 242, 120),
    "False alarm",
    "the model flagged it, the doctor did not mark it",
    "hollow outline",
)

DOCTOR = Layer(
    "doctor", (255, 255, 255), "Doctor's marks", "where a radiologist marked a clot", "white"
)

ANATOMY = (LUNGS, AIRWAYS, ARTERIES, VEINS)
OUTCOMES = (FOUND, MISSED, FALSE_ALARM)
ALL_LAYERS = (*ANATOMY, DOCTOR, *OUTCOMES)
BY_KEY = {layer.key: layer for layer in ALL_LAYERS}

# Machado et al. 2009, severity 1.0, applied to linear RGB.
_SIMULATIONS: dict[str, NDArray[np.float64]] = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
}
VISION = ("normal", *_SIMULATIONS)


def _linear(color: Rgb) -> NDArray[np.float64]:
    c = np.asarray(color, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab(linear: NDArray[np.float64]) -> NDArray[np.float64]:
    matrix = np.array(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    )
    xyz = (matrix @ linear) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def simulate(color: Rgb, vision: str) -> NDArray[np.float64]:
    """Return the CIELAB value of ``color`` as seen with the given kind of vision."""
    linear = _linear(color)
    if vision != "normal":
        linear = np.clip(_SIMULATIONS[vision] @ linear, 0.0, 1.0)
    return _lab(linear)


def distance(first: Rgb, second: Rgb, vision: str = "normal") -> float:
    """Colour difference (CIE76 delta E) between two colours as seen with ``vision``."""
    return float(np.linalg.norm(simulate(first, vision) - simulate(second, vision)))


def hex_color(color: Rgb) -> str:
    """Return ``#rrggbb``."""
    return "#{:02x}{:02x}{:02x}".format(*color)
