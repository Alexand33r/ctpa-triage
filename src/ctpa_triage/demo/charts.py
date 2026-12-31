"""Inline SVG charts and plain-words headlines for the demo page, built from a ``Headline``.

No chart library and no external request: every mark is drawn here from the result files.
Found clots are solid dots, missed clots are dots with a ring, so the outcome never depends on
colour alone.
"""

import math
from html import escape

import numpy as np

from ctpa_triage.clot.headline import GRID, Headline
from ctpa_triage.demo.palette import FALSE_ALARM, FOUND, MISSED, hex_color

GROUPS = ("small", "medium", "large")
ML_PER_MM3 = 1e-3
ROWS_PER_BLOCK = 12


def _of(found: int, total: int) -> str:
    return f"{found} of {total}"


def headline_text(head: Headline) -> dict[str, str]:
    """Return the plain-words sentences of the three charts and the lead, with whole numbers."""
    total = len(head.clots)
    small, large = head.group("small"), head.group("large")
    central, peripheral = head.group("central"), head.group("peripheral")
    return {
        "lead": (
            f"The model found {_of(head.found, total)} clots the doctors marked, "
            f"with {head.fp_per_scan:.1f} false alarms per scan."
        ),
        "large": f"It found {_of(*large)} of the largest clots.",
        "small": f"It found only {_of(*small)} of the smallest.",
        "dots": (
            f"Each dot is one marked clot. The model found {_of(head.found, total)} of them, "
            f"{_of(*large)} large ones but only {_of(*small)} small ones."
        ),
        "size": (
            f"Clots near the chest centre were found {_of(*central)} times, clots far from it "
            f"{_of(*peripheral)} times. Bigger clots are easier."
        ),
        "froc": (
            f"Allowing more false alarms finds more clots. The marked point is the setting used "
            f"here: {head.fp_per_scan:.1f} false alarms per scan, "
            f"{_of(head.found, total)} clots found."
        ),
    }


def chart_key() -> str:
    return (
        '<svg class="key" viewBox="0 0 400 24" role="img" aria-label="Key: solid dot is found, '
        'dot with ring is missed"><g>'
        f'<circle cx="10" cy="12" r="6" fill="{hex_color(FOUND.color)}"/>'
        '<text x="24" y="16">found by the model</text>'
        f'<circle cx="196" cy="12" r="6" fill="{hex_color(MISSED.color)}"/>'
        f'<circle cx="196" cy="12" r="9.5" fill="none" stroke="{hex_color(MISSED.color)}" '
        'stroke-width="1.6"/>'
        '<text x="214" y="16">missed by the model</text></g></svg>'
    )


def _dot(x: float, y: float, found: bool, radius: float = 4.2) -> str:
    if found:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{hex_color(FOUND.color)}"/>'
    colour = hex_color(MISSED.color)
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{colour}"/>'
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius + 3}" fill="none" stroke="{colour}" '
        'stroke-width="1.4"/>'
    )


def dot_grid(head: Headline) -> str:
    """Chart 1: one dot per marked clot, grouped by size, found solid and missed ringed."""
    step, width = 15.0, 640
    parts: list[str] = []
    x_cursor = 8.0
    height = 40 + ROWS_PER_BLOCK * step
    for name in GROUPS:
        members = sorted(
            (c for c in head.clots if head.group_of(c) == name), key=lambda c: (c.found, c.case_id)
        )
        found, total = head.group(name)
        columns = max(1, math.ceil(len(members) / ROWS_PER_BLOCK))
        parts.append(
            f'<text x="{x_cursor:.0f}" y="16" class="lab">{name.capitalize()}</text>'
            f'<text x="{x_cursor:.0f}" y="32" class="sub">{_of(found, total)} found</text>'
        )
        for index, clot in enumerate(members):
            column, row = divmod(index, ROWS_PER_BLOCK)
            parts.append(_dot(x_cursor + 4 + column * step, 46 + row * step, clot.found))
        x_cursor += columns * step + 24
    width = max(width, int(x_cursor))
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height:.0f}" role="img" '
        f'aria-label="{escape(headline_text(head)["dots"])}">{"".join(parts)}</svg>'
    )


def _jitter(index: int) -> float:
    return ((index * 37) % 11 - 5) / 5.0


def size_strip(head: Headline) -> str:
    """Chart 2: clot size on a log axis, near and far from the crop centre in separate rows."""
    volumes = [c.volume_mm3 * ML_PER_MM3 for c in head.clots]
    low, high = math.floor(math.log10(min(volumes))), math.ceil(math.log10(max(volumes)))
    left, right, width = 90.0, 620.0, 640

    def x_of(value_ml: float) -> float:
        return left + (math.log10(value_ml) - low) / (high - low) * (right - left)

    parts: list[str] = []
    rows = (("Near centre", True, 62.0), ("Far from centre", False, 150.0))
    for label, central, centre in rows:
        found, total = head.group("central" if central else "peripheral")
        parts.append(f'<text x="4" y="{centre - 2:.0f}" class="lab">{label}</text>')
        parts.append(f'<text x="4" y="{centre + 13:.0f}" class="sub">{_of(found, total)}</text>')
        chosen = [c for c in head.clots if c.central == central]
        for index, clot in enumerate(sorted(chosen, key=lambda c: c.volume_mm3)):
            parts.append(
                _dot(
                    x_of(clot.volume_mm3 * ML_PER_MM3),
                    centre + 26 * _jitter(index),
                    clot.found,
                    3.4,
                )
            )
    for tick in range(low, high + 1):
        x = x_of(10.0**tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="14" x2="{x:.1f}" y2="196" class="grid"/>'
            f'<text x="{x:.1f}" y="214" text-anchor="middle" class="sub">{10.0**tick:g} ml</text>'
        )
    cuts = (head.small_below_mm3, head.large_above_mm3)
    for value in cuts:
        x = x_of(value * ML_PER_MM3)
        parts.append(f'<line x1="{x:.1f}" y1="14" x2="{x:.1f}" y2="196" class="cut"/>')
    first, second = (x_of(value * ML_PER_MM3) for value in cuts)
    for x, anchor, name in (
        (first - 6, "end", "small"),
        ((first + second) / 2, "middle", "medium"),
        (second + 6, "start", "large"),
    ):
        parts.append(f'<text x="{x:.1f}" y="10" text-anchor="{anchor}" class="sub">{name}</text>')
    return (
        f'<svg class="chart" viewBox="0 0 {width} 226" role="img" '
        f'aria-label="{escape(headline_text(head)["size"])}">{"".join(parts)}</svg>'
    )


def froc_chart(head: Headline) -> str:
    """Chart 3: sensitivity against false alarms per scan, fold spread and operating point."""
    left, top, plot_w, plot_h = 54.0, 14.0, 560.0, 250.0
    all_curves = np.vstack(head.froc)
    seen = ~np.isnan(all_curves).all(axis=0)
    curves, grid = all_curves[:, seen], GRID[seen]
    lower, upper, mean = (
        np.nanmin(curves, axis=0),
        np.nanmax(curves, axis=0),
        np.nanmean(curves, axis=0),
    )

    def x_of(fp: float) -> float:
        return left + fp / float(GRID[-1]) * plot_w

    def y_of(sens: float) -> float:
        return top + (1 - sens) * plot_h

    band = [(x_of(g), y_of(u)) for g, u in zip(grid, upper, strict=True)]
    band += [(x_of(g), y_of(v)) for g, v in zip(grid[::-1], lower[::-1], strict=True)]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in band)
    line = " ".join(f"{x_of(g):.1f},{y_of(m):.1f}" for g, m in zip(grid, mean, strict=True))
    parts = [f'<polygon points="{path}" class="band"/><polyline points="{line}" class="mean"/>']
    for tick in range(5):
        parts.append(
            f'<line x1="{x_of(tick):.1f}" y1="{top}" x2="{x_of(tick):.1f}" y2="{top + plot_h}" '
            f'class="grid"/><text x="{x_of(tick):.1f}" y="{top + plot_h + 18}" '
            f'text-anchor="middle" class="sub">{tick}</text>'
        )
    for level in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{left}" y1="{y_of(level):.1f}" x2="{left + plot_w}" y2="{y_of(level):.1f}" '
            f'class="grid"/><text x="{left - 8}" y="{y_of(level) + 4:.1f}" text-anchor="end" '
            f'class="sub">{round(level * 100)}%</text>'
        )
    sens = head.found / len(head.clots)
    px, py = x_of(min(head.fp_per_scan, float(GRID[-1]))), y_of(sens)
    right = px > left + plot_w * 0.6
    lx, anchor = (px - 14, "end") if right else (px + 14, "start")
    colour = hex_color(FOUND.color)
    parts.append(
        f'<path d="M{px:.1f},{py - 9:.1f} L{px + 9:.1f},{py:.1f} L{px:.1f},{py + 9:.1f} '
        f'L{px - 9:.1f},{py:.1f} Z" fill="{colour}" stroke="#ffffff" stroke-width="1.5"/>'
        f'<text x="{lx:.1f}" y="{py + 24:.1f}" text-anchor="{anchor}" '
        'class="lab">Setting used</text>'
        f'<text x="{lx:.1f}" y="{py + 41:.1f}" text-anchor="{anchor}" class="sub">'
        f"{head.fp_per_scan:.1f} false alarms per scan, {sens:.0%} found</text>"
        f'<text x="{left + plot_w / 2}" y="{top + plot_h + 38}" text-anchor="middle" '
        'class="sub">False alarms per scan</text>'
    )
    return (
        f'<svg class="chart" viewBox="0 0 640 310" role="img" '
        f'aria-label="{escape(headline_text(head)["froc"])}">{"".join(parts)}</svg>'
    )


def outcome_key() -> str:
    """Return the three outcome words with their non-colour cue, for the chart legend."""
    items = ((FOUND, "solid dot"), (MISSED, "dot with ring"), (FALSE_ALARM, "hollow outline"))
    return "".join(
        f'<li><span class="mark {layer.key}" aria-hidden="true"></span> {escape(layer.label)} '
        f"<small>({cue})</small></li>"
        for layer, cue in items
    )
