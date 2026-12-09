"""Visual QC sheet of stored lung crops, the stage-1 studies by default (ADR 0002, Consequences).

``build_qc_sheet`` renders one PNG tile per stored study, three orthogonal views in the lung
window, and one static ``index.html`` that groups the tiles by mask status and label group. It
reads the store and writes only under the output directory. It never prints or logs, and it
reads neither the archive nor ``study_key``: studies are named by study id only. The caller takes
the store lock and chooses the output directory.

The sheet shows derived images, which the RSPECT license keeps under the data directory.
"""

import html
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image

from ctpa_triage.ingest.outcome import StudyState
from ctpa_triage.ingest.subset import GROUPS
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.store.volume_store import StoreError, StoreLayout, read_volume

WINDOW_LEVEL_HU = -600
WINDOW_WIDTH_HU = 1500
SEPARATOR_PX = 4
TILES_DIRNAME = "tiles"
INDEX_FILENAME = "index.html"

MASK_STATUS_ORDER = (
    MaskStatus.NO_COMPONENT,
    MaskStatus.NARROW,
    MaskStatus.SHORT_EXTENT,
    MaskStatus.IMPLAUSIBLE_VOLUME,
    MaskStatus.OK,
)

_MANIFEST_COLUMNS = (
    "study_id",
    "state",
    "in_stage1",
    "group",
    "mask_status",
    "stored_slices",
    "lung_volume_ml",
    "lung_extent_z_mm",
    "output_row_spacing_mm",
    "output_column_spacing_mm",
    "output_z_spacing_mm",
    "spec_hash",
    "store_spec_hash",
)
_UINT8_MAX = 255

Section = tuple[str, str]
"""A mask status and a label group."""

UInt8Image = NDArray[np.uint8]


@dataclass(frozen=True)
class _Study:
    """The manifest values of one study that the sheet uses."""

    study_id: str
    group: str
    mask_status: str
    stored_slices: int
    lung_volume_ml: float
    lung_extent_z_mm: float
    row_spacing_mm: float
    column_spacing_mm: float
    z_spacing_mm: float


@dataclass(frozen=True)
class QcReport:
    """What one QC sheet contains."""

    studies_rendered: int
    unreadable: tuple[str, ...]
    section_counts: dict[Section, int]
    missing: tuple[str, ...] = ()


def lung_window(voxels: NDArray[np.int16]) -> UInt8Image:
    """Map HU to uint8 with the lung window, level -600 and width 1500, clipped at both ends."""
    low = WINDOW_LEVEL_HU - WINDOW_WIDTH_HU / 2
    scaled = (voxels.astype(np.float32) - low) / WINDOW_WIDTH_HU
    return np.rint(np.clip(scaled, 0.0, 1.0) * _UINT8_MAX).astype(np.uint8)


def orthogonal_views(
    voxels: NDArray[np.int16],
    row_spacing_mm: float,
    column_spacing_mm: float,
    z_spacing_mm: float,
) -> tuple[UInt8Image, UInt8Image, UInt8Image]:
    """Return the axial, coronal and sagittal views through the middle of ``voxels``.

    ``voxels`` is indexed ``(z, row, column)``. The axial view is the middle slice, the coronal
    view is ``voxels[:, rows // 2, :]`` and the sagittal view is ``voxels[:, :, columns // 2]``.

    Orientation. The store keeps slices in the order of ``_sorted_by_normal``: ascending along
    the slice normal, the cross product of the row and column direction cosines. For
    ``ImageOrientationPatient`` ``[1, 0, 0, 0, 1, 0]`` the normal is +z of the patient
    coordinate system, which points towards the head, so slice index 0 is inferior and the last
    slice is superior. The RSPECT studies on the z-flip list are upside down in the source and are
    reversed at ingest, so this holds for every current study. Both side views are therefore
    flipped along z to put superior at the top.

    The side views are resampled along z only, by nearest-neighbour index mapping, to the physical
    aspect ratio: the height is ``round(n * z_spacing / in-plane spacing)`` with the column
    spacing for the coronal view and the row spacing for the sagittal view.
    """
    slices, rows, columns = voxels.shape
    axial = lung_window(voxels[slices // 2])
    coronal = _stretch_z(lung_window(voxels[::-1, rows // 2, :]), z_spacing_mm / column_spacing_mm)
    sagittal = _stretch_z(lung_window(voxels[::-1, :, columns // 2]), z_spacing_mm / row_spacing_mm)
    return axial, coronal, sagittal


def compose(views: Sequence[UInt8Image]) -> UInt8Image:
    """Place ``views`` side by side, top-aligned, with 4 px of 0 between them.

    Shorter views are padded with 0 at the bottom to the height of the tallest.
    """
    height = max(view.shape[0] for view in views)
    gap = np.zeros((height, SEPARATOR_PX), dtype=np.uint8)
    parts: list[UInt8Image] = []
    for position, view in enumerate(views):
        if position:
            parts.append(gap)
        padded = np.zeros((height, view.shape[1]), dtype=np.uint8)
        padded[: view.shape[0]] = view
        parts.append(padded)
    return np.concatenate(parts, axis=1)


def build_qc_sheet(
    layout: StoreLayout,
    out_dir: Path,
    *,
    generated_at: datetime | None = None,
    mask_statuses: frozenset[MaskStatus] | None = None,
    study_ids: frozenset[str] | None = None,
) -> QcReport:
    """Write ``out_dir/tiles/<study_id>.png`` and ``out_dir/index.html`` for the selected studies.

    Without ``mask_statuses`` the studies are the manifest rows that are done and in stage 1.
    With it they are the done studies of any stage whose mask status is in the set, and
    ``in_stage1`` is ignored. An empty set selects no study and is not an error. With
    ``study_ids`` they are the done studies with those ids, in any stage; ids that are not done
    or not in the manifest are returned sorted in ``QcReport.missing``. ``mask_statuses`` and
    ``study_ids`` are mutually exclusive: setting both raises ``ValueError``. A study whose
    volume cannot be read gets no tile, a placeholder in the page, and its id in
    ``QcReport.unreadable``. The studies are read one at a time. ``out_dir`` must exist.
    ``generated_at`` is the time shown in the header, now by default.
    """
    if mask_statuses is not None and study_ids is not None:
        raise ValueError("mask_statuses and study_ids are mutually exclusive")
    manifest = pd.read_parquet(layout.manifest_path, columns=list(_MANIFEST_COLUMNS))
    is_done = manifest["state"] == StudyState.DONE
    if study_ids is not None:
        chosen = is_done & manifest["study_id"].isin(study_ids)
    elif mask_statuses is not None:
        chosen = is_done & manifest["mask_status"].isin(mask_statuses)
    else:
        chosen = is_done & manifest["in_stage1"].eq(True)
    selected = manifest.loc[chosen].sort_values("study_id")
    missing = (
        ()
        if study_ids is None
        else tuple(sorted(study_ids - set(selected["study_id"].astype(str))))
    )
    tiles_dir = out_dir / TILES_DIRNAME
    tiles_dir.mkdir()

    unreadable: list[str] = []
    rendered = 0
    for study in _studies(selected):
        try:
            stored = read_volume(layout.study_dir(study.study_id))
        except StoreError:
            unreadable.append(study.study_id)
            continue
        views = orthogonal_views(
            stored.voxels, study.row_spacing_mm, study.column_spacing_mm, study.z_spacing_mm
        )
        Image.fromarray(compose(views)).save(tiles_dir / f"{study.study_id}.png")
        rendered += 1

    sections = _sections(_studies(selected))
    when = datetime.now(UTC) if generated_at is None else generated_at.astimezone(UTC)
    hashes = (
        sorted(selected["spec_hash"].unique()),
        sorted(selected["store_spec_hash"].unique()),
    )
    (out_dir / INDEX_FILENAME).write_text(
        _page(_title(mask_statuses, study_ids), sections, frozenset(unreadable), hashes, when),
        encoding="utf-8",
    )
    return QcReport(
        studies_rendered=rendered,
        unreadable=tuple(unreadable),
        section_counts={section: len(studies) for section, studies in sections.items()},
        missing=missing,
    )


def _stretch_z(view: UInt8Image, factor: float) -> UInt8Image:
    """Resample the first axis to ``round(n * factor)`` rows by nearest-neighbour index mapping."""
    count = view.shape[0]
    height = max(1, round(count * factor))
    source = ((2 * np.arange(height) + 1) * count) // (2 * height)
    stretched: UInt8Image = view[source]
    return stretched


def _studies(selected: pd.DataFrame) -> list[_Study]:
    return [
        _Study(
            study_id=str(row["study_id"]),
            group=str(row["group"]),
            mask_status=str(row["mask_status"]),
            stored_slices=int(row["stored_slices"]),
            lung_volume_ml=float(row["lung_volume_ml"]),
            lung_extent_z_mm=float(row["lung_extent_z_mm"]),
            row_spacing_mm=float(row["output_row_spacing_mm"]),
            column_spacing_mm=float(row["output_column_spacing_mm"]),
            z_spacing_mm=float(row["output_z_spacing_mm"]),
        )
        for row in selected.to_dict("records")
    ]


def _sections(studies: list[_Study]) -> dict[Section, list[_Study]]:
    """Group by mask status, then label group, in display order. Empty groups are left out."""
    sections: dict[Section, list[_Study]] = {}
    for status in MASK_STATUS_ORDER:
        for group in GROUPS:
            members = [s for s in studies if s.mask_status == status and s.group == group]
            if members:
                sections[(str(status), group)] = members
    return sections


def _title(mask_statuses: frozenset[MaskStatus] | None, study_ids: frozenset[str] | None) -> str:
    if study_ids is not None:
        return f"QC sheet: selected studies ({len(study_ids)})"
    if mask_statuses is None:
        return "Stage-1 QC sheet"
    return f"QC sheet: mask status {', '.join(sorted(mask_statuses))}"


def _page(
    title: str,
    sections: dict[Section, list[_Study]],
    unreadable: frozenset[str],
    hashes: tuple[list[str], list[str]],
    generated_at: datetime,
) -> str:
    escape = html.escape
    heading = escape(title)
    spec_hashes = ", ".join(escape(value) for value in hashes[0])
    store_hashes = ", ".join(escape(value) for value in hashes[1])
    stamp = escape(generated_at.strftime("%Y-%m-%d %H:%M:%S"))
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{heading}</title>",
        "<style>",
        "body { font-family: sans-serif; margin: 1rem; }",
        "figure { display: inline-block; margin: 0 1rem 1rem 0; vertical-align: top; }",
        "figcaption { font-size: 0.8rem; }",
        ".placeholder { border: 1px dashed #888; padding: 2rem; }",
        "</style>",
        "</head>",
        "<body>",
        f"<h1>{heading}</h1>",
        f"<p>Generated {stamp} UTC</p>",
        f"<p>spec_hash: {spec_hashes}</p>",
        f"<p>store_spec_hash: {store_hashes}</p>",
        "<ul>",
    ]
    lines.extend(
        f"<li>{escape(status)}, {escape(group)}: {len(studies)}</li>"
        for (status, group), studies in sections.items()
    )
    lines.append("</ul>")
    for (status, group), studies in sections.items():
        lines.append(f"<h2>{escape(status)}, {escape(group)} ({len(studies)})</h2>")
        lines.extend(_figure(study, study.study_id in unreadable) for study in studies)
    lines.extend(["</body>", "</html>", ""])
    return "\n".join(lines)


def _figure(study: _Study, is_unreadable: bool) -> str:
    escape = html.escape
    study_id = escape(study.study_id)
    if is_unreadable:
        picture = '<div class="placeholder">unreadable</div>'
    else:
        picture = f'<img src="{TILES_DIRNAME}/{study_id}.png" alt="{study_id}" loading="lazy">'
    caption = (
        f"{study_id} | {escape(study.group)} | {escape(study.mask_status)} | "
        f"{study.stored_slices} slices | {study.lung_volume_ml:.1f} ml | "
        f"{study.lung_extent_z_mm:.1f} mm"
    )
    return f"<figure>{picture}<figcaption>{caption}</figcaption></figure>"
