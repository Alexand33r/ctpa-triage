from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from PIL import Image

from ctpa_triage.ingest.qc import (
    QcReport,
    build_qc_sheet,
    compose,
    lung_window,
    orthogonal_views,
)
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.store.volume_store import SHARD_PATH, StoreLayout

if TYPE_CHECKING:
    from conftest import IngestedStore, IngestedStoreFactory

LOW = -1350
HIGH = 150


def _volume(slices: int, rows: int, columns: int, fill: int = 0) -> NDArray[np.int16]:
    return np.full((slices, rows, columns), fill, dtype=np.int16)


# lung_window


def test_lung_window_bounds_and_clipping() -> None:
    voxels = np.array([-3024, LOW - 1, LOW, -600, HIGH, HIGH + 1, 3000], dtype=np.int16)

    assert lung_window(voxels).tolist() == [0, 0, 0, 128, 255, 255, 255]


def test_lung_window_returns_uint8_of_the_same_shape() -> None:
    result = lung_window(_volume(2, 3, 4))

    assert result.dtype == np.uint8
    assert result.shape == (2, 3, 4)


# orthogonal_views


def test_views_come_from_the_middle_slice_row_and_column() -> None:
    # Odd sizes pin the index: 5 // 2 = 2, 7 // 2 = 3, 9 // 2 = 4. Each view has one bright voxel
    # at the crossing of the other two planes, so a wrong index misses it.
    voxels = _volume(5, 7, 9, fill=LOW)
    voxels[2, 3, 4] = HIGH

    axial, coronal, sagittal = orthogonal_views(voxels, 1.0, 1.0, 1.0)

    assert axial.shape == (7, 9)
    assert axial[3, 4] == 255
    assert axial.sum() == 255
    # Coronal rows run from superior to inferior, so slice 2 of 5 is row 2 again.
    assert coronal.shape == (5, 9)
    assert coronal[2, 4] == 255
    assert coronal.sum() == 255
    assert sagittal.shape == (5, 7)
    assert sagittal[2, 3] == 255
    assert sagittal.sum() == 255


@pytest.mark.parametrize(
    ("z_spacing", "coronal_height", "sagittal_height"),
    [(1.25, 17, 25), (0.5, 7, 10), (0.01, 1, 1)],
)
def test_side_views_are_resampled_to_the_physical_aspect(
    z_spacing: float, coronal_height: int, sagittal_height: int
) -> None:
    # Column spacing 0.75 gives 10 * 1.25 / 0.75 = 16.67 rows; row spacing 0.5 gives 25.
    axial, coronal, sagittal = orthogonal_views(_volume(10, 8, 6), 0.5, 0.75, z_spacing)

    assert axial.shape == (8, 6)
    assert coronal.shape == (coronal_height, 6)
    assert sagittal.shape == (sagittal_height, 8)


def test_side_views_repeat_slices_by_nearest_neighbour() -> None:
    voxels = _volume(3, 2, 2)
    voxels[:, :, :] = np.array([LOW, -600, HIGH], dtype=np.int16)[:, None, None]

    _, coronal, _ = orthogonal_views(voxels, 1.0, 1.0, 2.0)

    # Superior is at the top, so the last slice comes first, each repeated twice.
    assert coronal[:, 0].tolist() == [255, 255, 128, 128, 0, 0]


def test_side_views_put_superior_at_the_top() -> None:
    """Slice 0 is inferior and the last slice superior for orientation [1,0,0,0,1,0].

    ``_sorted_by_normal`` sorts ascending along cross([1,0,0], [0,1,0]) = +z, towards the head.
    """
    voxels = _volume(4, 6, 6, fill=LOW)
    voxels[-1] = HIGH  # the most superior slice

    _, coronal, sagittal = orthogonal_views(voxels, 1.0, 1.0, 1.0)

    for view in (coronal, sagittal):
        assert (view[0] == 255).all()
        assert (view[1:] == 0).all()


# compose


def test_compose_pads_and_separates() -> None:
    views = [
        np.full((2, 3), 255, dtype=np.uint8),
        np.full((4, 2), 255, dtype=np.uint8),
        np.full((1, 1), 255, dtype=np.uint8),
    ]

    sheet = compose(views)

    assert sheet.dtype == np.uint8
    assert sheet.shape == (4, 3 + 4 + 2 + 4 + 1)
    assert (sheet[:2, :3] == 255).all()
    assert (sheet[2:, :3] == 0).all()
    assert (sheet[:, 3:7] == 0).all()
    assert (sheet[:, 7:9] == 255).all()
    assert (sheet[:, 9:13] == 0).all()
    assert sheet[0, 13] == 255
    assert (sheet[1:, 13] == 0).all()


# build_qc_sheet


def _layout(ingested: IngestedStore) -> StoreLayout:
    return StoreLayout.at(ingested.train.data_dir)


def truncate_shard(layout: StoreLayout, study_id: str) -> None:
    """Cut the shard in half: ``read_volume`` raises ``StoreError``, as it does for any shard it
    cannot decode. A deleted shard would not: zarr then returns the fill value."""
    shard = layout.study_dir(study_id).joinpath("volume.zarr", *SHARD_PATH)
    shard.write_bytes(shard.read_bytes()[: shard.stat().st_size // 2])


def _out(tmp_path: Path) -> Path:
    out_dir = tmp_path / "qc"
    out_dir.mkdir()
    return out_dir


def _edit_manifest(layout: StoreLayout, edits: dict[str, dict[str, str | float | bool]]) -> None:
    """Set ``edits[study_id][column]`` in the manifest."""
    manifest = pd.read_parquet(layout.manifest_path)
    for study_id, columns in edits.items():
        for column, value in columns.items():
            manifest.at[manifest.index[manifest["study_id"] == study_id][0], column] = value
    manifest.to_parquet(layout.manifest_path, index=False)


def test_one_decodable_png_per_study_with_the_expected_size(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    out_dir = _out(tmp_path)

    report = build_qc_sheet(layout, out_dir)

    manifest = pd.read_parquet(layout.manifest_path).set_index("study_id")
    assert report.studies_rendered == 3
    assert report.unreadable == ()
    assert sorted(path.name for path in (out_dir / "tiles").iterdir()) == [
        "s0000.png",
        "s0001.png",
        "s0002.png",
    ]
    for study_id, row in manifest.iterrows():
        rows, columns, slices = row["stored_rows"], row["stored_columns"], row["stored_slices"]
        coronal = round(slices * row["output_z_spacing_mm"] / row["output_column_spacing_mm"])
        sagittal = round(slices * row["output_z_spacing_mm"] / row["output_row_spacing_mm"])
        with Image.open(out_dir / "tiles" / f"{study_id}.png") as image:
            image.load()
            assert image.mode == "L"
            assert image.size == (columns + 4 + columns + 4 + rows, max(rows, coronal, sagittal))


def test_the_page_is_static_lazy_and_relative(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    out_dir = _out(tmp_path)

    build_qc_sheet(layout, out_dir)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    sources = re.findall(r'<img src="([^"]*)"[^>]*>', page)
    assert sources == ["tiles/s0000.png", "tiles/s0001.png", "tiles/s0002.png"]
    assert page.count('loading="lazy"') == 3
    for forbidden in ("http", "<script", "<link", "url(", "@import"):
        assert forbidden not in page


def test_sections_are_ordered_and_captions_carry_the_manifest_values(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store(studies=5))
    _edit_manifest(
        layout,
        {
            "s0000": {"mask_status": "ok", "group": "negative"},
            "s0001": {"mask_status": "no_component", "group": "critical"},
            "s0002": {"mask_status": "ok", "group": "negative", "lung_volume_ml": 1234.56},
            "s0003": {"mask_status": "narrow", "group": "indeterminate"},
            "s0004": {"mask_status": "short_extent", "group": "negative", "in_stage1": False},
        },
    )
    _edit_manifest(layout, {"s0003": {"lung_extent_z_mm": 98.76}})
    out_dir = _out(tmp_path)

    report = build_qc_sheet(layout, out_dir)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    headings = re.findall(r"<h2>([^<]*)</h2>", page)
    assert headings == [
        "no_component, critical (1)",
        "narrow, indeterminate (1)",
        "ok, negative (2)",
    ]
    assert report.section_counts == {
        ("no_component", "critical"): 1,
        ("narrow", "indeterminate"): 1,
        ("ok", "negative"): 2,
    }
    assert re.findall(r"<figcaption>(s\d{4})", page) == ["s0001", "s0003", "s0000", "s0002"]
    captions = re.findall(r"<figcaption>([^<]*)</figcaption>", page)
    manifest = pd.read_parquet(layout.manifest_path).set_index("study_id")
    for caption in captions:
        study_id = caption.split(" | ")[0]
        row = manifest.loc[study_id]
        assert caption == (
            f"{study_id} | {row['group']} | {row['mask_status']} | "
            f"{row['stored_slices']} slices | {row['lung_volume_ml']:.1f} ml | "
            f"{row['lung_extent_z_mm']:.1f} mm"
        )
    assert "1234.6 ml" in page
    assert "98.8 mm" in page
    assert not (out_dir / "tiles" / "s0004.png").exists()
    assert report.studies_rendered == 4


def test_implausible_volume_sections_come_before_ok(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    _edit_manifest(
        layout,
        {
            "s0000": {"mask_status": "ok", "group": "negative"},
            "s0001": {"mask_status": "implausible_volume", "group": "negative"},
            "s0002": {"mask_status": "short_extent", "group": "negative"},
        },
    )
    out_dir = _out(tmp_path)

    build_qc_sheet(layout, out_dir)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert re.findall(r"<h2>([^<]*)</h2>", page) == [
        "short_extent, negative (1)",
        "implausible_volume, negative (1)",
        "ok, negative (1)",
    ]


def test_only_done_stage1_studies_are_selected(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    _edit_manifest(layout, {"s0000": {"state": "quarantined"}, "s0001": {"in_stage1": False}})
    out_dir = _out(tmp_path)

    report = build_qc_sheet(layout, out_dir)

    assert report.studies_rendered == 1
    assert [path.name for path in (out_dir / "tiles").iterdir()] == ["s0002.png"]


def test_the_header_has_the_time_the_hashes_and_the_counts(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    manifest = pd.read_parquet(layout.manifest_path)
    spec_hash, store_hash = manifest.loc[0, ["spec_hash", "store_spec_hash"]]
    _edit_manifest(layout, {"s0001": {"spec_hash": "other-spec"}})
    out_dir = _out(tmp_path)
    when = datetime(2026, 11, 24, 12, 30, 5, tzinfo=timezone(timedelta(hours=2)))

    build_qc_sheet(layout, out_dir, generated_at=when)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "Generated 2026-11-24 10:30:05 UTC" in page
    assert f"spec_hash: {', '.join(sorted([str(spec_hash), 'other-spec']))}</p>" in page
    assert f"store_spec_hash: {store_hash}</p>" in page
    assert re.search(r"<li>[a-z_]+, [a-z_]+: \d+</li>", page)


def test_the_header_time_defaults_to_now(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    out_dir = _out(tmp_path)
    before = datetime.now(UTC).replace(microsecond=0)

    build_qc_sheet(layout, out_dir)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    match = re.search(r"Generated (\S+ \S+) UTC", page)
    assert match is not None
    stamp = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    assert before <= stamp <= datetime.now(UTC)


def test_every_text_value_is_escaped(tmp_path: Path, ingested_store: IngestedStoreFactory) -> None:
    layout = _layout(ingested_store())
    _edit_manifest(
        layout,
        {"s0000": {"spec_hash": "<b>x&y", "store_spec_hash": '"><i>'}},
    )
    out_dir = _out(tmp_path)

    build_qc_sheet(layout, out_dir)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "&lt;b&gt;x&amp;y" in page
    assert "&quot;&gt;&lt;i&gt;" in page
    assert "<b>" not in page
    assert "<i>" not in page


def test_an_unreadable_study_gets_a_placeholder_and_no_tile(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    layout = _layout(ingested)
    truncate_shard(layout, "s0001")
    out_dir = _out(tmp_path)

    report = build_qc_sheet(layout, out_dir)

    assert isinstance(report, QcReport)
    assert report.unreadable == ("s0001",)
    assert report.studies_rendered == 2
    assert sum(report.section_counts.values()) == 3
    assert not (out_dir / "tiles" / "s0001.png").exists()
    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert page.count('<div class="placeholder">unreadable</div>') == 1
    assert "tiles/s0001.png" not in page
    assert "tiles/s0000.png" in page
    assert "tiles/s0002.png" in page


def test_the_page_names_studies_by_id_only(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    out_dir = _out(tmp_path)

    build_qc_sheet(_layout(ingested), out_dir)

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    for key in ingested.train.keys:
        assert key not in page
    for url in (ingested.server.url, "127.0.0.1"):
        assert url not in page


def test_building_a_sheet_leaves_the_store_untouched(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    before = {path: path.read_bytes() for path in layout.root.rglob("*") if path.is_file()}
    entries = sorted(layout.root.rglob("*"))

    build_qc_sheet(layout, _out(tmp_path))

    assert sorted(layout.root.rglob("*")) == entries
    assert {path: path.read_bytes() for path in entries if path.is_file()} == before


def test_a_mask_status_selection_ignores_stage1_and_excludes_other_studies(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store(studies=5))
    _edit_manifest(
        layout,
        {
            "s0000": {"mask_status": "narrow", "in_stage1": False},
            "s0001": {"mask_status": "narrow", "in_stage1": True},
            "s0002": {"mask_status": "narrow", "state": "quarantined"},
            "s0003": {"mask_status": "ok", "in_stage1": False},
            "s0004": {"mask_status": "short_extent", "in_stage1": False},
        },
    )
    out_dir = _out(tmp_path)

    report = build_qc_sheet(
        layout, out_dir, mask_statuses=frozenset({MaskStatus.NARROW, MaskStatus.SHORT_EXTENT})
    )

    assert report.studies_rendered == 3
    assert sorted(path.name for path in (out_dir / "tiles").iterdir()) == [
        "s0000.png",
        "s0001.png",
        "s0004.png",
    ]
    assert sum(report.section_counts.values()) == 3
    assert {status for status, _ in report.section_counts} == {"narrow", "short_extent"}


def test_an_empty_mask_status_selection_writes_a_page_with_no_studies(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    out_dir = _out(tmp_path)

    report = build_qc_sheet(layout, out_dir, mask_statuses=frozenset())

    assert report == QcReport(studies_rendered=0, unreadable=(), section_counts={})
    assert list((out_dir / "tiles").iterdir()) == []
    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "<title>QC sheet: mask status </title>" in page
    assert "<img" not in page


def test_the_title_names_the_sorted_mask_statuses(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    stage1_dir = _out(tmp_path)
    selected_dir = tmp_path / "selected"
    selected_dir.mkdir()

    build_qc_sheet(layout, stage1_dir)
    build_qc_sheet(
        layout,
        selected_dir,
        mask_statuses=frozenset({MaskStatus.SHORT_EXTENT, MaskStatus.NARROW}),
    )

    stage1_page = (stage1_dir / "index.html").read_text(encoding="utf-8")
    assert "<title>Stage-1 QC sheet</title>" in stage1_page
    assert "<h1>Stage-1 QC sheet</h1>" in stage1_page
    selected_page = (selected_dir / "index.html").read_text(encoding="utf-8")
    title = "QC sheet: mask status narrow, short_extent"
    assert f"<title>{title}</title>" in selected_page
    assert f"<h1>{title}</h1>" in selected_page


def test_a_study_id_selection_renders_done_studies_of_any_stage_and_reports_the_missing(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store(studies=4))
    _edit_manifest(
        layout,
        {
            "s0000": {"in_stage1": False, "mask_status": "narrow"},
            "s0001": {"in_stage1": True},
            "s0002": {"state": "quarantined"},
        },
    )
    out_dir = _out(tmp_path)

    report = build_qc_sheet(
        layout, out_dir, study_ids=frozenset({"s0000", "s0002", "s0003", "s0042", "s0009"})
    )

    assert report.studies_rendered == 2
    assert report.missing == ("s0002", "s0009", "s0042")
    assert sorted(path.name for path in (out_dir / "tiles").iterdir()) == ["s0000.png", "s0003.png"]
    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "<h1>QC sheet: selected studies (5)</h1>" in page


def test_a_selection_without_study_ids_reports_nothing_missing(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())

    assert build_qc_sheet(layout, _out(tmp_path)).missing == ()


def test_study_ids_and_mask_statuses_are_mutually_exclusive(
    tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    layout = _layout(ingested_store())
    out_dir = _out(tmp_path)

    with pytest.raises(ValueError, match="mutually exclusive"):
        build_qc_sheet(layout, out_dir, mask_statuses=frozenset(), study_ids=frozenset({"s0000"}))

    assert list(out_dir.iterdir()) == []
