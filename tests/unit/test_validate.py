from __future__ import annotations

import itertools
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ctpa_triage.ingest import validate
from ctpa_triage.ingest.rspect_corrections import StudyIdList
from ctpa_triage.ingest.validate import (
    Defect,
    ManifestState,
    ValidationReport,
    count_lines,
    defect_lines,
    validate_store,
)
from ctpa_triage.preprocessing.spec import PreprocessSpec
from ctpa_triage.store.volume_store import (
    SHARD_PATH,
    StoreError,
    StoreLayout,
    read_volume,
    voxels_sha256,
)

if TYPE_CHECKING:
    from conftest import IngestedStore, IngestedStoreFactory

STUDIES = ("s0000", "s0001", "s0002")


def _layout(ingested: IngestedStore) -> StoreLayout:
    return StoreLayout.at(ingested.train.data_dir)


def _ticks(step: float = 1.0) -> Callable[[], float]:
    """A monotonic clock that advances by ``step`` seconds on every call."""
    return itertools.count(step, step).__next__


def _validate(ingested: IngestedStore) -> ValidationReport:
    return validate_store(_layout(ingested), preprocess_spec=ingested.spec, clock=_ticks())


def _study(ingested: IngestedStore, study_id: str = "s0001") -> Path:
    return _layout(ingested).study_dir(study_id)


def _metadata(ingested: IngestedStore, study_id: str = "s0001") -> Path:
    return _study(ingested, study_id) / "volume.zarr" / "zarr.json"


def _shard(ingested: IngestedStore, study_id: str = "s0001") -> Path:
    return _study(ingested, study_id).joinpath("volume.zarr", *SHARD_PATH)


def _edit_metadata(ingested: IngestedStore, change: Callable[[dict[str, Any]], None]) -> None:
    path = _metadata(ingested)
    document: dict[str, Any] = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def _edit_manifest(
    ingested: IngestedStore, change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
) -> None:
    path = _layout(ingested).manifest_path
    table = pq.read_table(path)
    rows: list[dict[str, Any]] = table.to_pylist()
    pq.write_table(pa.Table.from_pylist(change(rows), schema=table.schema), path)


def _write_record(ingested: IngestedStore, name: str, content: str) -> None:
    (_layout(ingested).quarantine_dir / name).write_text(content)


def _record(study_id: str) -> str:
    return json.dumps(
        {"study_id": study_id, "quarantine_reason": "dicom_parse", "failed_stage": "decode"}
    )


def _flip_shard_byte(ingested: IngestedStore, *, decodes: bool) -> None:
    """Flip the first shard byte, from the start of the data, that leaves the shard decodable
    with other voxels (``decodes``) or undecodable."""
    shard, study = _shard(ingested), _study(ingested)
    original = shard.read_bytes()
    expected = voxels_sha256(read_volume(study).voxels)
    for offset in range(len(original) // 2):
        damaged = bytearray(original)
        damaged[offset] ^= 0xFF
        shard.write_bytes(bytes(damaged))
        try:
            stored = read_volume(study)
        except StoreError:
            if not decodes:
                return
            continue
        if decodes and voxels_sha256(stored.voxels) != expected:
            return
    pytest.fail("no shard byte gives the wanted damage")


def _assert_only(report: ValidationReport, study_id: str, *defects: Defect) -> None:
    assert report.study_defects == {study_id: tuple(sorted(defects))}
    for defect in Defect:
        assert report.defect_counts[defect] == (1 if defect in defects else 0)


# A clean store


def test_a_clean_store_has_no_defects_and_every_study_is_current(
    ingested_store: IngestedStoreFactory,
) -> None:
    report = _validate(ingested_store())

    assert not report.has_defects
    assert report.study_defects == {}
    assert (report.manifest_state, report.manifest_out_of_date) == (ManifestState.OK, 0)
    assert (report.studies_checked, report.current, report.stale) == (3, 3, 0)
    assert (report.quarantine_records, report.shadowed_records, report.tmp_leftovers) == (0, 0, 0)
    assert (report.not_in_manifest, report.unexpected_entries) == (0, 0)
    assert set(report.defect_counts.values()) == {0}
    assert defect_lines(report) == []


def test_a_store_built_with_an_older_spec_is_stale_without_defects(
    ingested_store: IngestedStoreFactory,
) -> None:
    report = _validate(ingested_store(stale=True))

    assert not report.has_defects
    assert (report.studies_checked, report.current, report.stale) == (3, 0, 3)


# One test per defect


def test_a_flipped_shard_byte_that_still_decodes_is_a_voxels_mismatch(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    _flip_shard_byte(ingested, decodes=True)

    _assert_only(_validate(ingested), "s0001", Defect.VOXELS_MISMATCH)


def test_a_shard_that_does_not_decode_is_voxels_unreadable(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    _flip_shard_byte(ingested, decodes=False)

    _assert_only(_validate(ingested), "s0001", Defect.VOXELS_UNREADABLE)


def test_a_missing_shard(ingested_store: IngestedStoreFactory) -> None:
    ingested = ingested_store()
    _shard(ingested).unlink()

    report = _validate(ingested)
    _assert_only(report, "s0001", Defect.SHARD_MISSING)
    assert report.manifest_out_of_date == 1


@pytest.mark.parametrize(
    "content",
    [None, "{broken", "[1, 2]", json.dumps({"attributes": 7}), json.dumps({"attributes": {}})],
    ids=["deleted", "truncated", "not_an_object", "no_attributes", "no_hashes"],
)
def test_unreadable_metadata(ingested_store: IngestedStoreFactory, content: str | None) -> None:
    ingested = ingested_store()
    path = _metadata(ingested)
    if content is None:
        path.unlink()
    else:
        path.write_text(content)

    report = _validate(ingested)
    _assert_only(report, "s0001", Defect.METADATA_UNREADABLE)
    assert report.manifest_out_of_date == 1
    assert (report.current, report.stale) == (2, 0)


@pytest.mark.parametrize("content", [None, "{", "[]"], ids=["deleted", "truncated", "list"])
def test_an_invalid_run_record(ingested_store: IngestedStoreFactory, content: str | None) -> None:
    ingested = ingested_store()
    path = _study(ingested) / "run.json"
    if content is None:
        path.unlink()
    else:
        path.write_text(content)

    _assert_only(_validate(ingested), "s0001", Defect.RUN_RECORD_INVALID)


def _set_attribute(name: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document["attributes"][name] = value

    return change


def _set_field(name: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document[name] = value

    return change


def _set_extent(position: int, delta: int) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document["shape"][position] += delta

    return change


def _drop_attribute(name: str) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        del document["attributes"][name]

    return change


def _flip_fallback(document: dict[str, Any]) -> None:
    attributes = document["attributes"]
    attributes["is_fallback"] = not attributes["is_fallback"]


@pytest.mark.parametrize(
    "change",
    [
        _set_attribute("schema_version", 2),
        _set_attribute("schema_version", True),
        _set_attribute("study_id", "s0002"),
        _set_attribute("voxels_sha256", 7),
        _set_attribute("store_spec", "int16"),
        _set_attribute("store_spec", {"clevel": 42}),
        _set_attribute("store_spec", {"no_such_field": 1}),
        _set_attribute("store_spec_hash", "0" * 16),
        _set_attribute("mask_status", "bogus"),
        _set_attribute("mask_status", 0),
        _flip_fallback,
        _set_attribute("crop_z_stop", None),
        _set_field("data_type", "uint8"),
        _set_field("shape", [8, 32]),
        _set_field("shape", "8x32x32"),
        _set_extent(0, 1),
        _set_extent(1, 1),
        _drop_attribute("patient_position"),
        _drop_attribute("instance_direction"),
        _set_attribute("patient_position", 5),
        _set_attribute("patient_position", ["HFS"]),
        _set_attribute("instance_direction", None),
        _set_attribute("instance_direction", True),
        _set_attribute("instance_direction", 2),
        _set_attribute("instance_direction", -2),
        _set_attribute("instance_direction", 1.0),
        _drop_attribute("inplane_rot180"),
        _set_attribute("inplane_rot180", None),
        _set_attribute("inplane_rot180", 1),
        _drop_attribute("z_flipped"),
        _set_attribute("z_flipped", None),
        _set_attribute("z_flipped", 0),
    ],
    ids=[
        "schema_version",
        "schema_version_bool",
        "study_id",
        "voxels_sha256_not_a_string",
        "store_spec_not_an_object",
        "store_spec_invalid_value",
        "store_spec_unknown_field",
        "store_spec_hash",
        "mask_status",
        "mask_status_not_a_string",
        "is_fallback",
        "crop_z_stop",
        "data_type",
        "shape_2d",
        "shape_not_a_list",
        "slice_count",
        "in_plane_size",
        "patient_position_missing",
        "instance_direction_missing",
        "patient_position_not_a_string",
        "patient_position_a_list",
        "instance_direction_null",
        "instance_direction_bool",
        "instance_direction_above_range",
        "instance_direction_below_range",
        "instance_direction_float",
        "inplane_rot180_missing",
        "inplane_rot180_null",
        "inplane_rot180_int",
        "z_flipped_missing",
        "z_flipped_null",
        "z_flipped_int",
    ],
)
def test_an_invalid_attribute(
    ingested_store: IngestedStoreFactory, change: Callable[[dict[str, Any]], None]
) -> None:
    ingested = ingested_store()
    _edit_metadata(ingested, change)

    report = _validate(ingested)
    assert set(report.study_defects) == {"s0001"}
    assert Defect.ATTRIBUTES_INVALID in report.study_defects["s0001"]


def test_a_non_string_voxels_sha256_skips_the_voxel_comparison(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    _edit_metadata(ingested, _set_attribute("voxels_sha256", 7))

    report = _validate(ingested)
    _assert_only(report, "s0001", Defect.ATTRIBUTES_INVALID)
    assert report.manifest_out_of_date == 1


def test_a_valid_position_and_direction_are_not_defects(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    _edit_metadata(ingested, _set_attribute("patient_position", None))
    _edit_metadata(ingested, _set_attribute("instance_direction", -1))
    _edit_metadata(ingested, _set_attribute("inplane_rot180", True))

    assert not _validate(ingested).has_defects


def test_a_stale_study_without_position_and_direction_has_no_defect(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store(stale=True)
    _edit_metadata(ingested, _drop_attribute("patient_position"))
    _edit_metadata(ingested, _drop_attribute("instance_direction"))
    _edit_metadata(ingested, _drop_attribute("inplane_rot180"))
    _edit_metadata(ingested, _drop_attribute("z_flipped"))

    report = _validate(ingested)
    assert not report.has_defects
    assert report.stale == 3


def _list_studies(monkeypatch: pytest.MonkeyPatch, *study_ids: str) -> list[None]:
    """Replace the z-flip list. The returned list grows by one item per load."""
    loads: list[None] = []

    def load() -> StudyIdList:
        loads.append(None)
        return StudyIdList(frozenset(study_ids), "0" * 64)

    monkeypatch.setattr(validate, "load_z_flip_list", load)
    return loads


def _set_headers(ingested: IngestedStore, position: str, kernel: str, flipped: bool) -> None:
    _edit_metadata(ingested, _set_attribute("patient_position", position))
    _edit_metadata(ingested, _set_attribute("convolution_kernel", kernel))
    _edit_metadata(ingested, _set_attribute("z_flipped", flipped))


@pytest.mark.parametrize(
    ("listed", "position", "kernel", "flipped"),
    [
        (True, "HFS", "B", False),
        (False, "FFS", "B", True),
        (False, "HFS", "B", False),
        (True, "HFS", "STANDARD", True),
        (True, "FFS", "B", True),
    ],
    ids=[
        "listed_not_flipped",
        "flipped_not_listed",
        "upside_down_headers_not_listed",
        "listed_with_another_kernel",
        "listed_with_another_position",
    ],
)
def test_a_study_that_disagrees_with_the_z_flip_list(
    ingested_store: IngestedStoreFactory,
    monkeypatch: pytest.MonkeyPatch,
    listed: bool,
    position: str,
    kernel: str,
    flipped: bool,
) -> None:
    ingested = ingested_store()
    _set_headers(ingested, position, kernel, flipped)
    _list_studies(monkeypatch, *(["s0001"] if listed else []))

    _assert_only(_validate(ingested), "s0001", Defect.Z_FLIP_MISMATCH)


@pytest.mark.parametrize(
    ("listed", "position", "kernel", "flipped"),
    [
        (True, "HFS", "B", True),
        (False, "HFS", "STANDARD", False),
        (False, "HFS", "B/LUNG", False),
        (False, "FFS", "B", False),
    ],
    ids=["listed_and_flipped", "another_kernel", "kernel_not_exactly_b", "another_position"],
)
def test_a_study_that_agrees_with_the_z_flip_list(
    ingested_store: IngestedStoreFactory,
    monkeypatch: pytest.MonkeyPatch,
    listed: bool,
    position: str,
    kernel: str,
    flipped: bool,
) -> None:
    ingested = ingested_store()
    _set_headers(ingested, position, kernel, flipped)
    _list_studies(monkeypatch, *(["s0001"] if listed else []))

    assert not _validate(ingested).has_defects


def test_a_stale_study_is_not_compared_with_the_z_flip_list(
    ingested_store: IngestedStoreFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingested = ingested_store(stale=True)
    _list_studies(monkeypatch, "s0001")

    report = _validate(ingested)
    assert not report.has_defects
    assert report.z_flip_not_current == 1


def test_listed_studies_that_are_not_current_are_counted(
    ingested_store: IngestedStoreFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """s0001 is current, s0002 is made stale, and the other two are not in the store."""
    ingested = ingested_store()
    _set_headers(ingested, "HFS", "B", True)
    path = _metadata(ingested, "s0002")
    document = json.loads(path.read_text())
    document["attributes"]["spec_hash"] = "0" * 64
    path.write_text(json.dumps(document))
    loads = _list_studies(monkeypatch, "s0001", "s0002", "s0784", "s1073")

    report = _validate(ingested)
    assert not report.has_defects
    assert report.z_flip_not_current == 3
    assert "Listed z-flip studies that are not current: 3" in count_lines(report)
    assert len(loads) == 1


def test_a_stale_study_is_not_checked_for_the_output_size(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store(stale=True)

    report = validate_store(
        _layout(ingested),
        preprocess_spec=PreprocessSpec(output_size=16),
        clock=_ticks(),
    )
    assert not report.has_defects
    assert report.stale == 3


@pytest.mark.parametrize(
    "content",
    ["{", json.dumps({"quarantine_reason": "nope", "failed_stage": "decode"}), _record("s0002")],
    ids=["truncated", "bad_reason", "other_study"],
)
def test_an_invalid_quarantine_record(ingested_store: IngestedStoreFactory, content: str) -> None:
    ingested = ingested_store()
    _write_record(ingested, "s0005.json", content)

    report = _validate(ingested)
    _assert_only(report, "s0005", Defect.RECORD_INVALID)
    assert report.quarantine_records == 0


def test_unexpected_entries_are_counted_but_not_defects(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    layout = _layout(ingested)
    (layout.studies_dir / "notes").mkdir()
    (layout.studies_dir / "stray.txt").write_text("x")
    (layout.studies_dir / "s0009").write_text("not a directory")
    _write_record(ingested, ".s0001.json.0123abcd.tmp", _record("s0001"))
    _write_record(ingested, "s0001", _record("s0001"))
    (layout.quarantine_dir / "s0002.json").mkdir()

    report = _validate(ingested)
    assert not report.has_defects
    assert report.unexpected_entries == 6
    assert report.studies_checked == 3


# The manifest is a snapshot, so its findings are counts


def test_a_missing_manifest_is_a_state_and_no_defect(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    _layout(ingested).manifest_path.unlink()

    report = _validate(ingested)
    assert not report.has_defects
    assert report.manifest_state is ManifestState.MISSING
    assert (report.manifest_out_of_date, report.not_in_manifest) == (0, 0)
    assert defect_lines(report) == []
    assert "Manifest: missing" in count_lines(report)


def test_a_missing_manifest_over_no_study_is_still_missing(tmp_path: Path) -> None:
    layout = StoreLayout.at(tmp_path)
    layout.create()
    (layout.studies_dir / "stray.txt").write_text("x")

    report = validate_store(layout, clock=_ticks())
    assert not report.has_defects
    assert report.manifest_state is ManifestState.MISSING
    assert (report.studies_checked, report.unexpected_entries) == (0, 1)


def _rename_first_study(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows[0]["study_id"] = "study-x"
    return rows


@pytest.mark.parametrize("damage", ["bytes", "schema", "study_id"])
def test_an_unreadable_manifest(ingested_store: IngestedStoreFactory, damage: str) -> None:
    ingested = ingested_store()
    path = _layout(ingested).manifest_path
    if damage == "bytes":
        path.write_bytes(b"PAR1 not a parquet file")
    elif damage == "schema":
        pq.write_table(pa.table({"study_id": ["s0000"]}), path)
    else:
        _edit_manifest(ingested, _rename_first_study)

    report = _validate(ingested)
    assert not report.has_defects
    assert report.manifest_state is ManifestState.UNREADABLE
    assert (report.manifest_out_of_date, report.not_in_manifest) == (0, 0)
    assert "Manifest: unreadable" in count_lines(report)


def _grow_stored_bytes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows[1]["stored_bytes"] += 1
    return rows


def _pend(row: dict[str, Any]) -> None:
    row.update(
        state="pending", spec_hash=None, store_spec_hash=None, voxels_sha256=None, completed_at=None
    )


def _mark_pending(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    _pend(rows[1])
    return rows


def _mark_all_pending(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in rows:
        _pend(row)
    return rows


@pytest.mark.parametrize(
    ("change", "out_of_date"),
    [(_grow_stored_bytes, 1), (_mark_pending, 1), (_mark_all_pending, 3)],
    ids=["edited_done_row", "pending_row", "killed_run"],
)
def test_an_out_of_date_row_is_counted_and_no_defect(
    ingested_store: IngestedStoreFactory,
    change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    out_of_date: int,
) -> None:
    ingested = ingested_store()
    _edit_manifest(ingested, change)

    report = _validate(ingested)
    assert not report.has_defects
    assert report.manifest_state is ManifestState.OK
    assert report.manifest_out_of_date == out_of_date
    lines = count_lines(report)
    assert "Manifest: ok" in lines
    assert (
        f"Studies the manifest is out of date for, rebuilt by the next run: {out_of_date}" in lines
    )


def test_a_done_row_without_a_directory_is_out_of_date(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    shutil.rmtree(_study(ingested))

    report = _validate(ingested)
    assert not report.has_defects
    assert (report.studies_checked, report.manifest_out_of_date) == (2, 1)


def test_a_defective_study_with_a_pending_row_is_not_out_of_date(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    _edit_manifest(ingested, _mark_pending)
    (_study(ingested) / "run.json").unlink()

    report = _validate(ingested)
    _assert_only(report, "s0001", Defect.RUN_RECORD_INVALID)
    assert report.manifest_out_of_date == 0


# Counts that are not defects


def _drop_last_row(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return rows[:-1]


def test_shadowed_records_tmp_leftovers_and_studies_outside_the_manifest_are_counts(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    layout = _layout(ingested)
    _write_record(ingested, "s0000.json", _record("s0000"))
    _write_record(ingested, "s0007.json", _record("s0007"))
    (layout.tmp_dir / "s0001.run.old").mkdir()
    (layout.tmp_dir / "leftover").write_text("x")
    _edit_manifest(ingested, _drop_last_row)

    report = _validate(ingested)
    assert not report.has_defects
    assert (report.quarantine_records, report.shadowed_records) == (2, 1)
    assert report.tmp_leftovers == 2
    assert report.not_in_manifest == 1
    assert report.current == 3


def test_missing_quarantine_and_tmp_directories_count_zero(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store()
    layout = _layout(ingested)
    layout.quarantine_dir.rmdir()
    layout.tmp_dir.rmdir()

    report = _validate(ingested)
    assert not report.has_defects
    assert (report.quarantine_records, report.tmp_leftovers) == (0, 0)


# Progress, output and read-only


def test_progress_is_reported_at_most_every_30_seconds(
    ingested_store: IngestedStoreFactory,
) -> None:
    ingested = ingested_store(studies=7)
    clock = _ticks(10.0)
    calls: list[tuple[float, int, int]] = []
    now = 0.0

    def tick() -> float:
        nonlocal now
        now = clock()
        return now

    def progress(checked: int, total: int) -> None:
        calls.append((now, checked, total))

    validate_store(_layout(ingested), preprocess_spec=ingested.spec, clock=tick, progress=progress)

    assert [(checked, total) for _, checked, total in calls] == [(3, 7), (6, 7)]
    times = [time for time, _, _ in calls]
    assert times[0] - 10.0 >= 30.0
    assert all(later - earlier >= 30.0 for earlier, later in itertools.pairwise(times))


def test_defect_and_count_lines(ingested_store: IngestedStoreFactory) -> None:
    ingested = ingested_store()
    _shard(ingested).unlink()
    (_study(ingested, "s0002") / "run.json").unlink()

    report = _validate(ingested)
    assert defect_lines(report) == [
        "s0001: shard_missing",
        "s0002: run_record_invalid",
    ]
    lines = count_lines(report)
    assert lines[0] == "Studies checked: 3"
    assert "  shard_missing: 1" in lines
    assert "  voxels_mismatch: 0" in lines
    assert "Manifest: ok" in lines
    assert not any(line.startswith("Store defects") for line in lines)
    assert not any(study_id in line for line in lines for study_id in STUDIES)


def _tree(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
        if path.name != "LOCK"
    }


def test_validation_changes_nothing_in_the_store(ingested_store: IngestedStoreFactory) -> None:
    ingested = ingested_store()
    layout = _layout(ingested)
    _flip_shard_byte(ingested, decodes=True)
    (_study(ingested, "s0002") / "run.json").unlink()
    _write_record(ingested, "s0005.json", "{")
    (layout.tmp_dir / "leftover").mkdir()
    before = _tree(layout.root)

    report = _validate(ingested)

    assert report.has_defects
    assert _tree(layout.root) == before
