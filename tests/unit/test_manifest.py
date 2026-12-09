import datetime as dt
from collections.abc import Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ctpa_triage.ingest.manifest import (
    ENUM_COLUMNS,
    MANIFEST_SCHEMA,
    build_manifest,
    write_manifest,
)
from ctpa_triage.ingest.outcome import FailedStage, QuarantineReason, StudyState
from ctpa_triage.preprocessing.masks import MaskStatus

STUDY_KEY = "1.2.3.secret.study.key"
NON_NULLABLE = {"study_key", "study_id", "study_index", "state"}

# Independent of the implementation: name -> Arrow type, in ADR 0003 table order.
EXPECTED_TYPES: dict[str, str] = {
    "study_key": "string",
    "study_id": "string",
    "study_index": "int32",
    "state": "string",
    "quarantine_reason": "string",
    "failed_stage": "string",
    "error_type": "string",
    "error_message": "string",
    "study_attempts": "int8",
    "group": "string",
    "negative_exam_for_pe": "bool",
    "indeterminate": "bool",
    "rv_lv_ratio_gte_1": "bool",
    "central_pe": "bool",
    "size_tercile": "int8",
    "in_stage1": "bool",
    "non_chest": "bool",
    "entry_count": "int32",
    "compressed_bytes": "int64",
    "fetched_bytes": "int64",
    "crc_verified_entries": "int32",
    "source_slice_count": "int32",
    "source_rows": "int32",
    "source_columns": "int32",
    "source_row_spacing_mm": "double",
    "source_column_spacing_mm": "double",
    "slice_thickness_mm": "double",
    "z_spacing_median_mm": "double",
    "z_spacing_min_mm": "double",
    "z_spacing_max_mm": "double",
    "kvp": "double",
    "image_orientation": "fixed_size_list<item: double>[6]",
    "patient_position": "string",
    "instance_direction": "int8",
    "inplane_rot180": "bool",
    "z_flipped": "bool",
    "convolution_kernel": "string",
    "bits_stored": "int8",
    "pixel_representation": "int8",
    "transfer_syntax_uid": "string",
    "transfer_syntax_name": "string",
    "mask_status": "string",
    "is_fallback": "bool",
    "crop_z_start": "int32",
    "crop_z_stop": "int32",
    "crop_y_start": "int32",
    "crop_x_start": "int32",
    "crop_side_px": "int32",
    "output_row_spacing_mm": "double",
    "output_column_spacing_mm": "double",
    "output_z_spacing_mm": "double",
    "lung_volume_ml": "double",
    "lung_width_mm": "double",
    "lung_extent_z_mm": "double",
    "spec_hash": "string",
    "store_spec_hash": "string",
    "store_dtype": "string",
    "chunk_slices": "int16",
    "stored_slices": "int32",
    "stored_rows": "int32",
    "stored_columns": "int32",
    "uncompressed_bytes": "int64",
    "stored_bytes": "int64",
    "voxels_sha256": "string",
    "fetch_seconds": "double",
    "unzip_seconds": "double",
    "decode_seconds": "double",
    "preprocess_seconds": "double",
    "store_seconds": "double",
    "total_seconds": "double",
    "worker_peak_rss_bytes": "int64",
    "completed_at": "timestamp[us, tz=UTC]",
    "run_id": "string",
    "package_version": "string",
    "zarr_version": "string",
}

SAMPLE_VALUES: dict[str, object] = {
    "string": "x",
    "int8": 3,
    "int16": 8,
    "int32": 5,
    "int64": 7,
    "double": 1.5,
    "bool": True,
    "fixed_size_list<item: double>[6]": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    "timestamp[us, tz=UTC]": dt.datetime(2026, 11, 19, 12, 0, tzinfo=dt.UTC),
}


def _full_row() -> dict[str, object]:
    row = {name: SAMPLE_VALUES[kind] for name, kind in EXPECTED_TYPES.items()}
    row.update(
        state="done",
        quarantine_reason=None,
        failed_stage="decode",
        mask_status="ok",
        study_id="s0001",
    )
    return row


def _done(study_id: str = "s0001", index: int = 1) -> dict[str, object]:
    return {
        "study_key": STUDY_KEY,
        "study_id": study_id,
        "study_index": index,
        "state": "done",
        "spec_hash": "a",
        "store_spec_hash": "b",
        "voxels_sha256": "c",
    }


def _quarantined() -> dict[str, object]:
    return {
        "study_key": STUDY_KEY,
        "study_id": "s0002",
        "study_index": 2,
        "state": "quarantined",
        "quarantine_reason": "dicom_parse",
        "failed_stage": "decode",
    }


def _pending() -> dict[str, object]:
    return {"study_key": STUDY_KEY, "study_id": "s0003", "study_index": 3, "state": "pending"}


def _with(row: Mapping[str, object], **changes: object) -> dict[str, object]:
    return {**row, **changes}


def _without(row: Mapping[str, object], name: str) -> dict[str, object]:
    return {key: value for key, value in row.items() if key != name}


def test_schema_has_the_documented_columns_types_and_nullability() -> None:
    assert MANIFEST_SCHEMA.names == list(EXPECTED_TYPES)
    for field in MANIFEST_SCHEMA:
        assert str(field.type) == EXPECTED_TYPES[field.name], field.name
        assert field.nullable is (field.name not in NON_NULLABLE), field.name


def test_enum_columns() -> None:
    assert {
        "state": StudyState,
        "quarantine_reason": QuarantineReason,
        "failed_stage": FailedStage,
        "mask_status": MaskStatus,
    } == ENUM_COLUMNS


def test_round_trip_with_all_optional_columns_null(tmp_path: Path) -> None:
    table = build_manifest([_done(), _quarantined(), _pending()])
    path = tmp_path / "manifest.parquet"
    write_manifest(table, path)
    read = pq.read_table(path)
    assert read.schema == MANIFEST_SCHEMA
    assert read.num_rows == 3
    for name in MANIFEST_SCHEMA.names:
        if name in NON_NULLABLE:
            assert read[name].null_count == 0, name
    assert read["kvp"].null_count == 3
    assert read["image_orientation"].null_count == 3
    assert read["patient_position"].null_count == 3
    assert read["instance_direction"].null_count == 3
    assert read["inplane_rot180"].null_count == 3
    assert read["z_flipped"].null_count == 3
    assert read["completed_at"].null_count == 3
    assert read["spec_hash"].to_pylist() == ["a", None, None]


def test_round_trip_with_every_column_present(tmp_path: Path) -> None:
    table = build_manifest([_full_row()])
    path = tmp_path / "manifest.parquet"
    write_manifest(table, path)
    read = pq.read_table(path)
    assert read.schema == MANIFEST_SCHEMA
    row = read.to_pylist()[0]
    assert row["image_orientation"] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert (row["patient_position"], row["instance_direction"]) == ("x", 3)
    assert row["completed_at"] == dt.datetime(2026, 11, 19, 12, 0, tzinfo=dt.UTC)
    assert row["state"] == "done"
    assert row["study_attempts"] == 3
    assert row["chunk_slices"] == 8


def test_rows_are_sorted_by_study_index() -> None:
    rows = [_done("s0002", 2), _done("s0000", 0), _done("s0001", 1)]
    table = build_manifest(rows)
    assert table["study_index"].to_pylist() == [0, 1, 2]
    assert table["study_id"].to_pylist() == ["s0000", "s0001", "s0002"]


def test_no_rows_give_an_empty_table_with_the_schema() -> None:
    table = build_manifest([])
    assert table.num_rows == 0
    assert table.schema == MANIFEST_SCHEMA


def test_enum_members_are_stored_as_plain_strings() -> None:
    table = build_manifest(
        [
            _with(
                _quarantined(),
                quarantine_reason=QuarantineReason.HU_RANGE,
                mask_status=MaskStatus.OK,
            )
        ]
    )
    assert table["quarantine_reason"].to_pylist() == ["hu_range"]
    assert table["mask_status"].to_pylist() == ["ok"]


def _assert_rejected(rows: list[dict[str, object]], match: str) -> None:
    with pytest.raises(ValueError, match=match) as raised:
        build_manifest(rows)
    message = str(raised.value)
    assert STUDY_KEY not in message
    assert "secret" not in message


def test_unknown_key_is_rejected() -> None:
    _assert_rejected([_with(_done(), bogus_column=1)], "unknown column: bogus_column")


@pytest.mark.parametrize("name", sorted(NON_NULLABLE))
def test_none_in_a_non_nullable_column_is_rejected(name: str) -> None:
    _assert_rejected([_with(_done(), **{name: None})], f"{name}: must not be null")


@pytest.mark.parametrize("name", sorted(NON_NULLABLE))
def test_missing_non_nullable_column_is_rejected(name: str) -> None:
    _assert_rejected([_without(_done(), name)], f"{name}: must not be null")


@pytest.mark.parametrize("name", sorted(ENUM_COLUMNS))
@pytest.mark.parametrize("bad", ["not-a-member", 5])
def test_enum_value_outside_its_enum_is_rejected(name: str, bad: object) -> None:
    row = _full_row()
    row[name] = bad
    _assert_rejected([row], f"{name}: not a valid")


def test_enum_value_of_another_enum_is_rejected() -> None:
    _assert_rejected([_with(_done(), mask_status="done")], "mask_status: not a valid MaskStatus")


def test_duplicate_study_id_is_rejected() -> None:
    _assert_rejected([_done("s0001", 1), _done("s0001", 2)], "study_id: duplicate")


def test_naive_datetime_is_rejected() -> None:
    _assert_rejected(
        [_with(_done(), completed_at=dt.datetime(2026, 1, 1))],
        "completed_at: must be a timezone-aware",
    )


def test_non_datetime_completed_at_is_rejected() -> None:
    _assert_rejected([_with(_done(), completed_at="2026-01-01")], "completed_at: must be")


@pytest.mark.parametrize("orientation", [[1.0] * 5, [1.0] * 7, [], "abcdef"])
def test_orientation_of_wrong_length_or_type_is_rejected(orientation: object) -> None:
    _assert_rejected([_with(_done(), image_orientation=orientation)], "image_orientation: must be")


def test_orientation_tuple_is_accepted() -> None:
    table = build_manifest([_with(_done(), image_orientation=(1, 0, 0, 0, 1, 0))])
    assert table["image_orientation"].to_pylist() == [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("study_index", "x"),
        ("kvp", "x"),
        ("study_attempts", 300),
        ("compressed_bytes", 2**70),
        ("image_orientation", ["a"] * 6),
        ("instance_direction", 300),
        ("inplane_rot180", "x"),
        ("z_flipped", "x"),
        ("patient_position", 5),
    ],
)
def test_wrong_type_or_range_names_the_column(column: str, bad: object) -> None:
    _assert_rejected([_with(_done(), **{column: bad})], f"{column}: value has the wrong type")


@pytest.mark.parametrize("missing", ["quarantine_reason", "failed_stage"])
def test_quarantined_requires_reason_and_stage(missing: str) -> None:
    _assert_rejected(
        [_with(_quarantined(), **{missing: None})], f"{missing}: required when state is quarantined"
    )


@pytest.mark.parametrize("missing", ["spec_hash", "store_spec_hash", "voxels_sha256"])
def test_done_requires_the_three_hashes(missing: str) -> None:
    _assert_rejected([_with(_done(), **{missing: None})], f"{missing}: required when state is done")


def test_done_has_no_quarantine_reason() -> None:
    _assert_rejected(
        [_with(_done(), quarantine_reason="hu_range")],
        "quarantine_reason: must be null when state is done",
    )


def test_pending_has_no_quarantine_reason() -> None:
    _assert_rejected(
        [_with(_pending(), quarantine_reason="hu_range")],
        "quarantine_reason: must be null when state is pending",
    )


def test_pending_has_no_spec_hash() -> None:
    _assert_rejected(
        [_with(_pending(), spec_hash="a")], "spec_hash: must be null when state is pending"
    )


def test_pending_may_carry_a_store_spec_hash_and_failed_stage() -> None:
    table = build_manifest([_with(_pending(), store_spec_hash="b", failed_stage="fetch")])
    assert table["failed_stage"].to_pylist() == ["fetch"]


def _directory_names(directory: Path) -> list[str]:
    return sorted(child.name for child in directory.iterdir())


def test_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.parquet"
    write_manifest(build_manifest([_done()]), path)
    assert _directory_names(tmp_path) == ["manifest.parquet"]
    assert pq.read_table(path).num_rows == 1


def test_write_replaces_the_previous_manifest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.parquet"
    write_manifest(build_manifest([_done()]), path)
    write_manifest(build_manifest([_done(), _quarantined()]), path)
    assert pq.read_table(path).num_rows == 2
    assert _directory_names(tmp_path) == ["manifest.parquet"]


def test_fault_at_temp_written_keeps_the_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.parquet"
    write_manifest(build_manifest([_done()]), path)
    before = path.read_bytes()
    steps: list[str] = []

    def hook(step: str) -> None:
        steps.append(step)
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        write_manifest(build_manifest([_done(), _quarantined()]), path, fault=hook)
    assert steps == ["temp_written"]
    assert path.read_bytes() == before
    assert _directory_names(tmp_path) == ["manifest.parquet"]


def test_fault_hook_sees_a_complete_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.parquet"
    seen: list[int] = []

    def hook(step: str) -> None:
        temporaries = [child for child in tmp_path.iterdir() if child.name != path.name]
        assert len(temporaries) == 1
        seen.append(pq.read_table(temporaries[0]).num_rows)

    write_manifest(build_manifest([_done(), _quarantined()]), path, fault=hook)
    assert seen == [2]
    assert not any(child.name != path.name for child in tmp_path.iterdir())


def test_failed_write_removes_the_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.parquet"
    table = pa.table({"a": [1]})
    path.mkdir()
    with pytest.raises(OSError, match="directory"):
        write_manifest(table, path)
    assert _directory_names(tmp_path) == ["manifest.parquet"]
