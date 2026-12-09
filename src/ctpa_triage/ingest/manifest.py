"""Manifest schema, validated row building and atomic writing (ADR 0003, decision 3).

``manifest.parquet`` is a derived snapshot, never the source of truth. The schema is explicit and
never inferred. Rows are validated here before Arrow sees them, because ``Table.from_pylist``
drops unknown keys, accepts ``None`` in a non-nullable field and treats a naive datetime as UTC.
Error messages name the column and the problem, never a value or a study key.

``write_manifest`` takes an optional fault hook, called with ``temp_written`` once the temporary
file is complete and flushed, before it replaces the manifest.
"""

import os
from collections.abc import Iterable, Mapping
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from ctpa_triage.ingest.outcome import FailedStage, QuarantineReason, StudyState
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.store.volume_store import FaultHook

_STR = pa.string()
_BOOL = pa.bool_()
_I8 = pa.int8()
_I16 = pa.int16()
_I32 = pa.int32()
_I64 = pa.int64()
_F64 = pa.float64()

_NON_NULLABLE = frozenset({"study_key", "study_id", "study_index", "state"})
_ORIENTATION_LENGTH = 6

_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    # Identity
    ("study_key", _STR),
    ("study_id", _STR),
    ("study_index", _I32),
    ("state", _STR),
    # Failure
    ("quarantine_reason", _STR),
    ("failed_stage", _STR),
    ("error_type", _STR),
    ("error_message", _STR),
    ("study_attempts", _I8),
    # Labels
    ("group", _STR),
    ("negative_exam_for_pe", _BOOL),
    ("indeterminate", _BOOL),
    ("rv_lv_ratio_gte_1", _BOOL),
    ("central_pe", _BOOL),
    ("size_tercile", _I8),
    ("in_stage1", _BOOL),
    ("non_chest", _BOOL),
    # Source
    ("entry_count", _I32),
    ("compressed_bytes", _I64),
    ("fetched_bytes", _I64),
    ("crc_verified_entries", _I32),
    # Geometry
    ("source_slice_count", _I32),
    ("source_rows", _I32),
    ("source_columns", _I32),
    ("source_row_spacing_mm", _F64),
    ("source_column_spacing_mm", _F64),
    ("slice_thickness_mm", _F64),
    ("z_spacing_median_mm", _F64),
    ("z_spacing_min_mm", _F64),
    ("z_spacing_max_mm", _F64),
    ("kvp", _F64),
    ("image_orientation", pa.list_(_F64, _ORIENTATION_LENGTH)),
    ("patient_position", _STR),
    ("instance_direction", _I8),
    ("inplane_rot180", _BOOL),
    ("z_flipped", _BOOL),
    ("convolution_kernel", _STR),
    ("bits_stored", _I8),
    ("pixel_representation", _I8),
    ("transfer_syntax_uid", _STR),
    ("transfer_syntax_name", _STR),
    # Crop and QC
    ("mask_status", _STR),
    ("is_fallback", _BOOL),
    ("crop_z_start", _I32),
    ("crop_z_stop", _I32),
    ("crop_y_start", _I32),
    ("crop_x_start", _I32),
    ("crop_side_px", _I32),
    ("output_row_spacing_mm", _F64),
    ("output_column_spacing_mm", _F64),
    ("output_z_spacing_mm", _F64),
    ("lung_volume_ml", _F64),
    ("lung_width_mm", _F64),
    ("lung_extent_z_mm", _F64),
    # Specs
    ("spec_hash", _STR),
    ("store_spec_hash", _STR),
    ("store_dtype", _STR),
    ("chunk_slices", _I16),
    # Shape and size
    ("stored_slices", _I32),
    ("stored_rows", _I32),
    ("stored_columns", _I32),
    ("uncompressed_bytes", _I64),
    ("stored_bytes", _I64),
    # Integrity
    ("voxels_sha256", _STR),
    # Timings
    ("fetch_seconds", _F64),
    ("unzip_seconds", _F64),
    ("decode_seconds", _F64),
    ("preprocess_seconds", _F64),
    ("store_seconds", _F64),
    ("total_seconds", _F64),
    ("worker_peak_rss_bytes", _I64),
    ("completed_at", pa.timestamp("us", tz="UTC")),
    ("run_id", _STR),
    ("package_version", _STR),
    ("zarr_version", _STR),
)

MANIFEST_SCHEMA: pa.Schema = pa.schema(
    [pa.field(name, kind, nullable=name not in _NON_NULLABLE) for name, kind in _COLUMNS]
)

ENUM_COLUMNS: Mapping[str, type[StrEnum]] = {
    "state": StudyState,
    "quarantine_reason": QuarantineReason,
    "failed_stage": FailedStage,
    "mask_status": MaskStatus,
}

_DONE_REQUIRED = ("spec_hash", "store_spec_hash", "voxels_sha256")


def build_manifest(rows: Iterable[Mapping[str, object]]) -> pa.Table:
    """Validate rows and return the manifest table, sorted by ``study_index``.

    Each row maps column names to values, and absent columns are null.

    Raises:
        ValueError: a row has an unknown key; a ``None`` or missing value in a non-nullable
            column; an enum value outside its ``StrEnum``; a naive ``completed_at``; an
            ``image_orientation`` that is not of length 6; a value of the wrong type or range for
            its column; or broken state invariants. Also raised for a duplicate ``study_id``.
    """
    known = {name for name, _ in _COLUMNS}
    prepared: list[dict[str, object]] = []
    seen_ids: set[object] = set()
    for row in rows:
        unknown = sorted(str(key) for key in row if key not in known)
        if unknown:
            raise ValueError(f"unknown column: {', '.join(unknown)}")
        prepared_row = {name: row.get(name) for name, _ in _COLUMNS}
        _check_row(prepared_row)
        study_id = prepared_row["study_id"]
        if study_id in seen_ids:
            raise ValueError("study_id: duplicate")
        seen_ids.add(study_id)
        prepared.append(prepared_row)

    arrays = []
    for name, kind in _COLUMNS:
        try:
            arrays.append(pa.array([row[name] for row in prepared], type=kind))
        except (pa.ArrowException, OverflowError):
            raise ValueError(f"{name}: value has the wrong type or is out of range") from None
    return pa.Table.from_arrays(arrays, schema=MANIFEST_SCHEMA).sort_by("study_index")


def write_manifest(table: pa.Table, path: Path, *, fault: FaultHook | None = None) -> None:
    """Write ``table`` to ``path`` atomically.

    The table goes to a uniquely named temporary file in ``path``'s directory, which is flushed
    with ``os.fsync``, then replaces ``path`` with ``os.replace``, then the directory is flushed.
    On any exception the temporary file is removed and the exception re-raised, so a previous
    manifest stays intact.
    """
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        pq.write_table(table, temp)
        _fsync(temp)
        if fault is not None:
            fault("temp_written")
        temp.replace(path)
        _fsync(path.parent)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _check_row(row: dict[str, object]) -> None:
    """Normalise enum values to plain strings and enforce the per-row rules, in place."""
    for name in sorted(_NON_NULLABLE):
        if row[name] is None:
            raise ValueError(f"{name}: must not be null")
    for name, enum_type in ENUM_COLUMNS.items():
        value = row[name]
        if value is None:
            continue
        if not isinstance(value, str) or value not in set(enum_type):
            raise ValueError(f"{name}: not a valid {enum_type.__name__} value")
        row[name] = str(value)
    completed_at = row["completed_at"]
    if completed_at is not None and (
        not isinstance(completed_at, datetime) or completed_at.tzinfo is None
    ):
        raise ValueError("completed_at: must be a timezone-aware datetime")
    orientation = row["image_orientation"]
    if orientation is not None and (
        not isinstance(orientation, list | tuple) or len(orientation) != _ORIENTATION_LENGTH
    ):
        raise ValueError(f"image_orientation: must be a list of {_ORIENTATION_LENGTH} values")
    _check_state(row)


def _check_state(row: Mapping[str, object]) -> None:
    state = row["state"]
    if state == StudyState.QUARANTINED:
        for name in ("quarantine_reason", "failed_stage"):
            if row[name] is None:
                raise ValueError(f"{name}: required when state is quarantined")
    elif state == StudyState.DONE:
        for name in _DONE_REQUIRED:
            if row[name] is None:
                raise ValueError(f"{name}: required when state is done")
        if row["quarantine_reason"] is not None:
            raise ValueError("quarantine_reason: must be null when state is done")
    else:
        if row["quarantine_reason"] is not None:
            raise ValueError("quarantine_reason: must be null when state is pending")
        if row["spec_hash"] is not None:
            raise ValueError("spec_hash: must be null when state is pending")


def _fsync(path: Path) -> None:
    """Flush one file or directory with ``os.fsync``. ``F_FULLFSYNC`` is deliberately not used."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
