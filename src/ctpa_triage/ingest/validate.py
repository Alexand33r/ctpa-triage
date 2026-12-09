"""Read-only validation of the store (ADR 0003, amendments from task 6 and from stage 1).

``validate_store`` checks every published study, the quarantine records, ``tmp/`` and the manifest
and reports defects and counts. It reads the store only: never the zip index,
``train.csv`` or the selection. It never writes, renames or deletes anything, and it logs nothing.
The caller takes the store lock.

A defect is damage that the next run does not repair by itself. Stale studies, quarantine records
shadowed by a published study, leftovers in ``tmp/``, published studies outside the manifest and
unexpected entries are counts, not defects: the next run redoes, deletes or ignores them. Manifest
findings are not defects either: the manifest is a snapshot that a kill leaves out of date, and the
next run rebuilds it.

Studies are named by study id only. Unexpected entries are counted and never named, because their
names could be anything.
"""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeGuard

import pyarrow as pa
import pyarrow.parquet as pq

from ctpa_triage.ingest.manifest import MANIFEST_SCHEMA
from ctpa_triage.ingest.outcome import StudyState
from ctpa_triage.ingest.rspect_corrections import load_z_flip_list
from ctpa_triage.ingest.runner import PROGRESS_SECONDS, load_quarantine_record
from ctpa_triage.ingest.worker import RUN_RECORD_FILENAME
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec, spec_hash
from ctpa_triage.store.spec import INT16_SPEC, StoreSpec, store_spec_hash
from ctpa_triage.store.volume_store import (
    METADATA_FILENAME,
    SCHEMA_VERSION,
    SHARD_PATH,
    VOLUME_DIRNAME,
    StoreError,
    StoreLayout,
    read_volume,
    scan_studies,
    voxels_sha256,
)

EXIT_CLEAN = 0
EXIT_NOT_FOUND = 1
EXIT_DEFECTS = 3
EXIT_FAILED = 4
EXIT_LOCKED = 5

_STUDY_ID = re.compile(r"s[0-9]{4}")
_STORED_DTYPE = "int16"
_DIMENSIONS = 3
_MANIFEST_COLUMNS = (
    "study_id",
    "state",
    "spec_hash",
    "store_spec_hash",
    "voxels_sha256",
    "stored_bytes",
)


class Defect(StrEnum):
    """A finding about one study that makes validation fail."""

    METADATA_UNREADABLE = "metadata_unreadable"
    SHARD_MISSING = "shard_missing"
    RUN_RECORD_INVALID = "run_record_invalid"
    ATTRIBUTES_INVALID = "attributes_invalid"
    VOXELS_UNREADABLE = "voxels_unreadable"
    VOXELS_MISMATCH = "voxels_mismatch"
    RECORD_INVALID = "record_invalid"
    Z_FLIP_MISMATCH = "z_flip_mismatch"


class ManifestState(StrEnum):
    """Whether the manifest could be compared with the studies on disk."""

    OK = "ok"
    MISSING = "missing"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class ValidationReport:
    """The defects and counts of one validation.

    ``study_defects`` holds only studies with a defect, by sorted study id, each with a sorted
    tuple of defects. ``defect_counts`` holds the number of studies per defect, zero included.
    ``manifest_out_of_date`` is the number of studies whose manifest row disagrees with disk; it
    and ``not_in_manifest`` are zero unless ``manifest_state`` is ``ok``. ``z_flip_not_current`` is
    the number of ids on the z-flip list that are not current studies.
    """

    study_defects: Mapping[str, tuple[Defect, ...]]
    studies_checked: int
    current: int
    stale: int
    quarantine_records: int
    shadowed_records: int
    tmp_leftovers: int
    not_in_manifest: int
    manifest_state: ManifestState
    manifest_out_of_date: int
    unexpected_entries: int
    z_flip_not_current: int
    defect_counts: Mapping[Defect, int]

    @property
    def has_defects(self) -> bool:
        """True when any study has a defect."""
        return bool(self.study_defects)


@dataclass
class _Study:
    """What the checks of one study found on disk."""

    attributes: dict[str, Any] | None = None
    shard_bytes: int | None = None
    current: bool = False
    defects: set[Defect] = field(default_factory=set)


def validate_store(
    layout: StoreLayout,
    *,
    preprocess_spec: PreprocessSpec = DEFAULT_SPEC,
    store_spec: StoreSpec = INT16_SPEC,
    clock: Callable[[], float],
    progress: Callable[[int, int], None] | None = None,
) -> ValidationReport:
    """Validate the store at ``layout`` and return its report. Nothing in the store is changed.

    Studies are checked one at a time in study id order, so peak memory is one volume.
    ``progress`` is called with (checked, total) at most every 30 s of the monotonic ``clock``.

    Raises:
        OSError: ``studies/`` does not exist or cannot be listed.
    """
    hashes = (spec_hash(preprocess_spec), store_spec_hash(store_spec))
    z_flip_ids = load_z_flip_list().ids
    study_ids: list[str] = []
    unexpected = 0
    for child in sorted(layout.studies_dir.iterdir()):
        if child.is_dir() and _is_study_id(child.name):
            study_ids.append(child.name)
        else:
            unexpected += 1

    studies: dict[str, _Study] = {}
    last = clock()
    for checked, study_id in enumerate(study_ids, start=1):
        studies[study_id] = _check_study(
            layout.study_dir(study_id),
            hashes,
            preprocess_spec.output_size,
            listed=study_id in z_flip_ids,
        )
        if progress is not None:
            now = clock()
            if now - last >= PROGRESS_SECONDS:
                last = now
                progress(checked, len(study_ids))
    defects = {study_id: study.defects for study_id, study in studies.items()}
    published = set(scan_studies(layout.studies_dir)).intersection(studies)

    records, shadowed, stray = _check_quarantine(layout.quarantine_dir, published, defects)
    manifest_state, out_of_date, not_in_manifest = _check_manifest(
        layout.manifest_path, studies, published, defects
    )
    study_defects = {
        study_id: tuple(sorted(found)) for study_id, found in sorted(defects.items()) if found
    }
    return ValidationReport(
        study_defects=study_defects,
        studies_checked=len(studies),
        current=sum(study.current for study in studies.values()),
        stale=sum(study.attributes is not None and not study.current for study in studies.values()),
        quarantine_records=records,
        shadowed_records=shadowed,
        tmp_leftovers=len(list(layout.tmp_dir.iterdir())) if layout.tmp_dir.is_dir() else 0,
        not_in_manifest=not_in_manifest,
        manifest_state=manifest_state,
        manifest_out_of_date=out_of_date,
        unexpected_entries=unexpected + stray,
        z_flip_not_current=sum(
            study_id not in studies or not studies[study_id].current for study_id in z_flip_ids
        ),
        defect_counts={
            defect: sum(defect in found for found in study_defects.values()) for defect in Defect
        },
    )


def defect_lines(report: ValidationReport) -> list[str]:
    """Return one line per defective study, ``<study_id>: <defect>, ...``."""
    return [f"{study_id}: {', '.join(found)}" for study_id, found in report.study_defects.items()]


def count_lines(report: ValidationReport) -> list[str]:
    """Return the counts of a report. They name no study, so they can go to a report file."""
    lines = [
        f"Studies checked: {report.studies_checked:,}",
        f"  current: {report.current:,}",
        f"  stale, redone by the next run: {report.stale:,}",
        f"Quarantine records: {report.quarantine_records:,}",
        f"  shadowed by a published study: {report.shadowed_records:,}",
        f"Leftovers in tmp/: {report.tmp_leftovers:,}",
        f"Manifest: {report.manifest_state}",
        "Studies the manifest is out of date for, rebuilt by the next run: "
        f"{report.manifest_out_of_date:,}",
        f"Published studies not in the manifest: {report.not_in_manifest:,}",
        f"Unexpected entries: {report.unexpected_entries:,}",
        f"Listed z-flip studies that are not current: {report.z_flip_not_current:,}",
        "Studies per defect:",
    ]
    lines.extend(f"  {defect}: {count:,}" for defect, count in report.defect_counts.items())
    return lines


def _is_study_id(name: str) -> bool:
    return _STUDY_ID.fullmatch(name) is not None


def _is_int(value: object) -> TypeGuard[int]:
    """True for an int that is not a bool, so that ``True`` never passes for ``1``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _read_object(path: Path) -> dict[str, Any] | None:
    """Return a JSON object from ``path``, or None when it is missing, unreadable or no object."""
    try:
        document = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _check_study(
    directory: Path, hashes: tuple[str, str], output_size: int, *, listed: bool
) -> _Study:
    """Run the checks of one study directory. A check whose input failed an earlier one is
    skipped. ``listed`` tells whether the study is on the z-flip list."""
    study = _Study()
    volume = directory / VOLUME_DIRNAME
    shard = volume.joinpath(*SHARD_PATH)
    study.shard_bytes = shard.stat().st_size if shard.is_file() else None
    if study.shard_bytes is None:
        study.defects.add(Defect.SHARD_MISSING)
    if _read_object(directory / RUN_RECORD_FILENAME) is None:
        study.defects.add(Defect.RUN_RECORD_INVALID)

    document = _read_object(volume / METADATA_FILENAME)
    attributes = None if document is None else document.get("attributes")
    if not (
        document is not None
        and isinstance(attributes, dict)
        and isinstance(attributes.get("spec_hash"), str)
        and isinstance(attributes.get("store_spec_hash"), str)
    ):
        study.defects.add(Defect.METADATA_UNREADABLE)
        return study
    study.attributes = attributes
    study.current = (attributes["spec_hash"], attributes["store_spec_hash"]) == hashes
    size = output_size if study.current else None
    if not _attributes_valid(document, attributes, directory.name, size):
        study.defects.add(Defect.ATTRIBUTES_INVALID)
    if study.current and _z_flip_mismatch(attributes, listed):
        study.defects.add(Defect.Z_FLIP_MISMATCH)
    if study.shard_bytes is not None:
        study.defects.update(_check_voxels(directory, attributes.get("voxels_sha256")))
    return study


def _attributes_valid(
    document: dict[str, Any], attributes: dict[str, Any], study_id: str, output_size: int | None
) -> bool:
    """Check the attributes, ``shape`` and ``data_type`` of ``zarr.json`` without the voxels.

    ``output_size`` is the expected in-plane size for a current study and None for a stale one.
    """
    schema_version = attributes.get("schema_version")
    mask_status = attributes.get("mask_status")
    return (
        (output_size is None or _orientation_valid(attributes))
        and _is_int(schema_version)
        and schema_version == SCHEMA_VERSION
        and attributes.get("study_id") == study_id
        and isinstance(attributes.get("voxels_sha256"), str)
        and _hash_of_store_spec(attributes.get("store_spec")) == attributes["store_spec_hash"]
        and isinstance(mask_status, str)
        and mask_status in set(MaskStatus)
        and attributes.get("is_fallback") is (mask_status != MaskStatus.OK)
        and document.get("data_type") == _STORED_DTYPE
        and _shape_valid(
            document.get("shape"),
            attributes.get("crop_z_start"),
            attributes.get("crop_z_stop"),
            output_size,
        )
    )


def _orientation_valid(attributes: dict[str, Any]) -> bool:
    """Require ``patient_position`` as a string or null, ``instance_direction`` in -1, 0, 1, and
    ``inplane_rot180`` and ``z_flipped`` as bools."""
    if "patient_position" not in attributes or "instance_direction" not in attributes:
        return False
    position = attributes["patient_position"]
    direction = attributes["instance_direction"]
    return (
        (position is None or isinstance(position, str))
        and _is_int(direction)
        and direction in (-1, 0, 1)
        and isinstance(attributes.get("inplane_rot180"), bool)
        and isinstance(attributes.get("z_flipped"), bool)
    )


def _z_flip_mismatch(attributes: dict[str, Any], listed: bool) -> bool:
    """True when the study's flip or its source headers disagree with the z-flip list.

    The listed studies are exactly the HFS studies with convolution kernel ``B``, so the header
    comparison catches a wrong or incomplete list. A ``z_flipped`` that is not a bool is an
    attribute defect and is not compared.
    """
    flipped = attributes.get("z_flipped")
    upside_down = (
        attributes.get("patient_position") == "HFS" and attributes.get("convolution_kernel") == "B"
    )
    return (isinstance(flipped, bool) and flipped != listed) or upside_down != listed


def _hash_of_store_spec(value: object) -> str | None:
    """Return the hash of a stored store spec, or None when it cannot build a ``StoreSpec``."""
    if not isinstance(value, dict):
        return None
    try:
        return store_spec_hash(StoreSpec(**value))
    except (TypeError, ValueError):
        return None


def _shape_valid(shape: object, start: object, stop: object, output_size: int | None) -> bool:
    """Require a 3D shape whose slice count is the crop extent and, if given, the output size."""
    if not (
        isinstance(shape, list)
        and len(shape) == _DIMENSIONS
        and all(_is_int(extent) for extent in shape)
    ):
        return False
    if not (_is_int(start) and _is_int(stop) and shape[0] == stop - start):
        return False
    return output_size is None or shape[1:] == [output_size, output_size]


def _check_voxels(directory: Path, expected: object) -> set[Defect]:
    """Decode the voxels and compare their sha256 with the ``voxels_sha256`` attribute.

    The comparison is skipped when the attribute is not a string, which is an attribute defect.
    The volume is released when this returns.
    """
    try:
        stored = read_volume(directory)
    except StoreError:
        return {Defect.VOXELS_UNREADABLE}
    if isinstance(expected, str) and voxels_sha256(stored.voxels) != expected:
        return {Defect.VOXELS_MISMATCH}
    return set()


def _check_quarantine(
    quarantine_dir: Path, published: set[str], defects: dict[str, set[Defect]]
) -> tuple[int, int, int]:
    """Check the quarantine records. Return the valid, shadowed and unexpected entry counts."""
    if not quarantine_dir.is_dir():
        return 0, 0, 0
    records = shadowed = unexpected = 0
    for path in sorted(quarantine_dir.iterdir()):
        study_id = path.name.removesuffix(".json")
        if not (path.is_file() and path.suffix == ".json" and _is_study_id(study_id)):
            unexpected += 1
            continue
        record = load_quarantine_record(path)
        if record is None or record.get("study_id") != study_id:
            defects.setdefault(study_id, set()).add(Defect.RECORD_INVALID)
            continue
        records += 1
        shadowed += study_id in published
    return records, shadowed, unexpected


def _read_manifest(path: Path) -> list[dict[str, Any]] | None:
    """Return the identity, state and integrity columns of the manifest, or None when it is
    unreadable, has another schema, or has a row whose ``study_id`` is not a study id.

    The ``study_key`` column is never read.
    """
    try:
        if not pq.read_schema(path).equals(MANIFEST_SCHEMA, check_metadata=False):
            return None
        rows: list[dict[str, Any]] = pq.read_table(
            path, columns=list(_MANIFEST_COLUMNS)
        ).to_pylist()
    except (pa.ArrowException, OSError):
        return None
    if not all(_is_study_id(str(row["study_id"])) for row in rows):
        return None
    return rows


def _check_manifest(
    path: Path,
    studies: Mapping[str, _Study],
    published: set[str],
    defects: Mapping[str, set[Defect]],
) -> tuple[ManifestState, int, int]:
    """Compare the manifest with the studies on disk.

    Return its state, the number of studies it is out of date for and the number of published
    studies without a manifest row. A study is out of date when its done row disagrees with disk,
    or when it is current, has no defect and its row is not done.
    """
    if not path.exists():
        return ManifestState.MISSING, 0, 0
    rows = _read_manifest(path)
    if rows is None:
        return ManifestState.UNREADABLE, 0, 0
    by_id = {str(row["study_id"]): row for row in rows}
    out_of_date = {
        study_id
        for study_id, row in by_id.items()
        if row["state"] == StudyState.DONE and _differs(row, studies.get(study_id))
    }
    not_in_manifest = 0
    for study_id, study in studies.items():
        found = by_id.get(study_id)
        if found is None:
            not_in_manifest += study_id in published
        elif study.current and not defects[study_id] and found["state"] != StudyState.DONE:
            out_of_date.add(study_id)
    return ManifestState.OK, len(out_of_date), not_in_manifest


def _differs(row: Mapping[str, Any], study: _Study | None) -> bool:
    """True when a done row has no complete study on disk or disagrees with it."""
    if study is None or study.attributes is None or study.shard_bytes is None:
        return True
    on_disk = (
        study.attributes["spec_hash"],
        study.attributes["store_spec_hash"],
        study.attributes.get("voxels_sha256"),
        study.shard_bytes,
    )
    return tuple(row[name] for name in _MANIFEST_COLUMNS[2:]) != on_disk
