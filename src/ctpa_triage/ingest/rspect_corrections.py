"""Explicit per-study corrections of the RSPECT dataset.

A correction is a packaged list of study ids, not a rule on DICOM headers. The z-flip list's sha256
is pinned in the preprocessing spec, so a changed list changes the spec hash and every study is
redone. The non-chest list is not pinned: it is a manifest label and changes no stored voxels.
"""

import hashlib
import itertools
import re
from dataclasses import dataclass
from importlib import resources

_STUDY_ID = re.compile(rb"s[0-9]{4}")


@dataclass(frozen=True)
class StudyIdList:
    """The study ids of one list file and the sha256 hex digest of the file's bytes."""

    ids: frozenset[str]
    sha256: str


def parse_study_ids(data: bytes) -> StudyIdList:
    """Parse a list file: one study id per line, strictly ascending, with a trailing newline.

    Raises:
        ValueError: the file is empty or lacks the trailing newline, a line is not exactly ``s``
            and four ASCII digits, or the lines are not strictly ascending.
    """
    if not data:
        raise ValueError("the study id list is empty")
    if not data.endswith(b"\n"):
        raise ValueError("the study id list must end with a newline")
    lines = data[:-1].split(b"\n")
    for number, line in enumerate(lines, start=1):
        if _STUDY_ID.fullmatch(line) is None:
            raise ValueError(f"line {number}: not a study id")
    for number, (previous, line) in enumerate(itertools.pairwise(lines), start=2):
        if line <= previous:
            raise ValueError(f"line {number}: study ids must be strictly ascending")
    return StudyIdList(
        ids=frozenset(line.decode("ascii") for line in lines),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def load_z_flip_list() -> StudyIdList:
    """Return the RSPECT studies that are stored upside down along z in the source archive."""
    return _load_list("rspect_z_flip.txt")


def load_non_chest_list() -> StudyIdList:
    """Return the RSPECT studies that do not show a chest."""
    return _load_list("rspect_non_chest.txt")


def _load_list(filename: str) -> StudyIdList:
    path = resources.files("ctpa_triage.ingest") / "study_lists" / filename
    return parse_study_ids(path.read_bytes())
