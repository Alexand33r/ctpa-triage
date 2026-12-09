import hashlib

import pytest

from ctpa_triage.ingest.rspect_corrections import (
    load_non_chest_list,
    load_z_flip_list,
    parse_study_ids,
)
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC


def test_a_valid_list_gives_its_ids_and_the_digest_of_its_bytes() -> None:
    data = b"s0001\ns0020\ns9999\n"
    parsed = parse_study_ids(data)
    assert parsed.ids == {"s0001", "s0020", "s9999"}
    assert parsed.sha256 == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty"),
        (b"s0001\ns0002", "end with a newline"),
        (b"\n", "line 1: not a study id"),
        (b"s0001\n\ns0002\n", "line 2: not a study id"),
        (b"s0001\ns0002\n\n", "line 3: not a study id"),
        (b"s001\n", "line 1: not a study id"),
        (b"s00011\n", "line 1: not a study id"),
        (b"S0001\n", "line 1: not a study id"),
        (b"s0001 \n", "line 1: not a study id"),
        (b"s0001\r\n", "line 1: not a study id"),
        ("s000\u0661\n".encode(), "line 1: not a study id"),
        (b"s0001\ns0003\ns0002\n", "line 3: study ids must be strictly ascending"),
        (b"s0001\ns0001\n", "line 2: study ids must be strictly ascending"),
    ],
    ids=[
        "empty",
        "no_trailing_newline",
        "only_a_newline",
        "blank_line",
        "blank_last_line",
        "short_id",
        "long_id",
        "uppercase",
        "trailing_space",
        "crlf",
        "non_ascii_digit",
        "unsorted",
        "duplicate",
    ],
)
def test_an_invalid_list_is_rejected(data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_study_ids(data)


def test_the_packaged_z_flip_list_is_the_one_the_spec_pins() -> None:
    """A changed list must come with a changed spec literal, so that the spec hash changes."""
    packaged = load_z_flip_list()
    assert len(packaged.ids) == 43
    assert packaged.sha256 == DEFAULT_SPEC.z_flip_list_sha256


def test_the_packaged_non_chest_list() -> None:
    assert load_non_chest_list().ids == {"s0707", "s5011", "s5031"}
