import pandas as pd
import pytest

from ctpa_triage.ingest.manifest import build_manifest
from ctpa_triage.ingest.report import (
    FULL_RUN_STUDIES,
    SUMMARY_COLUMNS,
    ProgressReporter,
    format_duration,
    summary_lines,
)
from ctpa_triage.ingest.runner import ProgressSnapshot

STUDY_KEY = "1.2.826.0.1.3680043.study-key-4711"


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def snapshot(
    done: int = 0, quarantined: int = 0, pending: int = 0, fetched_bytes: int = 0
) -> ProgressSnapshot:
    return ProgressSnapshot(
        done=done, quarantined=quarantined, pending=pending, fetched_bytes=fetched_bytes
    )


def make_reporter(clock: FakeClock) -> tuple[ProgressReporter, list[str]]:
    lines: list[str] = []
    return ProgressReporter(clock, lines.append), lines


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0:00:00"), (59.4, "0:00:59"), (59.6, "0:01:00"), (3725, "1:02:05"), (45296, "12:34:56")],
)
def test_format_duration(seconds: float, expected: str) -> None:
    assert format_duration(seconds) == expected


def test_first_line_has_the_documented_format_and_an_unknown_eta() -> None:
    clock = FakeClock()
    reporter, lines = make_reporter(clock)
    clock.now += 30

    reporter(snapshot(done=3, quarantined=1, pending=196, fetched_bytes=60_000_000))

    assert lines == ["progress: done 3 | quarantined 1 | pending 196 | 2.0 MB/s | ETA unknown"]


def test_throughput_is_zero_when_no_time_has_passed() -> None:
    reporter, lines = make_reporter(FakeClock())

    reporter(snapshot(fetched_bytes=5_000_000))

    assert "| 0.0 MB/s |" in lines[0]


def test_eta_follows_the_studies_finished_since_the_first_line() -> None:
    clock = FakeClock()
    reporter, lines = make_reporter(clock)
    clock.now += 30
    reporter(snapshot(done=0, pending=100))
    clock.now += 60
    reporter(snapshot(done=6, pending=94))

    assert lines[1].endswith("ETA 0:15:40")


def test_eta_after_a_resume_uses_only_the_change_in_done() -> None:
    clock = FakeClock()
    reporter, lines = make_reporter(clock)
    clock.now += 30
    reporter(snapshot(done=150, pending=50))
    clock.now += 100
    reporter(snapshot(done=160, pending=40))

    assert lines[1].endswith("ETA 0:06:40")


def test_eta_is_unknown_without_progress() -> None:
    clock = FakeClock()
    reporter, lines = make_reporter(clock)
    clock.now += 30
    reporter(snapshot(done=5, pending=10))
    clock.now += 30
    reporter(snapshot(done=5, pending=10))

    assert lines[1].endswith("ETA unknown")


def manifest_frame(*rows: dict[str, object]) -> pd.DataFrame:
    frame: pd.DataFrame = build_manifest(rows).to_pandas()
    return frame


def done_row(index: int, group: str, mask_status: str, stored_bytes: int) -> dict[str, object]:
    return {
        "study_key": f"{STUDY_KEY}-{index}",
        "study_id": f"s{index:04d}",
        "study_index": index,
        "state": "done",
        "spec_hash": "a",
        "store_spec_hash": "b",
        "voxels_sha256": "c",
        "group": group,
        "mask_status": mask_status,
        "stored_bytes": stored_bytes,
    }


def mixed_manifest() -> pd.DataFrame:
    return manifest_frame(
        done_row(0, "critical", "ok", 1000),
        done_row(1, "negative", "ok", 2000),
        done_row(2, "negative", "narrow", 3000),
        done_row(3, "negative", "ok", 4000),
        {
            "study_key": f"{STUDY_KEY}-4",
            "study_id": "s0004",
            "study_index": 4,
            "state": "quarantined",
            "quarantine_reason": "dicom_parse",
            "failed_stage": "decode",
            "group": "negative",
        },
        {
            "study_key": f"{STUDY_KEY}-5",
            "study_id": "s0005",
            "study_index": 5,
            "state": "quarantined",
            "quarantine_reason": "zip_inflate",
            "failed_stage": "unzip",
        },
        {"study_key": f"{STUDY_KEY}-6", "study_id": "s0006", "study_index": 6, "state": "pending"},
    )


def test_summary_counts_states_reasons_masks_and_bytes() -> None:
    lines = summary_lines(mixed_manifest())

    assert lines == [
        "Studies per state:",
        "  done: 4",
        "  quarantined: 2",
        "  pending: 1",
        "Quarantined studies per reason:",
        "  dicom_parse: 1",
        "  zip_inflate: 1",
        "Done studies per label group and mask status:",
        "  negative, narrow: 1",
        "  negative, ok: 2",
        "  critical, ok: 1",
        "Stored bytes of done studies: 10,000",
        f"Projected stored bytes for 7,279 studies: {10_000 // 4 * FULL_RUN_STUDIES:,}",
    ]


def test_summary_without_done_studies_has_zero_counts_and_no_projection() -> None:
    lines = summary_lines(
        manifest_frame(
            {"study_key": STUDY_KEY, "study_id": "s0000", "study_index": 0, "state": "pending"}
        )
    )

    assert lines == [
        "Studies per state:",
        "  done: 0",
        "  quarantined: 0",
        "  pending: 1",
        "Quarantined studies per reason:",
        "Done studies per label group and mask status:",
        "Stored bytes of done studies: 0",
        "Projected stored bytes for 7,279 studies: n/a",
    ]


def test_summary_uses_thousands_separators() -> None:
    lines = summary_lines(manifest_frame(done_row(0, "negative", "ok", 1_234_567)))

    assert "Stored bytes of done studies: 1,234,567" in lines
    assert f"Projected stored bytes for 7,279 studies: {1_234_567 * FULL_RUN_STUDIES:,}" in lines


def test_summary_reads_only_the_documented_columns_and_prints_no_identifier() -> None:
    frame = mixed_manifest()[list(SUMMARY_COLUMNS)]

    text = "\n".join(summary_lines(frame))

    assert "study-key" not in text
    assert "s000" not in text
