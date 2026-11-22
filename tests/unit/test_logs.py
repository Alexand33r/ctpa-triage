import io
import logging
import re
from pathlib import Path

from ctpa_triage.ingest.logs import run_logging


def only_log_file(logs_dir: Path) -> Path:
    files = list(logs_dir.iterdir())
    assert len(files) == 1
    return files[0]


def test_the_log_file_is_created_under_the_logs_dir(tmp_path: Path) -> None:
    with run_logging(tmp_path, io.StringIO()):
        pass

    assert re.fullmatch(r"run-\d{8}T\d{6}Z\.log", only_log_file(tmp_path).name)


def test_parent_info_records_reach_the_file_with_a_utc_timestamp(tmp_path: Path) -> None:
    with run_logging(tmp_path, io.StringIO()):
        logging.getLogger("ctpa.test").info("parent line")

    line = only_log_file(tmp_path).read_text(encoding="utf-8").strip()
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} INFO MainProcess ctpa\.test: parent line", line
    )


def test_a_record_put_on_the_queue_reaches_the_file_after_exit(tmp_path: Path) -> None:
    record = logging.LogRecord("ctpa.worker", logging.INFO, __file__, 1, "worker line", None, None)

    with run_logging(tmp_path, io.StringIO()) as queue:
        queue.put(record)

    assert "ctpa.worker: worker line" in only_log_file(tmp_path).read_text(encoding="utf-8")


def test_httpx_info_records_are_not_logged(tmp_path: Path) -> None:
    with run_logging(tmp_path, io.StringIO()):
        logging.getLogger("httpx").info("HTTP Request: GET https://archive.invalid/secret")
        logging.getLogger("httpcore").info("connect https://archive.invalid/secret")

    assert only_log_file(tmp_path).read_text(encoding="utf-8") == ""


def test_warnings_reach_stderr_and_info_does_not(tmp_path: Path) -> None:
    stderr = io.StringIO()

    with run_logging(tmp_path, stderr):
        logging.getLogger("ctpa.test").info("quiet line")
        logging.getLogger("ctpa.test").warning("loud line")

    assert stderr.getvalue() == "WARNING: loud line\n"
    assert "quiet line" in only_log_file(tmp_path).read_text(encoding="utf-8")


def test_the_logging_state_is_restored_on_exit(tmp_path: Path) -> None:
    root = logging.getLogger()
    handlers = root.handlers[:]
    level = root.level
    levels = {name: logging.getLogger(name).level for name in ("httpx", "httpcore")}

    with run_logging(tmp_path, io.StringIO()):
        assert root.level == logging.INFO

    assert root.handlers == handlers
    assert root.level == level
    assert {name: logging.getLogger(name).level for name in levels} == levels


def test_the_logging_state_is_restored_when_the_body_raises(tmp_path: Path) -> None:
    root = logging.getLogger()
    handlers = root.handlers[:]

    try:
        with run_logging(tmp_path, io.StringIO()):
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    assert root.handlers == handlers
