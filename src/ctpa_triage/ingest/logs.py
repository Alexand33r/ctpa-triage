"""Logging for one ingestion run: a log file at INFO, warnings on stderr, and a worker queue.

ADR 0003 decision 10. The parent logs through handlers on the root logger. Worker processes log
through a ``QueueHandler`` onto the queue this module creates, and a ``QueueListener`` in the
parent writes those records to the same two handlers. The ``httpx`` and ``httpcore`` loggers are
held at WARNING because at INFO httpx writes the full request URL.
"""

import logging
import multiprocessing
import multiprocessing.queues
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from logging.handlers import QueueListener
from pathlib import Path
from typing import TextIO

from ctpa_triage.ingest.worker import QUIET_LOGGERS

FILE_FORMAT = "%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s"
STDERR_FORMAT = "%(levelname)s: %(message)s"


@contextmanager
def run_logging(
    logs_dir: Path, stderr: TextIO
) -> Iterator["multiprocessing.queues.Queue[logging.LogRecord]"]:
    """Configure logging for one run and yield the queue that workers log to.

    Creates ``run-<UTC timestamp>.log`` in ``logs_dir``, which must exist. Records of INFO and
    above from this process and from the queue go to the file, records of WARNING and above also
    go to ``stderr``. On exit the listener is stopped after it has drained the queue, the queue
    is closed, and the root logger and the httpx and httpcore loggers are restored.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    file_handler = logging.FileHandler(logs_dir / f"run-{stamp}.log", mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(FILE_FORMAT)
    file_formatter.converter = time.gmtime
    file_handler.setFormatter(file_formatter)
    stderr_handler = logging.StreamHandler(stderr)
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.setFormatter(logging.Formatter(STDERR_FORMAT))

    root = logging.getLogger()
    previous_handlers = root.handlers[:]
    previous_level = root.level
    quiet = [logging.getLogger(name) for name in QUIET_LOGGERS]
    previous_quiet_levels = [logger.level for logger in quiet]
    queue: multiprocessing.queues.Queue[logging.LogRecord] = multiprocessing.get_context(
        "spawn"
    ).Queue()
    listener = QueueListener(queue, file_handler, stderr_handler, respect_handler_level=True)
    try:
        root.addHandler(file_handler)
        root.addHandler(stderr_handler)
        root.setLevel(logging.INFO)
        for logger in quiet:
            logger.setLevel(logging.WARNING)
        listener.start()
        yield queue
    finally:
        listener.stop()
        queue.close()
        queue.join_thread()
        root.handlers[:] = previous_handlers
        root.setLevel(previous_level)
        for logger, level in zip(quiet, previous_quiet_levels, strict=True):
            logger.setLevel(level)
        file_handler.close()
        stderr_handler.close()
