"""Test-only child process: run the ingestion runner with real spawn executors and die hard.

Reads ``{"data_dir", "url", "output_size"}`` as JSON on stdin and runs a stage-1 ingestion with
two spawned worker slots. The parent fault hook calls ``os._exit(137)`` at the first ``renamed``
step, so the process dies right after the first study is published, before anything else is
flushed or cleaned up. If the run ever finishes, the process exits with the run's exit code.
"""

import json
import os
import sys
import time
from pathlib import Path

from pydantic import SecretStr

from ctpa_triage.ingest.outcome import RetryPolicy
from ctpa_triage.ingest.runner import RunConfig, Subset, run_ingestion, spawn_executor_factory
from ctpa_triage.preprocessing.spec import PreprocessSpec

KILLED_EXIT_CODE = 137


def _exit_at_rename(step: str) -> None:
    if step == "renamed":
        os._exit(KILLED_EXIT_CODE)


def main() -> None:
    params = json.loads(sys.stdin.read())
    config = RunConfig(
        data_dir=Path(params["data_dir"]),
        archive_url=SecretStr(params["url"]),
        subset=Subset.STAGE1,
        workers=2,
        retry_policy=RetryPolicy.TRANSIENT,
        limit=None,
        max_outage_seconds=1800.0,
        min_free_gb=0.0,
        preprocess_spec=PreprocessSpec(output_size=params["output_size"]),
    )
    result = run_ingestion(
        config,
        executor_factory=spawn_executor_factory,
        clock=time.monotonic,
        parent_fault=_exit_at_rename,
    )
    sys.exit(result.exit_code)


if __name__ == "__main__":
    main()
