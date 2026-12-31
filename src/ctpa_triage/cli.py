import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from pydantic import ValidationError

from ctpa_triage import __version__
from ctpa_triage.clot.anatomy import (
    artery_distance,
    filter_candidates,
    final_system,
    run_comparison,
)
from ctpa_triage.clot.anatomy import build_report as build_anatomy_report
from ctpa_triage.clot.data import ClotDataError, PreparedCase, mask_filename, read_folds
from ctpa_triage.clot.export import OPERATING_FP_PER_SCAN, Refine, export_cases
from ctpa_triage.clot.headline import (
    OPERATING_FP,
    Headline,
    compute,
    load_results,
    select_cases,
)
from ctpa_triage.clot.run import (
    FINAL_VERSION,
    METHODS,
    Derived,
    build_report,
    evaluate_fold,
    operating_threshold,
    prepare_all,
    strict_count,
    train_one,
    validation_thresholds,
)
from ctpa_triage.clot.train import TrainConfig, load_model
from ctpa_triage.clot.vessels import VesselError, segment_all
from ctpa_triage.demo.film import FilmError, encode, shots, srt, storyboard
from ctpa_triage.demo.joint import read_joint
from ctpa_triage.demo.nrrd import NrrdError, read_labels, read_nrrd
from ctpa_triage.demo.page import StudyEntry, build_page
from ctpa_triage.demo.release import add_music, cut_loop, poster, probe_seconds
from ctpa_triage.demo.scene3d import Stage, load_scene
from ctpa_triage.demo.stages import render_stages, save_stages
from ctpa_triage.demo.video import VideoError, render_video
from ctpa_triage.eval.features import load_encoder, pick_device
from ctpa_triage.eval.joint import evaluate as evaluate_joint
from ctpa_triage.eval.joint import render as render_joint
from ctpa_triage.eval.joint import score_split
from ctpa_triage.eval.report import render_results
from ctpa_triage.eval.run import EvalError, create_split, embed_all, run_test
from ctpa_triage.eval.split import SplitError
from ctpa_triage.ingest.errors import IngestError
from ctpa_triage.ingest.index import compute_study_spans, load_zip_index
from ctpa_triage.ingest.logs import run_logging
from ctpa_triage.ingest.outcome import RetryPolicy
from ctpa_triage.ingest.qc import QcReport, build_qc_sheet
from ctpa_triage.ingest.report import SUMMARY_COLUMNS, ProgressReporter, summary_lines
from ctpa_triage.ingest.runner import (
    EXIT_ABORT,
    EXIT_INPUTS,
    MAX_WORKERS,
    RunConfig,
    Subset,
    default_workers,
    run_ingestion,
    spawn_executor_factory,
)
from ctpa_triage.ingest.subset import (
    GROUPS,
    TERCILES,
    derive_study_labels,
    load_train_labels,
    select_stage1,
    write_selection,
)
from ctpa_triage.ingest.validate import (
    EXIT_CLEAN,
    EXIT_DEFECTS,
    EXIT_FAILED,
    EXIT_LOCKED,
    EXIT_NOT_FOUND,
    count_lines,
    defect_lines,
    validate_store,
)
from ctpa_triage.ingest.worker import describe_error
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.settings import Settings, describe_validation_error
from ctpa_triage.store.spec import INT16_SPEC, StoreSpec
from ctpa_triage.store.volume_store import StoreError, StoreLayout, acquire_store_lock

logger = logging.getLogger(__name__)

STUDY_ID_PATTERN = re.compile(r"^s\d{4}$")

SECONDS_PER_MINUTE = 60


class StoreSpecChoice(StrEnum):
    """The store specs ``--store-spec`` accepts."""

    INT16 = "int16"


STORE_SPECS: dict[StoreSpecChoice, StoreSpec] = {StoreSpecChoice.INT16: INT16_SPEC}

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

ingest_app = typer.Typer(
    help="Plan and run ingestion of RSPECT studies.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
app.add_typer(ingest_app, name="ingest")

eval_app = typer.Typer(
    help="Frozen-embedding baseline for PE detection (ADR 0004).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
app.add_typer(eval_app, name="eval")

demo_app = typer.Typer(
    help="Build the visual pipeline demo from CAD-PE studies.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
app.add_typer(demo_app, name="demo")

clot_app = typer.Typer(
    help="Clot localization on CAD-PE (ADR 0005).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
app.add_typer(clot_app, name="clot")


@app.callback()
def main() -> None:
    """CTPA Triage command-line interface."""


@app.command("version")
def version_command() -> None:
    """Print the installed package version."""
    typer.echo(__version__)


def _fail(*lines: str) -> typer.Exit:
    for line in lines:
        typer.echo(line, err=True)
    return typer.Exit(code=EXIT_INPUTS)


def _check_study_ids(study_ids: list[str] | None) -> None:
    """Reject a ``--study-id`` value that is not ``s`` followed by four digits."""
    if not all(STUDY_ID_PATTERN.fullmatch(value) for value in study_ids or []):
        raise typer.BadParameter("--study-id must match s followed by four digits.")


def _summary_lines(selection: pd.DataFrame) -> list[str]:
    """Format counts only: per group, per group and tercile, and total compressed bytes."""
    lines = ["Selected studies per group:"]
    for group in GROUPS:
        lines.append(f"  {group}: {int((selection['group'] == group).sum())}")
    lines.append("Selected studies per group and tercile:")
    for group in GROUPS:
        for tercile in range(TERCILES):
            count = int(((selection["group"] == group) & (selection["tercile"] == tercile)).sum())
            lines.append(f"  {group}, tercile {tercile}: {count}")
    lines.append(f"Total compressed bytes: {int(selection['compressed_bytes'].sum()):,}")
    return lines


@ingest_app.command("plan")
def plan_command() -> None:
    """Select the stage-1 subset and write it under the data directory.

    Reads the zip index and train.csv from the RSPECT metadata directory and prints counts only.
    """
    try:
        settings = Settings()
    except ValidationError as error:
        raise _fail("Missing or invalid settings:", *describe_validation_error(error)) from None

    metadata_dir = settings.data_dir / "rspect" / "metadata"
    index_path = metadata_dir / "zip_index.parquet"
    labels_path = metadata_dir / "train.csv"
    for path in (index_path, labels_path):
        if not path.is_file():
            raise _fail(f"Input file not found: {path.name}")

    try:
        spans = compute_study_spans(load_zip_index(index_path))
        labels = derive_study_labels(load_train_labels(labels_path))
        selection = select_stage1(spans, labels)
    except IngestError as error:
        raise _fail(f"Cannot plan ingestion: {error}") from None

    write_selection(
        selection, settings.data_dir / "rspect" / "derived" / "stage1_selection.parquet"
    )
    for line in _summary_lines(selection):
        typer.echo(line)


def _echo_store_summary(layout: StoreLayout) -> None:
    """Print the counts of the manifest on stderr, or say that none was written."""
    if not layout.manifest_path.exists():
        typer.echo("No manifest was written.", err=True)
        return
    manifest = pd.read_parquet(layout.manifest_path, columns=list(SUMMARY_COLUMNS))
    typer.echo("Store summary:", err=True)
    for line in summary_lines(manifest):
        typer.echo(line, err=True)


@ingest_app.command("run")
def run_command(
    subset: Annotated[
        Subset, typer.Option(help="Studies to ingest. The full run must be asked for.")
    ] = Subset.STAGE1,
    study_id: Annotated[
        list[str] | None,
        typer.Option(
            help="Add the study with this id (s####) to stage 1. Repeatable. "
            "Exclusive with --subset all.",
        ),
    ] = None,
    store_spec: Annotated[StoreSpecChoice, typer.Option(help="Stored voxel format.")] = (
        StoreSpecChoice.INT16
    ),
    workers: Annotated[
        int | None,
        typer.Option(
            min=1,
            max=MAX_WORKERS,
            help="Worker processes. Default: fetch concurrency plus one.",
        ),
    ] = None,
    retry_quarantined: Annotated[
        RetryPolicy, typer.Option(help="Which quarantined studies to retry.")
    ] = RetryPolicy.TRANSIENT,
    limit: Annotated[
        int | None, typer.Option(min=0, help="Process at most this many pending studies.")
    ] = None,
    max_outage: Annotated[
        int, typer.Option(min=1, help="Minutes of source outage before the run aborts.")
    ] = 30,
    min_free_gb: Annotated[
        float, typer.Option(min=0, help="Free disk space in GB required to keep going.")
    ] = 20,
) -> None:
    """Ingest the selected studies into the store, resuming from what is already there.

    Each ``--study-id`` adds that study to stage 1; it cannot be combined with ``--subset all``.
    Prints one progress line every 30 s and a store summary at the end, both on stderr. The
    exit code is 0 when complete, 3 when complete with quarantined studies, 4 on an abort, 5 on
    a lock, disk or write error, and 130 when interrupted.
    """
    if study_id and subset is Subset.ALL:
        raise typer.BadParameter("--study-id and --subset all cannot be combined.")
    _check_study_ids(study_id)
    try:
        settings = Settings()
    except ValidationError as error:
        raise _fail("Missing or invalid settings:", *describe_validation_error(error)) from None

    config = RunConfig(
        data_dir=settings.data_dir,
        archive_url=settings.archive_url,
        subset=subset,
        workers=default_workers(settings.fetch_concurrency) if workers is None else workers,
        retry_policy=retry_quarantined,
        limit=limit,
        max_outage_seconds=max_outage * SECONDS_PER_MINUTE,
        min_free_gb=min_free_gb,
        store_spec=STORE_SPECS[store_spec],
        study_ids=frozenset(study_id or []),
    )
    layout = StoreLayout.at(settings.data_dir)
    layout.create()
    with run_logging(layout.logs_dir, sys.stderr) as log_queue:
        reporter = ProgressReporter(time.monotonic, lambda line: typer.echo(line, err=True))
        try:
            exit_code = run_ingestion(
                config,
                executor_factory=spawn_executor_factory,
                clock=time.monotonic,
                progress=reporter,
                log_queue=log_queue,
            ).exit_code
        except Exception as error:
            logger.error("ingestion failed: %s", describe_error(error))
            exit_code = EXIT_ABORT
    _echo_store_summary(layout)
    raise typer.Exit(code=exit_code)


def _echo_validate_progress(checked: int, total: int) -> None:
    typer.echo(f"validate: {checked} of {total} studies checked", err=True)


@ingest_app.command("validate")
def validate_command() -> None:
    """Check the store read-only: studies, voxels, quarantine records and the manifest.

    Prints one line per defective study on stderr and counts only on stdout. Manifest findings are
    counts, not defects, because the next run rebuilds the manifest. The exit code is 0
    with no defects, 1 when settings are invalid or the store does not exist, 3 with at least one
    defect, 4 on an unexpected error and 5 when another process holds the store lock.
    """
    try:
        settings = Settings()
    except ValidationError as error:
        raise _fail("Missing or invalid settings:", *describe_validation_error(error)) from None

    layout = StoreLayout.at(settings.data_dir)
    if not layout.studies_dir.is_dir():
        typer.echo("Store not found.", err=True)
        raise typer.Exit(code=EXIT_NOT_FOUND)
    # typer.Exit is a RuntimeError, so it is raised only after the broad handler below.
    try:
        lock = acquire_store_lock(layout.lock_path)
        if lock is None:
            report = None
        else:
            try:
                report = validate_store(
                    layout, clock=time.monotonic, progress=_echo_validate_progress
                )
            finally:
                os.close(lock)
    except Exception as error:
        typer.echo(f"Validation failed: {describe_error(error)}", err=True)
        raise typer.Exit(code=EXIT_FAILED) from None

    if report is None:
        typer.echo("Another process holds the store lock.", err=True)
        raise typer.Exit(code=EXIT_LOCKED)
    for line in defect_lines(report):
        typer.echo(line, err=True)
    for line in count_lines(report):
        typer.echo(line)
    raise typer.Exit(code=EXIT_DEFECTS if report.has_defects else EXIT_CLEAN)


EXIT_UNREADABLE = 3
QC_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def _utc_now() -> datetime:
    return datetime.now(UTC)


@ingest_app.command("qc")
def qc_command(
    mask_status: Annotated[
        list[MaskStatus] | None,
        typer.Option(
            help="Render the done studies with this mask status, in any stage. Repeatable.",
        ),
    ] = None,
    study_id: Annotated[
        list[str] | None,
        typer.Option(
            help="Render the done study with this id (s####), in any stage. Repeatable. "
            "Exclusive with --mask-status.",
        ),
    ] = None,
) -> None:
    """Write a visual QC sheet of stored lung crops under the data directory.

    Renders three orthogonal lung-window views per stored study. Without ``--mask-status`` the
    studies are the stage-1 studies and the output goes to
    ``<data_dir>/rspect/derived/qc/stage1-<UTC timestamp>/``. With it, the studies are the done
    studies of any stage with one of the given mask statuses, and the output goes to
    ``<data_dir>/rspect/derived/qc/mask-<statuses sorted, joined by "-">-<UTC timestamp>/``. The
    sheet is derived data: it stays under the data directory. With ``--study-id`` the studies are
    the done studies with those ids, in any stage, and the output goes to
    ``<data_dir>/rspect/derived/qc/ids-<n>-<UTC timestamp>/`` with n the number of distinct ids.
    An id that is not done or not in the manifest is reported as ``<study_id>: not found`` on
    stderr. ``--study-id`` and ``--mask-status`` cannot be combined. Prints the output path and the
    counts per section on stdout and one line per unreadable study on stderr. The exit code is 0
    when every study rendered, 1 when settings are invalid, the store or manifest is missing or
    the output directory exists or every given study id is not found, 2 on a usage error, 3 with
    at least one unreadable study, 4 on an unexpected error and 5 when another process holds the
    store lock.
    """
    if study_id and mask_status:
        raise typer.BadParameter("--study-id and --mask-status cannot be combined.")
    _check_study_ids(study_id)
    try:
        settings = Settings()
    except ValidationError as error:
        raise _fail("Missing or invalid settings:", *describe_validation_error(error)) from None

    layout = StoreLayout.at(settings.data_dir)
    if not layout.studies_dir.is_dir():
        raise _fail("Store not found.")
    if not layout.manifest_path.is_file():
        raise _fail("Manifest not found. Run ingest first.")
    started = _utc_now()
    mask_statuses = frozenset(mask_status) if mask_status else None
    study_ids = frozenset(study_id) if study_id else None
    if study_ids is not None:
        prefix = f"ids-{len(study_ids)}"
    elif mask_statuses is not None:
        prefix = f"mask-{'-'.join(sorted(mask_statuses))}"
    else:
        prefix = "stage1"
    out_dir = (
        settings.data_dir
        / "rspect"
        / "derived"
        / "qc"
        / f"{prefix}-{started.strftime(QC_TIMESTAMP_FORMAT)}"
    )
    report: QcReport | None = None
    locked = False
    # typer.Exit is a RuntimeError, so it is raised only after the broad handler below.
    try:
        lock = acquire_store_lock(layout.lock_path)
        if lock is None:
            locked = True
        else:
            try:
                if not out_dir.exists():
                    out_dir.mkdir(parents=True)
                    report = build_qc_sheet(
                        layout,
                        out_dir,
                        generated_at=started,
                        mask_statuses=mask_statuses,
                        study_ids=study_ids,
                    )
            finally:
                os.close(lock)
    except Exception as error:
        typer.echo(f"QC failed: {describe_error(error)}", err=True)
        raise typer.Exit(code=EXIT_FAILED) from None

    if locked:
        typer.echo("Another process holds the store lock.", err=True)
        raise typer.Exit(code=EXIT_LOCKED)
    if report is None:
        raise _fail("Output directory already exists.")
    typer.echo(f"QC sheet: {out_dir.relative_to(settings.data_dir)}/")
    typer.echo(f"Studies rendered: {report.studies_rendered}")
    typer.echo("Studies per section:")
    for (status, group), count in report.section_counts.items():
        typer.echo(f"  {status}, {group}: {count}")
    for unreadable_id in report.unreadable:
        typer.echo(f"{unreadable_id}: unreadable", err=True)
    for missing_id in report.missing:
        typer.echo(f"{missing_id}: not found", err=True)
    if study_ids is not None and len(report.missing) == len(study_ids):
        raise typer.Exit(code=EXIT_NOT_FOUND)
    raise typer.Exit(code=EXIT_UNREADABLE if report.unreadable else EXIT_CLEAN)


def _settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        raise _fail("Missing or invalid settings:", *describe_validation_error(error)) from None


@eval_app.command("split")
def eval_split_command() -> None:
    """Write the 70/15/15 study-level split once; it is never recomputed."""
    settings = _settings()
    try:
        frame = create_split(settings.data_dir)
    except (EvalError, SplitError) as error:
        raise _fail(str(error)) from None
    for name, count in frame["split"].value_counts().sort_index().items():
        typer.echo(f"{name}: {count}")


def _echo_embed_progress(done: int, total: int) -> None:
    if done % 500 == 0 or done == total:
        typer.echo(f"embed: {done} of {total} studies", err=True)


@eval_app.command("embed")
def eval_embed_command() -> None:
    """Embed the split studies with the frozen encoder; resumes where a run stopped."""
    settings = _settings()
    try:
        count = embed_all(settings.data_dir, load_encoder(pick_device()), _echo_embed_progress)
    except (EvalError, SplitError) as error:
        raise _fail(str(error)) from None
    typer.echo(f"embedded {count} new studies")


@eval_app.command("joint-score")
def eval_joint_score_command(
    split: Annotated[str, typer.Option(help="val (timing) or test (once).")],
    limit: Annotated[int | None, typer.Option(min=1, help="Score at most this many.")] = None,
) -> None:
    """Score RSPECT studies with the five clot models (ADR 0006); resumable."""
    if split not in ("val", "test"):
        raise _fail("--split must be val or test.")
    settings = _settings()
    derived = Derived(settings.data_dir)
    config = TrainConfig()
    device = pick_device()
    try:
        thresholds = validation_thresholds(derived, OPERATING_FP)
        models = [
            load_model(derived.model_dir(fold) / "best.pt", config, device) for fold in range(5)
        ]
        count = score_split(
            settings.data_dir,
            split,
            models,
            [thresholds[fold] for fold in range(5)],
            device,
            config,
            limit,
            _echo_line,
        )
    except (EvalError, SplitError, StoreError, ClotDataError, OSError, KeyError) as error:
        raise _fail(f"cannot score ({type(error).__name__}: {error})") from None
    typer.echo(f"scored {count} studies")


@eval_app.command("joint-report")
def eval_joint_report_command(
    out: Annotated[Path, typer.Option(help="Markdown file to write.")] = Path(
        "docs/joint-results.md"
    ),
) -> None:
    """Write the one-time aggregate result of the joining experiment."""
    settings = _settings()
    try:
        result = evaluate_joint(settings.data_dir)
    except (EvalError, SplitError, OSError) as error:
        raise _fail(str(error)) from None
    out.write_text(render_joint(result))
    typer.echo(render_joint(result))


@eval_app.command("test")
def eval_test_command(
    report: Annotated[
        Path | None,
        typer.Option(help="Write the aggregate results markdown to this path."),
    ] = None,
) -> None:
    """Tune on validation, score the locked test split once and print the aggregates."""
    settings = _settings()
    try:
        result = run_test(settings.data_dir)
    except (EvalError, SplitError) as error:
        raise _fail(str(error)) from None
    text = render_results(result)
    if report is not None:
        report.write_text(text)
    typer.echo(text)


CASE_PATTERN = re.compile(r"^[0-9a-z]{1,8}$")
DEFAULT_CASES = ["001", "003", "005"]
DEMO_DIR = Path("docs/demo")


def _check_cases(cases: list[str]) -> None:
    if not all(CASE_PATTERN.fullmatch(case) for case in cases):
        raise _fail("A --case must be 1 to 8 lowercase letters or digits.")


def _export_rules(
    derived: Derived,
) -> tuple[Callable[[str], float], Callable[[str, PreparedCase], Refine] | None]:
    """Threshold and anatomy filter of each scan, matching the headline numbers."""
    final = final_system(derived)
    if final is None:
        return (
            lambda case_id: operating_threshold(derived, case_id, OPERATING_FP_PER_SCAN),
            None,
        )
    folds = read_folds(derived.folds)
    vessels = derived.root / "vessels"

    def refine_for(case_id: str, case: PreparedCase) -> Refine:
        arteries = vessels / f"seg_{case_id}" / "lung_arteries.nii.gz"
        distance = artery_distance(arteries, case.image.shape)
        setting = final.settings[folds[case_id]]
        return lambda candidates: filter_candidates(candidates, distance, setting)

    return (lambda case_id: final.thresholds[folds[case_id]]), refine_for


def _headline(derived: Derived) -> Headline | None:
    """Return the numbers of the page from the result files, or ``None`` when there are none."""
    if not derived.results.is_dir():
        return None
    final = final_system(derived)
    if final is not None:
        return compute(final.results, read_folds(derived.folds), final.thresholds)
    thresholds = validation_thresholds(derived, OPERATING_FP)
    return compute(load_results(derived.results), read_folds(derived.folds), thresholds)


def _strict(derived: Derived) -> int | None:
    """Clots found under the stricter coverage rule by the same system as the headline."""
    if final_system(derived) is None:
        return strict_count(derived)
    rows = json.loads((derived.results / "anatomy.json").read_text())
    return sum(int(row["strict_found"]) for row in rows)


@demo_app.command("build")
def demo_build_command(
    case: Annotated[
        list[str] | None,
        typer.Option(help="CAD-PE case to render, such as 001. Repeatable. Default: 001 003 005."),
    ] = None,
    out: Annotated[Path, typer.Option(help="Output directory of the page.")] = DEMO_DIR,
    version: Annotated[str, typer.Option(help="Result version to quote, such as v3a.")] = (
        FINAL_VERSION
    ),
) -> None:
    """Render the preprocessing stages of CAD-PE cases and write the static demo page.

    Reads ``<data_dir>/cadpe/images/<case>.nrrd`` and writes ``index.html`` and
    ``img/<case>/<stage>.png`` under ``--out``. No RSPECT image is used.
    """
    cases = case or DEFAULT_CASES
    _check_cases(cases)
    settings = _settings()
    entries: list[StudyEntry] = []
    for name in cases:
        path = settings.data_dir / "cadpe" / "images" / f"{name}.nrrd"
        try:
            volume = read_nrrd(path)
        except (OSError, NrrdError) as error:
            raise _fail(f"{name}: cannot read the study ({type(error).__name__})") from None
        try:
            labels, _ = read_labels(settings.data_dir / "cadpe" / "rs" / mask_filename(name))
        except (OSError, NrrdError) as error:
            raise _fail(f"{name}: cannot read the clot mask ({type(error).__name__})") from None
        result = render_stages(volume, labels)
        save_stages(result, out / "img" / name)
        entries.append(
            StudyEntry(name, result.status, result.slice_index, result.slices, result.stored_slices)
        )
        typer.echo(f"{name}: {result.status}")
    out.mkdir(parents=True, exist_ok=True)
    findings_path = out / "3d" / "findings.json"
    findings = json.loads(findings_path.read_text()) if findings_path.is_file() else None
    head = _headline(Derived(settings.data_dir, version))
    if head is None:
        typer.echo("no result files found: the page is written without the result charts")
    strict = None if head is None else _strict(Derived(settings.data_dir, version))
    joint = read_joint(settings.data_dir)
    if joint is None:
        typer.echo("no joint result yet: the page is written without it")
    (out / "index.html").write_text(build_page(entries, findings, head, strict, joint))
    typer.echo(f"wrote {out / 'index.html'}")


@demo_app.command("video")
def demo_video_command(
    case: Annotated[
        list[str] | None,
        typer.Option(help="CAD-PE case to include. Repeatable. Default: 001 003 005."),
    ] = None,
    source: Annotated[Path, typer.Option(help="Directory written by `demo build`.")] = DEMO_DIR,
    out: Annotated[
        Path | None,
        typer.Option(help="Output mp4. Default: <data_dir>/cadpe/demo/pipeline-walkthrough.mp4."),
    ] = None,
) -> None:
    """Render the walkthrough video from the stage images; it stays under the data directory."""
    cases = case or DEFAULT_CASES
    _check_cases(cases)
    settings = _settings()
    target = out or settings.data_dir / "cadpe" / "demo" / "pipeline-walkthrough.mp4"
    try:
        seconds = render_video(source, cases, target)
    except VideoError as error:
        raise _fail(str(error)) from None
    typer.echo(f"wrote {target.name}: {seconds:.0f} s")


@demo_app.command("film")
def demo_film_command(
    case: Annotated[
        str, typer.Option(help="Exported scan to follow. Default: the rule's pick.")
    ] = "",
    source: Annotated[Path, typer.Option(help="Directory written by `clot export`.")] = DEMO_DIR
    / "3d",
    out: Annotated[
        Path | None,
        typer.Option(help="Output mp4. Default: <data_dir>/cadpe/demo/clot-film.mp4."),
    ] = None,
    music: Annotated[Path | None, typer.Option(help="Music file to mix in (CC0 or CC BY).")] = None,
    music_credit: Annotated[str, typer.Option(help="Credit line for the music (end card).")] = "",
) -> None:
    """Render the 1080p explainer film of one exported scan (kept under the data directory).

    Writes the silent film, the film with music (when given), a short loop, a poster and the
    subtitle file next to ``--out``.
    """
    derived = Derived(_settings().data_dir)
    head = _headline(derived)
    if head is None:
        raise _fail("cannot render the film: no result files")
    case_id = case or select_cases(head)[0]
    _check_cases([case_id])
    target = out or derived.root.parent / "demo" / "clot-film.mp4"
    try:
        findings = {f["case_id"]: f for f in json.loads((source / "findings.json").read_text())}
        stage = Stage(load_scene(source / case_id, findings[case_id]), (1920, 1080))
        target.parent.mkdir(parents=True, exist_ok=True)
        captions: list[tuple[float, float, str]] = []
        starts: dict[str, tuple[float, float]] = {}
        shot_list = shots(
            stage,
            head,
            f"{FILM_CREDIT} {music_credit}".strip(),
            _strict(derived),
            read_joint(derived.cadpe.parent),
        )
        silent = target.with_name(f"{target.stem}-silent.mp4")
        frames = encode(storyboard(shot_list, captions=captions, starts=starts), silent)
        target.with_suffix(".srt").write_text(srt(captions))
        begin, length = starts["answer"]
        cut_loop(silent, target.with_name(f"{target.stem}-loop.mp4"), begin, min(14.0, length))
        poster(silent, target.with_name(f"{target.stem}-poster.png"), begin + 0.6 * length)
        if music is not None:
            add_music(silent, music, target, probe_seconds(music), frames / 30)
    except (FilmError, KeyError, OSError) as error:
        raise _fail(f"cannot render the film ({type(error).__name__}: {error})") from None
    typer.echo(f"wrote {target.name}: {frames / 30:.0f} s")


FILM_CREDIT = (
    "Scans: CAD-PE (CC BY 4.0). Vessels: TotalSegmentator (Apache-2.0). Built with Python, "
    "PyTorch, MONAI, PyVista, scikit-learn, Zarr and Parquet."
)


def _echo_line(line: str) -> None:
    typer.echo(line, err=True)


@clot_app.command("prepare")
def clot_prepare_command() -> None:
    """Crop and resample every CAD-PE scan and write the five folds once."""
    settings = _settings()
    try:
        summary = prepare_all(Derived(settings.data_dir), _echo_line)
    except (ClotDataError, NrrdError) as error:
        raise _fail(str(error)) from None
    typer.echo(f"scans: {summary['scans']}, clots lost in resampling: {summary['lost_clots']}")


@clot_app.command("vessels")
def clot_vessels_command(
    executable: Annotated[
        Path | None,
        typer.Option(help="TotalSegmentator command. Default: <data_dir>/tools/ts/bin/..."),
    ] = None,
) -> None:
    """Segment the lung vessels of every prepared scan (resumable; skips finished scans)."""
    settings = _settings()
    derived = Derived(settings.data_dir)
    program = executable or settings.data_dir / "tools" / "ts" / "bin" / "TotalSegmentator"
    try:
        device = "mps" if pick_device().type == "mps" else None
        ran = segment_all(derived.prep, derived.root / "vessels", program, _echo_line, device)
    except (VesselError, ClotDataError, OSError) as error:
        raise _fail(str(error)) from None
    typer.echo(f"segmented {ran} scans")


@clot_app.command("anatomy")
def clot_anatomy_command(
    out: Annotated[Path, typer.Option(help="Markdown file to write.")] = Path(
        "docs/clot-anatomy.md"
    ),
    version: Annotated[str, typer.Option(help="Model version to filter.")] = FINAL_VERSION,
) -> None:
    """Score the anatomy filter on all folds and write the paired comparison."""
    derived = Derived(_settings().data_dir, version)
    try:
        path = run_comparison(derived)
    except (ClotDataError, OSError) as error:
        raise _fail(f"cannot compare ({type(error).__name__})") from None
    out.write_text(build_anatomy_report(json.loads(path.read_text())))
    typer.echo(f"wrote {out}")


@clot_app.command("train")
def clot_train_command(
    fold: Annotated[int, typer.Option(min=0, max=4, help="Test fold to train for.")],
    epochs: Annotated[int, typer.Option(min=1, help="Epochs.")] = TrainConfig.epochs,
    iterations: Annotated[
        int, typer.Option(min=1, help="Iterations per epoch.")
    ] = TrainConfig.iterations_per_epoch,
    sampling: Annotated[
        str, typer.Option(help="Patch centre: voxel (random clot voxel) or clot (random clot).")
    ] = TrainConfig.sampling,
    version: Annotated[str, typer.Option(help="Output version, such as v2 or v3a.")] = (
        FINAL_VERSION
    ),
) -> None:
    """Train the U-Net of one fold; rerun the same command to resume."""
    if sampling not in ("voxel", "clot"):
        raise _fail("--sampling must be voxel or clot.")
    settings = _settings()
    config = TrainConfig(epochs=epochs, iterations_per_epoch=iterations, sampling=sampling)
    try:
        best = train_one(
            Derived(settings.data_dir, version), fold, config, pick_device(), _echo_line
        )
    except ClotDataError as error:
        raise _fail(str(error)) from None
    typer.echo(f"best checkpoint: {best.name}")


@clot_app.command("evaluate")
def clot_evaluate_command(
    method: Annotated[str, typer.Option(help="model or rule.")],
    fold: Annotated[list[int] | None, typer.Option(help="Fold to score. Repeatable.")] = None,
    split: Annotated[
        str, typer.Option(help="test, or val for the model's own validation scans.")
    ] = "test",
    version: Annotated[str, typer.Option(help="Model version to score, such as v3a.")] = (
        FINAL_VERSION
    ),
) -> None:
    """Score the test (or validation) scans of the given folds (default all five)."""
    if split not in ("test", "val"):
        raise _fail("--split must be test or val.")
    if method not in METHODS:
        raise _fail(f"--method must be one of {', '.join(METHODS)}.")
    settings = _settings()
    derived = Derived(settings.data_dir, version)
    try:
        for index in fold or list(range(5)):
            payload = evaluate_fold(derived, index, method, TrainConfig(), pick_device(), split)
            summary = payload["summary"]
            typer.echo(
                f"fold {index}: sensitivity at 2 FP {summary['sensitivity_at_2_fp']:.2f}, "
                f"Dice {summary['mean_dice']:.2f}"
            )
    except (ClotDataError, OSError) as error:
        raise _fail(f"cannot evaluate ({type(error).__name__})") from None


@clot_app.command("report")
def clot_report_command(
    out: Annotated[Path, typer.Option(help="Markdown file to write.")] = Path(
        "docs/clot-results.md"
    ),
    version: Annotated[str, typer.Option(help="Model version to report.")] = FINAL_VERSION,
) -> None:
    """Write the aggregate localization results of every method that has results."""
    settings = _settings()
    out.write_text(build_report(Derived(settings.data_dir, version)))
    typer.echo(f"wrote {out}")


@clot_app.command("export")
def clot_export_command(
    case: Annotated[
        list[str] | None,
        typer.Option(help="Held-out scan to export. Repeatable. Default: 001 003 005."),
    ] = None,
    out: Annotated[Path, typer.Option(help="Output directory.")] = DEMO_DIR / "3d",
    vessels: Annotated[
        bool, typer.Option(help="Add the TotalSegmentator lung_vessels masks, if computed.")
    ] = True,
) -> None:
    """Write NIfTI volumes and findings of scans scored by `clot evaluate --method model`.

    Vessel masks are read from ``<data_dir>/cadpe/derived/vessels/seg_<case>/``, written by
    TotalSegmentator's ``lung_vessels`` task (Apache-2.0) run on the ``<case>_hu.nii.gz`` crops.
    """
    cases = case or DEFAULT_CASES
    _check_cases(cases)
    derived = Derived(_settings().data_dir)
    try:
        threshold_for, refine_for = _export_rules(derived)
        findings = export_cases(
            derived.prep,
            derived.pred,
            cases,
            out,
            threshold_for,
            derived.root / "vessels" if vessels else None,
            refine_for,
        )
    except (ClotDataError, OSError) as error:
        raise _fail(f"cannot export ({type(error).__name__})") from None
    typer.echo(f"exported {len(findings)} scans to {out}")
