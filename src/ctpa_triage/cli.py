import pandas as pd
import typer
from pydantic import ValidationError

from ctpa_triage import __version__
from ctpa_triage.ingest.errors import IngestError
from ctpa_triage.ingest.index import compute_study_spans, load_zip_index
from ctpa_triage.ingest.subset import (
    GROUPS,
    TERCILES,
    derive_study_labels,
    load_train_labels,
    select_stage1,
    write_selection,
)
from ctpa_triage.settings import Settings, describe_validation_error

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
    return typer.Exit(code=1)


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
