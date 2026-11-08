import typer

from ctpa_triage import __version__

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


@app.callback()
def main() -> None:
    """CTPA Triage command-line interface."""


@app.command("version")
def version_command() -> None:
    """Print the installed package version."""
    typer.echo(__version__)
