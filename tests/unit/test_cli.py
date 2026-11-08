from typer.testing import CliRunner

import ctpa_triage
from ctpa_triage.cli import app


def test_version_prints_package_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == ctpa_triage.__version__
