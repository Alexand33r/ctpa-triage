from pathlib import Path

import pytest
from pydantic import ValidationError

from ctpa_triage.settings import Settings, describe_validation_error

ARCHIVE_URL = "https://archive.invalid/rspect.zip"
VARIABLES = ("CTPA_ARCHIVE_URL", "CTPA_DATA_DIR", "CTPA_FETCH_CONCURRENCY")


def configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **values: str) -> None:
    """Run in an empty working directory with only the given CTPA_ variables set."""
    monkeypatch.chdir(tmp_path)
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def valid(tmp_path: Path) -> dict[str, str]:
    return {"CTPA_ARCHIVE_URL": ARCHIVE_URL, "CTPA_DATA_DIR": str(tmp_path / "data")}


def test_valid_settings_use_default_concurrency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, **valid(tmp_path))

    settings = Settings()

    assert settings.archive_url.get_secret_value() == ARCHIVE_URL
    assert settings.data_dir == tmp_path / "data"
    assert settings.fetch_concurrency == 4


@pytest.mark.parametrize("value", [1, 8])
def test_fetch_concurrency_accepts_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: int
) -> None:
    configure(monkeypatch, tmp_path, **valid(tmp_path), CTPA_FETCH_CONCURRENCY=str(value))

    assert Settings().fetch_concurrency == value


@pytest.mark.parametrize("value", ["0", "9", "-1", "many"])
def test_fetch_concurrency_rejects_out_of_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    configure(monkeypatch, tmp_path, **valid(tmp_path), CTPA_FETCH_CONCURRENCY=value)

    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize(
    "url",
    [
        "http://archive.invalid/rspect.zip",
        "ftp://archive.invalid/rspect.zip",
        "https:///rspect.zip",
        "archive.invalid/rspect.zip",
        "",
    ],
)
def test_archive_url_requires_https(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str
) -> None:
    configure(monkeypatch, tmp_path, **{**valid(tmp_path), "CTPA_ARCHIVE_URL": url})

    with pytest.raises(ValidationError):
        Settings()


def test_validation_error_does_not_echo_the_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "http://leak.invalid/token-4711"
    configure(monkeypatch, tmp_path, **{**valid(tmp_path), "CTPA_ARCHIVE_URL": secret})

    with pytest.raises(ValidationError) as caught:
        Settings()

    assert "leak.invalid" not in str(caught.value)
    assert "token-4711" not in str(caught.value)


def test_archive_url_is_hidden_in_representations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, **valid(tmp_path))

    settings = Settings()

    assert "archive.invalid" not in repr(settings)
    assert "archive.invalid" not in str(settings)


def test_data_dir_expands_the_home_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, **{**valid(tmp_path), "CTPA_DATA_DIR": "~/ctpa"})
    monkeypatch.setenv("HOME", str(tmp_path))

    assert Settings().data_dir == tmp_path / "ctpa"


@pytest.mark.parametrize("path", ["data", "./data", "../data", "~no_such_user_ctpa/data"])
def test_data_dir_must_be_absolute_after_expansion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str
) -> None:
    configure(monkeypatch, tmp_path, **{**valid(tmp_path), "CTPA_DATA_DIR": path})

    with pytest.raises(ValidationError):
        Settings()


def test_values_are_read_from_a_dotenv_file_in_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)
    (tmp_path / ".env").write_text(
        f"CTPA_ARCHIVE_URL={ARCHIVE_URL}\nCTPA_DATA_DIR={tmp_path / 'from-file'}\n"
        "CTPA_FETCH_CONCURRENCY=6\n"
    )

    settings = Settings()

    assert settings.data_dir == tmp_path / "from-file"
    assert settings.fetch_concurrency == 6


def test_describe_missing_settings_names_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)

    with pytest.raises(ValidationError) as caught:
        Settings()

    lines = describe_validation_error(caught.value)
    assert sorted(line.split(":")[0] for line in lines) == ["CTPA_ARCHIVE_URL", "CTPA_DATA_DIR"]


def test_describe_invalid_settings_never_contains_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(
        monkeypatch,
        tmp_path,
        CTPA_ARCHIVE_URL="http://leak.invalid/token-4711",
        CTPA_DATA_DIR="relative-dir-marker",
        CTPA_FETCH_CONCURRENCY="4242",
    )

    with pytest.raises(ValidationError) as caught:
        Settings()

    text = "\n".join(describe_validation_error(caught.value))
    assert "CTPA_ARCHIVE_URL" in text
    assert "CTPA_DATA_DIR" in text
    assert "CTPA_FETCH_CONCURRENCY" in text
    for leaked in ("leak.invalid", "token-4711", "relative-dir-marker", "4242"):
        assert leaked not in text


def test_describe_unknown_prefixed_variable_uses_its_own_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, **valid(tmp_path))
    (tmp_path / ".env").write_text("CTPA_FETCH_CONCURENCY=2\n")

    with pytest.raises(ValidationError) as caught:
        Settings()

    assert [line.split(":")[0] for line in describe_validation_error(caught.value)] == [
        "CTPA_FETCH_CONCURENCY"
    ]
