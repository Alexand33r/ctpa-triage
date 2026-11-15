"""Runtime settings read from CTPA_ environment variables and an optional .env file."""

from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PREFIX = "CTPA_"


class Settings(BaseSettings):
    """Configuration for ingestion and every command that touches the archive.

    Values come from process environment variables with the CTPA_ prefix and from a ``.env``
    file in the working directory. Validation errors never carry the offending input.
    """

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=".env",
        hide_input_in_errors=True,
    )

    archive_url: SecretStr
    data_dir: Path
    fetch_concurrency: int = Field(default=4, ge=1, le=8)

    @field_validator("archive_url")
    @classmethod
    def _require_https(cls, value: SecretStr) -> SecretStr:
        parts = urlsplit(value.get_secret_value())
        if parts.scheme != "https" or not parts.netloc:
            raise ValueError("must use the https scheme")
        return value

    @field_validator("data_dir")
    @classmethod
    def _expand_absolute(cls, value: Path) -> Path:
        try:
            expanded = value.expanduser()
        except RuntimeError:
            raise ValueError("must be an absolute path after expanding ~") from None
        if not expanded.is_absolute():
            raise ValueError("must be an absolute path after expanding ~")
        return expanded


def describe_validation_error(error: ValidationError) -> list[str]:
    """Return one ``VARIABLE: message`` line per failed setting, without any input value."""
    lines: list[str] = []
    for detail in error.errors(include_url=False, include_context=False, include_input=False):
        field = str(detail["loc"][0]) if detail["loc"] else ""
        name = f"{ENV_PREFIX}{field.upper()}" if field in Settings.model_fields else field.upper()
        lines.append(f"{name}: {detail['msg']}")
    return lines
