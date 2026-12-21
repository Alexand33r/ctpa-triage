"""Paths of the evaluation artefacts under the data directory (ADR 0004)."""

from dataclasses import dataclass
from pathlib import Path

DESIGN_VERSION = "v1"


@dataclass(frozen=True)
class EvalLayout:
    """The evaluation files, rooted at ``<data_dir>/rspect/derived/eval``."""

    root: Path

    @classmethod
    def at(cls, data_dir: Path) -> "EvalLayout":
        """Return the layout under ``data_dir``."""
        return cls(root=data_dir / "rspect" / "derived" / "eval")

    @property
    def split_path(self) -> Path:
        """The split, written once."""
        return self.root / "split.parquet"

    @property
    def embeddings_path(self) -> Path:
        """Pooled float16 study embeddings, versioned by the design."""
        return self.root / f"embeddings-{DESIGN_VERSION}.parquet"

    @property
    def result_path(self) -> Path:
        """The one-time test result; its existence locks the test split."""
        return self.root / f"test-result-{DESIGN_VERSION}.json"

    @property
    def manifest_path(self) -> Path:
        """The ingestion manifest."""
        return self.root.parent / "store" / "manifest.parquet"
