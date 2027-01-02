"""Where the real-data pipeline reads and writes. Tests use the same layout in a temporary folder."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parents[2]

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def features(self) -> Path:
        return self.root / "data" / "processed" / "features.parquet"

    @property
    def splits(self) -> Path:
        return self.root / "data" / "processed" / "splits.parquet"

    @property
    def synthetic(self) -> Path:
        """The dev and test sets of synthetic documents."""
        return self.root / "data" / "synthetic"

    @property
    def sample_documents(self) -> Path:
        return self.root / "examples" / "documents"

    @property
    def champion(self) -> Path:
        return self.root / "models" / "champion"

    @property
    def last_run(self) -> Path:
        """What happened to the most recently trained model."""
        return self.root / "models" / "last_run.json"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def model_results(self) -> Path:
        return self.reports / "model_results.json"

    @property
    def age_results(self) -> Path:
        return self.reports / "age_ablation.json"

    @property
    def monotone_results(self) -> Path:
        return self.reports / "monotone_check.json"

    @property
    def policy_results(self) -> Path:
        return self.reports / "policy_results.json"

    @property
    def profit_chart(self) -> Path:
        return self.reports / "profit_by_cutoff.png"

    @property
    def document_sets(self) -> Path:
        return self.reports / "synthetic_documents.json"

    @property
    def demo(self) -> Path:
        return self.root / "demo"

    @property
    def readme(self) -> Path:
        return self.root / "README.md"
