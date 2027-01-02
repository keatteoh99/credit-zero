"""What a reader is given, and the interface every reader follows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from credit_zero.extraction.schema import Extraction


@dataclass(frozen=True)
class ApplicantDocuments:
    """The application form and the PDFs. The correct answers are never included."""

    form: dict
    pdfs: dict[str, bytes]      # by file name: statement.pdf, business_registration.pdf

    @property
    def applicant_id(self) -> str:
        return self.form["applicant_id"]


def load_documents(folder: Path) -> ApplicantDocuments:
    """Load one applicant's folder, <set>/applicants/<id>."""
    return ApplicantDocuments(
        form=json.loads((folder / "application.json").read_text(encoding="utf-8")),
        pdfs={path.name: path.read_bytes() for path in sorted(folder.glob("*.pdf"))},
    )


class Reader(Protocol):
    name: str

    def read(self, documents: ApplicantDocuments) -> Extraction: ...
