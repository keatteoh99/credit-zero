"""Build the synthetic applicant documents.

    uv run python scripts/build_documents.py            # dev, test and samples
    uv run python scripts/build_documents.py dev        # one of them

Writes data/synthetic/dev and data/synthetic/test (git-ignored), examples/documents (committed) and
reports/synthetic_documents.json. The report holds a fingerprint of each set, which shows that the
held-out test set has not changed since it was first built.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from credit_zero.documents.build import build_samples, build_set
from credit_zero.paths import Paths

WORKERS = 4


def save_preview(folder: Path) -> None:
    """One statement page per sample applicant, side by side, for the README."""
    pages = []
    for applicant in sorted((folder / "applicants").iterdir()):
        truth = json.loads((folder / "truth" / f"{applicant.name}.json").read_text(encoding="utf-8"))
        injection = truth["planted"]["injection"]
        # Layout C lists June first, so June is page 0.
        number = 6 - int(injection["month"][-2:]) if injection and truth["layout"] == "C" else 0
        page = pdfium.PdfDocument(str(applicant / "statement.pdf"))[number].render(scale=1.2).to_pil()
        pages.append(page.convert("RGB").crop((0, 0, page.width, int(page.height * 0.62))))
    gap = 12
    sheet = Image.new("RGB", (sum(p.width + gap for p in pages) - gap, pages[0].height), "#888888")
    for i, page in enumerate(pages):
        sheet.paste(page, (i * (page.width + gap), 0))
    sheet.quantize(64).save(folder / "preview.png", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the synthetic applicant documents")
    parser.add_argument("sets", nargs="*", help="dev, test or samples (default: all three)")
    names = parser.parse_args().sets or ["dev", "test", "samples"]
    if unknown := set(names) - {"dev", "test", "samples"}:
        parser.error(f"unknown set: {', '.join(sorted(unknown))}")

    paths = Paths()
    report = json.loads(paths.document_sets.read_text()) if paths.document_sets.exists() else {}
    for name in names:
        start = time.perf_counter()
        if name == "samples":
            new = build_samples(paths.sample_documents)
            save_preview(paths.sample_documents)
        else:
            new = build_set(name, paths.synthetic / name, workers=WORKERS)
        old = report.get(name, {})
        for key in ("truth_sha256", "files_sha256"):
            if old and old[key] != new[key]:
                print(f"WARNING: {name} {key} changed. Earlier results on this set no longer compare.")
        report[name] = new
        print(f"{name}: {new['applicants']} applicants in {time.perf_counter() - start:.0f} s")
        print(json.dumps(new, indent=2))
    paths.document_sets.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
