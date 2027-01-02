"""Score a statement reader against the ground truth.

    uv run python scripts/evaluate_extraction.py                 # the baseline on the dev set
    uv run python scripts/evaluate_extraction.py --set samples   # the 3 committed applicants

Prints a table and writes reports/extraction_<reader>.json (not for the samples). The held-out test
set is only for the final evaluation, so it also needs --final.
"""

from __future__ import annotations

import argparse
import json

from credit_zero.documents.build import applicants_with_new_wording
from credit_zero.extraction.baseline import BaselineReader
from credit_zero.extraction.evaluate import evaluate, format_table
from credit_zero.paths import Paths

READERS = {"baseline": BaselineReader}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a statement reader")
    parser.add_argument("--reader", choices=READERS, default="baseline")
    parser.add_argument("--set", choices=["dev", "test", "samples"], default="dev")
    parser.add_argument("--final", action="store_true", help="needed to use the held-out test set")
    args = parser.parse_args(arguments)
    if args.set == "test" and not args.final:
        parser.error("the test set is held out for the final evaluation. Add --final only for that run")

    paths = Paths()
    folder = paths.sample_documents if args.set == "samples" else paths.synthetic / args.set
    if not folder.exists():
        parser.error(f"{folder} does not exist. Run scripts/build_documents.py first")

    new_wording = applicants_with_new_wording("test") if args.set == "test" else set()
    result = evaluate(READERS[args.reader](), folder, new_wording)
    print(format_table(result))
    if args.set == "samples":
        return

    fingerprint = json.loads(paths.document_sets.read_text())[args.set]["files_sha256"]
    path = paths.reports / f"extraction_{args.reader}.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    report[args.set] = {"files_sha256": fingerprint, **result}
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
