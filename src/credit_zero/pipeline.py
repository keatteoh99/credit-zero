"""Rebuild everything from the raw files with one command.

    uv run python -m credit_zero.pipeline                 run every step
    uv run python -m credit_zero.pipeline --resume        skip steps whose inputs have not changed
    uv run python -m credit_zero.pipeline --skip-demo     leave the demo page alone

Policy results, README and demo always describe the champion, never a model that was not promoted.
"""

import argparse
import hashlib
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from credit_zero.data.schemas import DataValidationError
from credit_zero.demo_page import build_page
from credit_zero.features.build import build_from_tables, load_raw_tables
from credit_zero.models.age_check import print_results as print_age_results
from credit_zero.models.age_check import run_age_check
from credit_zero.models.champion import POLICY_FILE, PDModel, model_label, read_json
from credit_zero.models.registry import git_state, outcome, print_result, register_run
from credit_zero.models.training import SuspiciousResult, train_and_evaluate
from credit_zero.paths import Paths
from credit_zero.policy.real_data import ChampionDataMismatch, run_policies
from credit_zero.policy.real_data import print_results as print_policy_results
from credit_zero.readme import update_readme

CODE = Path(__file__).resolve().parent
UNCHANGED = "inputs and code have not changed"


def is_fresh(outputs: list[Path], inputs: list[Path]) -> bool:
    """True if every output exists and is newer than every input (folders count as their code)."""
    files = [f for i in inputs for f in (i.rglob("*.py") if i.is_dir() else [i])]
    if not all(f.exists() for f in outputs + files):
        return False
    return min(f.stat().st_mtime for f in outputs) >= max(f.stat().st_mtime for f in files)


class Steps:
    """Runs steps in order, times them, and runs nothing more after a failure."""

    def __init__(self):
        self.rows: list[tuple[str, str, float, str]] = []
        self.failed = False

    def run(self, name: str, action: Callable[[], str | None], skip: str | None = None) -> None:
        """`action` may return a note for the summary. `skip` is the reason not to run it."""
        if self.failed:
            self.rows.append((name, "not run", 0, ""))
            return
        if skip:
            self.rows.append((name, "skipped", 0, skip))
            return
        print(f"\n=== {name} ===")
        started = time.perf_counter()
        status, note = "done", ""
        try:
            note = action() or ""
        except ChampionDataMismatch as exc:  # not a fault: the last valid results stay in place
            status, note = "kept", f"old results kept: {exc}"
        except (DataValidationError, SuspiciousResult) as exc:
            print(exc)
            self.failed, status, note = True, "FAILED", str(exc).splitlines()[0].rstrip(":")
        except Exception as exc:  # noqa: BLE001 (any other error: show the details, then stop)
            traceback.print_exc()
            self.failed, status, note = True, "FAILED", f"{type(exc).__name__}: {exc}"
        self.rows.append((name, status, time.perf_counter() - started, note))


def results_snapshot(paths: Paths) -> dict[str, str]:
    """A hash of every result file, to tell whether the run changed anything."""
    files = [
        paths.features,
        paths.champion / "model.txt",
        paths.model_results,
        paths.age_results,
        paths.policy_results,
        paths.profit_chart,
        paths.readme,
        paths.demo / "real_results.json",
        paths.demo / "index.html",
    ]
    return {
        f.relative_to(paths.root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
        if f.exists()
    }


def champion_label(paths: Paths) -> dict | None:
    exists = (paths.champion / "metadata.json").exists()
    return model_label(PDModel.metadata(paths.champion)) if exists else None


def run_pipeline(paths: Paths, resume: bool = False, skip_demo: bool = False) -> bool:
    """Run every step and print the summary. Returns True if nothing failed."""
    git = git_state(paths.root)  # before any file is written
    if git["dirty"]:
        print("WARNING: uncommitted changes, so the commit hash does not fully describe this run")
    before = results_snapshot(paths)
    steps = Steps()
    state = {}

    def skip_if_fresh(outputs: list[Path], inputs: list[Path]) -> str | None:
        return UNCHANGED if resume and is_fresh(outputs, inputs) else None

    # ---------- features ----------
    raw_files = [
        paths.raw / f
        for f in ["application_train.csv", "bureau.csv", "installments_payments.csv"]
    ]
    skip = skip_if_fresh([paths.features], [*raw_files, CODE / "data", CODE / "features"])

    def validate():
        state["raw"] = load_raw_tables(paths.raw)

    def build():
        table = build_from_tables(*state.pop("raw"), paths.features)
        return f"{len(table):,} applicants, {table.shape[1]} columns"

    steps.run("Validate raw data", validate, skip)
    steps.run("Build features", build, skip)

    # ---------- model ----------
    skip = None
    if champion_label(paths):  # without a champion, always train one
        skip = skip_if_fresh(
            [paths.splits, paths.last_run],
            [paths.features, CODE / "data", CODE / "features", CODE / "models"],
        )

    def train():
        state["run"] = train_and_evaluate(paths)

    def register():
        result = register_run(paths, state.pop("run"), git)
        print_result(result)
        return outcome(result)

    steps.run("Train and evaluate", train, skip)
    steps.run(
        "Register",
        register,
        f"{skip}. Last run: {outcome(read_json(paths.last_run))}" if skip else None,
    )
    champion = champion_label(paths)

    # ---------- results of the champion ----------
    same_champion = (
        paths.age_results.exists() and read_json(paths.age_results).get("model") == champion
    )
    steps.run(
        "Age check",
        lambda: print_age_results(run_age_check(paths)),
        f"no new champion, so the v{champion['version']} fairness results are reused"
        if champion and same_champion
        else None,
    )

    def policies():
        print_policy_results(run_policies(paths))
        return f"using champion v{champion['version']}"

    steps.run(
        "Policy simulator",
        policies,
        skip_if_fresh(
            [paths.policy_results, paths.profit_chart, paths.champion / POLICY_FILE],
            [
                paths.champion / "metadata.json",
                paths.features,
                paths.splits,
                CODE / "models",
                CODE / "policy",
            ],
        ),
    )

    def readme():
        problems = update_readme(paths)
        for claim in problems:
            print(f"WARNING: no longer true, reword README.md and the demo page: {claim}")
        return f"CHECK THE WORDING: {len(problems)} claims no longer hold" if problems else None

    steps.run("Update README", readme)
    steps.run(
        "Rebuild demo page",
        lambda: build_page(paths),
        "--skip-demo: run scripts/build_demo_real.py before pushing" if skip_demo else None,
    )

    print_summary(steps, champion, before, results_snapshot(paths))
    return not steps.failed


def print_summary(steps: Steps, champion: dict | None, before: dict, after: dict) -> None:
    print("\n=== Summary ===")
    for name, status, seconds, note in steps.rows:
        duration = f"{seconds:.0f}s" if status in ("done", "kept", "FAILED") else "-"
        print(f"{name:<20}{status:<9}{duration:>5}   {note}".rstrip())
    print(f"{'Total':<29}{sum(r[2] for r in steps.rows):>4.0f}s")
    if champion:
        print(
            f"\nChampion: {champion['name']} v{champion['version']}, "
            f"commit {champion['commit'][:7]}, trained {champion['trained']}"
        )
    else:
        print("\nChampion: none")
    changed = [f for f in after if after[f] != before.get(f)]
    print(f"Changed: {', '.join(changed) if changed else 'nothing'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild everything from the raw files.")
    parser.add_argument(
        "--resume", action="store_true", help="skip steps whose inputs have not changed"
    )
    parser.add_argument("--skip-demo", action="store_true", help="leave the demo page alone")
    args = parser.parse_args()
    sys.exit(0 if run_pipeline(Paths(), args.resume, args.skip_demo) else 1)


if __name__ == "__main__":
    main()
