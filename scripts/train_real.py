"""Train, evaluate and register the PD model on the real Home Credit features.

    uv run python scripts/train_real.py      (run scripts/build_features.py first)

To keep the policy results, README and demo page in step with the champion, run the whole
pipeline instead: uv run python -m credit_zero.pipeline --resume
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_zero.models.registry import git_state, print_result, register_run
from credit_zero.models.training import train_and_evaluate
from credit_zero.paths import Paths


def main() -> None:
    paths = Paths()
    git = git_state(paths.root)  # before any file is written
    if git["dirty"]:
        print("WARNING: uncommitted changes, so the commit hash does not fully describe this run\n")
    print_result(register_run(paths, train_and_evaluate(paths), git))


if __name__ == "__main__":
    main()
