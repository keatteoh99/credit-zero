"""Compare lending policies on the real test set, using the champion model.

    uv run python scripts/policy_real.py      (run scripts/train_real.py first)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_zero.paths import Paths
from credit_zero.policy.real_data import print_results, run_policies

if __name__ == "__main__":
    print_results(run_policies(Paths()))
