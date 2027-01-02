"""What changes if the PD may only move in the sensible direction for some features?

    uv run python scripts/monotone_check.py      (run the pipeline first)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_zero.models.monotone_check import print_results, run_monotone_check
from credit_zero.paths import Paths

if __name__ == "__main__":
    print_results(run_monotone_check(Paths()))
