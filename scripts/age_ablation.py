"""What happens to accuracy and fairness if the champion does not see age_years?

    uv run python scripts/age_ablation.py      (run scripts/train_real.py first)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_zero.models.age_check import print_results, run_age_check
from credit_zero.paths import Paths

if __name__ == "__main__":
    print_results(run_age_check(Paths()))
