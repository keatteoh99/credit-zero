"""Rebuild the README results and the demo page from the reports.

    uv run python scripts/build_demo_real.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_zero.demo_page import build_page
from credit_zero.paths import Paths
from credit_zero.readme import update_readme

if __name__ == "__main__":
    for claim in update_readme(Paths()):
        print(f"WARNING: no longer true, reword README.md and the demo page: {claim}")
    build_page(Paths())
    print("Updated README.md, demo/real_results.json and demo/index.html")
