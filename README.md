# CREDIT-ZERO

**A thin-file credit decisioning system for Malaysian digital lenders.**

CREDIT-ZERO reads loan documents with an AI agent, scores default risk with a calibrated ML model, turns that score into an approve / refer / decline decision with a policy engine, and drafts a credit memo for a human underwriter.

> Predictions are inputs. Decisions are the product.

## Why

Many Malaysians (gig workers, young adults, hawkers, micro-SME owners) have little or no credit history. Lenders either decline them or underwrite them slowly by hand. CREDIT-ZERO aims to make those decisions faster, more consistent and explainable. See [`docs/problem_statement.md`](docs/problem_statement.md).

## Status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Framing, data, baseline model, policy simulator | In progress |
| 2 | MLOps: pipelines, registry, serving, CI | Not started |
| 3 | Document extraction agent + eval harness | Not started |
| 4 | Credit memo agent + end-to-end integration | Not started |
| 5 | Monitoring, deployment, write-up | Not started |

## Data

| Data | Source | Real or simulated |
| --- | --- | --- |
| Loan applications and outcomes | [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) | Real (non-Malaysian proxy) |
| Bank statements, SSM documents | Synthetic generator (Phase 3) | Simulated, with ground truth |

No real personal data and no company data are used in this project.

## Project structure

```
credit-zero/
├── data/                 # raw + processed data (git-ignored)
│   ├── raw/
│   └── processed/
├── docs/                 # problem statement, decisions log
├── notebooks/            # exploration only; reusable code goes in src/
├── src/credit_zero/
│   ├── data/             # loading and cleaning
│   ├── features/         # feature engineering
│   ├── models/           # training, calibration, explainability
│   └── policy/           # decision rules and policy simulator
└── tests/
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Download the data (needs a Kaggle account + API token, and the competition rules accepted)
uv run kaggle competitions download -c home-credit-default-risk -p data/raw
cd data/raw && unzip home-credit-default-risk.zip && cd ../..

# 3. Run the tests
uv run pytest

# 4. Open the first notebook
uv run jupyter lab notebooks/01_first_look.ipynb
```

## End-to-end demo (simulated data)

Runs the whole flow on 20,000 simulated applicants: statements → extraction → PD model →
calibration → SHAP reasons → policy simulator → decisions → checked credit memos.

```bash
uv run python scripts/run_demo.py   # about 1 minute; writes demo/demo_data.json
```

`demo/index.html` is the interactive walkthrough built from that output. The statement
reader (`src/credit_zero/extract.py`) and memo writer (`src/credit_zero/memo.py`) are
rule-based stand-ins for the Phase 3 and 4 LLM agents; their interfaces and checks stay the same.

## Licence

MIT
