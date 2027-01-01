# CREDIT-ZERO — notes for Claude Code

## What this project is
A thin-file credit decisioning system for Malaysian digital lenders, built as a portfolio project
for Data Scientist / ML Engineer / AI Engineer roles. Read `README.md` and
`docs/problem_statement.md` before starting any task.

Guiding principle: **predictions are inputs, decisions are the product.** Every model result should
connect to a lending decision (approve / refer / decline) and its business effect.

## Commands
- Install: `uv sync`
- Tests: `uv run pytest`
- Lint: `uv run ruff check src tests scripts`
- Simulated end-to-end demo: `uv run python scripts/run_demo.py`

## Data
- Real data: Home Credit Default Risk (Kaggle) in `data/raw/`
  (`application_train.csv`, `bureau.csv`, `installments_payments.csv`,
  `HomeCredit_columns_description.csv` — read that one with `encoding="latin-1"`).
- `data/` is git-ignored. Never commit data files, never print large slices of raw data.
- Do not use `application_test.csv` (no labels) or anything from the Kaggle leaderboard.
- Amounts in Home Credit are in an unknown currency. Do not label them RM; call them
  "currency units" in outputs.
- Thin-file = applicant has no row in `bureau.csv` (see `docs/decisions_log.md`).

## Structure and conventions
- Reusable code goes in `src/credit_zero/`. Notebooks are for exploration only.
- Every new module gets tests in `tests/` using tiny hand-made DataFrames, not the real files.
- Tests must pass without the real data: CI (`.github/workflows/ci.yml`) has no `data/raw/` files.
- After changing results, run `uv run python scripts/build_demo_real.py` and commit the rebuilt demo
  page before pushing.
- Fixed random seeds. Split once, by applicant, stratified on TARGET:
  70% train / 15% validation / 15% test. The test set is only used for final reporting.
- Only use information available at application time. Watch for leakage.
- Data rules live in `src/credit_zero/data/schemas.py`. If a raw column or feature is added or
  changed, update its rule too. Hard rules stop the build; soft checks only print warnings.
- Strict category checks apply to training only. At scoring time an unknown category must not crash
  the API: refer the applicant, with a reason.
- Commit before running `scripts/train_real.py`, so the run records a commit that matches the code.
- Only `models/registry.py` may import MLflow (a dev dependency). The API loads `models/champion/`
  through `models/champion.py`, which must work without it.
- Report every model metric three ways: overall, thin-file, with history.
- Prefer simple, readable code over clever code. The owner must be able to explain every line
  in an interview.
- Keep the simulated demo pipeline (`simulate.py`, `extract.py`, `memo.py`, `scripts/run_demo.py`)
  working; real-data code lives alongside it, not in place of it.
- Record important choices in `docs/decisions_log.md` (date, decision, why, alternatives).
- Do not chase leaderboard-style AUC. Stop at a solid, calibrated model and spend effort on
  evaluation, decisions and clarity.

## Working style
- Before a multi-file change, explain the plan in a few lines and wait for approval.
- After each step, summarise what changed, what the results mean, and anything surprising.
- Ask before adding new dependencies.
