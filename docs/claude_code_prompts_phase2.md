# Claude Code prompts: Phase 2 (MLOps)

Goal of the phase: **one command retrains, registers and serves the model.**

Paste one prompt at a time. Approve the plan, read the diff, run `uv run pytest`,
then commit and push before moving on. Each step ends with something that works.

---

## Step 1 — CI (continuous integration)

```
Start Phase 2 with CI.

Add a GitHub Actions workflow (.github/workflows/ci.yml) that runs on every
push and pull request to main:
- checks out the code
- installs uv with the official astral-sh/setup-uv action and Python 3.11
- runs `uv sync --frozen`
- runs `uv run ruff check src tests scripts`
- runs `uv run pytest`

The real data is not in the repo, so every test must pass without data/raw/.
Find any test that reads real files and either make it use small fixtures or
mark it to skip when the data is missing (with a clear reason).

Add a CI status badge at the top of README.md.

Also, if not done yet: add a note to CLAUDE.md that after changing results you
must run scripts/build_demo_real.py before pushing.

Show me the plan first. When done, push, wait for the workflow to finish, and
tell me whether it passed.
```

---

## Step 2 — Data validation

```
Add data validation with Pandera (ask me before adding the dependency).

1. src/credit_zero/data/schemas.py with schemas for:
   - the raw columns we actually use from application_train.csv, bureau.csv
     and installments_payments.csv (types, allowed values, ranges, uniqueness
     of SK_ID_CURR in applications, TARGET only 0/1)
   - the final feature table (one row per applicant, no duplicate IDs, ratios
     non-negative, flags 0/1, expected columns present)
   Keep the rules realistic: use what we learned in Week 2 (e.g. DAYS_EMPLOYED
   365243, negative bureau debts before cleaning).
2. Validate raw inputs at the start of the feature build and the feature table
   at the end. On failure, stop with a clear message naming the column and rule.
3. Tests: one passing case and a few failing cases (wrong type, duplicate ID,
   TARGET = 2, missing column) using tiny DataFrames.
4. Log the validation rules in docs/decisions_log.md.

Show me the plan first. Run the full feature build once to confirm the real
data passes, then commit as "Phase 2: data validation" and push.
```

---

## Step 3 — Experiment tracking and model registry (MLflow)

```
Add MLflow tracking and a model registry (ask me before adding the dependency).

1. Use a local tracking store (sqlite at mlflow.db plus an artifacts folder,
   both git-ignored). No server needed.
2. Update scripts/train_real.py so each run logs:
   - parameters: model type, LightGBM settings, feature list, split seed,
     data row counts
   - metrics: AUC / KS / Brier overall, thin-file and with history, on
     validation and test
   - artifacts: calibration table, top features, model card
   - the calibrated model (with an input example and signature)
3. Register the calibrated model as "credit-zero-pd". Give the current best
   version the alias "champion".
4. Add a simple promotion rule in code: a new version becomes champion only if
   its validation AUC is not lower than the champion's by more than 0.002 and
   its thin-file calibration gap is not worse. Print why it was or wasn't
   promoted.
5. Add a short "How to view experiments" section to README.md
   (`uv run mlflow ui`).
6. Tests for the promotion rule with fake metrics (no MLflow server needed).

Show me the plan first. Run training once, show me the MLflow run summary and
the registered version, then commit as "Phase 2: MLflow tracking and registry"
and push.
```

---

## Step 4 — One-command pipeline

```
Create a one-command pipeline.

1. src/credit_zero/pipeline.py that runs, in order, stopping with a clear
   message if any step fails:
   validate raw data -> build features -> train and evaluate models ->
   run policy simulator -> register model (with the promotion rule) ->
   rebuild the demo page
2. Each step logs how long it took and skips work whose inputs haven't changed
   when run with --resume (simple file timestamps are fine).
3. Entry point: `uv run python -m credit_zero.pipeline` (options: --resume,
   --skip-demo).
4. Keep it plain Python for now (no Prefect); note in the decisions log why,
   and that Prefect could be added later for scheduling.
5. Update README.md: "Reproduce everything" becomes this one command.
6. A test that runs the pipeline end to end on tiny synthetic CSVs in a temp
   folder.

Show me the plan first. Run the full pipeline once on the real data and report
the step timings, then commit as "Phase 2: one-command pipeline" and push.
```

---

## Step 5 — Scoring API in Docker

```
Build a scoring API and package it with Docker.

1. src/credit_zero/api/ with a FastAPI app (ask me before adding fastapi and
   uvicorn):
   - GET /health -> status and model version
   - POST /score -> accepts one applicant's features (Pydantic model with
     types and ranges, missing values allowed where the model allows them)
     and returns: pd, decision (approve / refer / decline, using the inclusive
     referral policy), suggested_limit, top 3 reasons from SHAP in plain
     language, model_version
   - POST /score/batch for up to 1,000 applicants
   - clear 422 errors for invalid input
2. The app loads the "champion" model from the MLflow registry at startup, or
   from an exported model folder when MLflow isn't available (for Docker).
3. Tests with FastAPI's TestClient using a tiny model trained on fixtures, so
   CI doesn't need the real model.
4. A Dockerfile (slim Python base, uv for installs, non-root user, model folder
   copied in) and a short README section:
   docker build -t credit-zero .
   docker run -p 8000:8000 credit-zero
   with an example curl request and response.
5. Add three example applicants (approve, refer, decline) in
   examples/applicants.json, taken from the test set but without TARGET.

Show me the plan first. When done, run the container, score the three examples,
show me the responses, then commit as "Phase 2: scoring API and Docker" and
push.
```

Note: Step 5 needs Docker Desktop on Windows. Install it from docker.com before this step,
and restart your computer after installing.

---

## Phase 2 gate

When all five steps are done, check:
- [ ] Green CI badge on the README
- [ ] `uv run python -m credit_zero.pipeline` rebuilds everything from the raw CSVs
- [ ] `uv run mlflow ui` shows the runs and the registered champion model
- [ ] `docker run -p 8000:8000 credit-zero` serves decisions for the example applicants
