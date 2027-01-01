# CREDIT-ZERO

[![CI](https://github.com/keatteoh99/credit-zero/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/keatteoh99/credit-zero/actions/workflows/ci.yml)

**A thin-file credit decisioning system for Malaysian digital lenders.**

**[Live demo](https://keatteoh99.github.io/credit-zero/demo/)**: real-data results, a cutoff slider and a simulated applicant walkthrough.

CREDIT-ZERO reads loan documents with an AI agent, scores default risk with a calibrated ML model, turns that score into an approve / refer / decline decision with a policy engine, and drafts a credit memo for a human underwriter.

> Predictions are inputs. Decisions are the product.

<!-- headline:start -->
**Headline result:** on real Home Credit data, the model approves the same share of applicants as a traditional rule but earns **67% more profit**, because fewer of its approved loans default (4.7% against 7.8%). It also approves 72% of applicants with no credit bureau record, whom the rule rejects outright. The main downside is that it approves fewer under-30s, which the suggested policy addresses. See [Results](#results) and [Limitations](#limitations).
<!-- headline:end -->

## Why

Many Malaysians (gig workers, young adults, hawkers, micro-SME owners) have little or no credit history. Lenders either decline them or underwrite them slowly by hand. CREDIT-ZERO aims to make those decisions faster, more consistent and explainable. See [`docs/problem_statement.md`](docs/problem_statement.md).

## Status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Framing, data, risk models, policy simulator, demo | Complete |
| 2 | MLOps: pipelines, registry, serving, CI | Complete |
| 3 | Document extraction agent + eval harness | Not started |
| 4 | Credit memo agent + end-to-end integration | Not started |
| 5 | Monitoring, deployment, write-up | Not started |

## Results

<!-- results:start -->
Measured on 46,127 test applicants with credit-zero-pd v3 (commit b6d605d). All cutoffs were chosen on separate validation data.

| Policy | Approved | Thin-file approved | Under-30s approved | Default rate of approved | Profit (million currency units) |
| --- | --- | --- | --- | --- | --- |
| Traditional rule | 80.4% | 0% | 76.8% | 7.8% | 681 |
| Model, best cutoff (13.5%) | 85.3% | 79.4% | 74.3% | 5.2% | 1,112 |
| **Model, equal approval** (headline comparison) | 80.5% | 71.8% | 66.8% | 4.7% | 1,134 |
| Cautious referral | 85.3% | 79.4% | 74.3% | 5.2% | 1,121 |
| **Inclusive referral** (suggested policy) | 89.5% | 85.1% | 81.4% | 5.8% | 1,091 |

The traditional rule needs a bureau record, nothing overdue, and loan repayments under 35% of income. The referral policies offer some applicants a loan of half the size: 13.8% of applicants under cautious referral and 4.1% under inclusive referral. "Thin-file" means no usable credit bureau record.

![Profit by approval cutoff](reports/profit_by_cutoff.png)

- **Repayment history helps thin-file applicants most.** It raises AUC by 0.023 for them (95% interval 0.014 to 0.033), against 0.007 for applicants with bureau history. The final model's AUC is 0.769 overall and 0.754 for thin-file applicants.
- **The model is well calibrated.** It predicts a default rate of 8.0%, and 8.1% actually defaulted.
- **Removing age made the model less fair to young applicants.** With overall approval held equal, under-30 approval fell from 56.0% to 52.5% (tested at a cutoff of 10%). So age stays in the model, and the gap is handled in the policy.
<!-- results:end -->

More detail: [model card](docs/model_card.md), [decisions log](docs/decisions_log.md), and the [live demo](https://keatteoh99.github.io/credit-zero/demo/).

## Limitations

<!-- limitations:start -->
- **Selection bias.** Outcomes exist only for loans Home Credit had already approved, so results on a wider population could be worse.
- **Assumed margin and losses.** Profit assumes a net margin of 8% and a loss on default of 60%. The model beat the rule in all 9 combinations tested, but the amounts change a lot.
- **Currency units, not RM.** Home Credit does not say which currency it used.
- **Not Malaysian data.** The results show that the method works, not Malaysian default rates.
- **Few true first-time borrowers.** Only 0.8% of applicants have neither bureau nor repayment history, so the model is unproven for them.
<!-- limitations:end -->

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
├── demo/                 # interactive results page
├── docs/                 # problem statement, model card, decisions log
├── examples/             # three made-up applicants for the scoring API
├── notebooks/            # exploration only; reusable code goes in src/
├── reports/              # results and charts from the real data
├── scripts/              # commands that run each step
├── src/credit_zero/
│   ├── api/              # scoring API
│   ├── data/             # loading and cleaning
│   ├── features/         # feature engineering
│   ├── models/           # training, calibration, explainability, model registry
│   ├── policy/           # decision rules and policy simulator
│   └── pipeline.py       # runs every step with one command
├── tests/
└── Dockerfile            # the scoring API as a container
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

## Reproduce everything

With the Home Credit files in `data/raw/`, one command rebuilds everything:

```bash
uv run python -m credit_zero.pipeline
```

It validates the raw data, builds the features, trains and registers the model, checks the effect of age, runs the policy simulator, and rebuilds this page's results and the demo page. It stops at the first failure and ends with a summary of each step.

- `--resume` skips steps whose input files and code have not changed.
- `--skip-demo` leaves the demo page alone.

Results always describe the champion model. If a newly trained model is not promoted, the pipeline says so and the published results stay as they are. Each step can also be run on its own from `scripts/`.

## How to view experiments

Every training run is recorded with MLflow on your own computer: settings, metrics, calibration table, top features, model card and the model itself. No server or account is needed.

```bash
uv run mlflow ui    # then open http://127.0.0.1:5000
```

- **Experiments → credit-zero** lists the runs. Select two or more to compare them.
- **Models → credit-zero-pd** lists the registered versions. The one in use has the alias `champion`.

A new version becomes champion only if its validation AUC is at most 0.002 lower than the champion's and its thin-file calibration gap is at most 0.2 percentage points larger. The test set plays no part in this. The champion is also exported to `models/champion/` as plain files that load without MLflow.

The records (`mlflow.db`, `mlruns/`) and `models/` are git-ignored, so a fresh clone starts empty. Our training code turns off MLflow's usage reporting. To turn it off for the viewer as well, set the environment variable `MLFLOW_DISABLE_TELEMETRY=true` first.

## Scoring API

The champion model as a web service: applicant features in, a lending decision out.

**No authentication — local demo only.**

Run the pipeline first, because the image copies in `models/champion/`, which is not in git. Then:

```bash
docker build -t credit-zero .
docker run --rm -p 127.0.0.1:8000:8000 credit-zero    # only reachable from this computer
```

Score the three made-up applicants in [`examples/applicants.json`](examples/applicants.json) (on Windows PowerShell, type `curl.exe`):

```bash
curl http://127.0.0.1:8000/score/batch -H "Content-Type: application/json" -d "@examples/applicants.json"
```

They are approved, referred and declined. This is the answer for the second one, rounded:

```json
{
  "pd": 0.1914,
  "decision": "refer",
  "suggested_limit": 120000.0,
  "reasons": [
    "Share of instalments paid late in the last 12 months: 17% (raised the risk)",
    "No credit bureau record (raised the risk)",
    "External score 1: not available (raised the risk)"
  ],
  "model_version": "credit-zero-pd v3"
}
```

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Status and model version |
| `POST /score` | One applicant |
| `POST /score/batch` | 1 to 1,000 applicants |
| `GET /docs` | Every field, with a form to try it |

- Decisions follow the suggested policy, inclusive referral: a referred applicant is offered half the loan.
- An applicant with a category or value the model never saw in training is referred to a person, with the reason and no PD.
- Invalid input, such as text in a number field, gets a 422 error that names the field.
- The API expects finished features, not raw application data. Callers must compute them exactly as training did; [Phase 4](docs/phase4_todo.md) removes that risk.
## End-to-end demo (simulated data)

Runs the whole flow on 20,000 simulated applicants: statements → extraction → PD model →
calibration → SHAP reasons → policy simulator → decisions → checked credit memos.

```bash
uv run python scripts/run_demo.py   # about 2 minutes; writes demo/demo_data.json
```

The "Follow one simulated applicant" section of `demo/index.html` uses that output. The statement
reader (`src/credit_zero/extract.py`) and memo writer (`src/credit_zero/memo.py`) are
rule-based stand-ins for the Phase 3 and 4 LLM agents; their interfaces and checks stay the same.

## Licence

MIT
