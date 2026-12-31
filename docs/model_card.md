# Model card: probability of default on Home Credit data

*Version 1.1, 2026-12-31. Numbers come from `reports/model_results.json`
(`scripts/train_real.py`) and `reports/age_ablation.json` (`scripts/age_ablation.py`). All
results are on the held-out test set.*

## Purpose

The model estimates the probability that a loan applicant defaults (PD). The PD feeds an
approve / refer / decline policy. It supports an underwriter and does not make the final decision.

It is a portfolio project. It is **not** suitable for real lending decisions.

## Data

Home Credit Default Risk (Kaggle): 307,511 applicants, 8.1% of whom defaulted. It is real consumer
lending data, but not Malaysian. "Thin-file" means no usable credit bureau record at application
time: 44,021 applicants (14.3%).

Applicants were split once, stratified on the outcome (seed 42):

| Part | Share | Used for |
| --- | --- | --- |
| Train | 70% | Fitting the models |
| Validation, first half | 7.5% | Early stopping (choosing the number of trees) |
| Validation, second half | 7.5% | Fitting the calibration |
| Test | 15% (46,127) | Final results only |

The validation set is cut in two so that the calibration is fitted on applicants that played no
part in choosing the model.

## Features

The final model (c) uses 40 features from three sources:

- **Application form:** income, loan size and ratios, age, employment, education, housing,
  and three external scores (`EXT_SOURCE_1/2/3`)
- **Credit bureau:** number of loans, amounts, debt ratio, overdue history
- **Repayment history on earlier Home Credit loans:** late and short payments

Gender and family status are never model inputs. Records dated after the application are removed.
See `docs/decisions_log.md` for the reasoning.

## Results

AUC and KS measure how well the model ranks risk (higher is better). Brier measures the error of
the probabilities (lower is better).

| Model | Overall AUC / KS / Brier | Thin-file AUC / KS / Brier | With history AUC / KS / Brier |
| --- | --- | --- | --- |
| a. Logistic regression, application | 0.743 / 0.364 / 0.0687 | 0.707 / 0.307 / 0.0815 | 0.748 / 0.374 / 0.0666 |
| b. LightGBM, application | 0.754 / 0.380 / 0.0681 | 0.729 / 0.336 / 0.0800 | 0.757 / 0.388 / 0.0661 |
| **c. LightGBM, all features** | **0.769 / 0.412 / 0.0671** | **0.754 / 0.377 / 0.0787** | **0.771 / 0.417 / 0.0652** |
| d. LightGBM, all except `EXT_SOURCE` | 0.723 / 0.330 / 0.0697 | 0.708 / 0.323 / 0.0816 | 0.724 / 0.331 / 0.0677 |
| e. LightGBM, application + bureau | 0.760 / 0.397 / 0.0677 | 0.730 / 0.341 / 0.0801 | 0.764 / 0.406 / 0.0656 |
| Model c, calibrated | 0.769 / 0.409 / 0.0671 | 0.754 / 0.370 / 0.0786 | 0.771 / 0.413 / 0.0651 |

LightGBM used 352 (b), 357 (c), 315 (d) and 362 (e) boosting rounds.

### What repayment history adds

Model c minus model e, with a 95% interval from 1,000 paired bootstrap rounds:

| Segment | AUC gain | 95% interval |
| --- | --- | --- |
| Overall | +0.009 | +0.006 to +0.012 |
| **Thin-file** | **+0.023** | **+0.014 to +0.033** |
| With history | +0.007 | +0.004 to +0.010 |

Repayment history helps thin-file applicants about three times as much as others. It also narrows
the gap in AUC between the two groups from 0.034 (model e) to 0.017 (model c).

### Dependence on external scores

Removing the external scores costs 0.046 AUC, both overall and for thin-file applicants. They are
also the three most important features. We do not know how these scores are built.

Thin-file applicants depend on them as much as others do, because the scores are not only bureau
scores. Almost all thin-file applicants have `EXT_SOURCE_2`, and it is their most important feature:

| Share with the score | Thin-file | With history |
| --- | --- | --- |
| `EXT_SOURCE_1` | 39% | 44% |
| `EXT_SOURCE_2` | 99.7% | 99.8% |
| `EXT_SOURCE_3` | 3% | 93% |

A lender without a score like `EXT_SOURCE_2` should expect results closer to model d for thin-file
applicants (AUC 0.708, not 0.754).

### Top 15 features (mean absolute SHAP value, model c)

| Feature | Source | Importance |
| --- | --- | --- |
| `EXT_SOURCE_2` | Application (external score) | 0.327 |
| `EXT_SOURCE_3` | Application (external score) | 0.294 |
| `EXT_SOURCE_1` | Application (external score) | 0.195 |
| `credit_to_goods` | Application | 0.138 |
| `employment_years` | Application | 0.137 |
| `bureau_debt_to_credit` | Bureau | 0.133 |
| `inst_late_share_12m` | Installments | 0.104 |
| `NAME_EDUCATION_TYPE` | Application | 0.099 |
| `annuity_to_income` | Application | 0.085 |
| `age_years` | Application | 0.076 |
| `AMT_CREDIT` | Application | 0.068 |
| `owns_car` | Application | 0.056 |
| `bureau_ever_overdue_share` | Bureau | 0.051 |
| `bureau_active_count` | Bureau | 0.050 |
| `bureau_days_since_last_credit` | Bureau | 0.050 |

## Calibration

A calibrated model that predicts 10% should see about 10 in 100 such applicants default.

| Segment | Applicants | Predicted (raw) | Predicted (calibrated) | Actual |
| --- | --- | --- | --- | --- |
| Overall | 46,127 | 8.05% | 8.03% | 8.07% |
| Thin-file | 6,573 | 10.22% | 10.26% | 9.58% |
| With history | 39,554 | 7.68% | 7.66% | 7.82% |

Ten groups from lowest to highest predicted risk, all test applicants:

| Group | Applicants | Predicted | Actual |
| --- | --- | --- | --- |
| 1 | 5,161 | 0.8% | 1.1% |
| 2 | 4,090 | 1.8% | 2.0% |
| 3 | 8,399 | 2.8% | 3.0% |
| 4 | 1,467 | 4.1% | 4.2% |
| 5 | 5,982 | 4.7% | 4.6% |
| 6 | 3,743 | 6.1% | 6.0% |
| 7 | 4,153 | 7.8% | 7.6% |
| 8 | 5,018 | 11.6% | 12.1% |
| 9 | 4,343 | 17.0% | 17.1% |
| 10 | 3,771 | 30.1% | 29.4% |

Group sizes differ because the calibration gives many applicants exactly the same PD.

- The raw model was already well calibrated, so the calibration step changes little.
- Thin-file risk is overestimated by about 0.7 percentage points. This is close to what chance
  alone could produce in a group this size, but it should be monitored, because it would lead to
  slightly too many thin-file declines.

## Fairness check

Example policy: approve if the calibrated PD is below 10%. "Good borrowers approved" is the share
of people who did repay that the policy would have approved.

| Group | Applicants | Actual default rate | Mean PD | Approved | Good borrowers approved |
| --- | --- | --- | --- | --- | --- |
| Women | 30,429 | 7.0% | 7.5% | 75.7% | 78.5% |
| Men | 15,698 | 10.2% | 9.1% | 67.2% | 71.2% |
| Under 30 | 6,720 | 11.0% | 11.4% | 56.0% | 60.2% |
| 30-39 | 12,481 | 9.8% | 9.6% | 65.4% | 69.4% |
| 40-49 | 11,357 | 7.5% | 7.6% | 75.1% | 78.2% |
| 50-59 | 10,171 | 6.5% | 6.1% | 82.1% | 84.2% |
| 60+ | 5,398 | 4.9% | 4.9% | 88.7% | 90.0% |

- **Gender:** men are approved less often and also default more often. The model does not see
  gender, and it slightly overestimates risk for women and underestimates it for men. The approval
  ratio is 0.89, above the common 0.80 rule of thumb.
- **Age:** this is the main concern. Predictions match actual default rates in every band, but
  applicants under 30 are approved at 0.63 times the rate of those aged 60+, below the 0.80 rule
  of thumb. Among people who did repay, 40% of the under-30s would be missed, against 10% of the
  over-60s. The next section tests whether removing age helps.

### Would removing age make the model fairer?

No. We retrained model c without `age_years` (same settings and split, 313 rounds):

| AUC | With age | Without age | Change (95% interval) |
| --- | --- | --- | --- |
| Overall | 0.769 | 0.766 | -0.004 (-0.006 to -0.002) |
| Thin-file | 0.754 | 0.754 | 0.000 (-0.005 to +0.005) |

Each cell shows approved / good borrowers approved. At the same 10% cutoff the model without age
approves fewer people overall (70.2% against 72.8%), so the last column uses the cutoff at which
both models approve 72.8%.

| Group | With age | Without age, 10% cutoff | Without age, equal overall approval |
| --- | --- | --- | --- |
| Women | 75.7% / 78.5% | 73.0% / 75.8% | 75.5% / 78.2% |
| Men | 67.2% / 71.2% | 64.9% / 68.8% | 67.6% / 71.6% |
| Under 30 | 56.0% / 60.2% | 49.0% / 52.9% | 52.5% / 56.5% |
| 30-39 | 65.4% / 69.4% | 65.0% / 69.0% | 67.8% / 71.7% |
| 40-49 | 75.1% / 78.2% | 73.8% / 76.9% | 76.2% / 79.2% |
| 50-59 | 82.1% / 84.2% | 78.3% / 80.4% | 80.7% / 82.8% |
| 60+ | 88.7% / 90.0% | 86.0% / 87.2% | 87.8% / 89.1% |

- **Removing age makes the gap wider.** Under-30s are approved at 0.60 times the rate of over-60s
  at equal overall approval, against 0.63 with age. Their risk is also overestimated: 12.3%
  predicted against 11.0% actual (11.4% with age).
- **A likely reason:** features such as years in employment also reflect age. With age in the
  model, it can tell that a short work history is normal for a young person. Without it, a short
  history just looks risky. We have not tested this explanation directly.
- **The gender gap barely changes.**
- **The age gap is a policy issue as much as a model issue.** The PDs with age match actual default
  rates in every band, so the gap comes from applying one cutoff to groups with different default
  rates. Options such as a smaller limit instead of a decline belong in the policy, not the model.

We therefore keep `age_years`. Whether age may be used at all is a legal and compliance question
that a real lender must answer first.

## Limitations

- **Not Malaysian.** The results show that the method works, not Malaysian default rates.
- **Only approved loans have outcomes.** Applicants who were declined are not in the data, so the
  model may be wrong for people unlike those approved in the past.
- **"Thin-file" is not "no history".** About 95% of these applicants have had Home Credit loans
  before. Only 2,380 applicants (0.8% of all) have neither bureau nor repayment history, too few to
  test the model on reliably. The repayment-history gain does not apply to them. In a new digital
  bank this group could be much larger, and they are who the Phase 3 bank statement agent is for:
  statements can show income and payment behaviour when no credit record exists.
- **Thin-file risk is slightly overestimated** (10.3% predicted, 9.6% actual), so a fixed cutoff
  may decline slightly too many thin-file applicants.
- **Unknown external scores.** We assume they were available at application time and cannot check it.
- **No time dimension.** The split is random, so performance on future applicants is untested.
- **Little tuning, on purpose.** Settings are simple and shared by all LightGBM models.
- **The 10% cutoff is only an example.** The policy simulator will choose the cutoff.
