# Model card: probability of default on Home Credit data

*Version 1, 2026-12-31. Numbers come from `reports/model_results.json`, produced by
`scripts/train_real.py`. All results are on the held-out test set.*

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
  over-60s. `age_years` is a direct input, so its use needs a decision before any real deployment.

## Limitations

- **Not Malaysian.** The results show that the method works, not Malaysian default rates.
- **Only approved loans have outcomes.** Applicants who were declined are not in the data, so the
  model may be wrong for people unlike those approved in the past.
- **"Thin-file" is not "no history".** About 95% of these applicants have repaid Home Credit loans
  before. The repayment-history gain does not apply to true first-time borrowers.
- **Unknown external scores.** We assume they were available at application time and cannot check it.
- **No time dimension.** The split is random, so performance on future applicants is untested.
- **Little tuning, on purpose.** Settings are simple and shared by all LightGBM models.
- **The 10% cutoff is only an example.** The policy simulator will choose the cutoff.
