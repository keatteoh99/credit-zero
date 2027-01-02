# Model card: probability of default on Home Credit data

*Version 1.2, 2027-01-02, for credit-zero-pd v4. Numbers come from `reports/model_results.json`,
`reports/age_ablation.json` (both from the pipeline) and `reports/monotone_check.json`
(`scripts/monotone_check.py`). All results are on the held-out test set unless stated.*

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

### Direction constraints

With all else equal, in every LightGBM model the PD can only:

- **fall** as `EXT_SOURCE_1`, `EXT_SOURCE_2` or `EXT_SOURCE_3` rises
- **rise** as `inst_late_share`, `inst_late_share_12m`, `inst_days_late_mean`,
  `inst_days_late_max` or `bureau_max_days_overdue` rises

The other features are free. The rules cover known values only: going from a missing score to a low
one can still move the PD either way. See "What the direction constraints change" below.

## Results

AUC and KS measure how well the model ranks risk (higher is better). Brier measures the error of
the probabilities (lower is better).

| Model | Overall AUC / KS / Brier | Thin-file AUC / KS / Brier | With history AUC / KS / Brier |
| --- | --- | --- | --- |
| a. Logistic regression, application | 0.743 / 0.364 / 0.0687 | 0.707 / 0.307 / 0.0815 | 0.748 / 0.374 / 0.0666 |
| b. LightGBM, application | 0.753 / 0.385 / 0.0682 | 0.729 / 0.336 / 0.0801 | 0.756 / 0.392 / 0.0663 |
| **c. LightGBM, all features** | **0.769 / 0.416 / 0.0671** | **0.756 / 0.384 / 0.0784** | **0.771 / 0.418 / 0.0652** |
| d. LightGBM, all except `EXT_SOURCE` | 0.722 / 0.324 / 0.0697 | 0.709 / 0.319 / 0.0814 | 0.723 / 0.326 / 0.0678 |
| e. LightGBM, application + bureau | 0.761 / 0.399 / 0.0677 | 0.729 / 0.336 / 0.0802 | 0.765 / 0.409 / 0.0656 |
| Model c, calibrated | 0.769 / 0.415 / 0.0671 | 0.756 / 0.380 / 0.0784 | 0.771 / 0.418 / 0.0652 |

LightGBM used 263 (b), 424 (c), 380 (d) and 539 (e) boosting rounds.

### What the direction constraints change

Version 3 had no constraints, and sometimes moved the PD the wrong way. We trained model c with and
without them on the same split, in one attempt. The promotion decision used validation data only.

| Model c | Without (v3) | With (v4) | Change (95% interval) |
| --- | --- | --- | --- |
| Validation AUC, overall | 0.772 | 0.773 | +0.001 (-0.001 to +0.003) |
| Validation AUC, thin-file | 0.737 | 0.734 | -0.003 (-0.008 to +0.002) |
| Test AUC, overall | 0.769 | 0.769 | 0.000 (-0.001 to +0.002) |
| Test AUC, thin-file | 0.754 | 0.756 | +0.002 (-0.001 to +0.006) |
| Validation calibration gap, thin-file | 0.26 points | 0.19 points | |

Share of 5,000 applicants (those with a value) whose PD moved the wrong way:

| Change to the applicant | Without (v3) | With (v4) |
| --- | --- | --- |
| `EXT_SOURCE_1` up by 0.05 | 1.1% | 0% |
| `EXT_SOURCE_2` up by 0.05 | 1.5% | 0% |
| `EXT_SOURCE_3` up by 0.05 | 2.6% | 0% |
| `inst_late_share` up by 10 points | 7.1% | 0% |
| `inst_late_share_12m` up by 10 points | 3.3% | 0% |
| `inst_days_late_mean` up by 5 days | 10.8% | 0% |
| `inst_days_late_max` up by 10 days | 2.4% | 0% |
| `bureau_max_days_overdue` up by 30 days | 5.6% | 0% |

- **No measurable accuracy cost.** Every interval for the AUC change includes zero.
- **The PD is easier to defend.** A better score or fewer late days can never count against someone.
- **The policy cutoff moved** from 13.5% to 12.5%. Under the suggested policy about the same share of
  applicants is approved (89.6%, from 89.5%), but more of them get half the loan (11.6%, from 4.1%).

### What repayment history adds

Model c minus model e, with a 95% interval from 1,000 paired bootstrap rounds:

| Segment | AUC gain | 95% interval |
| --- | --- | --- |
| Overall | +0.009 | +0.006 to +0.011 |
| **Thin-file** | **+0.026** | **+0.017 to +0.035** |
| With history | +0.006 | +0.003 to +0.009 |

Repayment history helps thin-file applicants about four times as much as others. It also narrows
the gap in AUC between the two groups from 0.036 (model e) to 0.016 (model c).

### Dependence on external scores

Removing the external scores costs 0.048 AUC overall and 0.046 for thin-file applicants. They are
also the three most important features. We do not know how these scores are built.

Thin-file applicants depend on them as much as others do, because the scores are not only bureau
scores. Almost all thin-file applicants have `EXT_SOURCE_2`, and it is their most important feature:

| Share with the score | Thin-file | With history |
| --- | --- | --- |
| `EXT_SOURCE_1` | 39% | 44% |
| `EXT_SOURCE_2` | 99.7% | 99.8% |
| `EXT_SOURCE_3` | 3% | 93% |

A lender without a score like `EXT_SOURCE_2` should expect results closer to model d for thin-file
applicants (AUC 0.709, not 0.756).

### Top 15 features (mean absolute SHAP value, model c)

| Feature | Source | Importance |
| --- | --- | --- |
| `EXT_SOURCE_2` | Application (external score) | 0.344 |
| `EXT_SOURCE_3` | Application (external score) | 0.320 |
| `EXT_SOURCE_1` | Application (external score) | 0.207 |
| `credit_to_goods` | Application | 0.144 |
| `employment_years` | Application | 0.142 |
| `bureau_debt_to_credit` | Bureau | 0.139 |
| `NAME_EDUCATION_TYPE` | Application | 0.108 |
| `inst_late_share_12m` | Installments | 0.101 |
| `annuity_to_income` | Application | 0.099 |
| `age_years` | Application | 0.082 |
| `AMT_CREDIT` | Application | 0.075 |
| `owns_car` | Application | 0.059 |
| `inst_days_late_mean` | Installments | 0.056 |
| `bureau_ever_overdue_share` | Bureau | 0.050 |
| `bureau_days_since_last_credit` | Bureau | 0.050 |

## Calibration

A calibrated model that predicts 10% should see about 10 in 100 such applicants default.

| Segment | Applicants | Predicted (raw) | Predicted (calibrated) | Actual |
| --- | --- | --- | --- | --- |
| Overall | 46,127 | 8.06% | 8.05% | 8.07% |
| Thin-file | 6,573 | 10.27% | 10.33% | 9.58% |
| With history | 39,554 | 7.69% | 7.68% | 7.82% |

Nine groups from lowest to highest predicted risk, all test applicants:

| Group | Applicants | Predicted | Actual |
| --- | --- | --- | --- |
| 1 | 7,721 | 1.1% | 1.4% |
| 2 | 1,835 | 1.9% | 2.2% |
| 3 | 5,091 | 2.4% | 2.8% |
| 4 | 4,365 | 3.6% | 3.7% |
| 5 | 9,012 | 5.2% | 4.8% |
| 6 | 4,936 | 7.2% | 7.2% |
| 7 | 4,945 | 12.2% | 12.1% |
| 8 | 3,973 | 16.5% | 16.8% |
| 9 | 4,249 | 29.0% | 28.7% |

Groups differ in size, and there are nine instead of ten, because the calibration gives many
applicants exactly the same PD.

- The raw model was already well calibrated, so the calibration step changes little.
- Thin-file risk is overestimated by about 0.8 percentage points. This is close to what chance
  alone could produce in a group this size, but it should be monitored, because it would lead to
  slightly too many thin-file declines.

## Fairness check

Example policy: approve if the calibrated PD is below 10%. "Good borrowers approved" is the share
of people who did repay that the policy would have approved.

| Group | Applicants | Actual default rate | Mean PD | Approved | Good borrowers approved |
| --- | --- | --- | --- | --- | --- |
| Women | 30,429 | 7.0% | 7.5% | 74.4% | 77.3% |
| Men | 15,698 | 10.2% | 9.2% | 66.1% | 70.2% |
| Under 30 | 6,720 | 11.0% | 11.3% | 54.7% | 59.1% |
| 30-39 | 12,481 | 9.8% | 9.6% | 64.3% | 68.3% |
| 40-49 | 11,357 | 7.5% | 7.6% | 73.7% | 76.8% |
| 50-59 | 10,171 | 6.5% | 6.1% | 80.8% | 83.1% |
| 60+ | 5,398 | 4.9% | 4.9% | 87.4% | 88.7% |

- **Gender:** men are approved less often and also default more often. The model does not see
  gender, and it slightly overestimates risk for women and underestimates it for men. The approval
  ratio is 0.89, above the common 0.80 rule of thumb.
- **Age:** this is the main concern. Predictions match actual default rates in every band, but
  applicants under 30 are approved at 0.63 times the rate of those aged 60+, below the 0.80 rule
  of thumb. Among people who did repay, 41% of the under-30s would be missed, against 11% of the
  over-60s. The next section tests whether removing age helps.

### Would removing age make the model fairer?

No. We retrained model c without `age_years` (same settings and split, 237 rounds):

| AUC | With age | Without age | Change (95% interval) |
| --- | --- | --- | --- |
| Overall | 0.769 | 0.766 | -0.004 (-0.006 to -0.002) |
| Thin-file | 0.756 | 0.751 | -0.005 (-0.009 to -0.000) |

Each cell shows approved / good borrowers approved. At the same 10% cutoff the model without age
approves more people overall (74.3% against 71.6%), so the last column uses the cutoff at which
both models approve 71.6%.

| Group | With age | Without age, 10% cutoff | Without age, equal overall approval |
| --- | --- | --- | --- |
| Women | 74.4% / 77.3% | 77.0% / 79.7% | 74.3% / 77.1% |
| Men | 66.1% / 70.2% | 69.2% / 73.0% | 66.2% / 70.2% |
| Under 30 | 54.7% / 59.1% | 54.1% / 58.1% | 50.6% / 54.4% |
| 30-39 | 64.3% / 68.3% | 69.3% / 73.1% | 66.2% / 70.1% |
| 40-49 | 73.7% / 76.8% | 77.8% / 80.8% | 75.3% / 78.4% |
| 50-59 | 80.8% / 83.1% | 82.1% / 84.2% | 79.5% / 81.7% |
| 60+ | 87.4% / 88.7% | 89.2% / 90.5% | 87.4% / 88.8% |

- **Removing age makes the gap wider.** Under-30s are approved at 0.58 times the rate of over-60s
  at equal overall approval, against 0.63 with age. Their risk is also overestimated: 12.4%
  predicted against 11.0% actual (11.3% with age).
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
