# Claude Code prompts: Weeks 2–3 on real Home Credit data

Paste one prompt at a time. Review the plan Claude Code proposes, approve it, read the diff,
run the tests, then commit before moving on (`git add -A && git commit -m "..."`).

---

## Prompt 0 — Get oriented

```
Read CLAUDE.md, README.md, docs/problem_statement.md and docs/decisions_log.md.
Then check that data/raw/ contains application_train.csv, bureau.csv,
installments_payments.csv and HomeCredit_columns_description.csv, run `uv sync` and
`uv run pytest`, and tell me in a few lines what the project is and whether everything works.
Don't change any files yet.
```

---

## Prompt 1 — Feature engineering (Week 2)

```
Build the feature table for the real Home Credit data.

Create src/credit_zero/features/ with three modules:

1. application.py — from application_train.csv:
   - age_years (from DAYS_BIRTH), employment_years (DAYS_EMPLOYED; treat 365243 as missing
     and add a flag for it)
   - credit_to_income, annuity_to_income, credit_to_goods, income_per_family_member
   - keep EXT_SOURCE_1/2/3 as they are, plus a count of how many are missing
   - a small set of useful raw columns (contract type, income type,
     education, family status, housing type, region rating, own car / own realty flags)
   - do NOT use CODE_GENDER as a model feature (fairness); keep it only for fairness checks later

2. bureau.py — aggregate bureau.csv per SK_ID_CURR:
   - number of bureau loans, number active, number closed
   - total and mean AMT_CREDIT_SUM, total AMT_CREDIT_SUM_DEBT, debt-to-credit ratio
   - max CREDIT_DAY_OVERDUE, share of loans ever overdue (AMT_CREDIT_MAX_OVERDUE > 0)
   - days since most recent bureau credit (from DAYS_CREDIT)
   - has_bureau flag (applicants with no rows get has_bureau = 0 and missing aggregates)

3. installments.py — aggregate installments_payments.csv per SK_ID_CURR.
   Read only the columns needed, with efficient dtypes, because the file is ~700 MB:
   - number of instalments, number of previous loans (distinct SK_ID_PREV)
   - days_late = DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT (clip at 0); share of instalments
     paid late, mean and max days late
   - underpayment: share of instalments where AMT_PAYMENT < AMT_INSTALMENT
   - the same late-payment share for the most recent 12 months only (DAYS_INSTALMENT >= -365)
   - has_repayment_history flag

Then add src/credit_zero/features/build.py with build_feature_table() that joins all three on
SK_ID_CURR, adds TARGET and is_thin_file, and saves data/processed/features.parquet.
Add a script scripts/build_features.py that runs it and prints: row count, column count,
and the share of missing values for the bureau and installment features, split by thin-file
vs with history.

Write tests for each module with tiny hand-made DataFrames (3–5 rows). Add an entry to
docs/decisions_log.md for: the DAYS_EMPLOYED = 365243 handling, excluding CODE_GENDER,
and the 12-month recent window.

Show me the plan first.
```

---

## Prompt 2 — Risk model on real data (Week 3)

```
Train and evaluate the probability-of-default model on data/processed/features.parquet.

Create src/credit_zero/models/real.py and scripts/train_real.py:

1. Split once by applicant, stratified on TARGET, seed 42: 70% train / 15% valid / 15% test.
   Save the split IDs to data/processed/splits.parquet so every later step uses the same split.

2. Models (compare all on the test set):
   a. Logistic regression baseline on application features only (impute medians, scale).
   b. LightGBM on application features only.
   c. LightGBM on all features (application + bureau + installments).
   d. LightGBM on all features EXCEPT EXT_SOURCE_1/2/3 — to show how much the model depends
      on external scores that thin-file applicants mostly don't have.
   Use early stopping on the validation set. Keep LightGBM settings sensible and simple;
   no big hyperparameter search.

3. Calibrate model c with isotonic regression fitted on the validation set.

4. Report for every model: AUC, KS, Brier — overall, thin-file, with history.
   Also a calibration table (10 bins of predicted vs actual default rate) for the calibrated model,
   and the top 15 features by mean absolute SHAP value, marking which come from bureau,
   installments or application.

5. Fairness check: default rate, mean predicted PD and approval rate at a 10% cutoff,
   split by CODE_GENDER (used only for this check, never as a feature).

Save results to reports/model_results.json and write docs/model_card.md
(purpose, data, features, metrics table, calibration, fairness check, limitations).
Save the trained calibrated model to models/ (git-ignored).

Add tests for the metric functions and the split (no overlap, stratification roughly holds).
Explain what the results mean in plain language when done, especially for thin-file applicants.
Show me the plan first.
```

---

## Prompt 3 — Policy simulator on real data

```
Run the policy simulator on the real test set using the calibrated model saved in models/.

Reuse src/credit_zero/policy/simulator.py. Create scripts/policy_real.py that:

1. Uses AMT_CREDIT as the loan amount (label it "currency units", not RM).
2. Uses the same assumptions as the demo (net margin 8%, LGD 60%) and states them clearly.
3. Sweeps cutoffs from 1% to 40% in 0.5% steps and records approval rate, thin-file approval
   rate, default rate among approved, total profit and total loss.
4. Finds the profit-maximising cutoff and compares it with the break-even PD.
5. Compares against a traditional rule: approve only if has_bureau = 1, max overdue days = 0
   and annuity_to_income < 0.35.
6. Also runs a sensitivity check: the best cutoff and profit when margin is 5%, 8% and 12%,
   and LGD is 45%, 60% and 75%.

Save reports/policy_results.json and a chart reports/profit_by_cutoff.png
(profit vs cutoff, with the traditional rule as a dashed line and the best cutoff marked).
Summarise the trade-off in 5–6 plain sentences a Head of Credit would understand.
Show me the plan first.
```

---

## Prompt 4 — Update the demo with real results

```
Update the demo so it shows the real Home Credit results alongside the simulated walkthrough.

1. Create scripts/build_demo_real.py that reads reports/model_results.json and
   reports/policy_results.json and writes demo/real_results.json.
2. Update demo/index.template.html (and the script that fills it) so the page:
   - leads with the real-data headline numbers (thin-file AUC, profit vs traditional rule,
     thin-file approval rate, dependence on EXT_SOURCE scores)
   - uses the real policy sweep for the cutoff slider
   - shows the real model comparison table, calibration and top features
   - keeps the "Follow one applicant" section, clearly labelled as simulated data, because
     the statement extraction and memo steps need documents Home Credit does not have
   - labels amounts as "currency units" for real data and RM only for the simulated part
3. Rebuild demo/index.html and open it to check it renders without console errors.

Keep the existing look and structure of the page. Show me the plan first.
```

After Prompt 4, attach `demo/index.html` in the Claude chat and ask Claude to update the
CREDIT-ZERO demo page with it.

---

## Good habits while using Claude Code

- Ask "why?" whenever a choice isn't obvious. You'll need to explain it in interviews.
- Run `uv run pytest` yourself after each step.
- Commit after every prompt with a clear message, so your GitHub history tells the story.
- If results look too good (e.g. AUC jumps to 0.95), suspect leakage and ask Claude Code to check.
