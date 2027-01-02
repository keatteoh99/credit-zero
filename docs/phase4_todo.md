# Phase 4 to-do

- [ ] **Add an API endpoint that accepts raw application data.** Today `/score` takes finished
  features, so the caller must compute them exactly as training did. If they differ (training-serving
  skew), the PD is wrong and nothing fails. The new endpoint should take the raw application, bureau
  and instalment records and run the same code as training (`src/credit_zero/features/`).
  Test: score some applicants from raw data and from the feature table, and check the PDs are equal.

## Backlog (any time)

- [ ] **Calibration experiment** — isotonic creates tied PDs, so small cutoff moves shift whole groups
  (v4: thin-file full approval 79.4% → 68.5%). Compare isotonic vs Platt/sigmoid calibration, decide
  on validation only with the existing promotion rules.
