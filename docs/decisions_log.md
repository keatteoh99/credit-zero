# Decisions log

Record every important choice and why. Interviewers love this, and future-you will too.

| Date | Decision | Why | Alternatives considered |
| --- | --- | --- | --- |
| 2026-12-28 | Use Home Credit Default Risk as the training data | Real lending data with many limited-history customers | LendingClub (mostly prime borrowers), fully synthetic data (no real signal) |
| 2026-12-28 | Define "thin-file" as no record in `bureau.csv` | Simple, transparent, matches "no credit bureau history" | Fewer than N bureau records; no prior Home Credit loans either |
| | | | |
