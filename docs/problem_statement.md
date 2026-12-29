# Problem statement

*Draft v0.1 — edit this into your own words. Items marked [TODO] need your input or Week 1 numbers.*

## 1. The problem

Malaysian lenders struggle to lend to **thin-file** customers: people and micro-businesses with little or no record in CCRIS or CTOS. Gig workers, young adults, hawkers and small shop owners fall into this group.

Without a credit history, a bureau score says almost nothing about them. Lenders fall back on reading bank statements and business documents by hand, which is slow, costly and inconsistent. As a result, good borrowers get declined or wait too long, and some risky ones slip through.

## 2. Who the user is

The **credit team of a Malaysian digital bank or SME lender**:

- **Head of Credit** — sets the risk appetite and the approval cutoffs
- **Underwriter** — reviews individual applications that are referred
- **Model validator / compliance** — checks the model is sound, fair and explainable

## 3. The decision

For each loan application, the system recommends one of:

| Decision | Meaning |
| --- | --- |
| Approve | Lend the requested amount (or a suggested limit) |
| Refer | Send to a human underwriter, possibly with a smaller suggested amount |
| Decline | Do not lend, with plain-language reasons |

A human makes the final call on every refer and decline.

## 4. What success looks like

Success is measured in business terms first, model terms second.

| Type | Metric |
| --- | --- |
| Business | Expected profit at the chosen cutoff, vs a simple rule-based policy |
| Business | Approval rate, overall and for thin-file applicants (inclusion) |
| Business | Expected credit loss |
| Model | AUC / KS, overall and for the thin-file segment |
| Model | Calibration: a predicted 9% PD means about 9 in 100 such borrowers default |
| Model | Stability and fairness across groups |

[TODO] Set target numbers after the baseline model exists (end of Phase 1).

## 5. Constraints

- **Explainability** — every decline must come with reasons a customer and a regulator can understand.
- **Fairness** — no protected attributes as model inputs; outcomes checked across groups.
- **Privacy** — no real personal data in this project; PDPA-style handling documented.
- **Human in the loop** — the system recommends, a person decides.

## 6. Data and its limits

- **Home Credit Default Risk (Kaggle)** — real consumer lending data with many customers who have limited credit history. It is **not Malaysian**, so results show the method, not Malaysian default rates.
- **Synthetic documents (Phase 3)** — generated bank statements and SSM documents with known correct values, used to measure the extraction agent.
- **Selection bias** — outcomes only exist for approved loans; declined applicants have no outcome. Reject inference will be discussed.

First-look numbers from `notebooks/01_first_look.ipynb`:

- Applicants: 307,511
- Overall default rate: 8.1%
- Thin-file applicants (no bureau record): 44,020 (14.3% of all)
- Default rate, thin-file vs with history: 10.1% vs 7.7% (thin-file is about 1.3 times riskier)
- Most thin-file applicants still have repayment history on earlier Home Credit loans; only 2,380 (0.8%) have neither
- The external score EXT_SOURCE_3 is missing for 97% of thin-file applicants (7% for others), so models that lean on it are weakest exactly where this project matters

## 7. Out of scope

- Real customer data or live bank integration
- Loan servicing and collections
- Full fraud detection
- Consumer-facing app
- Regulatory approval (expectations followed in spirit only)
