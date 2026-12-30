import pandas as pd
import pytest

from credit_zero.features.installments import (
    INSTALMENT_KEY,
    build_installment_features,
    combine_part_payments,
)


@pytest.fixture
def payments():
    # Loan 10, instalment 1: paid in two parts, the second one 4 days late.
    # Loan 10, instalment 2: paid early and in full.
    # Loan 11, instalment 1: old, paid on time but short.
    # Loan 11, instalment 2: old, never paid.
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1, 1],
            "SK_ID_PREV": [10, 10, 10, 11, 11],
            "NUM_INSTALMENT_VERSION": [1.0, 1.0, 1.0, 1.0, 1.0],
            "NUM_INSTALMENT_NUMBER": [1, 1, 2, 1, 2],
            "DAYS_INSTALMENT": [-100.0, -100.0, -365.0, -800.0, -770.0],
            "DAYS_ENTRY_PAYMENT": [-101.0, -96.0, -370.0, -800.0, None],
            "AMT_INSTALMENT": [100.0, 100.0, 100.0, 100.0, 100.0],
            "AMT_PAYMENT": [60.0, 40.0, 100.0, 90.0, None],
        }
    )


def test_part_payments_are_combined_to_one_unique_row_per_instalment(payments):
    out = combine_part_payments(payments)

    assert len(out) == 4
    assert not out.duplicated(INSTALMENT_KEY).any()
    assert out["amount_paid"].tolist() == [100, 100, 90, 0]


def test_conflicting_amounts_due_raise_an_error(payments):
    payments.loc[1, "AMT_INSTALMENT"] = 999.0

    with pytest.raises(ValueError, match="different due dates or amounts"):
        combine_part_payments(payments)


def test_applicant_features(payments):
    one = build_installment_features(payments).set_index("SK_ID_CURR").loc[1]

    assert one["inst_count"] == 4
    assert one["inst_loan_count"] == 2
    assert one["inst_late_share"] == 0.5  # the part-paid one and the never-paid one
    assert one["inst_underpaid_share"] == 0.5  # the short one and the never-paid one
    assert one["inst_days_late_mean"] == pytest.approx(4 / 3)  # never-paid is left out
    assert one["inst_days_late_max"] == 4  # early payment counts as 0, not negative
    assert one["inst_late_share_12m"] == 0.5  # day -365 is inside the window
    assert one["has_repayment_history"] == 1


def test_no_recent_instalments_gives_missing_recent_share(payments):
    old = payments[payments["SK_ID_PREV"] == 11]

    assert build_installment_features(old)["inst_late_share_12m"].isna().all()


def test_rows_after_application_are_removed(payments):
    payments.loc[2, "DAYS_ENTRY_PAYMENT"] = 5.0

    assert build_installment_features(payments)["inst_count"].tolist() == [3]
