from credit_zero.memo import unsupported_numbers


FACTS = {"applicant_id": "A00001", "loan_amount": 30000.0, "pd": 0.091, "avg_balance": -38.4}


def test_memo_with_only_known_numbers_passes():
    memo = "Applicant A00001 requests RM30,000. PD 9.1%. Balance -RM38."
    assert unsupported_numbers(memo, FACTS) == []


def test_memo_with_invented_number_is_caught():
    memo = "Applicant A00001 requests RM30,000 and earns RM12,500 a month."
    assert unsupported_numbers(memo, FACTS) == ["12500"]
