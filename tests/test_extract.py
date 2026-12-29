from credit_zero.extract import extract_statement

LAYOUT_A = """BANK STATEMENT
ACCOUNT HOLDER: APPLICANT A1
PERIOD: 2026-01-01 TO 2026-06-30
DATE | DESCRIPTION | DEBIT | CREDIT | BALANCE
2026-01-01 | SALARY CREDIT |  | 3,000.00 | 3,000.00
2026-01-05 | SEWA RUMAH / RENT | 800.00 |  | 2,200.00
2026-01-09 | RETURNED ITEM - INSUFFICIENT FUNDS | 10.00 |  | 2,190.00
2026-02-01 | SALARY CREDIT |  | 3,000.00 | 5,190.00"""

SCANNED = """e-Statement (scanned copy)
Customer: APPLICANT A2
01.01.26 Salary Credit +RM3000.00 bal RM3000.00"""


def test_reads_layout_a():
    e = extract_statement("A1", LAYOUT_A)
    assert not e.needs_review
    assert e.avg_monthly_inflow == 3000.0
    assert e.monthly_rent == 800.0
    assert e.bounced_count == 1


def test_unreadable_layout_goes_to_human():
    e = extract_statement("A2", SCANNED)
    assert e.needs_review
