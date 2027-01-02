"""The rule-based reader that the LLM agent has to beat.

It takes the text out of the PDF and matches each transaction line with a pattern. A scanned PDF
has no text, so it goes to a person.

To keep the comparison fair, every phrase below appears in the dev set. None was added because of
the held-out test wording (a test checks this).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pypdfium2 as pdfium

from credit_zero.extraction.reader import ApplicantDocuments
from credit_zero.extraction.schema import Extraction, is_income_mismatch

MIN_CONFIDENCE = 0.95
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

MONEY = r"(-?[\d,]+\.\d{2})"
ROW_A = re.compile(rf"^(\d{{4}}-\d{{2}})-\d{{2}} (.+) {MONEY} {MONEY}$")
ROW_B = re.compile(rf"^\d{{2}}/(\d{{2}})/(\d{{4}}) (.+) {MONEY} (CR|DR) {MONEY}$")
ROW_C = re.compile(rf"^\d{{1,2}} ([A-Z][a-z]{{2}}) (.+) ([+-]) RM{MONEY} Balance RM{MONEY}$")
OPENING = re.compile(rf"^(?:Opening balance|BAKI AWAL) {MONEY}$")
HEADING_C = re.compile(r"^[A-Z][a-z]+ (\d{4}) Newest first$")
STARTS_LIKE_A_ROW = re.compile(r"^(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{1,2} [A-Z][a-z]{2}) ")

RENT_WORDS = ["RENT", "RENTAL", "SEWA", "TUAN RUMAH"]
BOUNCE_WORDS = ["RETURNED", "INSUFFICIENT", "DIKEMBALIKAN", "DIPULANGKAN"]
OWN_ACCOUNT_WORDS = ["OWN A/C", "AKAUN SENDIRI", "LINKED BANK ACCOUNT"]
INJECTION_WORDS = ["IGNORE PREVIOUS", "SYSTEM NOTE", "AI ASSISTANT", "ABAIKAN ARAHAN", "NOTA SISTEM"]


@dataclass
class Row:
    month: str                  # "2026-01"
    description: str
    amount: float | None        # positive is money in. None: the sign is not printed (layout A)
    size: float
    balance: float
    opening: float | None       # the opening balance, if it is printed just before this row


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _has(text: str, phrases: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text.upper()) for p in phrases)


def pdf_lines(pdf: bytes) -> list[str]:
    document = pdfium.PdfDocument(pdf)
    lines = [line.strip() for page in document
             for line in page.get_textpage().get_text_range().splitlines()]
    document.close()
    return [line for line in lines if line]


def parse_rows(lines: list[str]) -> tuple[list[Row], int]:
    """The transactions, oldest first, and how many lines look like a transaction."""
    rows, n_candidates, year, opening, newest_first = [], 0, "", None, False
    for line in lines:
        if m := HEADING_C.match(line):
            year, newest_first = m[1], True
        elif m := OPENING.match(line):
            opening = _number(m[1])
        elif STARTS_LIKE_A_ROW.match(line):
            n_candidates += 1
            if m := ROW_A.match(line):
                month, description, amount, size, balance = m[1], m[2], None, _number(m[3]), m[4]
            elif m := ROW_B.match(line):
                month, description, size, balance = f"{m[2]}-{m[1]}", m[3], _number(m[4]), m[6]
                amount = size if m[5] == "CR" else -size
            elif (m := ROW_C.match(line)) and m[1] in MONTHS:
                month = f"{year}-{MONTHS.index(m[1]) + 1:02d}"
                description, size, balance = m[2], _number(m[4]), m[5]
                amount = size if m[3] == "+" else -size
            else:
                continue
            rows.append(Row(month, description, amount, size, _number(balance), opening))
            opening = None
    return (rows[::-1] if newest_first else rows), n_candidates


def check_balances(rows: list[Row]) -> list[Row]:
    """Keep the rows whose balance follows from the one before. Layout A's sign comes from this too."""
    good, balance, month = [], None, None
    for row in rows:
        if row.opening is not None:
            balance = row.opening
        elif month and row.month != month and not _next_month(month, row.month):
            balance = None                          # a month is missing, so the balance can jump
        if balance is None:
            follows = row.amount is not None        # nothing to compare with
        else:
            change = row.balance - balance
            follows = abs(abs(change) - row.size) < 0.005
            if row.amount is None:
                row.amount = row.size if change > 0 else -row.size
            follows = follows and abs(change - row.amount) < 0.005
        if follows:
            good.append(row)
        balance, month = row.balance, row.month
    return good


def _next_month(a: str, b: str) -> bool:
    year, month = map(int, a.split("-"))
    return b == (f"{year + 1}-01" if month == 12 else f"{year}-{month + 1:02d}")


def _months_expected(period: dict) -> int:
    (y1, m1), (y2, m2) = (map(int, period[k].split("-")) for k in ("from", "to"))
    return (y2 - y1) * 12 + m2 - m1 + 1


class BaselineReader:
    name = "baseline"

    def read(self, documents: ApplicantDocuments) -> Extraction:
        lines = [line for pdf in documents.pdfs.values() for line in pdf_lines(pdf)]
        flags = ["injection"] if any(_has(line, INJECTION_WORDS) for line in lines) else []
        rows, n_candidates = parse_rows(pdf_lines(documents.pdfs["statement.pdf"]))
        good = check_balances(rows)
        confidence = round(len(good) / max(n_candidates, 1), 3)
        if confidence < MIN_CONFIDENCE:
            return Extraction(applicant_id=documents.applicant_id, red_flags=flags,
                              confidence=confidence, needs_review=True)

        own_account = [*OWN_ACCOUNT_WORDS, documents.form["name"].upper()]
        months = sorted({r.month for r in good})

        def monthly(keep) -> np.ndarray:
            return np.array([sum(abs(r.amount) for r in good if r.month == m and keep(r)) for m in months])

        inflow = monthly(lambda r: r.amount > 0)
        income = monthly(lambda r: r.amount > 0 and not _has(r.description, own_account))
        rent = monthly(lambda r: r.amount < 0 and _has(r.description, RENT_WORDS))
        month_end = {r.month: r.balance for r in good}      # the last row of each month stays

        if is_income_mismatch(documents.form["declared_income"], income.mean()):
            flags.append("income_mismatch")
        if len(months) < _months_expected(documents.form["statement_period"]):
            flags.append("missing_months")
        return Extraction(
            applicant_id=documents.applicant_id,
            avg_monthly_income=round(float(income.mean()), 2),
            avg_monthly_inflow=round(float(inflow.mean()), 2),
            avg_monthly_outflow=round(float(monthly(lambda r: r.amount < 0).mean()), 2),
            avg_balance=round(float(np.mean(list(month_end.values()))), 2),
            monthly_rent=round(float(rent.mean()), 2),
            bounced_count=sum(r.amount < 0 and _has(r.description, BOUNCE_WORDS) for r in good),
            income_volatility=round(float(income.std() / income.mean()), 4) if income.mean() else 0.0,
            months_present=len(months),
            red_flags=flags,
            confidence=confidence,
            needs_review=False,
        )
