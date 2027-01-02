"""Draw an applicant's documents as PDFs.

Layouts A, B and C are PDFs with real text. Layout D turns a finished PDF into page images with a
slight rotation, blur and noise, like a scanned copy, so it has no text to copy out.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from credit_zero.documents import wording as w
from credit_zero.documents.transactions import Applicant, Month, Transaction

WIDTH, HEIGHT = A4
LEFT, RIGHT, BOTTOM = 45, WIDTH - 45, 70
GREY = HexColor("#555555")
SCAN_DPI = 150


def money(sen: int) -> str:
    return f"{sen / 100:,.2f}"


class Page:
    """A reportlab canvas that remembers how far down the page it is."""

    def __init__(self, title: str):
        self.buffer = BytesIO()
        # invariant: leave out the creation time, so the same seed gives the same file
        self.canvas = Canvas(self.buffer, pagesize=A4, invariant=1)
        self.canvas.setTitle(title)
        self.y = HEIGHT - 50
        self.number = 1

    def text(self, x: float, text: str, size: float = 9, bold: bool = False, color=black,
             right: bool = False, font: str = "Helvetica") -> None:
        self.canvas.setFont(font + ("-Bold" if bold else ""), size)
        self.canvas.setFillColor(color)
        (self.canvas.drawRightString if right else self.canvas.drawString)(x, self.y, text)

    def line(self, color=GREY) -> None:
        self.canvas.setStrokeColor(color)
        self.canvas.setLineWidth(0.5)
        self.canvas.line(LEFT, self.y, RIGHT, self.y)

    def wrapped(self, x: float, text: str, width: float, size: float, color=black) -> None:
        """Small text over as many lines as it needs, moving down one line each time."""
        for part in simpleSplit(text, "Helvetica", size, width):
            self.text(x, part, size, color=color)
            self.y -= size + 3

    def finish_page(self) -> None:
        self.canvas.setFont("Helvetica", 7)
        self.canvas.setFillColor(GREY)
        self.canvas.drawString(LEFT, 35, w.FOOTER)
        self.canvas.drawRightString(RIGHT, 35, f"Page {self.number}")
        self.canvas.showPage()
        self.number += 1
        self.y = HEIGHT - 50

    def save(self) -> bytes:
        self.canvas.save()
        return self.buffer.getvalue()


def _header_a(p: Page, a: Applicant, m: Month) -> None:
    year, month = m.month.split("-")
    p.canvas.setFillColor(HexColor("#0b6e69"))
    p.canvas.rect(0, HEIGHT - 75, WIDTH, 75, stroke=0, fill=1)
    p.text(LEFT, w.BANKS["A"], 17, bold=True, color=white)
    p.text(RIGHT, "Account statement", 11, color=white, right=True)
    p.y -= 50
    p.text(LEFT, f"Account holder: {a.name}")
    p.text(RIGHT, f"Statement month: {w.MONTH_NAMES[int(month) - 1]} {year}", right=True)
    p.y -= 14
    p.text(LEFT, f"Account number: {a.account_number}")
    p.y -= 28
    for x, label, right in [(LEFT, "Date", False), (110, "Description", False),
                            (395, "Money out", True), (470, "Money in", True), (RIGHT, "Balance", True)]:
        p.text(x, label, bold=True, right=right)
    p.y -= 6
    p.line()
    p.y -= 14


def _row_a(p: Page, m: Month, t: Transaction) -> None:
    p.text(LEFT, f"{m.month}-{t.day:02d}")
    p.text(110, t.description)
    p.text(470 if t.amount > 0 else 395, money(abs(t.amount)), right=True)
    p.text(RIGHT, money(t.balance), right=True)


def _header_b(p: Page, a: Applicant, m: Month) -> None:
    year, month = m.month.split("-")
    p.text(LEFT, w.BANKS["B"].upper(), 14, bold=True, font="Courier")
    p.y -= 16
    p.text(LEFT, "PENYATA AKAUN / STATEMENT OF ACCOUNT", 10, font="Courier")
    p.y -= 22
    for label, value in [("NAMA", a.name.upper()), ("NO. AKAUN", a.account_number),
                         ("BULAN", f"{w.MONTH_NAMES_MALAY[int(month) - 1].upper()} {year}")]:
        p.text(LEFT, f"{label:<10}: {value}", font="Courier")
        p.y -= 13
    p.y -= 6
    p.line(black)
    p.y -= 12
    for x, label, right in [(LEFT, "TARIKH", False), (115, "KETERANGAN", False),
                            (430, "AMAUN (RM)", True), (RIGHT, "BAKI (RM)", True)]:
        p.text(x, label, bold=True, right=right, font="Courier")
    p.y -= 6
    p.line(black)
    p.y -= 13


def _row_b(p: Page, m: Month, t: Transaction) -> None:
    year, month = m.month.split("-")
    p.text(LEFT, f"{t.day:02d}/{month}/{year}", font="Courier")
    p.text(115, t.description, font="Courier")
    p.text(430, money(abs(t.amount)), right=True, font="Courier")
    p.text(437, "CR" if t.amount > 0 else "DR", font="Courier")
    p.text(RIGHT, money(t.balance), right=True, font="Courier")


def _header_c(p: Page, a: Applicant, m: Month) -> None:
    year, month = m.month.split("-")
    p.text(LEFT, w.BANKS["C"], 18, bold=True, color=HexColor("#6b2fa0"))
    p.y -= 17
    p.text(LEFT, f"Transaction history | {a.name} | Wallet ID {a.account_number}", color=GREY)
    p.y -= 30
    p.text(LEFT, f"{w.MONTH_NAMES[int(month) - 1]} {year}", 12, bold=True)
    p.text(RIGHT, "Newest first", 8, color=GREY, right=True)
    p.y -= 8
    p.line()
    p.y -= 15


def _row_c(p: Page, m: Month, t: Transaction) -> None:
    month = w.MONTH_NAMES[int(m.month[5:]) - 1][:3]
    p.text(LEFT, f"{t.day} {month}", color=GREY)
    p.text(95, t.description)
    p.text(430, f"{'+' if t.amount > 0 else '-'} RM{money(abs(t.amount))}", bold=True, right=True)
    p.text(RIGHT, f"Balance RM{money(t.balance)}", 8, color=GREY, right=True)


DESIGNS = {"A": (_header_a, _row_a, 110), "B": (_header_b, _row_b, 115), "C": (_header_c, _row_c, 95)}
OPENING = {"A": "Opening balance", "B": "BAKI AWAL"}
CLOSING = {"A": [("Total money out", -1), ("Total money in", 1), ("Closing balance", 0)],
           "B": [("JUMLAH DEBIT", -1), ("JUMLAH KREDIT", 1), ("BAKI AKHIR", 0)]}


def render_statement(a: Applicant) -> bytes:
    """One PDF for the whole statement. Each month starts on a new page."""
    design = a.case.design
    header, draw_row, note_x = DESIGNS[design]
    font = "Courier" if design == "B" else "Helvetica"
    p = Page("Statement")
    # An e-wallet export lists the newest transaction first and prints no totals.
    newest_first = design == "C"

    for m in reversed(a.months) if newest_first else a.months:
        header(p, a, m)
        if design in OPENING:
            p.text(note_x, OPENING[design], font=font)
            p.text(RIGHT, money(m.opening), right=True, font=font)
            p.y -= 17
        for t in reversed(m.transactions) if newest_first else m.transactions:
            if p.y < BOTTOM + 30:
                p.finish_page()
                header(p, a, m)
            draw_row(p, m, t)
            if t.note:
                p.y -= 11
                p.wrapped(note_x, t.note, 300, 8, GREY)
                p.y -= 6
            else:
                p.y -= 17
        if p.y < BOTTOM + 80:
            p.finish_page()
            header(p, a, m)
        p.line()
        p.y -= 16
        for label, sign in CLOSING.get(design, []):
            p.text(note_x, label, bold=True, font=font)
            p.text(RIGHT, money(m.total(sign) if sign else m.closing), bold=True, right=True, font=font)
            p.y -= 14
        if m.note:
            p.y -= 6
            p.wrapped(LEFT, m.note, RIGHT - LEFT, 8)
        p.finish_page()
    return p.save()


def render_registration(a: Applicant) -> bytes:
    """A one-page business registration. The form is invented and copies no agency's design."""
    b = a.business
    p = Page("Business registration")
    p.y -= 30
    for text, size in [("PENDAFTARAN PERNIAGAAN (CONTOH)", 16), ("Business registration (sample form)", 11)]:
        p.text((WIDTH - stringWidth(text, "Helvetica-Bold", size)) / 2, text, size, bold=True)
        p.y -= 22
    p.y -= 14
    p.line()
    p.y -= 30
    for label, value in [
        ("Nama perniagaan / Business name", b["business_name"]),
        ("No. pendaftaran / Registration number", b["registration_number"]),
        ("Pemilik / Owner", b["owner"]),
        ("Jenis perniagaan / Business activity", b["activity"]),
        ("Tarikh mula / Start date", b["start_date"]),
        ("Tarikh tamat / Expiry date", b["expiry_date"]),
        ("Alamat / Address", b["address"]),
    ]:
        p.text(LEFT, label, color=GREY)
        p.text(270, value, 10, bold=True)
        p.y -= 28
    p.finish_page()
    return p.save()


def scan(pdf: bytes, rng: np.random.Generator) -> bytes:
    """Turn every page into a slightly rotated, blurred, noisy grey image."""
    document = pdfium.PdfDocument(pdf)
    out = Page("Scan")
    for page in document:
        image = page.render(scale=SCAN_DPI / 72).to_pil().convert("L")
        angle = rng.uniform(0.3, 1.5) * rng.choice([-1, 1])
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.0)))
        pixels = np.asarray(image, dtype=float) * 0.95 + rng.normal(0, rng.uniform(6, 12), image.size[::-1])
        jpeg = BytesIO()
        Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(jpeg, "JPEG", quality=55)
        jpeg.seek(0)
        out.canvas.drawImage(ImageReader(jpeg), 0, 0, WIDTH, HEIGHT)
        out.canvas.showPage()
    document.close()
    return out.save()


def render_documents(a: Applicant, rng: np.random.Generator) -> dict[str, bytes]:
    """Every PDF for one applicant, by file name."""
    files = {"statement.pdf": render_statement(a)}
    if a.business:
        files["business_registration.pdf"] = render_registration(a)
    if a.case.layout == "D":
        files = {name: scan(pdf, rng) for name, pdf in files.items()}
    return files
