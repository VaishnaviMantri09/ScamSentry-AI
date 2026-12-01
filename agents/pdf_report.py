# In plain words: this file draws the PDF version of the investigation report using the fpdf2 library.
# reporting_agent.pdf_bytes() calls build_pdf() when the user clicks "Download PDF" in the app.
# It reads straight from the Investigation object (not from the Markdown report) and follows the case file on
# screen: verdict, what to do, the marked-up message, the score breakdown, identity checks, network, facts and
# claims, evidence and method. It borrows lookup tables and the word-marking code from ui/ so the PDF and the
# screen agree. Untrusted text goes through _clean() (and _md() in tables that understand bold markers).

"""PDF investigation report in the "Editorial case file" style.

Rendered from the Investigation model (not from the Markdown) so the PDF mirrors the case file: verdict first, then
actions, the marked-up message, the score breakdown, identity checks, network, facts and claims, evidence and method.
Fonts: the same self-hosted Newsreader (variable) and IBM Plex Mono files the app uses, so ₹ and other glyphs render
natively. If the font files are missing, a system font is used instead.
"""
from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import TableBordersLayout
from fpdf.fonts import FontFace

from schemas import Investigation
from utils.helpers import pretty_ts, safe_http_url, truncate

# Where the app's own font files live, plus common system fonts (macOS, Linux, Windows) to fall back on.
# Each system entry is (regular file, bold file).
FONT_DIR = Path(__file__).resolve().parent.parent / "static" / "fonts"
_SYSTEM_FONTS = [
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
]

# Tokens
# Colours as (red, green, blue) from 0 to 255. INK is the main text colour, INK2 and INK3 are lighter, RULE is for
# thin lines and PAPER is the light page colour. TONE maps the tone names used in ui/tokens.py to these colours.
INK, INK2, INK3 = (22, 20, 15), (92, 87, 76), (138, 132, 120)
RULE, FIELD = (213, 210, 203), (140, 133, 121)
ACCENT, CRITICAL, WARN, OK, INFO, PAPER = (200, 54, 31), (142, 31, 18), (135, 90, 0), (46, 106, 59), (45, 92, 136), (244, 241, 234)
TONE = {"critical": CRITICAL, "accent": ACCENT, "warn": WARN, "ok": OK, "info": INFO, "ink": INK, "ink2": INK2, "ink3": INK3}

# Characters stripped before drawing: emoji and other pictographic symbols (with the invisible characters used to
# build emoji), and control characters. _CTRL keeps tab and newline.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u2B00-\u2BFF\u200d]")
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


# Turns any value (None becomes "") into text with those characters removed.
def _clean(text: object) -> str:
    return _CTRL.sub("", _EMOJI.sub("", "" if text is None else str(text)))


# In cells drawn with markdown=True, fpdf2 reads ** as bold, __ as italics and -- as underline. This breaks those
# pairs up (with an invisible zero-width space, or by using one dash) so untrusted text cannot change the styling.
def _md(text: object) -> str:
    """Neutralise fpdf2 markdown markers (** __ --) inside untrusted text before it goes into a markdown cell."""
    return _clean(text).replace("**", "*\u200b*").replace("__", "_\u200b_").replace("--", "–")


# An fpdf2 document set up for this report. It remembers the case ID, chooses fonts, draws the header and footer
# on each page, and has small drawing helpers (labels, lines, paragraphs, status marks, notes, sections, tables).
class _CaseFilePDF(FPDF):
    def __init__(self, case_id: str):
        super().__init__(format="A4")
        self.case_id = case_id
        # Start with Helvetica, a font built into PDF, until register_fonts() loads better ones.
        self.f_serif = self.f_display = self.f_mono = "Helvetica"
        self.brand_fonts = False

    # --- fonts ----------------------------------------------------------- #
    # Loads fonts, trying three options in order and stopping at the first that works:
    # 1) ready-made font files for each weight in static/fonts/pdf, 2) the app's variable font files (one file that
    # holds every weight) with the weight chosen here, 3) a common system font. If all fail, Helvetica stays.
    def register_fonts(self) -> None:
        news, news_i = FONT_DIR / "Newsreader-Variable.ttf", FONT_DIR / "Newsreader-Italic-Variable.ttf"
        mono, mono_m = FONT_DIR / "IBMPlexMono-Regular.ttf", FONT_DIR / "IBMPlexMono-Medium.ttf"
        static = FONT_DIR / "pdf"  # pre-cut weights of the variable font: ~6x faster than instancing per build
        if (static / "Newsreader-Text-Regular.ttf").exists():
            try:
                self.add_font("Serif", "", static / "Newsreader-Text-Regular.ttf")
                self.add_font("Serif", "B", static / "Newsreader-Text-SemiBold.ttf")
                self.add_font("Serif", "I", static / "Newsreader-Text-Italic.ttf")
                self.add_font("Display", "", static / "Newsreader-Display-Medium.ttf")
                self.add_font("Display", "I", static / "Newsreader-Display-MediumItalic.ttf")
                self.add_font("Mono", "", mono)
                self.add_font("Mono", "B", mono_m)
                self.set_fallback_fonts(["Mono"], exact_match=False)
                self.f_serif, self.f_display, self.f_mono, self.brand_fonts = "Serif", "Display", "Mono", True
                return
            except Exception:
                pass
        # Second choice: "wght" sets the weight (boldness) and "opsz" the optical size (14 for text, 72 for headings).
        try:
            self.add_font("Serif", "", news, variations={"wght": 400, "opsz": 14})
            self.add_font("Serif", "B", news, variations={"wght": 600, "opsz": 14})
            self.add_font("Serif", "I", news_i, variations={"wght": 400, "opsz": 14})
            self.add_font("Display", "", news, variations={"wght": 500, "opsz": 72})
            self.add_font("Display", "I", news_i, variations={"wght": 500, "opsz": 72})
            self.add_font("Mono", "", mono)
            self.add_font("Mono", "B", mono_m)
            self.set_fallback_fonts(["Mono"], exact_match=False)  # arrows and symbols Newsreader lacks
            self.f_serif, self.f_display, self.f_mono, self.brand_fonts = "Serif", "Display", "Mono", True
            return
        except Exception:
            pass
        # Last resort: a system font such as Arial or DejaVu Sans for every role. Italic uses the regular file.
        for regular, bold in _SYSTEM_FONTS:
            if Path(regular).exists():
                try:
                    self.add_font("Body", "", regular)
                    self.add_font("Body", "B", bold if Path(bold).exists() else regular)
                    self.add_font("Body", "I", regular)
                    self.f_serif = self.f_display = self.f_mono = "Body"
                    return
                except Exception:
                    continue

    # --- page chrome ----------------------------------------------------- #
    # fpdf2 calls header() at the top of every page. Page 1 has its own masthead, so this small running header
    # (report name on the left, case ID on the right, then a line) appears from page 2 on.
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_y(9)
        self._label("ScamSentry AI · Investigation report", INK2, newline=False)
        self.set_font(self.f_mono, "", 7)
        self.cell(0, 4, self.case_id, align="R", new_x="LMARGIN", new_y="NEXT")
        self._rule(1.5, 5)

    # fpdf2 calls footer() at the bottom of every page: a thin line, the case ID with a short disclaimer, and
    # "Page X of Y". fpdf2 swaps {nb} for the total page count when the file is finished.
    def footer(self) -> None:
        self.set_y(-12)
        self.set_draw_color(*RULE)
        self.set_line_width(0.2)
        self.line(self.l_margin, self.get_y() - 1.5, self.w - self.r_margin, self.get_y() - 1.5)
        self.set_font(self.f_mono, "", 6.8)
        self.set_text_color(*INK2)
        self.cell(0, 4, f"{self.case_id} · Rule-based indicators, not a probability of fraud. Not a legal determination.")
        self.set_x(self.l_margin)
        self.cell(0, 4, f"Page {self.page_no()} of {{nb}}", align="R")

    # --- primitives ------------------------------------------------------ #
    # The usable width of the page between the left and right margins.
    @property
    def width(self) -> float:
        return self.w - self.l_margin - self.r_margin

    # Small, spaced-out capital letters in the mono font, used for labels such as "VERDICT".
    # With newline=False the cursor stays on the same line so more text can follow.
    def _label(self, text: str, color=INK2, newline: bool = True, size: float = 7.2) -> None:
        self.set_font(self.f_mono, "B", size)
        self.set_char_spacing(0.55)
        self.set_text_color(*color)
        if newline:
            self.multi_cell(0, 4, _clean(text).upper(), align="L", new_x="LMARGIN", new_y="NEXT")
        else:
            self.cell(self.get_string_width(_clean(text).upper()) + 2, 4, _clean(text).upper())
        self.set_char_spacing(0)

    # A thin line across the page, with some space before and after it.
    def _rule(self, before: float = 4, after: float = 3, color=RULE, width: float = 0.2) -> None:
        self.ln(before)
        y = self.get_y()
        self.set_draw_color(*color)
        self.set_line_width(width)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(after)

    # A wrapped paragraph. `lh` is the line height and `indent` moves it to the right. Empty text still takes a line.
    def _para(self, text: str, size: float = 10.5, style: str = "", color=INK, lh: float = 5.3, family: str | None = None,
              indent: float = 0) -> None:
        self.set_font(family or self.f_serif, style, size)
        self.set_text_color(*color)
        self.set_x(self.l_margin + indent)
        self.multi_cell(self.width - indent, lh, _clean(text) or " ", align="L", new_x="LMARGIN", new_y="NEXT")

    # A small status shape at (x, y): a filled dot, an empty ring, a triangle or a diamond.
    # These are the same shapes the app uses for each status (see ui/tokens.py).
    def _glyph(self, shape: str, rgb, x: float, y: float, s: float = 2.3) -> None:
        self.set_fill_color(*rgb)
        self.set_draw_color(*rgb)
        self.set_line_width(0.3)
        if shape == "dot":
            self.ellipse(x, y, s, s, style="F")
        elif shape == "ring":
            self.ellipse(x + 0.15, y + 0.15, s - 0.3, s - 0.3, style="D")
        elif shape == "tri":
            self.polygon([(x + s / 2, y), (x + s, y + s), (x, y + s)], style="F")
        else:  # diamond
            self.polygon([(x + s / 2, y), (x + s, y + s / 2), (x + s / 2, y + s), (x, y + s / 2)], style="F")

    # A status line: the shape, then the status word in bold, both in the colour for that tone.
    def _status(self, text: str, tone: str, shape: str, indent: float = 0) -> None:
        x, y = self.l_margin + indent, self.get_y()
        self._glyph(shape, TONE.get(tone, INK2), x, y + 1.05)
        self.set_xy(x + 4, y)
        self.set_font(self.f_mono, "B", 8)
        self.set_text_color(*TONE.get(tone, INK2))
        self.cell(0, 4.6, _clean(text), new_x="LMARGIN", new_y="NEXT")

    # A highlighted note: a coloured label, the text, and a thick coloured bar in the margin to the left of both.
    def _note(self, title: str, body: str, color) -> None:
        y0 = self.get_y()
        self._label(title, color)
        self._para(body, size=9.5, lh=4.8, indent=0)
        self.set_draw_color(*color)
        self.set_line_width(0.8)
        self.line(self.l_margin - 3.5, y0, self.l_margin - 3.5, self.get_y())
        self.ln(2.5)

    # Starts a new section: a line, a small label and a large title. If less than 70 mm of the page is left,
    # it starts a new page first, so a heading is not stranded at the bottom of a page.
    def _section(self, label: str, title: str) -> None:
        if self.get_y() > self.h - 70:
            self.add_page()
        self._rule(7, 3)
        self._label(label)
        self.set_font(self.f_display, "", 17)
        self.set_text_color(*INK)
        self.multi_cell(0, 8, _clean(title), align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(2.5)

    # A table with horizontal lines only; the first row is the heading. Columns listed in `mono_cols` use a small
    # mono font (except in the heading). With markdown=True cells may use **bold**, so untrusted text needs _md().
    def _table(self, rows: list[list[str]], widths: list[float], markdown: bool = False, size: float = 8.6,
               mono_cols: tuple[int, ...] = ()) -> None:
        self.set_font(self.f_serif, "", size)
        self.set_text_color(*INK)
        self.set_draw_color(*RULE)
        self.set_line_width(0.2)
        self.set_fill_color(255, 255, 255)  # earlier shape fills must not leak into table cells
        heading = FontFace(family=self.f_mono, emphasis="B", size_pt=6.8, color=INK2, fill_color=(255, 255, 255))
        with self.table(borders_layout=TableBordersLayout.HORIZONTAL_LINES, col_widths=widths, text_align="LEFT",
                        headings_style=heading, line_height=4.6, padding=(1.6, 2.2, 1.6, 0), markdown=markdown,
                        width=self.width, align="LEFT", v_align="TOP") as table:
            for r_i, row in enumerate(rows):
                tr = table.row()
                for c_i, cell in enumerate(row):
                    style = FontFace(family=self.f_mono, size_pt=7.6, color=INK2) if (r_i and c_i in mono_cols) else None
                    tr.cell(_clean(cell), style=style)
        self.ln(1)


# --------------------------------------------------------------------------- #
# Builds the whole PDF for one case and returns the file as bytes. Sections are drawn top to bottom.
# The ui imports sit inside the function to avoid a circular import (see docs/ARCHITECTURE.md).
def build_pdf(inv: Investigation) -> bytes:
    from ui.components import message_marks, number_indicators  # shared mapping, so PDF marks match the screen
    from ui.tokens import CHECK_STATUS, CONFIDENCE_BARS, INPUT_LABELS, RISK

    e, f, v, r, g = inv.entities, inv.findings, inv.verification, inv.risk, inv.graph
    # Set up the document: fonts, margins and automatic page breaks (in mm), and the title, author and language.
    pdf = _CaseFilePDF(inv.investigation_id)
    pdf.register_fonts()
    pdf.set_margins(20, 18, 20)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_title(f"ScamSentry AI investigation report {inv.investigation_id}")
    pdf.set_author("ScamSentry AI")
    pdf.set_lang("en")
    pdf.add_page()

    # ---- Masthead ------------------------------------------------------- #
    # "ScamSentry AI" in mixed fonts on the left (each piece is measured so the next sits right after it),
    # "INVESTIGATION REPORT" on the right, then a line and the case details.
    pdf.set_y(16)
    pdf.set_text_color(*INK)
    pdf.set_font(pdf.f_serif, "B", 20)
    pdf.cell(pdf.get_string_width("Scam"), 9, "Scam")
    pdf.set_font(pdf.f_display, "I", 20)
    pdf.cell(pdf.get_string_width("Sentry") + 1.5, 9, "Sentry")
    pdf.set_font(pdf.f_mono, "B", 7)
    pdf.set_text_color(*INK2)
    pdf.cell(10, 6, "AI")
    pdf.set_xy(pdf.l_margin, 18)
    pdf.set_font(pdf.f_mono, "B", 7.2)
    pdf.set_char_spacing(0.55)
    pdf.cell(0, 4, "INVESTIGATION REPORT", align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_char_spacing(0)
    pdf._rule(4, 3)
    pdf.set_font(pdf.f_mono, "", 8)
    pdf.set_text_color(*INK2)
    pdf.multi_cell(0, 4.5, _clean(f"{inv.investigation_id} · {pretty_ts(inv.created_at)} · "
                                  f"{INPUT_LABELS.get(inv.input_type, inv.input_type)} · {inv.status}"),
                   align="L", new_x="LMARGIN", new_y="NEXT")

    # ---- Verdict -------------------------------------------------------- #
    # The risk level in large type. Critical Risk is light text on a dark red box; other levels are just coloured.
    # `meaning` is the one-line explanation of the level, shared with the app.
    tone, meaning = RISK.get(r.risk_level, ("info", ""))
    pdf.ln(7)
    pdf._label("Verdict")
    pdf.ln(1)
    pdf.set_font(pdf.f_display, "", 32)
    level = _clean(r.risk_level)
    if tone == "critical":
        w = pdf.get_string_width(level) + 6
        pdf.set_fill_color(*CRITICAL)
        pdf.rect(pdf.l_margin, pdf.get_y(), w, 14, style="F")
        pdf.set_text_color(*PAPER)
        pdf.set_x(pdf.l_margin + 3)
        pdf.cell(w - 6, 14, level, new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_text_color(*TONE[tone])
        pdf.cell(0, 14, level, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf._para(meaning, size=11, color=INK2)
    pdf.ln(1.5)
    # Confidence as three small boxes filled from the left (Low 1, Medium 2, High 3), then the score and the
    # number of indicators.
    bars = CONFIDENCE_BARS.get(r.confidence, 1)
    y0 = pdf.get_y()
    pdf.set_font(pdf.f_mono, "", 8.5)
    pdf.set_text_color(*INK)
    pdf.cell(pdf.get_string_width("Confidence ") + 1, 4.6, "Confidence ")
    bx = pdf.get_x()
    pdf.set_draw_color(*INK)
    pdf.set_line_width(0.25)
    for k in range(3):
        pdf.set_fill_color(*(INK if k < bars else (255, 255, 255)))
        pdf.rect(bx + k * 4.4, y0 + 1.6, 3.6, 1.6, style="DF")
    pdf.set_x(bx + 14)
    n_ind = len(r.risk_indicators)
    pdf.cell(0, 4.6, _clean(f"{r.confidence}  ·  Rule-based score {r.score} / 100  ·  {n_ind} indicator"
                            f"{'s' if n_ind != 1 else ''}"), new_x="LMARGIN", new_y="NEXT")
    # The first recommended action is repeated here as the "First step".
    if r.recommendations:
        pdf._rule(4, 2.5)
        pdf._label("First step")
        pdf._para(r.recommendations[0], size=10.5)
        pdf._rule(2.5, 0)
    # The summary. If an AI model wrote it, the label says "AI interpretation" plus the provider named in brackets
    # in summary_source, and the text is in italics. Otherwise it is labelled "Rule-based summary".
    ai = r.summary_source.startswith("AI")
    pdf.ln(5)
    src = re.search(r"\(([^)]+)\)", r.summary_source)
    pdf._label(("AI interpretation" + (f" · {src.group(1)}" if src else "")) if ai else "Rule-based summary")
    pdf._para(r.summary, size=11.5, style="I" if ai else "", lh=5.8)
    pdf.ln(1.5)
    pdf._para(r.disclaimer, size=8.8, color=INK2, lh=4.4)

    # ---- Notes ---------------------------------------------------------- #
    # Coloured notes when they apply: demo data or no live search, the model being unavailable for this key or
    # region, any problems from the pipeline, and earlier cases that share details (up to five listed).
    pdf.ln(3)
    if f.synthetic_mode:
        pdf._note("Synthetic data", "Items marked SYNTHETIC are not real web findings. They exist only to demonstrate "
                  "the workflow offline.", WARN)
    elif not f.search_available:
        pdf._note("Note", "Live web investigation was unavailable. Results use message content and domain analysis "
                  "only. Absence of web evidence is not proof of fraud.", INFO)
    llm_label = inv.capabilities.get("llm", "")
    if any(k in llm_label.lower() for k in ("region", "credits")):
        pdf._note("Note", "The You.com model was not available for this key or region, so extraction and the summary "
                  "are rule-based. You.com Search and Answer still ran.", INFO)
    for w_ in inv.warnings:
        pdf._note("Problem", w_, ACCENT)
    if f.related_investigations:
        lines = "; ".join(f"{x.investigation_id} ({pretty_ts(x.created_at)}, {x.risk_level or 'n/a'}), matched on "
                          f"{', '.join(x.matched_on)}" for x in f.related_investigations[:5])
        pdf._note("Seen before", f"Details from this message appear in {len(f.related_investigations)} earlier "
                  f"case(s): {lines}.", WARN)

    # ---- What to do now ------------------------------------------------- #
    # Numbered recommended actions: the number in a narrow column, the text indented beside it. A new page is
    # started if less than 30 mm is left.
    pdf._section("What to do now", "Before you reply")
    for i, rec in enumerate(r.recommendations or ["No specific actions for this case."], 1):
        if pdf.get_y() > pdf.h - 30:
            pdf.add_page()
        y = pdf.get_y()
        pdf.set_font(pdf.f_mono, "", 8.5)
        pdf.set_text_color(*INK2)
        pdf.cell(7, 5.3, str(i))
        pdf.set_xy(pdf.l_margin + 7, y)
        pdf._para(rec, size=10.5, indent=7)
        pdf.ln(1.8)

    # ---- The message ---------------------------------------------------- #
    # The submitted message, with the words behind each risk indicator underlined in the accent colour and tagged
    # with small raised numbers. number_indicators() numbers the indicators by weight, and message_marks() finds the
    # exact stretches of text they refer to (the same code the app uses on screen).
    numbered = number_indicators(r)
    by_n = dict(numbered)
    pdf._section("The message", "What we marked")
    pdf._label(f"Submitted text · {INPUT_LABELS.get(inv.input_type, inv.input_type)}")
    pdf.ln(1.5)
    spans = message_marks(inv, numbered)
    text, pos = inv.input_text, 0
    pdf.set_x(pdf.l_margin)
    # For each marked stretch, in order: write the plain text before it, then the marked words, then their
    # indicator numbers as superscript. The rest of the message is written after the loop.
    for sp in spans:
        pdf.set_font(pdf.f_mono, "", 9.2)
        pdf.set_text_color(*INK)
        pdf.write(5, _clean(text[pos:sp["start"]]))
        hit = _clean(text[sp["start"]:sp["end"]])
        pdf.set_font(pdf.f_mono, "U", 9.2)
        first_word = hit.split(" ", 1)[0]
        if pdf.get_string_width(first_word) > pdf.w - pdf.r_margin - pdf.get_x():
            pdf.ln(5)  # keep emails/domains whole instead of splitting them mid-token
        pdf.set_text_color(*ACCENT)
        pdf.write(5, hit)
        pdf.set_font(pdf.f_mono, "B", 6.5)
        pdf.char_vpos = "SUP"
        pdf.write(5, ",".join(str(n) for n in sp["notes"]))
        pdf.char_vpos = "LINE"
        pos = sp["end"]
    pdf.set_font(pdf.f_mono, "", 9.2)
    pdf.set_text_color(*INK)
    pdf.write(5, _clean(text[pos:]))
    pdf.ln(8)
    # A key under the message: each marked number with its indicator name and weight. dict.fromkeys removes
    # repeated numbers but keeps their order.
    noted = list(dict.fromkeys(n for sp in spans for n in sp["notes"]))
    for n in noted:
        ind = by_n[n]
        if pdf.get_y() > pdf.h - 30:
            pdf.add_page()
        pdf.set_font(pdf.f_mono, "B", 8.5)
        pdf.set_text_color(*ACCENT)
        pdf.cell(7, 5, str(n))
        pdf.set_font(pdf.f_serif, "B", 10)
        pdf.set_text_color(*INK)
        pdf.cell(pdf.width - 22, 5, _clean(ind.indicator))
        pdf.set_font(pdf.f_mono, "B", 8.5)
        pdf.set_text_color(*INK2)
        pdf.cell(15, 5, f"+{ind.weight}", align="R", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.6)
    pdf.ln(1)
    pdf._para(f"Marked: {len(noted)} of {len(numbered)} indicators point to specific words in the message."
              if numbered else "No risk indicators point to specific words in this message.", size=8.8, color=INK2)
    pdf.ln(3)
    # A table of the details found in the message ("Not found" when empty), with values in the mono font.
    pdf._label(f"Found in the text · {e.extraction_method}")
    pay = (f"{e.payment_amount or 'Amount not stated'} requested" if e.payment_request else "None requested")
    rows = [["Field", "Value"]] + [[k, val or "Not found"] for k, val in [
        ("Company", e.company_name), ("Recruiter", e.recruiter_name), ("Email", ", ".join(e.email_addresses)),
        ("Phone", ", ".join(e.phone_numbers)), ("Website", ", ".join(e.website_urls)), ("Job title", e.job_title),
        ("Salary", e.salary), ("Payment", pay)]]
    pdf._table(rows, [30, pdf.width - 30], mono_cols=(1,))

    # ---- Why this verdict ----------------------------------------------- #
    # The score breakdown: one row per indicator (plus its weight) and per signal that lowers risk (minus its
    # weight), then the final score. If the plain sum differs from the score, the last row says it was capped.
    pdf._section("Why this verdict", f"{len(numbered)} indicator{'s' if len(numbered) != 1 else ''}, score {r.score}"
                 if numbered else "No indicators")
    if numbered or r.positive_signals:
        rows = [["Weight", "Indicator", "Basis", "Evidence"]]
        for n, ind in numbered:
            rows.append([f"+{ind.weight}", f"**{n}. {_md(ind.indicator)}** ({ind.severity})\n{_md(ind.explanation)}",
                         ind.basis, ", ".join(ind.evidence_ids) or "—"])
        for p in r.positive_signals:
            rows.append([f"−{abs(p.weight)}", f"**{_md(p.indicator)}** (reduces risk)\n{_md(p.explanation)}", p.basis,
                         ", ".join(p.evidence_ids) or "—"])
        raw = sum(i.weight for _, i in numbered) + sum(p.weight for p in r.positive_signals)
        rows.append([str(r.score), "**Rule-based score (0–100)**" + ("" if raw == r.score else f" · sum {raw}, capped"),
                     "", ""])
        pdf._table(rows, [16, pdf.width - 16 - 34 - 18, 34, 18], markdown=True, mono_cols=(2, 3))
    else:
        pdf._para("No risk indicators were identified in the available information.", size=10.5)
    pdf._para("Weights are summed and capped at 0–100. Critical Risk also requires evidence from outside the message. "
              "The score is a rule-based indicator, not a statistically validated probability.", size=8.8, color=INK2)

    # ---- Identity checks ------------------------------------------------ #
    # The section title counts checks by status (for example "2 verified, 1 inconsistent"). Each check then gets
    # its name, a status mark, the explanation and a small basis/evidence line.
    counts = {s: sum(c.status == s for c in v.checks) for s in ("Verified", "Inconsistent", "Unverified")}
    pdf._section("Identity checks", ", ".join(f"{n} {s.lower()}" for s, n in counts.items() if n)
                 or "Nothing could be confirmed")
    for c in v.checks:
        if pdf.get_y() > pdf.h - 40:
            pdf.add_page()
        tone_c, shape = CHECK_STATUS.get(c.status, ("ink2", "ring"))
        pdf.set_font(pdf.f_serif, "B", 10.5)
        pdf.set_text_color(*INK)
        pdf.cell(0, 5.2, _clean(c.label), new_x="LMARGIN", new_y="NEXT")
        pdf._status(c.status, tone_c, shape)
        pdf._para(c.explanation, size=9.8, lh=4.9)
        pdf._para(f"Basis: {c.basis}" + (f" · Evidence {', '.join(c.evidence_ids)}" if c.evidence_ids else ""),
                  size=7.6, color=INK2, family=pdf.f_mono, lh=4.2)
        pdf._rule(2.2, 2.6)
    if v.official_domain:
        pdf._para(f"Independently discoverable official domain: {v.official_domain} (corroborated: "
                  f"{'yes' if v.official_domain_corroborated else 'no'}).", size=9.5, color=INK2)

    # ---- Network -------------------------------------------------------- #
    # Graph totals, then a table of relationships with long entity names shortened to 40 characters.
    st = g.stats
    pdf._section("Network", f"{st.get('nodes', 0)} entities, {st.get('edges', 0)} links")
    pdf._para(f"{st.get('verified', 0)} verified · {st.get('claimed', 0)} claimed · {st.get('suspected', 0)} suspected. "
              "The interactive graph is in the app and in the Graph HTML download.", size=9.5, color=INK2)
    pdf.ln(1.5)
    if g.edges:
        labels = {n.id: n.label for n in g.nodes}
        rows = [["From", "Relationship", "To", "Status", "Evidence"]] + [
            [truncate(labels.get(ed.source, ed.source), 40), ed.label, truncate(labels.get(ed.target, ed.target), 40),
             ed.status, ", ".join(ed.evidence_ids) or "—"] for ed in g.edges]
        pdf._table(rows, [44, 36, 44, 22, pdf.width - 146], mono_cols=(3, 4), size=8.2)

    # ---- Facts and claims ----------------------------------------------- #
    # The four lists from reporting_agent.classify_facts(), each item with a short dash drawn in the margin.
    # Interpretations are set in italics.
    fc = inv.facts
    pdf._section("Facts and claims", "Kept apart")
    for title, items, style in (("Verified facts", fc.verified_facts, ""), ("Sender's claims", fc.unverified_claims, ""),
                                ("Interpretations", fc.ai_interpretations, "I"),
                                ("Missing information", fc.missing_information, "")):
        if pdf.get_y() > pdf.h - 40:
            pdf.add_page()
        pdf._label(title)
        for item in items or ["None."]:
            y = pdf.get_y()
            pdf.set_draw_color(*INK2)
            pdf.set_line_width(0.25)
            pdf.line(pdf.l_margin, y + 2.7, pdf.l_margin + 2, y + 2.7)
            pdf._para(item, size=9.8, style=style, lh=4.9, indent=5)
            pdf.ln(0.8)
        pdf.ln(2.5)

    # ---- Evidence ------------------------------------------------------- #
    # First the optional AI Answer brief (in italics, with its cited sources), then one block per web source.
    pdf._section("Evidence", f"{len(f.evidence)} source{'s' if len(f.evidence) != 1 else ''}" if f.evidence
                 else "No web sources")
    if f.ai_brief and f.ai_brief.answer:
        pdf._label(f"AI interpretation · {f.ai_brief.provider}")
        pdf._para(f"Asked: {f.ai_brief.query}", size=7.8, color=INK2, family=pdf.f_mono, lh=4.2)
        pdf.ln(1)
        pdf._para(f.ai_brief.answer, size=10.2, style="I", lh=5.1)
        pdf._para(f"Cited sources: {', '.join(f.ai_brief.evidence_ids) or 'none'}. This is an AI interpretation of the "
                  "cited sources; it does not change the rule-based score.", size=8.6, color=INK2)
        pdf._rule(3, 3)
    if not f.evidence:
        pdf._para("No external evidence was collected." if not f.search_available else
                  "The searches returned no results. Absence of information is not evidence of fraud.", size=10)
    # Each source: its ID, the title (a clickable link only for http/https addresses), a details line, the address
    # and a shortened snippet with a grey bar beside it.
    for x in f.evidence:
        if pdf.get_y() > pdf.h - 45:
            pdf.add_page()
        url = safe_http_url(x.url)
        pdf.set_font(pdf.f_mono, "B", 8.5)
        pdf.set_text_color(*INK2)
        pdf.write(5.2, f"{x.id}   ")
        pdf.set_font(pdf.f_serif, "BU" if url else "B", 10.5)
        pdf.set_text_color(*INK)
        pdf.write(5.2, _clean(x.title), link=url or "")
        pdf.ln(6)
        # Details line: warnings first (demo data, scam words), then site, purpose, time, relevance and reliability.
        # It is in the accent colour if the source mentions scam terms, or the warning colour for demo data.
        flags = (["SYNTHETIC: NOT A REAL SOURCE"] if x.is_synthetic else []) + \
                (["Mentions scam or fraud terms"] if x.scam_signal else [])
        meta = " · ".join(p for p in flags + [x.source_domain or x.provider, x.query_purpose, pretty_ts(x.retrieved_at),
                                              f"Relevance {x.relevance}", f"Reliability {x.reliability}"] if p)
        pdf._para(meta, size=7.4, color=ACCENT if x.scam_signal else (WARN if x.is_synthetic else INK2),
                  family=pdf.f_mono, lh=4)
        if url:
            pdf._para(url, size=7.2, color=INK2, family=pdf.f_mono, lh=3.9)
        if x.snippet:
            y0 = pdf.get_y() + 1
            pdf.set_y(y0)
            pdf._para(truncate(x.snippet, 420), size=8.4, family=pdf.f_mono, lh=4.4, indent=4)
            pdf.set_draw_color(*RULE)
            pdf.set_line_width(0.6)
            pdf.line(pdf.l_margin + 0.5, y0, pdf.l_margin + 0.5, pdf.get_y())
        pdf._rule(2.5, 3)
    # A table of the searches that were run, then each domain checked with its registration details and warning signs.
    if f.queries:
        pdf._label("Search log")
        rows = [["Purpose", "Query", "Status", "Results"]] + [
            [q.purpose, truncate(q.query, 90), q.status, str(q.result_count)] for q in f.queries]
        pdf._table(rows, [38, pdf.width - 38 - 22 - 16, 22, 16], mono_cols=(1, 2, 3), size=8)
    if f.domain_reports:
        pdf.ln(2)
        pdf._label("Domains")
        for rep in f.domain_reports:
            reg = (f"registered {rep.registration_date} ({rep.age_days} days ago)" if rep.registration_date
                   else (rep.rdap_message or "registration data not available"))
            pdf._para(f"{rep.domain} · role: {rep.role}{' · free email provider' if rep.is_free_email_provider else ''}"
                      f" · {reg}", size=8, family=pdf.f_mono, lh=4.3)
            for flag in rep.lexical_flags:
                pdf._para(f"– {flag}", size=9.2, lh=4.6, indent=4)
            pdf.ln(1.5)
        pdf._para("Domains are analysed as text and through the public RDAP registry. Submitted links are never "
                  "visited.", size=8.6, color=INK2)

    # ---- Method --------------------------------------------------------- #
    # How the verdict was reached: the scoring method, the thresholds for each level, which services were used,
    # and a closing disclaimer. pdf.output() produces the finished file.
    pdf._section("Method", "How this verdict was reached")
    pdf._para(r.methodology, size=9.6, lh=4.9)
    pdf.ln(1.5)
    pdf._para("Levels: Critical Risk needs a score of 70 or more and a high-severity indicator from a source outside "
              "the message; High Risk 40 or more; Moderate Risk 20 or more; Low Risk under 20; Insufficient Evidence "
              "when nothing was found to judge either way.", size=9.6, lh=4.9)
    pdf.ln(1.5)
    caps = inv.capabilities
    pdf._para(f"Model: {caps.get('llm', 'n/a')} · Search: {caps.get('search', 'n/a')} · Cited answer: "
              f"{caps.get('answer', 'n/a')}", size=7.8, color=INK2, family=pdf.f_mono, lh=4.2)
    pdf.ln(2)
    pdf._para("Generated by ScamSentry AI. External web content is treated as untrusted data and quoted, not endorsed. "
              "This report does not accuse any person or organisation of fraud.", size=8.6, color=INK2)
    return bytes(pdf.output())
