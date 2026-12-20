"""Render A4 research reports in memory using ReportLab."""

import os
import re

from functools import lru_cache
from io import BytesIO
from itertools import groupby
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit
from xml.sax.saxutils import escape, quoteattr

import pymupdf
from app.ingestion.image_processor import pdf_lock
import reportlab
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont, TTFError
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate

from app.reports.builder import report_sections
from app.reports.math_text import pdf_math_text
from app.reports.models import ResearchReport
from app.utils.logger import get_logger


logger = get_logger(__name__)
NAVY = colors.HexColor("#14304A")
TEAL = colors.HexColor("#006E70")
MARGIN = 50
_RENDER_LOCK = RLock()


@lru_cache(maxsize=1)
def _fonts() -> tuple[str, ...]:
    """Prefer system fonts and keep ReportLab's bundled Vera as a baseline."""

    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    dejavu = Path("/usr/share/fonts/truetype/dejavu")
    bundled = Path(reportlab.__file__).parent / "fonts"
    families = [
        (windows / "segoeui.ttf", windows / "segoeuib.ttf"),
        (dejavu / "DejaVuSans.ttf", dejavu / "DejaVuSans-Bold.ttf"),
        (bundled / "Vera.ttf", bundled / "VeraBd.ttf")
    ]
    for regular, bold in families:
        if regular.is_file() and bold.is_file():
            pdfmetrics.registerFont(TTFont("NexoraBody", str(regular)))
            pdfmetrics.registerFont(TTFont("NexoraBold", str(bold)))
            break
    else:
        raise RuntimeError("No usable report font family found.")

    names = ["NexoraBody"]
    for path in (windows / "seguisym.ttf", windows / "msyh.ttc",
                 windows / "msgothic.ttc", dejavu / "DejaVuSans.ttf"):
        if path.is_file() and path != regular:
            name = f"NexoraFallback{len(names)}"
            try:
                pdfmetrics.registerFont(TTFont(name, str(path)))
            except (OSError, TTFError):
                logger.warning("Unable to load report font %s", path.name)
                continue
            names.append(name)
    return tuple(names)


@lru_cache(maxsize=8192)
def _font_for(char: str, bold: bool) -> str | None:
    # Avoid broken surrogate mappings and unshaped complex scripts.
    code = ord(char)
    if code > 0xFFFF or 0x0590 <= code <= 0x0DFF or not char.isprintable():
        return None
    names = _fonts()
    if bold:
        names = ("NexoraBold", *names)
    for name in names:
        if pdfmetrics.getFont(name).face.charToGlyph.get(code):
            return name
    return None


def _text(value: str, bold: bool = False) -> str:
    """Escape all supplied text before adding trusted ReportLab markup."""

    parts = []
    for font, chars in groupby(value.expandtabs(), lambda c: _font_for(c, bold)):
        if font is None:
            parts.extend(
                "<br/>" if c == "\n" else f"[U+{ord(c):04X}]" for c in chars
            )
        else:
            parts.append(f'<font name="{font}">{escape("".join(chars))}</font>')
    return "".join(parts)


def _inline(line: str) -> str:
    pieces = re.split(r"\*\*([^*]+)\*\*", line)
    return "".join(_text(piece, index % 2 == 1) for index, piece in enumerate(pieces))


def _reference(entry: str, urls: set[str]) -> str:
    """Link only recorded HTTP(S) sources, never arbitrary HTML or file paths."""

    url = entry.rsplit(" — ", 1)[-1]
    if url in urls and not any(c.isspace() or not c.isprintable() for c in url):
        try:
            parsed = urlsplit(url)
            if parsed.scheme in {"http", "https"} and parsed.hostname:
                return (
                    _text(entry[:-len(url)])
                    + f'<link href={quoteattr(url)} color="#006E70">'
                    + _text(url) + "</link>"
                )
        except ValueError:
            pass
    return _text(entry)


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


def _findings(answer: str, body: ParagraphStyle, width: float):
    """Interpret a limited Markdown subset without parsing user-supplied HTML."""

    subhead = ParagraphStyle(
        "Subheading", parent=body, fontSize=12, leading=16, spaceBefore=5
    )
    item = ParagraphStyle("List", parent=body, leftIndent=14, firstLineIndent=-10)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9, leading=12, spaceAfter=0)
    lines = [line.strip() for line in answer.splitlines()]
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line:
            continue

        if "|" in line and index < len(lines):
            header = _cells(line)
            separator = _cells(lines[index])
            if (
                2 <= len(header) <= 6
                and len(separator) == len(header)
                and all(re.fullmatch(r":?-{3,}:?", part) for part in separator)
            ):
                rows = [[Paragraph(_text(part, True), cell) for part in header]]
                index += 1
                while index < len(lines) and "|" in lines[index]:
                    values = _cells(lines[index])
                    if len(values) != len(header):
                        break
                    rows.append([Paragraph(_inline(part), cell) for part in values])
                    index += 1
                yield LongTable(
                    rows, colWidths=[width / len(header)] * len(header),
                    repeatRows=1, splitInRow=1, spaceAfter=8,
                    style=[
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EEEE")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8CDDA")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP")
                    ]
                )
                continue

        heading = re.match(r"^#{1,6}\s+(.+)", line)
        if heading:
            yield Paragraph(_text(heading[1].replace("**", ""), True), subhead)
        elif re.match(r"^(?:[-*+]|\d+[.)])\s+", line):
            yield Paragraph(_inline(re.sub(r"^[-*+]\s+", "• ", line)), item)
        else:
            yield Paragraph(_inline(line), body)


@lru_cache(maxsize=1)
def _logo() -> ImageReader:
    path = Path(__file__).resolve().parents[2] / "shared" / "nexora.svg"
    source = path.read_bytes()
    with pdf_lock, pymupdf.open(stream=source, filetype="svg") as svg:
        pixmap = svg[0].get_pixmap(alpha=True)
        return ImageReader(BytesIO(pixmap.tobytes("png")))


def _page(canvas, document) -> None:
    canvas.saveState()
    right = A4[0] - MARGIN
    canvas.setFillColor(TEAL)
    canvas.setFont("NexoraBold", 11)
    canvas.drawImage(_logo(), MARGIN, A4[1] - 42, 19, 19, mask="auto")
    canvas.drawString(MARGIN + 25, A4[1] - 37, "NEXORA")
    canvas.setStrokeColor(TEAL)
    canvas.line(MARGIN, A4[1] - 47, right, A4[1] - 47)
    canvas.setFillColor(NAVY)
    canvas.setFont("NexoraBody", 9)
    canvas.drawString(MARGIN, 32, "NEXORA Research Report")
    canvas.drawRightString(right, 32, f"Page {document.page}")
    canvas.restoreState()


def export_pdf(report: ResearchReport) -> bytes:
    """Serialize rendering because ReportLab shares dynamic font state."""

    with _RENDER_LOCK:
        _fonts()
        output = BytesIO()
        document = SimpleDocTemplate(
            output, pagesize=A4, title=report.title, author="NEXORA", invariant=1,
            leftMargin=MARGIN, rightMargin=MARGIN, topMargin=58, bottomMargin=52
        )
        body = ParagraphStyle(
            "Body", fontName="NexoraBody", fontSize=10.5, leading=15,
            textColor=NAVY, spaceAfter=5, splitLongWords=1
        )
        title = ParagraphStyle(
            "Title", parent=body, fontName="NexoraBold", fontSize=23, leading=29
        )
        heading = ParagraphStyle(
            "Heading", parent=body, fontName="NexoraBold", fontSize=14,
            leading=19, textColor=TEAL, spaceBefore=10, keepWithNext=True
        )
        story = [Paragraph(escape(report.title), title)]
        urls = {citation.url for citation in report.citations if citation.url}
        urls.update(report.sources)
        for section in report_sections(report):
            story.append(Paragraph(section.heading, heading))
            if section.heading == "Research findings":
                story.extend(_findings(pdf_math_text(report.answer), body, document.width - 12))
                continue
            for entry in section.entries:
                if section.heading == "Sources and references":
                    markup = _reference(entry, urls)
                elif section.heading == "Research question":
                    markup = _text(pdf_math_text(entry))
                else:
                    markup = _text(entry)
                story.append(Paragraph(markup, body))

        document.build(story, onFirstPage=_page, onLaterPages=_page)
        return output.getvalue()
