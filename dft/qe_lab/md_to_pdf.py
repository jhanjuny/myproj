"""Convert the small, self-authored Markdown summaries into a Korean-capable PDF.

Not a general CommonMark parser -- purpose-built for exactly the subset qe_lab
itself emits (summary.md, uscan_summary.md): '#'/'##'/'###' headings, '- '
bullets, blank-line paragraph breaks, '**bold**'/`code` inline, and GFM-style
'|a|b|' pipe tables. A full markdown engine isn't worth the dependency weight
for content we generate ourselves.

Korean rendering needs an embedded font: reportlab's built-in "standard" CJK
fonts (UnicodeCIDFont) silently drop Hangul glyphs in common viewers, so we
embed Windows' bundled Malgun Gothic TTF directly instead (already present on
any Windows install -- nothing extra to download). If it can't be found, we
fall back to Helvetica and Korean text will render as blank/tofu; that's a
signal something about the environment changed, not a silent success.
"""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_FONT_CANDIDATES = [
    ("/mnt/c/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgunbd.ttf"),
    (r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf"),
]

_state = {"ready": False, "regular": "Helvetica", "bold": "Helvetica-Bold"}


def _ensure_font() -> None:
    if _state["ready"]:
        return
    for regular, bold in _FONT_CANDIDATES:
        if Path(regular).exists():
            pdfmetrics.registerFont(TTFont("Korean", regular))
            _state["regular"] = "Korean"
            if Path(bold).exists():
                pdfmetrics.registerFont(TTFont("Korean-Bold", bold))
                _state["bold"] = "Korean-Bold"
            else:
                _state["bold"] = "Korean"
            break
    _state["ready"] = True


def _inline(text: str) -> str:
    """Escape reportlab's mini-XML specials, then translate our inline subset."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+?)`", r'<font face="Courier">\1</font>', text)
    return text


def _is_table_delimiter(line: str) -> bool:
    return bool(re.match(r"^\|?[\s:|-]+\|?$", line.strip())) and "-" in line


_PIPE_PLACEHOLDER = "\x00PIPE\x00"


def _split_row(line: str) -> list[str]:
    """Split a '|a|b|' row on unescaped pipes; '\\|' stays literal in a cell."""
    protected = line.replace("\\|", _PIPE_PLACEHOLDER)
    cells = protected.strip().strip("|").split("|")
    return [c.strip().replace(_PIPE_PLACEHOLDER, "|") for c in cells]


def markdown_file_to_pdf(md_path: Path, pdf_path: Path) -> None:
    _ensure_font()
    regular, bold = _state["regular"], _state["bold"]
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()

    styles = {
        "h1": ParagraphStyle("h1", fontName=bold, fontSize=18, leading=24, spaceAfter=10),
        "h2": ParagraphStyle("h2", fontName=bold, fontSize=14, leading=19, spaceBefore=10, spaceAfter=6),
        "h3": ParagraphStyle("h3", fontName=bold, fontSize=12, leading=16, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName=regular, fontSize=10.5, leading=15, spaceAfter=4),
        "bullet": ParagraphStyle("bullet", fontName=regular, fontSize=10.5, leading=15),
        "cell": ParagraphStyle("cell", fontName=regular, fontSize=9.5, leading=13),
        "cell_h": ParagraphStyle("cell_h", fontName=bold, fontSize=9.5, leading=13),
    }

    story: list = []
    bullet_buf: list[str] = []

    def flush_bullets() -> None:
        if bullet_buf:
            items = [ListItem(Paragraph(_inline(b), styles["bullet"]), leftIndent=12) for b in bullet_buf]
            story.append(ListFlowable(items, bulletType="bullet", start="circle", leftIndent=14))
            story.append(Spacer(1, 4))
            bullet_buf.clear()

    i, n = 0, len(lines)
    while i < n:
        stripped = lines[i].strip()

        if not stripped:
            flush_bullets()
            i += 1
            continue

        if stripped.startswith("### "):
            flush_bullets()
            story.append(Paragraph(_inline(stripped[4:]), styles["h3"]))
            i += 1
            continue
        if stripped.startswith("## "):
            flush_bullets()
            story.append(Paragraph(_inline(stripped[3:]), styles["h2"]))
            i += 1
            continue
        if stripped.startswith("# "):
            flush_bullets()
            story.append(Paragraph(_inline(stripped[2:]), styles["h1"]))
            i += 1
            continue

        if stripped.startswith(("- ", "* ")):
            bullet_buf.append(stripped[2:])
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and _is_table_delimiter(lines[i + 1]):
            flush_bullets()
            header = _split_row(stripped)
            rows = [[Paragraph(_inline(c), styles["cell_h"]) for c in header]]
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                cells = _split_row(lines[j])
                rows.append([Paragraph(_inline(c), styles["cell"]) for c in cells])
                j += 1
            tbl = Table(rows, hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.95, 0.96, 0.97)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(tbl)
            story.append(Spacer(1, 8))
            i = j
            continue

        flush_bullets()
        story.append(Paragraph(_inline(stripped), styles["body"]))
        i += 1

    flush_bullets()

    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
    )
    doc.build(story or [Paragraph("(empty)", styles["body"])])


def convert_all_markdown(root: Path) -> list[Path]:
    """Convert every *.md under root (recursively) into a sibling *.pdf.

    Best-effort per file -- one malformed file shouldn't block the rest.
    Returns the list of PDF paths successfully produced.
    """
    produced = []
    for md_file in Path(root).rglob("*.md"):
        pdf_file = md_file.with_suffix(".pdf")
        try:
            markdown_file_to_pdf(md_file, pdf_file)
            produced.append(pdf_file)
        except Exception as exc:  # noqa: BLE001
            print(f"[md_to_pdf] failed for {md_file}: {type(exc).__name__}: {exc}")
    return produced
