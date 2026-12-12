"""reportlab 한글 PDF 공통 도구 (맑은고딕 임베드).

규칙(사용자 MBE 보고서 워크플로우에서 확립):
- <sub>/<super> 태그 금지 -> 화학식은 Cr2O3, 지수는 10^-6 처럼 풀어쓴다.
- '≈' 금지 -> '약'. 경로는 슬래시(/).
- 표 셀은 항상 Paragraph로 감싼다 (자동 줄바꿈).
- PageBreak는 표지 다음 한 번만, 그림+캡션은 KeepTogether.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

pdfmetrics.registerFont(TTFont("Malgun", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunB", "C:/Windows/Fonts/malgunbd.ttf"))
pdfmetrics.registerFontFamily("Malgun", normal="Malgun", bold="MalgunB", italic="Malgun", boldItalic="MalgunB")

BANNED = {"≈": "약 ", "⁺": "+", "⁻": "-", "‖": "||", "⟨": "<", "⟩": ">", "−": "-", "✕": "X", "≤": "<=", "≥": ">="}

S = {
    "title": ParagraphStyle("title", fontName="MalgunB", fontSize=19, leading=26, alignment=TA_CENTER, spaceAfter=8),
    "subtitle": ParagraphStyle("subtitle", fontName="Malgun", fontSize=10.5, leading=15, alignment=TA_CENTER,
                               textColor=colors.HexColor("#444444")),
    "h1": ParagraphStyle("h1", fontName="MalgunB", fontSize=14.5, leading=20, spaceBefore=12, spaceAfter=6,
                         textColor=colors.HexColor("#14365d")),
    "h2": ParagraphStyle("h2", fontName="MalgunB", fontSize=12, leading=17, spaceBefore=9, spaceAfter=4,
                         textColor=colors.HexColor("#1f4e79")),
    "h3": ParagraphStyle("h3", fontName="MalgunB", fontSize=10.5, leading=15, spaceBefore=6, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="Malgun", fontSize=9.6, leading=14.5, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", fontName="Malgun", fontSize=9.6, leading=14.2, leftIndent=12,
                             bulletIndent=2, spaceAfter=1.5),
    "cell": ParagraphStyle("cell", fontName="Malgun", fontSize=8.4, leading=11.5),
    "cellb": ParagraphStyle("cellb", fontName="MalgunB", fontSize=8.4, leading=11.5),
    "cap": ParagraphStyle("cap", fontName="Malgun", fontSize=8.6, leading=12, textColor=colors.HexColor("#333333"),
                          spaceBefore=2, spaceAfter=8),
    "note": ParagraphStyle("note", fontName="Malgun", fontSize=8.8, leading=13, textColor=colors.HexColor("#5a3d00"),
                           backColor=colors.HexColor("#fff7e0"), borderPadding=5, spaceBefore=4, spaceAfter=8),
    "ref": ParagraphStyle("ref", fontName="Malgun", fontSize=8.4, leading=12, leftIndent=14, firstLineIndent=-14,
                          spaceAfter=2),
}


def clean(text: str) -> str:
    for k, v in BANNED.items():
        text = text.replace(k, v)
    return text.replace("\\", "/")


class Doc:
    def __init__(self, path: Path, title: str):
        self.path = Path(path)
        self.title = title
        self.story: list = []
        self.fig_no = 0
        self.tab_no = 0

    # 텍스트
    def h1(self, t): self.story.append(Paragraph(clean(t), S["h1"]))
    def h2(self, t): self.story.append(Paragraph(clean(t), S["h2"]))
    def h3(self, t): self.story.append(Paragraph(clean(t), S["h3"]))
    def p(self, t): self.story.append(Paragraph(clean(t), S["body"]))
    def note(self, t): self.story.append(Paragraph(clean(t), S["note"]))
    def sp(self, h=4): self.story.append(Spacer(1, h))

    def bullets(self, items):
        for it in items:
            self.story.append(Paragraph(clean(it), S["bullet"], bulletText="•"))

    def refs(self, items):
        for it in items:
            self.story.append(Paragraph(clean(it), S["ref"]))

    def table(self, rows, widths, caption: str | None = None, header=True):
        data = []
        for r, row in enumerate(rows):
            st = S["cellb"] if (header and r == 0) else S["cell"]
            data.append([Paragraph(clean(str(c)), st) for c in row])
        t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7b5")),
                 ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                 ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ecf6")))
        t.setStyle(TableStyle(style))
        items = []
        if caption:
            self.tab_no += 1
            items.append(Paragraph(clean(f"<b>표 {self.tab_no}.</b> {caption}"), S["cap"]))
        items.append(t)
        self.story.append(KeepTogether(items) if len(rows) < 14 else t)
        self.sp(6)
        return self.tab_no

    def figure(self, img_path, width_mm, caption):
        from PIL import Image as PILImage
        w, h = PILImage.open(img_path).size
        width = width_mm * mm
        img = Image(str(img_path), width=width, height=width * h / w)
        self.fig_no += 1
        cap = Paragraph(clean(f"<b>그림 {self.fig_no}.</b> {caption}"), S["cap"])
        self.story.append(KeepTogether([img, cap]))
        return self.fig_no

    def cover(self, subtitle_lines):
        self.story += [Spacer(1, 40 * mm), Paragraph(clean(self.title), S["title"]), Spacer(1, 6)]
        for line in subtitle_lines:
            self.story.append(Paragraph(clean(line), S["subtitle"]))
        self.story.append(PageBreak())

    def build(self):
        def on_page(canvas, doc):
            canvas.saveState()
            canvas.setFont("Malgun", 7.5)
            canvas.setFillColor(colors.HexColor("#777777"))
            canvas.drawString(15 * mm, 9 * mm, clean(self.title)[:80])
            canvas.drawRightString(195 * mm, 9 * mm, f"{doc.page}")
            canvas.restoreState()
        doc = SimpleDocTemplate(str(self.path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                                topMargin=14 * mm, bottomMargin=16 * mm, title=self.title)
        doc.build(self.story, onFirstPage=on_page, onLaterPages=on_page)
        return self.path


def check_glyphs(text: str) -> set:
    """맑은고딕에 없을 수 있는 문자 후보 (BMP 밖, 첨자류)."""
    sus = set()
    for ch in text:
        o = ord(ch)
        if 0x2070 <= o <= 0x209F or o > 0xFFFF or ch in BANNED:
            sus.add(ch)
    return sus
