"""Tạo tài liệu Word học & hiểu toàn diện dự án ImageGuard Forensics.

Đầu ra: docs/Tai_lieu_Hoc_va_Hieu_Du_An_ImageGuard.docx
Không ghi đè báo cáo cuối kỳ chính thức trong docs/report/.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "docs" / "Tai_lieu_Hoc_va_Hieu_Du_An_ImageGuard.docx"

# Bảng màu đồng bộ với ứng dụng & bộ slide
NAVY_HEX = "0F1E3C"
BLUE_HEX = "0284C7"
SLATE_HEX = "1E293B"
MUTED_HEX = "475569"
LIGHT_BG = "F8FAFC"
CALLOUT_BLUE_BG = "EFF6FF"
CALLOUT_AMBER_BG = "FFFBEB"
CALLOUT_AMBER_BAR = "D97706"
CODE_BG = "F1F5F9"
BORDER_HEX = "CBD5E1"

NAVY = RGBColor(0x0F, 0x1E, 0x3C)
BLUE = RGBColor(0x02, 0x84, 0xC7)
SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xB4, 0x53, 0x09)

BODY_FONT = "Segoe UI"
MONO_FONT = "Consolas"


def _set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table, color=BORDER_HEX, sz="4") -> None:
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tbl_pr.append(borders)


def _set_run_font(run, name=BODY_FONT, size=10.5, bold=False, italic=False, color=SLATE) -> None:
    run.font.name = name
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), name)
    r_fonts.set(qn("w:hAnsi"), name)
    r_fonts.set(qn("w:cs"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def _add_page_number(paragraph) -> None:
    run = paragraph.add_run("Trang ")
    _set_run_font(run, size=8.5, color=MUTED)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    paragraph._p.append(fld)
    run2 = paragraph.add_run(" / ")
    _set_run_font(run2, size=8.5, color=MUTED)
    fld2 = OxmlElement("w:fldSimple")
    fld2.set(qn("w:instr"), "NUMPAGES")
    r2 = OxmlElement("w:r")
    t2 = OxmlElement("w:t")
    t2.text = "1"
    r2.append(t2)
    fld2.append(r2)
    paragraph._p.append(fld2)


def _configure_document(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.65)
    sec.right_margin = Inches(0.65)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = SLATE

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hdr.add_run("ImageGuard Forensics — Tài liệu học & hiểu dự án (đọc trước buổi báo cáo)")
    _set_run_font(r, size=8.5, italic=True, color=MUTED)
    p_pr = hdr._p.get_or_add_pPr()
    p_pr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="4" w:color="{BORDER_HEX}"/></w:pBdr>'
        )
    )

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_page_number(ftr)


def add_h1(doc: Document, title: str, *, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="{BLUE_HEX}"/></w:pBdr>'
        )
    )
    r = p.add_run(title)
    _set_run_font(r, size=17, bold=True, color=NAVY)


def add_h2(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    _set_run_font(r, size=13, bold=True, color=BLUE)


def add_h3(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    _set_run_font(r, size=11, bold=True, color=NAVY)


def add_rich_para(doc: Document, segments: list[tuple[str, str]], space_after=4, indent=0.0) -> None:
    """segments: [(text, style)] where style in {'n', 'b', 'i', 'c', 'bc', 'blue'}."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if indent:
        p.paragraph_format.left_indent = Inches(indent)
    for text, kind in segments:
        r = p.add_run(text)
        if kind == "b":
            _set_run_font(r, size=10.2, bold=True, color=NAVY)
        elif kind == "i":
            _set_run_font(r, size=10.2, italic=True, color=MUTED)
        elif kind == "c":
            _set_run_font(r, name=MONO_FONT, size=9.2, color=RGBColor(0x0F, 0x17, 0x2A))
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{CODE_BG}"/>')
            r._r.get_or_add_rPr().append(shd)
        elif kind == "bc":
            _set_run_font(r, name=MONO_FONT, size=9.2, bold=True, color=NAVY)
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{CODE_BG}"/>')
            r._r.get_or_add_rPr().append(shd)
        elif kind == "blue":
            _set_run_font(r, size=10.2, bold=True, color=BLUE)
        else:
            _set_run_font(r, size=10.2, color=SLATE)


def add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.28)
    p.paragraph_format.first_line_indent = Inches(-0.14)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.8)
    p.paragraph_format.line_spacing = 1.15
    rb = p.add_run("▸ ")
    _set_run_font(rb, size=10, bold=True, color=BLUE)
    if lead:
        rl = p.add_run(lead + " ")
        _set_run_font(rl, size=10, bold=True, color=NAVY)
    rt = p.add_run(text)
    _set_run_font(rt, size=10, color=SLATE)


def add_callout(doc: Document, title: str, body: str, *, amber: bool = False) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.95)
    bg = CALLOUT_AMBER_BG if amber else CALLOUT_BLUE_BG
    bar = CALLOUT_AMBER_BAR if amber else BLUE_HEX
    _set_cell_shading(cell, bg)
    _set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{bar}"/>'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'</w:tcBorders>'
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title)
    _set_run_font(rt, size=10, bold=True, color=AMBER if amber else NAVY)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    p2.paragraph_format.line_spacing = 1.15
    rb = p2.add_run(body)
    _set_run_font(rb, size=9.8, italic=True, color=SLATE)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_code_block(doc: Document, caption: str, code: str) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(5)
        cp.paragraph_format.space_after = Pt(1.5)
        cp.paragraph_format.keep_with_next = True
        rc = cp.add_run(caption)
        _set_run_font(rc, size=9.2, bold=True, color=MUTED)
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.95)
    _set_cell_shading(cell, CODE_BG)
    _set_cell_margins(cell, top=90, bottom=90, left=140, right=120)
    _set_table_borders(tbl, color=BORDER_HEX, sz="6")
    lines = code.rstrip().splitlines()
    for i, line in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0.5)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(line if line else " ")
        _set_run_font(r, name=MONO_FONT, size=8.4, color=RGBColor(0x0F, 0x17, 0x2A))
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, color=BORDER_HEX, sz="4")

    hdr_row = tbl.rows[0]
    tr_pr = hdr_row._tr.get_or_add_trPr()
    tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        c = hdr_row.cells[j]
        c.width = Inches(col_widths[j])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(c, NAVY_HEX)
        _set_cell_margins(c, top=75, bottom=75, left=95, right=95)
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        _set_run_font(r, size=9.2, bold=True, color=WHITE)

    for i, row in enumerate(rows):
        tr = tbl.rows[i + 1]
        bg = LIGHT_BG if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            c = tr.cells[j]
            c.width = Inches(col_widths[j])
            c.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            _set_cell_shading(c, bg)
            _set_cell_margins(c, top=65, bottom=65, left=95, right=95)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            is_code_col = val.startswith("`") and val.endswith("`")
            if is_code_col:
                r = p.add_run(val[1:-1])
                _set_run_font(r, name=MONO_FONT, size=8.5, bold=(j == 0), color=NAVY)
            else:
                r = p.add_run(val)
                _set_run_font(r, size=9.1, bold=(j == 0), color=NAVY if j == 0 else SLATE)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def add_figure(doc: Document, rel_path: str, caption: str, max_w: float = 6.75, max_h: float = 3.9) -> None:
    img_path = REPO_ROOT / rel_path
    if not img_path.is_file():
        raise FileNotFoundError(f"Thiếu ảnh minh họa: {img_path}")
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(w), height=Inches(h))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(6)
    rc = cp.add_run(caption)
    _set_run_font(rc, size=8.9, italic=True, color=MUTED)


def build_cover(doc: Document) -> None:
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    c = banner.cell(0, 0)
    c.width = Inches(6.95)
    _set_cell_shading(c, NAVY_HEX)
    _set_cell_margins(c, top=420, bottom=420, left=320, right=320)
    p0 = c.paragraphs[0]
    p0.paragraph_format.space_after = Pt(10)
    r0 = p0.add_run("TÀI LIỆU ÔN TẬP & HIỂU SÂU MÃ NGUỒN")
    _set_run_font(r0, size=11, bold=True, color=RGBColor(0x38, 0xBD, 0xF8))

    p1 = c.add_paragraph()
    p1.paragraph_format.space_after = Pt(12)
    r1 = p1.add_run("ImageGuard Forensics")
    _set_run_font(r1, size=34, bold=True, color=WHITE)

    p2 = c.add_paragraph()
    p2.paragraph_format.space_after = Pt(6)
    p2.paragraph_format.line_spacing = 1.25
    r2 = p2.add_run(
        "Xây dựng hệ thống phát hiện và định vị dấu hiệu giả mạo ảnh số "
        "kết hợp xử lý ảnh cổ điển và sàng lọc đa camera"
    )
    _set_run_font(r2, size=14.5, color=RGBColor(0xE2, 0xE8, 0xF0))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(16)

    info_rows = [
        ["Môn học", "Xử lý ảnh số (GVHD: PGS.TS. Hoàng Văn Dũng)"],
        ["Nhóm thực hiện", "Nguyễn Tiến Sơn · Trần Thị Ngọc Quyên · Trương Gia Kiệt"],
        ["Mục đích tài liệu", "Giải thích dễ hiểu toàn bộ công nghệ, cấu trúc code, luồng chạy, kịch bản demo và câu hỏi phản biện để đọc trước buổi bảo vệ."],
        ["Phạm vi kiểm chứng", "Tổng hợp trực tiếp từ mã nguồn src/imageguard/, configs/thresholds.yaml, docs/ và số liệu thực nghiệm của dự án."],
        ["Lưu ý quan trọng", "File này là tài liệu học nội bộ, KHÔNG thay thế báo cáo cuối kỳ chính thức trong docs/report/."],
    ]
    add_table(doc, ["Thông tin", "Chi tiết"], info_rows, [1.85, 5.10])

    add_callout(
        doc,
        "Cách đọc tài liệu này trong 30 phút tối nay",
        "• Phút 1–5: Đọc Phần 1 để nắm bức tranh tổng thể & 3 nguyên tắc vàng.\n"
        "• Phút 6–15: Đọc Phần 2 để hiểu từng thuật toán bằng ngôn ngữ đời thường + nhớ câu nói gọn với thầy.\n"
        "• Phút 16–22: Xem Phần 3 & Phần 4 để biết file code nào làm gì và luồng dữ liệu đi qua hàm nào.\n"
        "• Phút 23–30: Đọc Phần 5 (kịch bản demo + phím tắt) và Phần 6 (12 câu hỏi phản biện tủ).",
    )

    add_h2(doc, "Mục lục nhanh")
    toc = [
        ["Phần 1", "Hiểu dự án trong 3 phút — Bài toán, giải pháp & 3 nguyên tắc vàng"],
        ["Phần 2", "Giải thích từng công nghệ bằng ngôn ngữ đời thường (A → D)"],
        ["Phần 3", "Bản đồ mã nguồn (Codebase Map) — Thư mục & file nào làm gì?"],
        ["Phần 4", "Code chạy như thế nào? — Đọc hiểu 4 luồng chính kèm trích đoạn code thật"],
        ["Phần 5", "Kịch bản thuyết trình & demo 5–7 phút + Phím tắt & Xử lý sự cố"],
        ["Phần 6", "12 câu hỏi phản biện tủ & câu trả lời ngắn gọn, trúng ý"],
    ]
    add_table(doc, ["Phần", "Nội dung chính"], toc, [1.1, 5.85])


def build_part1(doc: Document) -> None:
    add_h1(doc, "Phần 1. Hiểu dự án trong 3 phút")

    add_h2(doc, "1.1. Dự án này giải quyết vấn đề gì ngoài đời?")
    add_rich_para(doc, [
        ("Hãy tưởng tượng 2 tình huống đang xảy ra rất nhiều:", "n"),
    ])
    add_bullet(
        doc,
        "Tình huống 1 — Ảnh bị chỉnh sửa:",
        "Một bức ảnh hiện trường bảo hiểm bị copy bụi cây dán đè lên vết trầy, bị xóa mất vật thể bằng AI (inpainting), "
        "hoặc bị cắt người từ ảnh này ghép sang ảnh khác (splicing).",
    )
    add_bullet(
        doc,
        "Tình huống 2 — Lừa đảo Deepfake qua cuộc gọi video:",
        "Kẻ gian dùng AI tráo khuôn mặt (face-swap) giả làm sếp/CFO gọi video yêu cầu chuyển tiền gấp. "
        "Vụ Arup tại Hồng Kông (02/2024) mất 25 triệu USD vì mọi người trong cuộc gọi đều là Deepfake; "
        "tại Việt Nam, Bộ Công an (02/2025) cũng liên tục cảnh báo thủ đoạn giả mặt/giọng nói lừa chuyển tiền.",
    )
    add_rich_para(doc, [
        ("ImageGuard Forensics", "b"),
        (" là ứng dụng desktop viết bằng ", "n"),
        ("Python + PySide6", "c"),
        (" giúp người dùng kiểm tra ", "n"),
        ("ảnh tĩnh, file video, camera trực tiếp và màn hình cuộc họp", "b"),
        (" để tìm ", "n"),
        ("dấu hiệu nghi vấn", "b"),
        (" chỉnh sửa hoặc Deepfake, kèm bằng chứng rõ ràng (vùng khoanh, bản đồ nhiệt, điểm số, biên bản JSON/Markdown).", "n"),
    ])

    add_h2(doc, "1.2. Triết lý \"1 Engine — 4 Sản phẩm\"")
    add_rich_para(doc, [
        ("Thay vì viết 4 phần mềm rời rạc, nhóm chỉ xây ", "n"),
        ("một lõi phân tích duy nhất (Qt-free)", "b"),
        (" rồi gắn lên 4 bề mặt sử dụng:", "n"),
    ])
    add_table(
        doc,
        ["Bề mặt", "Người dùng mở ở đâu?", "Dùng để làm gì?"],
        [
            ["1. Ảnh tĩnh", "Tab Phân tích / python -m imageguard analyze", "Soi copy-move, cắt ghép, nén JPEG, nhiễu, metadata, Deepfake, ảnh AI."],
            ["2. File video", "Nút Quét video Deepfake… / python -m imageguard video", "Lấy mẫu khung hình chia đều thời lượng, cảnh báo theo mốc giây + verdict tổng."],
            ["3. Camera trực tiếp", "Trình diễn trực tiếp (Ctrl+Shift+D)", "Thu webcam/USB, chẩn đoán quang học, gắn mặt thử nghiệm khép kín & so 2 camera."],
            ["4. Meeting Guard", "Giám sát họp trực tuyến (Ctrl+Shift+M)", "Chụp cửa sổ Google Meet/Zoom/Teams mỗi 3–60 giây, cảnh báo 2/3 & lưu bằng chứng."],
        ],
        [1.45, 2.55, 2.95],
    )

    add_h2(doc, "1.3. Ba nguyên tắc vàng (nhớ kỹ để không bị thầy vặn)")
    add_bullet(
        doc,
        "Nguyên tắc 1 — Không phán xét \"Thật / Giả 100%\":",
        "Hệ thống cố tình KHÔNG dùng từ FAKE hay REAL. Kết luận chỉ gồm 5 trạng thái thận trọng "
        "(Có dấu hiệu nghi vấn / Không thấy dấu hiệu / Không đủ bằng chứng / Không áp dụng / Lỗi). "
        "Các tín hiệu khám phá như ELA, EXIF, Noise bị khóa luật tối đa chỉ ra INCONCLUSIVE.",
    )
    add_bullet(
        doc,
        "Nguyên tắc 2 — Tách biệt tuyệt đối Tab Tăng cường khỏi Pháp y:",
        "Tab Tăng cường (làm nét, cân bằng sáng, siêu phân giải NAFNet...) chỉ để mắt người quan sát. "
        "Pixel đã tăng cường KHÔNG BAO GIỜ quay ngược lại bộ dò pháp y, vì thực nghiệm chứng minh CLAHE "
        "làm sụp đổ Block-DCT về 0/24 và Richardson-Lucy làm giảm Block-DCT IoU (-0,1086).",
    )
    add_bullet(
        doc,
        "Nguyên tắc 3 — Lõi xử lý tách khỏi giao diện (Qt-free):",
        "Toàn bộ core/, forensics/, services/, enhancement/, ingest/ đều không import PySide6. "
        "Nhờ vậy có thể chạy bằng dòng lệnh CLI, test tự động bằng pytest, và chạy ngầm trên worker thread mà không đơ giao diện.",
    )

    add_figure(
        doc,
        "docs/report/figures/v2/fig_01_layer_architecture.png",
        "Hình 1.1: Kiến trúc 4 tầng của ImageGuard Forensics (UI PySide6 → Services → Forensics Qt-free → Core & các phân hệ phụ trợ).",
        max_w=6.7,
        max_h=4.1,
    )


def build_part2(doc: Document) -> None:
    add_h1(doc, "Phần 2. Giải thích từng công nghệ bằng ngôn ngữ đời thường")
    add_rich_para(doc, [
        (("Mục này dịch toàn bộ thuật ngữ \"hàn lâm\" trong báo cáo và mã nguồn thành hình ảnh dễ hình dung. "
         "Mỗi công nghệ đều có "), "n"),
        ("câu nói gọn", "b"),
        (" để bạn trả lời thầy tự tin.", "n"),
    ])

    add_h2(doc, "Nhóm A — Pháp y ảnh tĩnh (soi từ ngoài vào trong)")
    add_table(
        doc,
        ["Công nghệ", "Hiểu nôm na (bắt lỗi gì?)", "Quyền verdict", "Câu nói gọn với thầy"],
        [
            [
                "Copy-Move Keypoint\n(SIFT/ORB + RANSAC)",
                "Tìm các điểm nổi bật (góc cạnh), so xem trong cùng 1 ảnh có 2 cụm điểm giống nhau bị copy–dán không. Bắt được cả khi bị xoay hoặc phóng to/thu nhỏ.",
                "Conclusive\n(được báo nghi vấn)",
                "\"Dùng SIFT/ORB tìm vùng copy trong cùng ảnh, lọc nhiễu bằng RANSAC 2 pha.\"",
            ],
            [
                "Copy-Move Block-DCT\n(16×16, 24 hệ số)",
                "Chia ảnh thành từng ô vuông 16×16, biến đổi DCT-II giữ 24 hệ số tần số thấp nhất (quét zigzag), sắp xếp rồi bỏ phiếu dịch chuyển (shift voting). Bắt tốt vùng trơn ít góc cạnh.",
                "Conclusive\n(được báo nghi vấn)",
                "\"Bổ sung cho keypoint trên mảng trơn; không bắt xoay/co giãn nhưng rất chính xác khi tịnh tiến.\"",
            ],
            [
                "ELA & JPEG Ghost",
                "Chỉ dùng cho ảnh JPEG. ELA nén lại ảnh 1 lần nữa rồi trừ ảnh cũ để lộ vùng có lịch sử nén khác nền. JPEG Ghost quét nhiều mức chất lượng Q để vùng chèn hiện rõ như 'bóng ma'.",
                "AUX\n(tối đa INCONCLUSIVE)",
                "\"So sánh lịch sử nén JPEG; cạnh sắc tự nhiên cũng sáng nên chỉ dùng gợi ý, không tự kết tội.\"",
            ],
            [
                "Phân tích nhiễu\n(Noise & Local-MAD)",
                "Cảm biến máy ảnh thật tạo lớp nhiễu hạt đều. Khi AI xóa vật thể (LaMa inpainting), vùng tô lại mịn bất thường (σ thấp hẳn). Local-MAD so từng ô với hàng xóm để khoanh vùng lạc loài.",
                "AUX\n(tối đa INCONCLUSIVE)",
                "\"Tìm vùng quá mịn do AI vá/inpaint hoặc lệch nhiễu do ghép từ máy khác.\"",
            ],
            [
                "Phân tích tần số\n(2D FFT + lưới 8×8)",
                "Biến đổi Fourier để xem ảnh dưới góc nhìn 'sóng': tìm vân lưới lặp lại bất thường (do resize/AI tạo) và đo độ gãy ở biên mỗi 8 pixel (lưới nén JPEG 8×8).",
                "AUX\n(tối đa INCONCLUSIVE)",
                "\"Dùng phổ 2D FFT xem pattern tuần hoàn và chỉ số JPEG blockiness 8×8.\"",
            ],
            [
                "Splicing Cues\n(Noise ∩ ELA)",
                "Khác Copy-Move (cùng ảnh), Splicing là ghép từ ảnh khác. Lấy bản đồ ELA nóng giao với bản đồ nhiễu bất thường — chỗ nào nóng cả 2 thì nghi là miếng ghép.",
                "AUX\n(tối đa INCONCLUSIVE)",
                "\"Kiểm tra giao thoa giữa dấu nén và dấu nhiễu để tìm vùng ghép từ ảnh khác.\"",
            ],
            [
                "Splicing TruFor\n(CVPR 2023, ONNX)",
                "Mạng AI hai luồng RGB + Noiseprint++ (CMX SegFormer-B2), vẽ bản đồ xác suất bị cắt ghép ở mức từng pixel (chế độ tiled 1:1 cho ảnh lớn).",
                "Conclusive\n(AUC 1,0000; F1 0,9910)",
                "\"Định vị cắt ghép phi khuôn mặt mức pixel bằng TruFor, 0/24 báo nhầm trên ảnh gốc kiểm thử.\"",
            ],
            [
                "Pháp y Metadata\n(EXIF / DQT / C2PA)",
                "Đọc 'giấy khai sinh' file ảnh: (1) So ảnh thu nhỏ EXIF thumbnail với ảnh chính (nếu sửa mà quên cập nhật sẽ lệch); (2) Bảng lượng tử JPEG DQT phi chuẩn; (3) Phát hiện hộp C2PA/JUMBF (chưa xác thực chữ ký mật mã).",
                "AUX\n(tối đa INCONCLUSIVE)",
                "\"Metadata dễ bị xóa nên chỉ cảnh báo gợi ý; riêng C2PA hiện mới dò sự tồn tại hộp dữ liệu.\"",
            ],
        ],
        [1.42, 2.75, 1.05, 1.73],
    )

    add_callout(
        doc,
        "Vì sao phải có Trọng tài Fusion 5 trạng thái & cờ --fusion-policy {any, corroborated}?",
        "Nếu mỗi thuật toán hô một kiểu, người dùng sẽ rối. Hàm fusion.combine() trong src/imageguard/forensics/fusion.py đóng vai trọng tài:\n"
        "• Loại bỏ NOT_APPLICABLE (vd: ảnh PNG không chạy ELA) và tách ERROR thành cảnh báo.\n"
        "• Ở chế độ mặc định (any): ≥ 1 detector conclusive báo SUSPICIOUS_INDICATION → tổng thể SUSPICIOUS_INDICATION.\n"
        "• Ở chế độ chặt hơn (corroborated): nếu CHỈ MỘT MÌNH copy_move_keypoint báo nghi vấn (vì dễ nhầm hàng rào/cửa sổ lặp tự nhiên) "
        "mà không có bộ dò nào khác đồng tình → hạ xuống INCONCLUSIVE để giảm báo động giả (~21,36% trên CASIA gốc).",
        amber=True,
    )

    add_figure(
        doc,
        "docs/report/figures/chuyen_sau/03_so_khop_diem_va_khoi.png",
        "Hình 2.1: So sánh trực quan Copy-Move bằng điểm đặc trưng SIFT/ORB và bằng khối Block-DCT trên cùng một ảnh có vùng dán.",
        max_w=6.7,
        max_h=2.5,
    )
    add_figure(
        doc,
        "docs/report/figures/chuyen_sau/05_dinh_vi_cat_ghep_trufor.png",
        "Hình 2.2: Định vị vùng cắt ghép liên ảnh bằng AI TruFor (trái → phải: ảnh gốc, ảnh ghép, vùng TruFor tô và mặt nạ đối chiếu GT).",
        max_w=6.7,
        max_h=2.5,
    )

    add_h2(doc, "Nhóm B — Phát hiện Deepfake & Ảnh do AI tạo (vì sao cần nhiều lớp?)")
    add_rich_para(doc, [
        ("Không có một mô hình AI duy nhất nào bắt giỏi mọi loại Deepfake, vì ", "n"),
        ("ảnh camera gốc, video nén qua mạng xã hội và ảnh quay lại từ màn hình", "b"),
        (" có dấu hiệu vật lý hoàn toàn khác nhau. Do đó ImageGuard tách thành các nhánh chuyên biệt:", "n"),
    ])
    add_table(
        doc,
        ["Nhánh / Tên trong code", "Bắt loại nào?", "Cơ chế dễ hiểu", "Số liệu thực đo trong báo cáo"],
        [
            [
                "`aigen_cues`",
                "Ảnh sinh hoàn toàn bằng AI (GAN/Diffusion)",
                "Thuần xử lý ảnh, không cần model: tìm đỉnh phổ lưới upsampling, độ dốc phổ cao tần và nhiễu dư quá đồng nhất (thiếu PRNU).",
                "5 khung webcam thật: 0 cue; ảnh lưới GAN mô phỏng: đỉnh phổ 8–56σ (ảnh thật 3–7σ). AUX.",
            ],
            [
                "`deepfake_cues`",
                "Viền & chi tiết khuôn mặt (cổ điển)",
                "6 trụ cột DIP (phổ 2D FFT cửa sổ Hann top 1%, LBP, nhiễu, màu...) + tùy chọn nạp mô hình Logistic hoặc so ảnh tham chiếu.",
                "Chuẩn hóa FFT hạ nhiễu giả ROI 32² từ 0,2832 → 0,000051; AUX.",
            ],
            [
                "`deepfake_physics`",
                "Ảnh/khung camera gốc CHƯA nén mạnh",
                "Soi dấu vết vật lý cảm biến Bayer CFA (KV-SRM gap, color-difference SRM, 2D-FFT slope, tự phát hiện nén 4:2:0).",
                "AUC = 1,0000 (21/21 TPR, 0/21 FPR) trên ảnh gốc; 0/16 báo nhầm trên mini-benchmark CoC.",
            ],
            [
                "`deepfake_effort`",
                "Video họp nén 4:2:0 & ảnh mạng xã hội JPEG",
                "Model Effort (ICML 2025 Spotlight, CLIP ViT-L/14 SVD ONNX FP16). Quét tối đa 4 khuôn mặt, khoanh vùng BiSeNet-19 + INFERNO.",
                "Video 4:2:0: Video AUC = 1,0000; JPEG Q60: 17/21 (AUC = 0,9864); 0/39 FPR.",
            ],
            [
                "`deepfake_screen`",
                "Ảnh/video quay lại từ màn hình (môiré)",
                "Model CoC Xception chuyên học dấu hiệu quang học khi dùng camera thật quay lại màn hình điện thoại/laptop.",
                "CoC test (716 ảnh): AUC = 0,9847 (86,5% giả, 3,3% báo nhầm).",
            ],
            [
                "`deepfake_ml` &\n`deepfake_ensemble`",
                "Khuôn mặt số thuần & gộp nhiều thành viên",
                "GenConViT-ED (224×224) + gộp với Physics/CoC/Effort. Áp dụng Domain-Gated Promotion (screen_clear_veto = 0,50) để chặn báo nhầm khi quay màn hình.",
                "Giảm FPR trên 716 ảnh CoC test từ 35,3% xuống 3,89%, giữ flag_yield giả 87,36%.",
            ],
            [
                "`deepfake_multicam`",
                "Thiết lập 2 camera (Webcam + USB)",
                "So cosine khuôn mặt ArcFace w600k_r50 + 68 điểm mốc 2DFAN-4 (EAR mắt, MAR miệng, yaw góc đầu) giữa 2 cảm biến.",
                "2 camera thật cùng người: cos_id = 0,860; tráo 1 camera: rơi xuống 0,087 (hoặc −0,0047).",
            ],
        ],
        [1.35, 1.45, 2.35, 1.80],
    )

    add_figure(
        doc,
        "docs/report/figures/chuyen_sau/04_ban_do_dau_hieu_cfa_srm.png",
        "Hình 2.3: Đối chứng trực tiếp trên webcam thật — ảnh gốc, ảnh ghép mặt Deepfake và bản đồ nhiệt CFA/SRM bám gọn vùng mặt (gọng kính giữ nguyên).",
        max_w=6.7,
        max_h=2.4,
    )
    add_figure(
        doc,
        "docs/report/figures/v2/fig_26_sota_trufor_effort.png",
        "Hình 2.4: Tổng hợp kết quả SOTA 2025–2026 — TruFor (CVPR'23), Effort (ICML'25) so với Physics trên nén 4:2:0 và tăng tốc GPU 720p.",
        max_w=6.7,
        max_h=3.6,
    )

    add_h2(doc, "Nhóm C — Video, Camera trực tiếp & Meeting Guard")
    add_bullet(
        doc,
        "Quét video Deepfake (VideoDeepfakeScanner):",
        "Mở file video (mp4/avi/mkv), dùng cv2.VideoCapture.grab() đọc tuần tự (không seek bằng CAP_PROP_POS_FRAMES vì codec Windows hay sai mốc), "
        "lấy mẫu chia đều tối đa 48 khung (trần 600), định vị mặt bằng YuNet rồi chạy bộ dò trên từng khung. Dùng luật k-of-N tránh kết luận từ 1 khung nhiễu.",
    )
    add_bullet(
        doc,
        "Phòng trình diễn Camera trực tiếp (LiveDemoStudioDialog — Ctrl+Shift+D):",
        "Dùng để tạo đối chứng khép kín ngay trước mặt thầy: chụp ảnh gốc sạch → gắn mặt Deepfake (Neural HyperSwap-256 / InSwapper-128 / FaceDancer HQ) → "
        "dò lại cả hai ảnh. Giữ gọng kính bằng mặt nạ BiSeNet-19 lớp eye_g trừ hai elip mắt. FaceTrackerCompositor đạt 16–18 fps trên CPU và ~17–19 fps 720p trên RTX 3060. "
        "Lưu ý: tính năng gắn mặt chỉ để TẠO MẪU THỬ kiểm chứng bộ dò, không phải công cụ tấn công.",
    )
    add_bullet(
        doc,
        "Giám sát họp trực tuyến (Meeting Guard — Ctrl+Shift+M):",
        "Kịch bản trọng tâm của đồ án. Chọn 1 trong 3 nguồn: Cửa sổ cuộc họp (tự dò Google Meet/Zoom/Teams và chụp bằng Windows PrintWindow(PW_RENDERFULLCONTENT) — "
        "bắt được cửa sổ Chrome/Edge tăng tốc GPU mà không bị đen), Màn hình cuộc họp, hoặc Camera trực tiếp (OBS Virtual Camera). "
        "Mỗi 3–60 giây chấm 1 khung bằng Effort + Physics + CoC. Lần nghi vấn đầu chỉ cảnh báo sớm (vàng); ≥ 2/3 lần gần nhất vượt ngưỡng mới bật cảnh báo xác nhận + âm báo "
        "và lưu gói bằng chứng cục bộ JSON/Markdown/PNG trong data/meeting_guard/.",
    )

    add_figure(
        doc,
        "docs/report/figures/chuyen_sau/02_doi_chieu_video_deepfake.png",
        "Hình 2.5: Kết quả quét video Deepfake từng khung tại mốc 1,0 giây — video gốc không thấy dấu hiệu, video ghép mặt bị khoanh nghi vấn.",
        max_w=6.6,
        max_h=3.0,
    )
    add_figure(
        doc,
        "docs/assets/meeting_guard_ui.png",
        "Hình 2.6: Giao diện Giám sát họp trực tuyến (Meeting Guard) với banner cảnh báo xác nhận, bảng theo giây và nút mở thư mục bằng chứng.",
        max_w=6.1,
        max_h=3.9,
    )

    add_h2(doc, "Nhóm D — Thư viện học thuật ipkit & Tab Tăng cường (Chỉ xem)")
    add_bullet(
        doc,
        "ipkit (17 module thuần NumPy):",
        "Cài đặt lại lý thuyết Chương 2–7 môn Xử lý ảnh (histogram, lọc không gian, FFT/Butterworth, hình thái học, Sobel/Canny/Otsu, "
        "Harris/HOG/LBP, PCA/LDA, SVM/MLP/CNN) mà không gọi OpenCV ở lõi. Dùng trực tiếp ở chẩn đoán quang học camera thời gian thực "
        "(Luma, Clip%, Laplacian nét) và hiệu chuẩn/lọc tần số xem trước.",
    )
    add_bullet(
        doc,
        "Tab Tăng cường (Chỉ xem):",
        "Gồm 7 toán tử cổ điển (Unsharp, CLAHE, NLM, Super-Resolution IBP, cam_calibrate, Match Histogram, Freq Sharpen) và mô hình AI NAFNet. "
        "Xuất file .view.png + sidecar JSON riêng, tuyệt đối KHÔNG đưa ngược vào fusion.combine() để giữ nguyên vẹn bằng chứng gốc.",
    )


def build_part3(doc: Document) -> None:
    add_h1(doc, "Phần 3. Bản đồ mã nguồn (Codebase Map — File nào làm gì?)")

    add_h2(doc, "3.1. Các thư mục ở gốc dự án")
    add_table(
        doc,
        ["Thư mục / File", "Vai trò"],
        [
            ["`src/imageguard/`", "Toàn bộ mã nguồn Python chính của ứng dụng, chia module rõ ràng."],
            ["`imageguard_gui.py`", "File khởi chạy giao diện (entry point cho PyInstaller khi đóng gói .exe)."],
            ["`configs/thresholds.yaml`", "Nơi lưu tập trung mọi ngưỡng thuật toán kèm nguồn trích dẫn (source) và khoảng hợp lệ (range)."],
            ["`models/`", "15 model ONNX đã kiểm chứng SHA-256 (YuNet, GenConViT, CoC, Effort, TruFor, NAFNet, ArcFace, HyperSwap, InSwapper, FaceDancer, BiSeNet, XSeg, 2DFAN-4, GFPGAN...)."],
            ["`scripts/`", "Các script demo, kiểm chứng, hiệu chuẩn, tạo slide/báo cáo (vd. demo_meeting_guard.py, demo_preflight.py)."],
            ["`tests/`", "Bộ test tự động bằng pytest kiểm tra hồi quy, hợp đồng fusion, giao diện, zone mặt."],
            ["`docs/`", "Báo cáo cuối kỳ, ADR, hướng dẫn test Meet thật, kịch bản demo, câu hỏi phản biện và hình minh họa."],
            ["`data/`", "Dữ liệu runtime (SQLite, artifacts, meeting_guard, camera_demo) — gitignored, không commit."],
            ["`demo_backup/`", "Clip và hình plate dự phòng khi phòng bảo vệ ngược sáng hoặc lỏng cáp USB."],
            ["`*.bat`", "File nhấp đúp demo nhanh: Chay_Demo_Bao_Ve.bat, Chay_Demo_Meeting.bat, Chay_Deepfake_Meet.bat, run_app.bat."],
        ],
        [2.05, 4.90],
    )

    add_h2(doc, "3.2. Các file quan trọng bên trong src/imageguard/")
    add_table(
        doc,
        ["Đường dẫn file (từ src/imageguard/)", "Làm nhiệm vụ gì? (để thầy hỏi biết chỉ đúng file)"],
        [
            ["`__main__.py` & `cli.py`", "Điểm vào dòng lệnh: hỗ trợ 5 lệnh con gui, analyze, video, eval, ingest."],
            ["`core/enums.py`", "Định nghĩa 5 trạng thái Verdict (cố tình không có FAKE/REAL) và danh sách MethodName."],
            ["`core/io.py`", "Hàm safe_open(): cổng an toàn kiểm tra tồn tại → size ≤ 100 MB → magic bytes → header ≤ 80 MP → decode → EXIF transpose → SHA-256."],
            ["`core/config.py`", "Đọc configs/thresholds.yaml thành ThresholdSet, kiểm tra miền giá trị và sinh snapshot_hash()."],
            ["`core/metadata.py`", "Trích xuất EXIF, kiểm toán thumbnail IFD1 (NCC/tỉ lệ), bảng lượng tử JPEG DQT, dò hộp C2PA/JUMBF."],
            ["`core/models.py`", "Cấu trúc dữ liệu dùng chung: ImageDocument, AlgorithmResult, ForensicReport."],
            ["`forensics/base.py`", "Giao diện chuẩn Method protocol (hàm analyze(doc, cfg, cancel)), kiểm tra cancel và analyze_dual_isolated() cho ảnh 2 camera."],
            ["`forensics/registry.py`", "Ánh xạ tên ngắn (keypoint, ela, deepfake_effort...) sang module:Class bằng lazy-import."],
            ["`forensics/fusion.py`", "Trọng tài combine(results, policy): gộp verdict 5 trạng thái, khóa AUX_METHODS, xử lý corroborated."],
            ["`forensics/keypoint/pipeline.py`", "KeypointCopyMove: detect (SIFT/ORB) → self_match (BFMatcher chunked) → geometric_verify (RANSAC affine) → mask."],
            ["`forensics/block/pipeline.py`", "BlockCopyMove: resize ≤ 768 px → DCT-II 16×16 lấy 24 hệ số zigzag → sort → shift voting."],
            ["`forensics/auxiliary/ela.py`", "ELA (Error Level Analysis) và hàm compute_jpeg_ghost() quét nhiều mức chất lượng JPEG."],
            ["`forensics/auxiliary/meta_report.py`", "audit_exif(): kiểm tra Software editor, thiếu Make/Model, lệch DateTime, thumbnail, DQT, C2PA."],
            ["`forensics/auxiliary/noise_local.py`", "Phát hiện vùng mịn bất thường (AI inpaint LaMa) bằng độ lệch chuẩn residual 2 tầng."],
            ["`forensics/auxiliary/freq_view.py`", "Tính phổ 2D FFT log-magnitude và chỉ số JPEG blockiness 8×8."],
            ["`forensics/auxiliary/splicing.py`", "SplicingCues: lấy giao mask noise_outlier và ELA-hot để gợi ý cắt ghép."],
            ["`forensics/auxiliary/aigen_cues.py`", "Dò dấu hiệu ảnh sinh bởi AI (lưới upsampling, dốc phổ, thiếu PRNU), thuần xử lý ảnh."],
            ["`forensics/auxiliary/deepfake_cues.py`", "6 trụ cột DIP vùng mặt + tích hợp dual-camera / ảnh tham chiếu phiên."],
            ["`forensics/ml/deepfake_effort.py`", "Effort (ICML 2025 CLIP ViT-L/14 SVD ONNX FP16), quét tối đa 4 mặt + mặt nạ BiSeNet-19."],
            ["`forensics/ml/deepfake_physics.py`", "Soi vật lý cảm biến Bayer CFA / KV-SRM / 2D-FFT, tự nhận 4:2:0."],
            ["`forensics/ml/deepfake_screen_coc.py`", "CoC Xception bắt ảnh/video Deepfake chụp lại qua màn hình."],
            ["`forensics/ml/deepfake_genconvit.py`", "GenConViT-ED ONNX bắt khuôn mặt số thuần."],
            ["`forensics/ml/deepfake_ensemble.py`", "Gộp thành viên Deepfake kèm cơ chế Domain-Gated Promotion (screen_clear_veto)."],
            ["`forensics/ml/splicing_trufor.py`", "TruFor (CVPR 2023 CMX SegFormer-B2 + Noiseprint++) định vị cắt ghép mức pixel."],
            ["`forensics/ml/multi_camera_forensics.py`", "Đối chiếu 2 camera: ArcFace w600k_r50 + 68 điểm mốc 2DFAN-4."],
            ["`forensics/ml/ort_runtime.py`", "Quản lý ONNX Runtime đa thiết bị: TensorRT FP16, CUDA, DirectML, CoreML, CPU."],
            ["`forensics/video/scan.py`", "VideoDeepfakeScanner & FrameAnalyzer: đọc tuần tự khung video, chấm & tổng hợp cảnh báo."],
            ["`services/analysis_service.py`", "Nhạc trưởng điều phối phân tích 1 ảnh: safe_open → cache thành viên → gọi method → fusion → lưu DB."],
            ["`services/report_service.py`", "Xuất report.md và report.json kèm chặn ghi đè vùng dữ liệu runtime."],
            ["`storage/db.py` & `artifacts.py`", "SQLite WAL (kiểm tra schema_version, bật foreign_keys mỗi connection) & lưu mask/heatmap."],
            ["`ui/main_window.py`", "Cửa sổ chính 5 tab: Phân tích, Tăng cường, Lịch sử, Thống kê, Cài đặt."],
            ["`ui/workers.py`", "Cầu nối QThreadPool + QRunnable chạy ngầm, tuyệt đối không chạm QWidget."],
            ["`ui/strings.py`", "Tập trung toàn bộ chữ tiếng Việt & màu trung tính của giao diện."],
            ["`ui/widgets/meeting_guard_dialog.py`", "Hộp thoại Giám sát họp trực tuyến (chu kỳ 3–60s, luật cảnh báo 2/3, lưu evidence pack)."],
            ["`ui/widgets/window_capture.py`", "Gọi Win32 PrintWindow(PW_RENDERFULLCONTENT) chụp đúng cửa sổ Google Meet/Zoom/Teams."],
            ["`ui/widgets/live_demo_dialog.py`", "Phòng trình diễn khép kín camera thật + gắn mặt thử nghiệm + kéo rèm so sánh."],
        ],
        [2.35, 4.60],
    )


def build_part4(doc: Document) -> None:
    add_h1(doc, "Phần 4. Code chạy như thế nào? (Đọc hiểu 4 luồng chính)")

    add_h2(doc, "4.1. Luồng 1 — Khi bạn chọn ảnh và bấm \"Phân tích\" trên GUI")
    add_rich_para(doc, [
        ("Đường đi: ", "b"),
        (("imageguard_gui.py → ui/app.py → MainWindow (5 tab) → AnalyzeScreen → ui/workers.py (AnalysisWorker trên QThreadPool) "
         "→ services/analysis_service.py (AnalysisService.analyze) → safe_open() → registry.load_method() → "
         "method.analyze(doc, cfg, cancel) → fusion.combine() → SQLite WAL + artifacts → signal trả ForensicReport về GUI."), "c"),
    ])
    add_figure(
        doc,
        "docs/report/figures/v2/fig_02_data_flow.png",
        "Hình 4.1: Luồng dữ liệu phân tích một ảnh tĩnh từ cổng kiểm tra safe_open() đến ForensicReport.",
        max_w=6.7,
        max_h=3.4,
    )

    add_code_block(
        doc,
        "Trích đoạn 1 — Hợp đồng 5 trạng thái (src/imageguard/core/enums.py)",
        '''class Verdict(str, Enum):
    """Kết luận pháp y ảnh. Có chủ đích KHÔNG dùng FORGED/FAKE:
    công cụ chỉ phát hiện *dấu hiệu*, không phán quyết sự thật."""
    SUSPICIOUS_INDICATION = "suspicious_indication"
    NO_INDICATION = "no_indication"
    INCONCLUSIVE = "inconclusive"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"''',
    )

    add_code_block(
        doc,
        "Trích đoạn 2 — Lazy-load thuật toán theo tên ngắn (src/imageguard/forensics/registry.py)",
        '''METHOD_SPECS = {
    "keypoint": "imageguard.forensics.keypoint.pipeline:KeypointCopyMove",
    "block": "imageguard.forensics.block.pipeline:BlockCopyMove",
    "ela": "imageguard.forensics.auxiliary.ela:ELA",
    "splicing_trufor": "imageguard.forensics.ml.splicing_trufor:SplicingTruFor",
    "deepfake_effort": "imageguard.forensics.ml.deepfake_effort:DeepfakeEffort",
    # ... (đủ 17 method)
}

def load_method(spec: str) -> Method:
    path = METHOD_SPECS.get(spec)
    mod, cls = path.split(":")
    return getattr(importlib.import_module(mod), cls)()  # Chỉ import khi cần chạy!''',
    )
    add_rich_para(doc, [
        ("Giải thích: ", "b"),
        ("Nhờ dùng ", "n"), ("importlib.import_module", "c"),
        ((", khi người dùng chỉ chạy ELA thì chương trình không cần nạp các mô hình Deepfake nặng. "
         "Muốn thêm thuật toán mới chỉ cần viết class có hàm "), "n"),
        ("analyze(doc, cfg, cancel)", "c"), (" rồi đăng ký 1 dòng vào ", "n"), ("METHOD_SPECS", "c"), (".", "n"),
    ])

    add_code_block(
        doc,
        "Trích đoạn 3 — Orchestrator an toàn (src/imageguard/services/analysis_service.py)",
        '''def analyze(self, req: AnalysisRequest) -> ForensicReport | ErrorResult:
    doc = safe_open(req.path, self.cfg)        # Bước 1: kiểm tra file fail-fast + SHA-256
    if isinstance(doc, ErrorResult):
        return doc
    member_cache = {}                          # Cache tránh chạy trùng model ONNX khi gọi ensemble
    for i, spec in enumerate(specs):
        if req.cancel is not None and req.cancel.is_set():
            results.extend(_cancelled_result(s) for s in specs[i:])
            break
        results.append(self._run_spec_on_doc(spec, req, doc, member_cache, run_member))
    # ... gọi fusion.combine(results, policy=req.fusion_policy) & lưu DB/artifacts''',
    )

    add_code_block(
        doc,
        "Trích đoạn 4 — Trọng tài gộp kết quả & Kiểm tra chéo (src/imageguard/forensics/fusion.py)",
        '''def combine(results: list[AlgorithmResult], *, policy: str = "any"):
    # Bỏ NOT_APPLICABLE; tách ERROR vào warnings (không tính vào quyết định)
    suspicious = [r.method.value for r in usable if r.verdict == Verdict.SUSPICIOUS_INDICATION]
    if suspicious:
        if (policy == "corroborated"
                and set(suspicious) == {MethodName.COPY_MOVE_KEYPOINT.value}
                and len(usable) >= 2):
            if not corroborated:  # Chưa có bộ dò khác xác nhận → hạ INCONCLUSIVE
                return Verdict.INCONCLUSIVE, signals, warnings
        return Verdict.SUSPICIOUS_INDICATION, signals, warnings
    if usable and all(r.verdict == Verdict.NO_INDICATION for r in usable):
        return Verdict.NO_INDICATION, signals, warnings
    return Verdict.INCONCLUSIVE, signals, warnings  # ≥2 AUX hit → ghi "aux_corroboration"''',
    )

    add_h2(doc, "4.2. Luồng 2 — Chạy trực tiếp từ dòng lệnh CLI (cli.py)")
    add_code_block(
        doc,
        "Các lệnh CLI thật để chạy demo hoặc kiểm thử nhanh",
        '''# Mở giao diện desktop
python -m imageguard gui

# Phân tích 1 ảnh tĩnh kèm kiểm tra chéo (không lưu DB)
python -m imageguard analyze anh.jpg --methods keypoint,block,ela --fusion-policy corroborated --no-persist

# Dò dấu hiệu ảnh AI sinh bằng xử lý ảnh thuần (không cần model ONNX)
python -m imageguard analyze anh.png --methods aigen_cues --no-persist

# Quét Deepfake từng khung trên file video
python -m imageguard video clip.mp4 --max-frames 48''',
    )

    add_h2(doc, "4.3. Luồng 3 — Video & Meeting Guard tái sử dụng cùng một Engine")
    add_rich_para(doc, [
        ("Cả ", "n"), ("Quét video", "b"), (" lẫn ", "n"), ("Giám sát họp trực tuyến (meeting_guard_dialog.py)", "b"),
        (" đều gọi lại ", "n"), ("FrameAnalyzer / FrameScanResult", "c"),
        (" từ ", "n"), ("src/imageguard/forensics/video/scan.py", "c"),
        (". Riêng khi chọn nguồn ", "n"), ("Cửa sổ cuộc họp (Google Meet)", "b"),
        (", code trong ", "n"), ("window_capture.py", "c"),
        (" gọi Win32 API ", "n"), ("PrintWindow(..., PW_RENDERFULLCONTENT)", "c"),
        (" để chụp đúng cửa sổ trình duyệt tăng tốc GPU (tránh bị khung đen như ", "n"),
        ("QScreen.grabWindow", "c"), (").", "n"),
    ])

    add_h2(doc, "4.4. Luồng 4 — Các chốt an toàn kỹ thuật trong code")
    add_bullet(doc, "Worker không chạm giao diện (ui/workers.py):", "AnalysisWorker chạy trên QThreadPool (maxThreadCount=1) để kiểm soát RAM; mọi cập nhật progress/result đều gửi qua Qt Signal.")
    add_bullet(doc, "Pin SHA-256 cho model ONNX:", "Ví dụ deepfake_effort.py kiểm tra đủ cả kích thước (606.827.883 bytes) và mã băm SHA-256 trước khi nạp; thiếu file thì trả NOT_APPLICABLE thay vì sập app.")
    add_bullet(doc, "Cô lập 2 camera (analyze_dual_isolated):", "Ảnh ghép 1280×480 có PNG metadata ImageGuard.CaptureLayout chứa split_x=640 sẽ tự cắt làm 2 nửa trước khi chạy, tránh so nhầm điểm giữa 2 cảm biến khác nhau.")
    add_bullet(doc, "Cấu hình tái lập (core/config.py):", "Mọi ngưỡng nằm trong configs/thresholds.yaml và được băm thành snapshot_hash lưu vào báo cáo để tái lập kết quả.")


def build_part5(doc: Document) -> None:
    add_h1(doc, "Phần 5. Kịch bản Thuyết trình & Demo 5–7 phút")

    add_h2(doc, "5.1. Chuẩn bị 30 giây trước khi gọi lên bảng")
    add_bullet(doc, "Cách nhanh nhất:", "Nhấp đúp Chay_Demo_Bao_Ve.bat (hoặc Chay_Demo_Meeting.bat nếu demo họp trực tuyến). Script tự kiểm tra camera/model ONNX rồi mở GUI.")
    add_bullet(doc, "Kiểm tra ánh sáng & camera:", "Chọn [0] Integrated Webcam hoặc [1] USB Camera (tránh [2] OBS Virtual Camera khi không phát clip). Nếu báo bão hòa sáng ≥ 5%, xoay nhẹ camera tránh đèn trần.")
    add_bullet(doc, "Phương án dự phòng:", "Nếu hội trường ngược sáng hoặc lỏng cáp USB, mở sẵn thư mục demo_backup/ (có clip gốc, Plate 3 cột CFA/SRM và Plate đa camera).")

    add_h2(doc, "5.2. Kịch bản nói từng mốc phút (theo Kich_ban_Demo_5_phut_ImageGuard.md)")
    add_table(
        doc,
        ["Thời gian", "Thao tác trên app", "Ý chính cần nói với thầy"],
        [
            [
                "0:00 – 1:00\nMở đầu",
                "Mở Tab Phân tích, lướt qua 5 tab (Phân tích · Tăng cường · Lịch sử · Thống kê · Cài đặt).",
                "Nêu vấn đề lừa đảo Deepfake họp video & ảnh cắt ghép. Nhấn mạnh 2 nguyên tắc: chỉ báo 'dấu hiệu' (5 trạng thái) và tách ly Tab Tăng cường khỏi Pháp y.",
            ],
            [
                "1:00 – 2:30\nDemo 1 (Đinh)",
                "Bấm Ctrl+Shift+D (Trình diễn trực tiếp) → chọn Webcam/USB → Bật Camera → chọn portrait_p15 + HyperSwap-256 → bấm F5.",
                "Chỉ thông số Luma/Clip%/Laplacian (ipkit). Sau F5: ảnh gốc 0/6 nghi vấn (Effort ~0,45–0,47, Physics 0,000), ảnh gắn mặt 6/6 nghi vấn (Effort ~0,96–0,98, Physics ~0,96–1,00). Kéo rèm so sánh chỉ gọng kính vẫn sạch.",
            ],
            [
                "2:30 – 3:30\nDemo 2",
                "Nếu có USB: quay màn hình điện thoại bấm F6 (CoC + FFT), hoặc bấm Chụp đối chứng 2 Camera / F10.",
                "Giải thích vì sao cần nhiều lớp: ảnh số thuần dùng GenConViT/Effort/Physics, quay màn hình có moiré dùng CoC Xception (AUC 0,9847), 2 camera dùng ArcFace (cos từ 0,860 tụt về 0,087).",
            ],
            [
                "3:30 – 4:30\nDemo 3",
                "Bấm F7 (Copy-Move ngay trên ảnh thật) hoặc mở mẫu 028_F.png; bật Rèm so sánh, Colorbar TruFor, Xác nhận chéo Keypoint.",
                "Nói rõ SIFT/ORB bắt xoay/co giãn, Block-DCT bắt mảng trơn, TruFor bắt cắt ghép khác nguồn mức pixel (F1 = 0,9910), ELA/JPEG Ghost/EXIF là nhóm AUX chỉ gợi ý.",
            ],
            [
                "4:30 – 5:00\nTổng kết",
                "Mở Tab Lịch sử (SQLite WAL + SHA-256), Cài đặt (thresholds.yaml chỉ đọc). Xuất Markdown/JSON.",
                "Chốt trung thực giới hạn: không khẳng định 100%, ảnh nén mạnh làm mất vết Bayer CFA nên bổ sung Effort ICML 2025 để lấp lỗ hổng video 4:2:0.",
            ],
            [
                "Mở rộng 2 phút\nMeeting Guard",
                "Bấm Ctrl+Shift+M → chọn Cửa sổ cuộc họp / Màn hình → Bắt đầu giám sát → chờ cảnh báo 2/3 → Mở thư mục bằng chứng.",
                "Nhấn mạnh ứng dụng thực tế chống lừa đảo chuyển tiền qua cuộc họp video: chụp bằng PrintWindow không bị đen, cảnh báo sớm 1 khung + cảnh báo đỏ 2/3, lưu JSON/MD/PNG cục bộ.",
            ],
        ],
        [1.15, 2.55, 3.25],
    )

    add_h2(doc, "5.3. Bảng phím tắt thao tác một tay & Xử lý sự cố nhanh")
    add_table(
        doc,
        ["Phím tắt", "Chức năng", "Tình huống sự cố & xử lý ≤ 5 giây"],
        [
            ["`Ctrl+Shift+M`", "Mở Giám sát họp trực tuyến (Meeting Guard)", "Camera báo không mở được → chuyển sang nguồn Cửa sổ/Màn hình cuộc họp."],
            ["`Ctrl+Shift+D`", "Mở Phòng trình diễn trực tiếp (LiveDemoStudio)", "Preview màn hình đen → kiểm tra chọn đúng cửa sổ Meet/màn hình."],
            ["`F5` (Tab Phân tích / Studio)", "Chạy phân tích / Đối chứng Face-Swap khép kín", "Khung vàng 'Bão hòa ≥ 5%' → nghiêng camera tránh đèn trần."],
            ["`F6 / F7 / F8` (Studio)", "Quay màn hình USB / Copy-Move thật / Bật Camera", "Không bắt được mặt → ngồi thẳng cách camera 40–60 cm."],
            ["`F9 / F10` (Studio)", "Burst đa camera N khung / Tráo mặt 2 camera", "USB lỏng hoặc ngược sáng → chuyển [0] Webcam hoặc mở demo_backup/."],
        ],
        [1.80, 2.40, 2.75],
    )

    add_figure(
        doc,
        "docs/report/figures/v2/fig_22_gui_live_demo_studio.png",
        "Hình 5.1: Phòng trình diễn trực tiếp (LiveDemoStudioDialog) khi chạy đối chứng khép kín F5 trên webcam thật.",
        max_w=6.3,
        max_h=4.0,
    )
    add_figure(
        doc,
        "docs/report/figures/v2/fig_10_gui_analyze_current.png",
        "Hình 5.2: Màn hình Phân tích với Rèm so sánh trước/sau, bản đồ nhiệt TruFor, Colorbar [0,00..1,00] và nút Xuất Markdown/JSON.",
        max_w=6.3,
        max_h=3.8,
    )


def build_part6(doc: Document) -> None:
    add_h1(doc, "Phần 6. 12 câu hỏi phản biện \"tủ\" & cách trả lời ngắn gọn")
    qa = [
        (
            "1. Công cụ có khẳng định chắc chắn ảnh thật hay ảnh giả 100% không?",
            ("Không. Kết quả chỉ là dấu hiệu kỹ thuật theo 5 trạng thái thận trọng (enums.py cố tình không có FAKE/REAL). "
            "Các tín hiệu phụ AUX như ELA/EXIF/Noise/Freq bị khóa tối đa INCONCLUSIVE; NO_INDICATION chỉ nghĩa là chưa thấy bất thường theo bộ dò đã chọn."),
        ),
        (
            "2. Tại sao không dùng một model AI duy nhất cho mọi tác vụ Deepfake?",
            ("Vì dữ liệu khác miền vật lý: ảnh camera gốc còn vết Bayer CFA (Physics đạt AUC 1,0000); video họp nén 4:2:0 làm mất CFA "
            "(cần Effort ICML 2025 đạt Video AUC 1,0000); ảnh quay màn hình có vân moiré (cần CoC Xception AUC 0,9847, nếu chạy GenConViT sẽ báo nhầm 33,1%)."),
        ),
        (
            "3. SIFT/ORB (Keypoint) khác Block-DCT ở điểm nào?",
            ("Keypoint tìm điểm nổi bật + RANSAC lọc hình học nên bắt được copy có xoay/đổi tỉ lệ (94/103 trên CASIA), nhưng dễ nhầm họa tiết lặp tự nhiên. "
            "Block-DCT (16×16, 24 hệ số zigzag) không bắt xoay nhưng rất mạnh trên mảng trơn không nén mất dữ liệu (CoMoFoD PNG: Macro IoU = 0,7074)."),
        ),
        (
            "4. Copy-Move khác Splicing ở điểm nào?",
            ("Copy-Move là sao chép một vùng TRONG CÙNG bức ảnh (tìm 2 vùng giống nhau). Splicing là cắt ghép TỪ ẢNH KHÁC sang (không có bản sao trong ảnh). "
            "Trong dự án, Splicing dùng giao mask Noise ∩ ELA (splicing_cues) và mạng AI TruFor (splicing_trufor, Pixel F1 = 0,9910)."),
        ),
        (
            "5. Vì sao không cho Tab Tăng cường đưa ảnh đã làm nét quay ngược lại bộ dò?",
            ("Thực nghiệm đối chứng (N=24) chứng minh tăng cường làm méo bằng chứng gốc: CLAHE kéo Block-DCT về 0/24, "
            "Richardson-Lucy tăng PSNR (+1,76 dB) nhưng giảm Block-DCT IoU (−0,1086), còn Wiener sai PSF gây 3 cảnh báo giả trên ảnh gốc."),
        ),
        (
            "6. Khi ảnh bị AI xóa hẳn vật thể (LaMa inpainting) thì Copy-Move chịu thua, xử lý sao?",
            ("Đúng, vì không còn bản sao để so khớp. Lúc này noise_local (2 tầng MAD) phát hiện vùng AI tô lại mịn bất thường hơn nền "
            "(IoU = 0,665 cho erase, 0,376 cho move). Do tường phẳng/trời xanh tự nhiên cũng mịn nên noise_local thuộc nhóm AUX."),
        ),
        (
            "7. Vì sao người đeo kính khi gắn mặt thử nghiệm không bị mất gọng?",
            ("Nhánh neural dùng BiSeNet-19 trích lớp kính (eye_g) rồi loại bỏ hai elip mắt (_extract_glasses_rim_512) "
            "để giữ lại đúng vành gọng của người đích và tránh đè đồng tử của mặt nguồn."),
        ),
        (
            "8. Có phải toàn bộ SIFT/ORB nhóm tự viết không?",
            ("Không — phải nói thật: SIFT/ORB lấy từ OpenCV. Phần nhóm tự làm là quy trình self-match chunked an toàn cancel, "
            "RANSAC lọc hình học (SVD + hub-collapse), block-DCT tự viết, luật fusion và gói ipkit (17 module thuần NumPy)."),
        ),
        (
            "9. Thư viện ipkit để làm gì khi đã có OpenCV?",
            ("Chứng minh nắm vững lý thuyết Chương 2–7 môn Xử lý ảnh bằng NumPy thuần, đồng thời được gọi trực tiếp khi chẩn đoán quang học "
            "camera thời gian thực (Otsu, clip%, Laplacian nét, LBPH) và các toán tử hiệu chuẩn/lọc tần số."),
        ),
        (
            "10. Tại sao tốc độ bản mới nhanh hơn hẳn bản cũ?",
            ("Trước tối ưu, SIFT không giới hạn điểm làm ảnh 2048 px mất 47,60 s. Nhóm giới hạn top 8.000 điểm + chunked BFMatcher + "
            "chiếu trực tiếp 24 hệ số zigzag cho Block-DCT → rút toàn pipeline từ 51,22 s xuống 3,34 s (nhanh hơn 15,3×)."),
        ),
        (
            "11. Meeting Guard chụp cửa sổ Google Meet trên Chrome bằng cách nào để không bị đen?",
            ("Dùng Win32 API PrintWindow kèm cờ PW_RENDERFULLCONTENT trong src/imageguard/ui/widgets/window_capture.py — "
            "bắt được nội dung cửa sổ trình duyệt tăng tốc GPU nơi QScreen.grabWindow thường trả khung đen."),
        ),
        (
            "12. Hạn chế lớn nhất hiện nay là gì?",
            ("Ảnh/video nén quá mạnh (q≤70) làm suy giảm dấu vết cảm biến Bayer CFA; mẫu thử thực địa còn nhỏ nên ngưỡng chưa hiệu chuẩn "
            "trên bộ lớn; model Effort trên CPU chậm hơn GPU; và nhánh nghiên cứu SBI+NPR (AUC 0,8500 trên ảnh số) chưa gộp vào production "
            "do bị lệch miền trên webcam mờ (0,5324) và ảnh chụp màn hình CoC (0,5625)."),
        ),
    ]
    for q, a in qa:
        add_h3(doc, q)
        add_rich_para(doc, [("Trả lời ngắn: ", "blue"), (a, "n")], space_after=4, indent=0.12)

    add_callout(
        doc,
        "Ghi nhớ câu chốt trước khi kết thúc phần trình bày",
        "\"ImageGuard Forensics là công cụ sàng lọc dấu hiệu kỹ thuật có thể giải thích và tái lập được — "
        "không phải cỗ máy phán quyết thật/giả tuyệt đối. Điểm mạnh nhất của đồ án là kết hợp minh bạch xử lý ảnh cổ điển, "
        "các mô hình AI chuyên biệt theo từng miền vật lý và một ứng dụng thực tiễn rõ ràng là Giám sát họp trực tuyến (Meeting Guard).\"",
    )


def main() -> None:
    doc = Document()
    _configure_document(doc)
    build_cover(doc)
    build_part1(doc)
    build_part2(doc)
    build_part3(doc)
    build_part4(doc)
    build_part5(doc)
    build_part6(doc)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
