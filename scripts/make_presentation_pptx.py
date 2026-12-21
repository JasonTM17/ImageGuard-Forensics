"""Tạo bộ slide PowerPoint trực quan, dễ hiểu để thuyết trình ImageGuard Forensics.

Đầu ra: docs/Slide_Thuyet_Trinh_De_Hieu_ImageGuard.pptx
Không ghi đè slide nộp chính thức trong docs/report/.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "docs" / "Slide_Thuyet_Trinh_De_Hieu_ImageGuard.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT = "Segoe UI"
MONO = "Consolas"

# Bảng màu chuyên nghiệp, đồng bộ với ứng dụng
NAVY = RGBColor(0x0F, 0x1E, 0x3C)
NAVY_SOFT = RGBColor(0x1E, 0x33, 0x5A)
ACCENT = RGBColor(0x02, 0x84, 0xC7)
SKY = RGBColor(0x38, 0xBD, 0xF8)
BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

# Màu trạng thái trung tính khớp src/imageguard/ui/strings.py
V_SUSP = RGBColor(0xD9, 0x77, 0x06)
V_NO = RGBColor(0x6B, 0x72, 0x80)
V_INC = RGBColor(0xB7, 0x79, 0x1F)
V_NA = RGBColor(0x9C, 0xA3, 0xAF)
V_ERR = RGBColor(0x7C, 0x3A, 0xED)

TOTAL_SLIDES = 13


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _rect(slide, x, y, w, h, fill: RGBColor, border: RGBColor | None = None, *, rounded=False, border_pt=1.0):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    shp.shadow.inherit = False
    return shp


def _textbox(
    slide,
    x,
    y,
    w,
    h,
    text="",
    *,
    size=16,
    bold=False,
    italic=False,
    color=TEXT,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    font=FONT,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = valign
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tf


def _add_lines(tf, items: list[tuple[str, str]], *, size=14.5, space_after=7, lead_color=NAVY, text_color=TEXT, bullet="▸ "):
    """items: [(bold_lead, body_text)]"""
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if bullet:
            rb = p.add_run()
            rb.text = bullet
            rb.font.name = FONT
            rb.font.size = Pt(size)
            rb.font.bold = True
            rb.font.color.rgb = ACCENT
        if lead:
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = FONT
            rl.font.size = Pt(size)
            rl.font.bold = True
            rl.font.color.rgb = lead_color
        rt = p.add_run()
        rt.text = body
        rt.font.name = FONT
        rt.font.size = Pt(size)
        rt.font.color.rgb = text_color


def _add_image_fit(slide, rel_path: str, x, y, box_w, box_h, *, border=True):
    img_path = REPO_ROOT / rel_path
    if not img_path.is_file():
        raise FileNotFoundError(f"Thiếu ảnh: {img_path}")
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = box_w
    h = w / ratio
    if h > box_h:
        h = box_h
        w = h * ratio
    px = x + (box_w - w) / 2
    py = y + (box_h - h) / 2
    if border:
        _rect(slide, px - 0.04, py - 0.04, w + 0.08, h + 0.08, WHITE, BORDER, border_pt=0.8)
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))
    return px, py, w, h


def _chrome(slide, num: int, section: str, title: str, notes: str) -> None:
    _set_bg(slide, BG)
    _rect(slide, 0, 0, 13.333, 1.08, NAVY)
    _rect(slide, 0, 1.08, 13.333, 0.06, ACCENT)
    _textbox(slide, 0.55, 0.14, 11.5, 0.28, section.upper(), size=11, bold=True, color=SKY)
    _textbox(slide, 0.55, 0.40, 12.2, 0.58, title, size=25, bold=True, color=WHITE)
    _rect(slide, 0, 7.12, 13.333, 0.38, WHITE, BORDER, border_pt=0.5)
    _textbox(
        slide,
        0.55,
        7.17,
        9.5,
        0.26,
        "ImageGuard Forensics — Đồ án Xử lý ảnh số (chỉ báo dấu hiệu, không phán quyết thật/giả)",
        size=10,
        color=MUTED,
    )
    _textbox(
        slide,
        11.6,
        7.17,
        1.2,
        0.26,
        f"{num} / {TOTAL_SLIDES}",
        size=10,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
    )
    slide.notes_slide.notes_text_frame.text = notes


def _card(slide, x, y, w, h, title: str, accent: RGBColor = ACCENT, fill: RGBColor = CARD, *, title_size=15.5, body_offset=0.56):
    _rect(slide, x, y, w, h, fill, BORDER, rounded=True, border_pt=0.9)
    _rect(slide, x + 0.01, y + 0.01, w - 0.02, 0.07, accent)
    _textbox(slide, x + 0.20, y + 0.14, w - 0.40, 0.36, title, size=title_size, bold=True, color=NAVY)
    return _textbox(slide, x + 0.20, y + body_offset, w - 0.40, h - body_offset - 0.10)


def make_slides() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: Trang bìa ---
    s = prs.slides.add_slide(blank)
    _set_bg(s, NAVY)
    _rect(s, 0, 0, 0.24, 7.5, ACCENT)
    _rect(s, 0.85, 1.35, 3.0, 0.40, NAVY_SOFT, ACCENT, rounded=True, border_pt=1.0)
    _textbox(s, 0.95, 1.40, 2.8, 0.30, "ĐỒ ÁN XỬ LÝ ẢNH SỐ", size=12, bold=True, color=SKY, align=PP_ALIGN.CENTER)
    _textbox(s, 0.85, 2.02, 11.4, 1.15, "ImageGuard Forensics", size=54, bold=True, color=WHITE)
    _textbox(
        s,
        0.85,
        3.20,
        10.9,
        1.10,
        "Xây dựng hệ thống phát hiện và định vị dấu hiệu giả mạo ảnh số\n"
        "kết hợp xử lý ảnh cổ điển và sàng lọc đa camera",
        size=22,
        color=RGBColor(0xE2, 0xE8, 0xF0),
    )
    _rect(s, 0.85, 4.65, 11.6, 0.03, ACCENT)
    _textbox(
        s,
        0.85,
        4.95,
        11.2,
        1.45,
        "GVHD:  PGS.TS. Hoàng Văn Dũng\n"
        "Nhóm thực hiện:  Nguyễn Tiến Sơn  ·  Trần Thị Ngọc Quyên  ·  Trương Gia Kiệt\n"
        "Công nghệ:  Python · PySide6 · OpenCV · NumPy (ipkit) · ONNX Runtime · SQLite WAL",
        size=16,
        color=RGBColor(0xCB, 0xD5, 0xE1),
    )
    s.notes_slide.notes_text_frame.text = (
        "Kính chào thầy. Hôm nay nhóm em trình bày đồ án ImageGuard Forensics — "
        "ứng dụng desktop hỗ trợ phát hiện và định vị dấu hiệu giả mạo ảnh số, video và "
        "cuộc gọi họp trực tuyến bằng cách kết hợp xử lý ảnh cổ điển và AI chuyên biệt."
    )

    # --- SLIDE 2: Vấn đề thực tế & Giải pháp ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 2, "Mở đầu", "Vấn đề thực tế & Giải pháp “1 Engine — 4 Sản phẩm”",
        "Đặt vấn đề bằng vụ Arup mất 25 triệu USD qua cuộc gọi Deepfake và cảnh báo của Bộ Công an Việt Nam. "
        "Nhấn mạnh đồ án không chỉ làm thuật toán trên ảnh tĩnh mà xây thành công cụ gác cổng thực tiễn, luôn thận trọng không overclaim."
    )
    tf_l = _card(s, 0.55, 1.48, 5.95, 5.20, "Vì sao cần ImageGuard?", V_SUSP)
    _add_lines(tf_l, [
        ("Lừa đảo Deepfake gọi video:", "Vụ Arup (Hồng Kông, 02/2024) mất 25 triệu USD khi toàn bộ người trong cuộc họp đều là Deepfake."),
        ("Cảnh báo tại Việt Nam:", "Bộ Công an (02/2025) cảnh báo thủ đoạn giả mặt/giọng nói sếp hoặc người thân để lừa chuyển tiền."),
        ("Ảnh cắt ghép tinh vi:", "Copy–dán che biển số, ghép người từ ảnh khác, hoặc xóa vật thể bằng AI rất khó nhìn bằng mắt thường."),
        ("Hạn chế của 1 model đơn lẻ:", "Kết quả 'Fake 92%' kiểu hộp đen khó giải thích và dễ báo nhầm khi đổi nguồn (ảnh gốc vs nén vs quay màn hình)."),
    ], size=15.5, space_after=14)

    tf_r = _card(s, 6.83, 1.48, 5.95, 5.20, "Giải pháp: 1 Engine — 4 bề mặt sử dụng", ACCENT)
    _add_lines(tf_r, [
        ("1. Ảnh tĩnh:", "Soi Copy-Move, cắt ghép (TruFor), nén JPEG (ELA/Ghost), nhiễu, tần số và metadata."),
        ("2. File video:", "Quét đều khung hình theo thời lượng, cảnh báo từng mốc giây và verdict tổng thận trọng."),
        ("3. Camera trực tiếp:", "Thu webcam/USB, chẩn đoán quang học, đối chứng khép kín và so khớp 2 camera."),
        ("4. Meeting Guard:", "Giám sát cửa sổ Google Meet/Zoom/Teams mỗi 3–60 giây, cảnh báo 2/3 kèm bằng chứng cục bộ."),
    ], size=15.5, space_after=14)
    _rect(s, 7.05, 5.55, 5.50, 0.85, SOFT_BLUE, ACCENT, rounded=True, border_pt=0.9)
    _textbox(
        s, 7.20, 5.64, 5.20, 0.68,
        "Nguyên tắc cốt lõi: chỉ báo DẤU HIỆU nghi vấn,\nkhông khẳng định ảnh thật/giả tuyệt đối.",
        size=14.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # --- SLIDE 3: Kiến trúc 4 tầng ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 3, "Kiến trúc", "Kiến trúc 4 tầng rõ ràng — Tách lõi khỏi giao diện",
        "Chỉ cho thầy thấy thiết kế tách lớp sạch sẽ: tầng UI không chứa thuật toán; tầng Services và Forensics hoàn toàn Qt-free "
        "nên chạy được cả CLI, GUI và kiểm thử tự động pytest."
    )
    _add_image_fit(s, "docs/report/figures/v2/fig_01_layer_architecture.png", 0.50, 1.38, 7.85, 5.45)
    layers = [
        ("Tầng 1 · UI (PySide6)", "5 tab chính + hộp thoại Camera & Meeting Guard. Worker nền không chạm widget.", ACCENT),
        ("Tầng 2 · Services (Qt-free)", "AnalysisService điều phối pipeline; ReportService xuất Markdown & JSON.", NAVY),
        ("Tầng 3 · Forensics (Qt-free)", "17 bộ dò lazy-load: nhóm kết luận, nhóm phụ (AUX) & trọng tài fusion.py.", V_SUSP),
        ("Tầng 4 · Core & Lưu trữ", "safe_open() + SHA-256, thresholds.yaml, SQLite WAL & artifacts.", V_NO),
    ]
    for i, (lt, lb, col) in enumerate(layers):
        tf = _card(s, 8.60, 1.38 + i * 1.38, 4.20, 1.24, lt, col, title_size=14.2, body_offset=0.50)
        _add_lines(tf, [("", lb)], size=12.0, space_after=0, bullet="")

    # --- SLIDE 4: Pháp y ảnh tĩnh (1) Copy-Move & Splicing ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 4, "Pháp y ảnh tĩnh (1/2)", "Phát hiện vùng sao chép (Copy-Move) & cắt ghép (Splicing)",
        "Phân biệt cực ngắn cho thầy: Copy-Move là sao chép trong CÙNG 1 ảnh; Splicing là ghép từ ẢNH KHÁC sang. "
        "Chỉ trên hai hình thật: bên trái Copy-Move (điểm SIFT vs khối DCT), bên phải TruFor định vị vùng cắt ghép."
    )
    _rect(s, 0.55, 1.32, 5.95, 1.28, CARD, BORDER, rounded=True)
    _rect(s, 0.56, 1.33, 5.93, 0.06, ACCENT)
    _textbox(s, 0.72, 1.44, 5.6, 0.34, "Copy-Move — Sao chép TRONG CÙNG ảnh", size=15.5, bold=True, color=NAVY)
    _textbox(
        s, 0.72, 1.80, 5.6, 0.70,
        "• Keypoint SIFT/ORB + RANSAC: bắt xoay, phóng to/thu nhỏ.\n"
        "• Block-DCT 16×16 (24 hệ số): bắt tốt vùng trơn ít góc cạnh.",
        size=13.0, color=TEXT,
    )

    _rect(s, 6.83, 1.32, 5.95, 1.28, CARD, BORDER, rounded=True)
    _rect(s, 6.84, 1.33, 5.93, 0.06, V_SUSP)
    _textbox(s, 7.00, 1.44, 5.6, 0.34, "Splicing — Cắt ghép TỪ ẢNH KHÁC sang", size=15.5, bold=True, color=NAVY)
    _textbox(
        s, 7.00, 1.80, 5.6, 0.70,
        "• splicing_cues (AUX): giao mặt nạ Noise ∩ ELA nóng.\n"
        "• TruFor ONNX (CVPR'23): mức pixel (AUC 1,0000; F1 0,9910).",
        size=13.0, color=TEXT,
    )

    _add_image_fit(s, "docs/report/figures/chuyen_sau/03_so_khop_diem_va_khoi.png", 0.55, 2.82, 5.95, 3.55)
    _textbox(
        s, 0.55, 6.45, 5.95, 0.42,
        "Ví dụ Copy-Move: SIFT/ORB (đỏ) và Block-DCT (đỏ) đều khoanh đúng vùng đã dán.",
        size=12, italic=True, color=MUTED, align=PP_ALIGN.CENTER,
    )
    _add_image_fit(s, "docs/report/figures/chuyen_sau/05_dinh_vi_cat_ghep_trufor.png", 6.83, 2.82, 5.95, 3.55)
    _textbox(
        s, 6.83, 6.45, 5.95, 0.42,
        "Ví dụ Splicing (TruFor): vùng đỏ trùng khít mặt nạ ghép đã biết (viền xanh).",
        size=12, italic=True, color=MUTED, align=PP_ALIGN.CENTER,
    )

    # --- SLIDE 5: Pháp y ảnh tĩnh (2) Nén, Nhiễu, Tần số, Metadata ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 5, "Pháp y ảnh tĩnh (2/2)", "4 tín hiệu khám phá (AUX): Nén · Nhiễu · Tần số · Metadata",
        "Giải thích đời thường từng công nghệ nhóm AUX. Lưu ý với thầy: cả 4 tín hiệu này đều có trường hợp tự nhiên gây sáng/lệch "
        "(cạnh sắc, tường phẳng, mạng xã hội nén lại) nên hệ thống khóa luật tối đa INCONCLUSIVE."
    )
    cards_5 = [
        (0.55, 1.48, "1. ELA & JPEG Ghost (lịch sử nén)", ACCENT,
         [("ELA:", "Tự nén lại ảnh JPEG rồi trừ ảnh cũ để lộ vùng có lịch sử nén khác nền."),
          ("JPEG Ghost:", "Quét qua nhiều mức chất lượng Q — vùng chèn từ ảnh khác hiện rõ như 'bóng ma'."),
          ("Giới hạn:", "Ảnh mạng xã hội nén đè toàn bộ hoặc PNG thì không áp dụng.")]),
        (6.83, 1.48, "2. Phân tích nhiễu (Noise & Local-MAD)", NAVY,
         [("Ý tưởng:", "Cảm biến camera thật có lớp nhiễu hạt trải đều giống 'vân tay'."),
          ("Bắt AI xóa (LaMa):", "noise_local tìm vùng mịn bất thường (σ tụt mạnh so với nền)."),
          ("Giới hạn:", "Bầu trời xanh hay tường trắng tự nhiên cũng mịn.")]),
        (0.55, 3.92, "3. Phân tích tần số (2D FFT & lưới 8×8)", V_INC,
         [("Phổ 2D FFT:", "Nhìn ảnh dưới dạng sóng để phát hiện vân lưới lặp bất thường (resize/AI)."),
          ("JPEG blockiness:", "Đo độ gãy ở biên mỗi 8 pixel để biết dấu vết nén JPEG trước đó."),
          ("Vai trò:", "Hiển thị phổ khám phá để chuyên gia đối chiếu.")]),
        (6.83, 3.92, "4. Pháp y Metadata (giấy khai sinh file)", V_NO,
         [("EXIF thumbnail:", "So ảnh nhỏ ẩn bên trong với ảnh chính (NCC/tỉ lệ) để bắt sửa quên cập nhật."),
          ("Bảng DQT & C2PA:", "Phát hiện bảng lượng tử JPEG phi chuẩn và hộp dữ liệu C2PA/JUMBF."),
          ("Lưu ý:", "Metadata dễ bị xóa; C2PA hiện mới dò tồn tại, chưa xác thực chữ ký.")]),
    ]
    for cx, cy, ct, col, items in cards_5:
        tf = _card(s, cx, cy, 5.95, 2.26, ct, col, title_size=14.8, body_offset=0.50)
        _add_lines(tf, items, size=12.4, space_after=6)

    _rect(s, 0.55, 6.32, 12.23, 0.58, SOFT_AMBER, V_SUSP, rounded=True, border_pt=1.0)
    _textbox(
        s, 0.78, 6.42, 11.77, 0.38,
        "Luật an toàn (AUX_METHODS): Cả 4 tín hiệu trên bị khóa tối đa chỉ báo INCONCLUSIVE — không bao giờ tự ý kết tội ảnh giả!",
        size=13.8, bold=True, color=RGBColor(0x92, 0x40, 0x0E), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # --- SLIDE 6: Trọng tài Fusion 5 trạng thái ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 6, "Nguyên tắc thận trọng", "Trọng tài Fusion 5 trạng thái & Kiểm tra chéo",
        "Đây là điểm ăn tiền khi trả lời phản biện: dự án không có từ FAKE hay REAL. "
        "Giải thích rõ 5 trạng thái và cờ --fusion-policy corroborated giúp giảm báo động giả khi keypoint hô đơn độc."
    )
    states = [
        ("SUSPICIOUS_INDICATION", "Có dấu hiệu nghi vấn", "Chỉ bộ dò mạnh\n(Copy-Move, TruFor,\nEffort, Physics, CoC…)", V_SUSP),
        ("INCONCLUSIVE", "Không đủ bằng chứng", "Chỉ có tín hiệu phụ\nhoặc chưa đồng thuận\n→ cần xem lại", V_INC),
        ("NO_INDICATION", "Không thấy dấu hiệu", "Mọi bộ dò chạy được\nđều sạch (không đảm bảo\n100% ảnh gốc)", V_NO),
        ("NOT_APPLICABLE", "Không áp dụng", "Ví dụ: ảnh PNG chạy\nELA, hoặc ảnh không\ncó khuôn mặt", V_NA),
        ("ERROR", "Lỗi thực thi", "Bỏ khỏi kết luận,\nghi cảnh báo riêng,\nkhông sập hệ thống", V_ERR),
    ]
    for i, (code, label, desc, col) in enumerate(states):
        x = 0.55 + i * 2.48
        _rect(s, x, 1.62, 2.30, 2.28, CARD, col, rounded=True, border_pt=2.0)
        _rect(s, x + 0.01, 1.63, 2.28, 0.52, col)
        _textbox(s, x + 0.08, 1.68, 2.14, 0.42, label, size=13.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _textbox(s, x + 0.08, 2.24, 2.14, 0.42, code, size=9.2, bold=True, color=col, align=PP_ALIGN.CENTER, font=MONO)
        _textbox(s, x + 0.12, 2.70, 2.06, 1.05, desc, size=12.2, color=TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    tf_p1 = _card(s, 0.55, 4.24, 5.95, 2.52, "Chế độ mặc định: --fusion-policy any", ACCENT, title_size=15.0, body_offset=0.52)
    _add_lines(tf_p1, [
        ("Luật:", "≥ 1 bộ dò Conclusive báo nghi vấn → kết luận chung là Có dấu hiệu nghi vấn."),
        ("Ưu điểm:", "Nhạy cao, giữ đúng hợp đồng chuẩn của từng bộ dò độc lập."),
        ("Nhược điểm:", "SIFT dễ báo nhầm trên họa tiết lặp tự nhiên (cửa sổ, hàng rào)."),
    ], size=12.8, space_after=7)

    tf_p2 = _card(s, 6.83, 4.24, 5.95, 2.52, "Kiểm tra chéo: --fusion-policy corroborated", V_SUSP, title_size=15.0, body_offset=0.52)
    _add_lines(tf_p2, [
        ("Luật:", "Nếu CHỈ keypoint báo nghi vấn mà không bộ dò nào khác đồng tình → hạ INCONCLUSIVE."),
        ("Lý do:", "Giảm cảnh báo giả đơn lẻ (~21,36% trên tập ảnh gốc CASIA)."),
        ("Kết nối:", "Có ngay checkbox “Xác nhận chéo Keypoint” trên giao diện."),
    ], size=12.8, space_after=7)

    # --- SLIDE 7: Phát hiện Deepfake đa lớp & Ảnh AI ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 7, "Deepfake & Ảnh AI", "Tại sao cần 4 lớp phát hiện Deepfake chuyên biệt?",
        "Giải thích ngắn gọn: ảnh gốc, video nén mạng xã hội và ảnh quay màn hình có dấu hiệu vật lý hoàn toàn khác nhau. "
        "Chỉ vào hình bên dưới: webcam gốc không sáng, webcam ghép mặt sáng rực đúng vùng mặt nhưng gọng kính vẫn sạch."
    )
    df_cards = [
        ("1. Vật lý cảm biến", "deepfake_physics", "Soi vết Bayer CFA / KV-SRM / 2D-FFT.\nRất mạnh trên ảnh camera gốc chưa nén\n(AUC = 1,0000; 0/16 FP CoC).", NAVY),
        ("2. Hình nén 4:2:0", "deepfake_effort", "CLIP ViT-L/14 SVD (ICML 2025).\nLấp lỗ hổng video họp & JPEG nén\n(Video AUC = 1,0000; 0/39 FPR).", ACCENT),
        ("3. Quay màn hình", "deepfake_screen / ML", "CoC Xception bắt moiré màn hình\n(AUC 0,9847); GenConViT-ED bắt mặt số\nkèm khóa screen_clear_veto.", V_SUSP),
        ("4. Đa cam & Ảnh AI", "multicam · aigen_cues", "ArcFace so 2 cam (0,860 → 0,087).\naigen_cues tìm đỉnh phổ lưới GAN\n(thuần xử lý ảnh, không cần model).", V_INC),
    ]
    for i, (t, sub, desc, col) in enumerate(df_cards):
        x = 0.55 + i * 3.12
        _rect(s, x, 1.38, 2.95, 2.32, CARD, BORDER, rounded=True)
        _rect(s, x + 0.01, 1.39, 2.93, 0.07, col)
        _textbox(s, x + 0.16, 1.54, 2.63, 0.34, t, size=15.0, bold=True, color=NAVY)
        _textbox(s, x + 0.16, 1.88, 2.63, 0.28, sub, size=10.2, bold=True, color=col, font=MONO)
        _textbox(s, x + 0.16, 2.22, 2.63, 1.35, desc, size=12.0, color=TEXT)

    _add_image_fit(s, "docs/report/figures/chuyen_sau/04_ban_do_dau_hieu_cfa_srm.png", 0.55, 3.88, 12.23, 2.64)
    _textbox(
        s, 0.55, 6.60, 12.23, 0.34,
        "Đối chứng thực tế trên webcam: Ảnh gốc sạch → Ảnh ghép mặt Deepfake → Bản đồ nhiệt CFA/SRM bám gọn vùng mặt (gọng kính giữ nguyên).",
        size=12, italic=True, color=MUTED, align=PP_ALIGN.CENTER,
    )

    # --- SLIDE 8: Kết quả thực nghiệm nổi bật ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 8, "Thực nghiệm", "Kết quả đo đạc nổi bật trên phần cứng thật",
        "Đọc 3 con số lớn ở bên dưới cho hội đồng nhớ. Thẳng thắn nhấn mạnh đây là kết quả trên các tập đối chứng/benchmark của đồ án, "
        "còn triển khai đại trà vẫn cần hiệu chuẩn thêm."
    )
    _add_image_fit(s, "docs/report/figures/v2/fig_26_sota_trufor_effort.png", 0.55, 1.32, 12.23, 4.45)
    kpis = [
        ("TruFor (Cắt ghép)", "AUC 1,0000 · F1 0,9910", "20/20 bắt trúng · 0/24 báo nhầm (JPEG Q85)", ACCENT),
        ("Effort (Video 4:2:0)", "Video AUC 1,0000", "JPEG Q60 AUC 0,9864 · 0/39 FPR", NAVY),
        ("Tối ưu tốc độ", "Nhanh hơn 15,3×", "Pipeline 2048 px: 51,22 s → 3,34 s · Swap 17–19 FPS", V_SUSP),
    ]
    for i, (k_title, k_val, k_sub, col) in enumerate(kpis):
        x = 0.55 + i * 4.18
        _rect(s, x, 5.92, 3.88, 1.00, CARD, col, rounded=True, border_pt=1.5)
        _textbox(s, x + 0.16, 5.99, 3.56, 0.24, k_title, size=11.5, bold=True, color=MUTED)
        _textbox(s, x + 0.16, 6.23, 3.56, 0.36, k_val, size=20, bold=True, color=col)
        _textbox(s, x + 0.16, 6.60, 3.56, 0.24, k_sub, size=11.0, color=TEXT)

    # --- SLIDE 9: Video & Camera trực tiếp ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 9, "Video & Camera", "Quét Video Deepfake & Đối chứng trực tiếp trên Camera",
        "Giới thiệu hai bề mặt tiếp theo: (1) Quét video từng khung, đọc tuần tự bằng grab() để không sai mốc giây trên Windows; "
        "(2) Phòng trình diễn khép kín ngay trên webcam/USB với HyperSwap-256 và giữ gọng kính bằng BiSeNet."
    )
    _rect(s, 0.55, 1.40, 5.95, 5.42, CARD, BORDER, rounded=True)
    _rect(s, 0.56, 1.41, 5.93, 0.07, ACCENT)
    _textbox(s, 0.78, 1.56, 5.5, 0.36, "Quét file video từng khung (CLI / GUI)", size=16.5, bold=True, color=NAVY)
    _add_image_fit(s, "docs/report/figures/chuyen_sau/02_doi_chieu_video_deepfake.png", 0.78, 2.02, 5.49, 2.85)
    tf_v = _textbox(s, 0.78, 5.00, 5.49, 1.65)
    _add_lines(tf_v, [
        ("Lấy mẫu đều:", "Tối đa 48 khung (trần 600), dùng grab() tránh lỗi seek."),
        ("Chống báo nhầm:", "Phối hợp Effort + Physics theo luật k-of-N (5/5 video giả, 0/5 thật)."),
        ("Đầu ra:", "Bảng cảnh báo theo mốc giây + xuất báo cáo JSON."),
    ], size=13.2, space_after=8)

    _rect(s, 6.83, 1.40, 5.95, 5.42, CARD, BORDER, rounded=True)
    _rect(s, 6.84, 1.41, 5.93, 0.07, V_SUSP)
    _textbox(s, 7.06, 1.56, 5.5, 0.36, "Live Demo Studio (Ctrl+Shift+D)", size=16.5, bold=True, color=NAVY)
    _add_image_fit(s, "docs/report/figures/v2/fig_22_gui_live_demo_studio.png", 7.06, 2.02, 5.49, 3.00)
    tf_c = _textbox(s, 7.06, 5.12, 5.49, 1.55)
    _add_lines(tf_c, [
        ("Khép kín:", "Chụp ảnh gốc → gắn HyperSwap-256 → dò lại ngay trên khung đó."),
        ("Giữ gọng kính:", "Mặt nạ BiSeNet lớp eye_g loại trừ 2 elip mắt."),
        ("Mượt:", "FaceTrackerCompositor 16–18 fps CPU · ~17–19 fps GPU."),
    ], size=13.2, space_after=8)

    # --- SLIDE 10: Meeting Guard ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 10, "Ứng dụng trọng tâm", "Giám sát họp trực tuyến — Meeting Guard (Ctrl+Shift+M)",
        "Nhấn mạnh đây là câu chuyện ứng dụng đắt giá nhất của đồ án: không cần quyền truy cập API Google Meet/Zoom/Teams, "
        "chỉ chụp đúng pixel cửa sổ họp bằng PrintWindow(PW_RENDERFULLCONTENT), chấm mỗi 3–60 giây, luật 2/3 giảm báo nhầm."
    )
    _add_image_fit(s, "docs/assets/meeting_guard_ui.png", 0.55, 1.48, 7.65, 5.20)
    tf_m = _card(s, 8.48, 1.48, 4.30, 5.20, "Cách hoạt động (4 bước)", V_SUSP, title_size=15.5, body_offset=0.54)
    _add_lines(tf_m, [
        ("1. Chọn nguồn:", "Tự dò cửa sổ Google Meet / Zoom / Teams (PrintWindow, không đen), toàn màn hình hoặc camera."),
        ("2. Quét định kỳ:", "Mỗi 3–60 giây chấm 1 khung bằng Effort + Physics + CoC (~1,3–1,5 s/khung CPU sau nạp model)."),
        ("3. Cảnh báo 2 mức:", "1 khung nghi vấn → cảnh báo sớm; ≥ 2/3 lần gần nhất → banner xác nhận + âm báo."),
        ("4. Bằng chứng cục bộ:", "Xuất JSON / Markdown / PNG trong data/meeting_guard/ — không gửi cloud."),
    ], size=12.5, space_after=9)
    _rect(s, 8.68, 5.76, 3.90, 0.72, SOFT_BLUE, ACCENT, rounded=True, border_pt=0.9)
    _textbox(
        s, 8.80, 5.83, 3.66, 0.58,
        "Demo 1 click: Chay_Demo_Meeting.bat\n→ Ctrl+Shift+M → Bắt đầu giám sát",
        size=12.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # --- SLIDE 11: Giao diện, ipkit & Tab Tăng cường ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 11, "Gắn kết môn học", "Giao diện Phân tích, thư viện ipkit & Tab Tăng cường",
        "Chỉ vào ảnh giao diện Phân tích thật: có Rèm so sánh kéo qua lại, thanh Colorbar TruFor [0..1] và nút Xuất báo cáo. "
        "Giải thích rõ vai trò học thuật của ipkit (17 module NumPy thuần) và nguyên tắc tách ly Tab Tăng cường."
    )
    _add_image_fit(s, "docs/report/figures/v2/fig_10_gui_analyze_current.png", 0.55, 1.48, 7.65, 5.20)
    tf_i1 = _card(s, 8.48, 1.46, 4.30, 2.52, "Tiện ích nổi bật trên UI", ACCENT, title_size=14.8, body_offset=0.50)
    _add_lines(tf_i1, [
        ("Rèm so sánh:", "Kéo trái/phải soi ảnh gốc và heatmap."),
        ("Colorbar TruFor:", "Thang xác suất pixel [0,00 .. 1,00]."),
        ("Quét thư mục:", "Chạy hàng loạt, xuất CSV/JSON."),
        ("Lịch sử & Cài đặt:", "SQLite WAL + SHA-256; thresholds.yaml."),
    ], size=12.0, space_after=6)

    tf_i2 = _card(s, 8.48, 4.18, 4.30, 2.52, "ipkit & Tab Tăng cường (Chỉ xem)", V_INC, title_size=14.8, body_offset=0.50)
    _add_lines(tf_i2, [
        ("ipkit (17 module):", "NumPy thuần (Chương 2–7): FFT, Otsu, morphology, Harris, HOG, SVM/MLP/CNN."),
        ("Dùng thật:", "Chẩn đoán quang học camera (Luma, Clip%, Laplacian nét)."),
        ("Tab Tăng cường:", "7 toán tử + NAFNet — KHÔNG đưa ngược vào bộ dò pháp y."),
    ], size=12.0, space_after=6)

    # --- SLIDE 12: Tổ chức code & Kịch bản Demo ---
    s = prs.slides.add_slide(blank)
    _chrome(
        s, 12, "Mã nguồn & Demo", "Tổ chức code (src/imageguard/) & Kịch bản Demo 5 phút",
        "Giúp thầy hình dung nhanh cấu trúc dự án gọn gàng và chuẩn bị bước sang phần demo thực tế."
    )
    tf_code = _card(s, 0.55, 1.48, 5.95, 5.20, "Các module code chính", NAVY)
    _add_lines(tf_code, [
        ("cli.py · imageguard_gui.py:", "Điểm vào dòng lệnh và giao diện .exe."),
        ("core/:", "io.py (safe_open), enums.py (5 Verdict), config.py (YAML), metadata.py (EXIF/DQT/C2PA)."),
        ("forensics/:", "registry.py (lazy-load), fusion.py, keypoint/, block/, auxiliary/, ml/, video/scan.py."),
        ("services/ & storage/:", "analysis_service.py, report_service.py, SQLite WAL (db.py), artifacts.py."),
        ("ui/:", "main_window.py, workers.py (QThreadPool), meeting_guard_dialog.py, window_capture.py, live_demo_dialog.py."),
        ("configs/ & models/:", "thresholds.yaml + 15 model ONNX pin SHA-256."),
    ], size=13.8, space_after=11)

    tf_demo = _card(s, 6.83, 1.48, 5.95, 5.20, "Lộ trình Demo trực tiếp (5 phút)", ACCENT)
    _add_lines(tf_demo, [
        ("Chuẩn bị (30 s):", "Chạy Chay_Demo_Bao_Ve.bat (kiểm tra camera + ONNX)."),
        ("Phút 1–2 (F5):", "Phòng trình diễn (Ctrl+Shift+D) → webcam thật → portrait_p15 + HyperSwap-256 → gốc 0/6 vs giả 6/6."),
        ("Phút 2–3 (F6/F10):", "Quay màn hình bằng USB (CoC) hoặc đối chứng 2 camera (ArcFace)."),
        ("Phút 3–4 (F7):", "Copy-Move trực tiếp trên ảnh thật, kéo rèm & bật Xác nhận chéo."),
        ("Phút 4–5:", "Meeting Guard (Ctrl+Shift+M) + mở thư mục bằng chứng JSON/MD/PNG."),
        ("Dự phòng:", "Thư mục demo_backup/ sẵn clip & plate khi hội trường ngược sáng."),
    ], size=13.8, space_after=11)

    # --- SLIDE 13: Hạn chế & Kết thúc ---
    s = prs.slides.add_slide(blank)
    _set_bg(s, NAVY)
    _rect(s, 0, 0, 0.24, 7.5, ACCENT)
    _textbox(s, 0.85, 0.72, 11.5, 0.34, "MINH BẠCH KHOA HỌC & TỔNG KẾT", size=12, bold=True, color=SKY)
    _textbox(s, 0.85, 1.08, 11.5, 0.70, "Hạn chế trung thực & Hướng phát triển", size=32, bold=True, color=WHITE)

    _rect(s, 0.85, 2.02, 5.70, 3.65, NAVY_SOFT, ACCENT, rounded=True, border_pt=1.0)
    _textbox(s, 1.12, 2.22, 5.15, 0.38, "Hạn chế cần nêu thẳng với hội đồng", size=17.5, bold=True, color=SKY)
    tf_lim = _textbox(s, 1.12, 2.72, 5.15, 2.75)
    _add_lines(
        tf_lim,
        [
            ("Không khẳng định 100%:", "Chỉ là dấu hiệu kỹ thuật, không thay thế giám định viên pháp y."),
            ("Ảnh/video nén quá mạnh:", "JPEG q≤70 làm mờ vết cảm biến Bayer CFA; nên cần phối hợp Effort."),
            ("Mẫu thử & hiệu chuẩn:", "Các ngưỡng còn cần hiệu chuẩn trên bộ dữ liệu lớn đa thiết bị."),
            ("Tốc độ CPU & giấy phép:", "Model Effort/neural chạy chậm trên CPU; model nghiên cứu phi thương mại."),
        ],
        size=13.0, space_after=9, lead_color=WHITE, text_color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    _rect(s, 6.95, 2.02, 5.55, 3.65, NAVY_SOFT, V_SUSP, rounded=True, border_pt=1.0)
    _textbox(s, 7.22, 2.22, 5.0, 0.38, "Hướng phát triển tiếp theo", size=17.5, bold=True, color=RGBColor(0xFC, 0xD3, 0x4D))
    tf_fut = _textbox(s, 7.22, 2.72, 5.0, 2.75)
    _add_lines(
        tf_fut,
        [
            ("Xác thực chữ ký C2PA:", "Nâng từ dò hộp dữ liệu lên kiểm tra chữ ký mật mã X.509/COSE."),
            ("Mở rộng tập dữ liệu:", "Hiệu chuẩn xác suất (ECE/Temperature Scaling) trên FF++/DFDC/WildDeepfake."),
            ("Tổng quát hóa SBI+NPR:", "Mở rộng tập huấn luyện ngoài studio để giảm lệch miền trên webcam mờ."),
            ("Âm thanh đa phương thức:", "Kết hợp phát hiện giả mạo giọng nói (audio deepfake) cho Meeting Guard."),
        ],
        size=13.0, space_after=9, lead_color=WHITE, text_color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    _textbox(
        s, 0.85, 6.08, 11.65, 0.65,
        "Cảm ơn thầy và hội đồng đã lắng nghe!  ·  Sẵn sàng Demo & Trả lời câu hỏi",
        size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    _textbox(
        s, 0.85, 6.80, 11.65, 0.32,
        "Tài liệu học sâu kèm mã nguồn: docs/Tai_lieu_Hoc_va_Hieu_Du_An_ImageGuard.docx  ·  13 / 13",
        size=11, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER,
    )
    s.notes_slide.notes_text_frame.text = (
        "Tổng kết lại, điểm mạnh nhất của đồ án là tính minh bạch, giải thích được và tái lập được. "
        "Nhóm em xin cảm ơn thầy và sẵn sàng trình diễn trực tiếp cũng như trả lời câu hỏi phản biện."
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    make_slides()
