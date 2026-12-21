"""Tạo PPT các chức năng chính của ImageGuard Forensics."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

NAVY = RGBColor(0x0F, 0x1E, 0x3C)
ACCENT = RGBColor(0x00, 0xB4, 0xD8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT = RGBColor(0x22, 0x2B, 0x3A)

SLIDES = [
    ("Tổng quan dự án", [
        "Ứng dụng desktop (Python + PySide6) phân tích ảnh số, video và camera trực tiếp",
        "Mục tiêu: phát hiện DẤU HIỆU nghi vấn chỉnh sửa / Deepfake / ảnh do AI sinh",
        "Nguyên tắc: không khẳng định ảnh giả; thiếu tín hiệu → INCONCLUSIVE",
        "Đồ án môn Xử lý ảnh số",
    ]),
    ("1. Pháp y ảnh tĩnh", [
        "Copy-move: keypoint SIFT/ORB và block DCT",
        "ELA + JPEG ghost: bất thường nén JPEG",
        "Noise / local-MAD, phân tích tần số, splicing",
        "Metadata: EXIF thumbnail, bảng lượng tử DQT, marker C2PA/JUMBF",
        "Fusion verdict 5 trạng thái, chính sách any / corroborated",
    ]),
    ("2. Phát hiện Deepfake & ảnh AI", [
        "aigen_cues: đỉnh phổ lưới upsampling, dốc phổ, nhiễu dư (không cần model)",
        "deepfake_physics: Bayer CFA, SRM, FFT slope, chroma-lattice",
        "deepfake_multicam: đối chiếu 2 cảm biến, ArcFace, landmark EAR/MAR/yaw",
        "Model ONNX: GenConViT, CoC + ensemble",
        "Temporal shimmer/pulse cho video",
    ]),
    ("3. Quét video Deepfake", [
        "Bắt khung đều theo thời lượng, chạy bộ dò trên từng khung",
        "Cảnh báo kèm mốc giây + verdict tổng thận trọng",
        "CLI: python -m imageguard video <video>",
        "GUI: nút Quét video Deepfake…, bảng cảnh báo, xuất JSON",
    ]),
    ("4. Camera trực tiếp", [
        "Webcam / USB / IoT camera, chẩn đoán quang học",
        "Đa camera độc lập; Dual-Camera Cross-Sensor",
        "Tạo mẫu thử gắn mặt: Classical Laplacian và Neural (HyperSwap-256)",
        "Phát lên OBS Virtual Camera để kiểm tra trong Meet",
    ]),
    ("5. Meeting Guard (Ctrl+Shift+M)", [
        "Nguồn: cửa sổ Meet/Zoom/Teams, toàn màn hình, camera",
        "Chấm khung mỗi 3–60 giây (effort + physics + screen)",
        "Cảnh báo sớm (1 khung) và cảnh báo đỏ + âm báo (2/3 lần quét)",
        "Evidence pack JSON / Markdown / PNG, bảng theo giây",
    ]),
    ("6. Khôi phục & hiệu chuẩn camera", [
        "Super-Resolution",
        "Match Histogram",
        "Lọc tần số FFT",
    ]),
    ("7. Tiện ích & đánh giá", [
        "Rèm so sánh trước/sau, colorbar TruFor, quét thư mục hàng loạt",
        "Xuất báo cáo và bằng chứng",
        "Khung đánh giá seed cố định, script đối chứng tái lập",
        "Kiểm toán vùng mặt theo giải phẫu",
    ]),
    ("Demo & hạn chế", [
        "Demo: Chay_Demo_Meeting.bat → Ctrl+Shift+M → Bắt đầu giám sát",
        "Đối chứng: ảnh gốc inconclusive (0,5652); ảnh tráo mặt suspicious (0,9616)",
        "Hạn chế: mẫu thử nhỏ, ảnh nén mạnh khó, ngưỡng chưa hiệu chuẩn bộ lớn",
        "Kết quả là gợi ý điều tra, không thay thế chuyên gia",
    ]),
]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    s = prs.slides.add_slide(blank)
    bg(s, NAVY)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(3)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    p.text = "ImageGuard Forensics"
    p.font.size, p.font.bold, p.font.color.rgb = Pt(54), True, WHITE
    p = tb.add_paragraph()
    p.text = "Các chức năng chính — phân tích dấu hiệu chỉnh sửa & Deepfake"
    p.font.size, p.font.color.rgb = Pt(26), ACCENT

    for title, bullets in SLIDES:
        s = prs.slides.add_slide(blank)
        bg(s, WHITE)
        bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.3))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        t = s.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(12), Inches(0.9)).text_frame
        t.text = title
        t.paragraphs[0].font.size = Pt(34)
        t.paragraphs[0].font.bold = True
        t.paragraphs[0].font.color.rgb = WHITE
        body = s.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5)).text_frame
        body.word_wrap = True
        for i, b in enumerate(bullets):
            p = body.paragraphs[0] if i == 0 else body.add_paragraph()
            p.text = "•  " + b
            p.font.size, p.font.color.rgb = Pt(24), TEXT
            p.space_after = Pt(14)

    out = Path(__file__).resolve().parent.parent / "docs" / "ImageGuard_Chuc_Nang_Chinh.pptx"
    out.parent.mkdir(exist_ok=True)
    prs.save(out)
    print(out)


if __name__ == "__main__":
    main()
