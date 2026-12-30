# Thư viện tài liệu

[Trang dự án](../README.md) · [Kiến trúc](architecture.md) · [Hướng dẫn sử dụng](user-guide.md)

Để chạy thử, bắt đầu từ trang dự án. Khi trích số liệu, đọc điều kiện lấy mẫu và giới hạn của từng nghiên cứu. Các báo cáo và slide phản ánh phiên bản tại thời điểm biên soạn.

## Lộ trình đọc

- **Lần đầu dùng ứng dụng** — thực hiện [bài phân tích ảnh mẫu](first-analysis.md), sau đó mở [lịch sử và thư mục đầu ra](database.md).
- **Phát triển tính năng** — theo dõi [vòng đời một ảnh](architecture.md#vòng-đời-một-ảnh), kiểm tra [JSON đầu ra](forensic-report-schema.md) và chọn [bộ kiểm thử](testing-strategy.md).
- **Chuẩn bị báo cáo** — xem [các phương pháp](algorithms.md), [giới hạn phép đo](limitations.md) và [kết quả CASIA](casia-formal-evidence-summary.md).

## Bắt đầu và vận hành

| Tài liệu | Nội dung |
| --- | --- |
| [Bài thực hành đầu tiên](first-analysis.md) | Đọc kết quả trên ảnh mẫu, đối chiếu SHA-256 và mở lại tệp đã lưu |
| [Sử dụng GUI và CLI](user-guide.md) | Vận hành GUI/CLI, verdict, Enhance, ingest |
| [Ứng dụng thực tiễn](ung-dung-thuc-tien.md) | Ứng dụng thực tiễn, Giám sát họp trực tuyến, 8 bối cảnh, bản đồ môn Xử lý ảnh & kịch bản demo 7 phút |
| [Thu nhận camera](camera-dialog.md) | Luồng hộp thoại camera, worker và hủy thao tác |
| [Quét video](video-deepfake-scan.md) | Quét Deepfake từng khung trên video: CLI/GUI, contract JSON, luật verdict |
| [Tiếp nhận ảnh theo thư mục](ingest.md) | Quét thư mục và ghi nhật ký tiếp nhận |
| [Khắc phục sự cố](troubleshooting.md) | Khắc phục sự cố trên Windows |
| [English README](README.en.md) | Hướng dẫn tiếng Anh, hình ảnh, thuật toán, sơ đồ kiến trúc và ví dụ CLI |

## Kiến trúc và phát triển

| Tài liệu | Nội dung |
| --- | --- |
| [Kiến trúc hệ thống](architecture.md) | Ranh giới thành phần, sơ đồ luồng xử lý và lưu trữ |
| [Thiết kế giao diện](ui-design.md) | Các tab, tác vụ nền và lớp hiển thị bằng chứng |
| [Giao diện dịch vụ](service-interface.md) | Phân tích, tra lịch sử và đánh giá |
| [Cơ sở dữ liệu](database.md) | Sơ đồ quan hệ, truy vấn SQLite và xử lý thiếu tệp kết quả |
| [Cấu trúc báo cáo](forensic-report-schema.md) | Hợp đồng JSON stdout của lệnh `analyze` |
| [Bảo mật và xử lý lỗi](security-error-handling.md) | safe_open, giới hạn tài nguyên |
| [Quyết định thiết kế](decisions.md) | Các quyết định kiến trúc và cơ sở thực nghiệm |
| [Môi trường](environment.md) | Phiên bản runtime đã xác minh |
| [Chiến lược kiểm thử](testing-strategy.md) | Chạy pytest, đọc kết quả GitHub Actions và phân loại bài bị bỏ qua |
| [Hiệu năng](performance.md) | Thời gian wall-clock đo trên một máy |
| [Đóng gói](packaging.md) | PyInstaller; giới hạn build `.exe` |

## Thuật toán và mô hình

| Tài liệu | Nội dung |
| --- | --- |
| [Tổng quan thuật toán](algorithms.md) | Tổng quan thuật toán |
| [Điểm đặc trưng](algorithms/02-keypoint.md) | Pipeline keypoint |
| [Khối DCT](algorithms/03-block.md) | Pipeline block DCT |
| [Đối chiếu phương pháp](algorithms/comparison.md) | So sánh Keypoint và Block |
| [Bộ toán tử xử lý ảnh](image-processing-toolkit.md) | Thư viện toán tử Xử lý ảnh số thuần NumPy (`ipkit`) phục vụ hiệu chuẩn & phân tích phụ trợ |
| [Tăng cường ảnh](enhancement-study.md) | Ảnh dẫn xuất phục vụ quan sát |
| [Mô hình bên thứ ba](third-party-models.md) | Danh mục đầy đủ model ONNX/PyTorch (Effort ICML 2025, SBI, GenConViT, CoC, HyperSwap 1c, FaceDancer, LivePortrait), SHA-256 & licence |
| [Model Forge](modelforge.md) | Model-forge / ONNX (design) |
| [Mở rộng học máy](ml-extension.md) | Logistic DIP hiện có và hướng mạng sâu (design-only) |
| [Cắt ghép ảnh](splicing-study.md) | Các dấu hiệu cắt ghép ở mức thăm dò |

## Dữ liệu và đánh giá

| Tài liệu | Nội dung |
| --- | --- |
| [Chiến lược dữ liệu](dataset-strategy.md) | synthforge, CoMoFoD, split |
| [Phương pháp đánh giá](evaluation-methodology.md) | Metric R1–R5, runner |
| [Bằng chứng CASIA](casia-formal-evidence-summary.md) | Kết quả tổng hợp và mã SHA-256 của dữ liệu lưu ngoài repo |
| [Tổng hợp kết quả ngoại tuyến](fusion-offline-analysis.md) | Đếm verdict gộp trên 103 cặp đã lưu (khám phá) |
| [Đánh giá Deepfake](deepfake-evaluation.md) | Manifest, huấn luyện DIP, grouped CV, test, coverage và chống rò rỉ dữ liệu |
| [Khả năng tổng quát hóa](deepfake-generalization-research.md) | Nghiên cứu tổng quát hóa Deepfake (SBI, Effort, domain shift & Promotion Gate) |
| [Hiệu chuẩn ảnh sinh](aigen-calibration.md) | Hiệu chuẩn `aigen_cues` trên bộ ảnh thật/sinh có nhãn: AUC, Youden, operating point; không tự sửa YAML |
| [Đối chứng vùng mặt](deepfake-facefit-validation-2026-12-02.md) | Đối chứng ca trực 2026-12-02: đo face-fit (cos/drift/SSIM), vật lý detector trên swap neural, camera sống dev0/dev1 |
| [Nhật ký thực nghiệm](experiments.md) | Ghi chép thử nghiệm |
| [Ca sai](failure-cases.md) | Mẫu lỗi đã quan sát |
| [Giới hạn](limitations.md) | Điều kiện làm giảm độ tin cậy |
| [Hiệu chuẩn Keypoint](keypoint-calibration-study.md) | Nghiên cứu offline false-cue keypoint (không đổi ngưỡng shipped) |
| [Tài liệu tham khảo](reading-list.md) | Tài liệu tham khảo |

## Báo cáo và trình diễn

| Tài liệu | Nội dung |
| --- | --- |
| [Nội dung môn học](course-coverage.md) | Bản đồ đối chiếu thuật toán → mã nguồn, kiểm thử |
| [Báo cáo Word](report/Bao_cao_cuoi_ky_ImageGuard_Forensics.docx) | Báo cáo cuối kỳ chính thức (tiếng Việt) |
| [Báo cáo PDF](report/Bao_cao_cuoi_ky_ImageGuard_Forensics.pdf) | Bản PDF xuất đồng bộ từ file Word báo cáo cuối kỳ |
| [Slide PowerPoint](report/Slide_Bao_cao_ImageGuard_Forensics.pptx) | Bộ slide thuyết trình bảo vệ đồ án |
| [Demo 5 phút](report/Kich_ban_Demo_5_phut_ImageGuard.md) | Kịch bản trình diễn trực tiếp 5 phút (Camera USB & Deepfake) |
| [Câu hỏi phản biện](report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md) | Bộ 20 câu hỏi phản biện chuyên sâu & trả lời chuẩn số liệu |
| [Kịch bản trình diễn](demo-script.md) | Kịch bản demo trực tiếp và Q&A hội đồng |
| [Thuật ngữ](glossary.md) | Thuật ngữ và vị trí trong mã nguồn |
| [Kiểm tra Google Meet](report/Huong_dan_Test_Meet_That.md) | Test Google Meet thật: một bên phát mặt Deepfake qua OBS Virtual Camera, bên kia dùng ImageGuard kiểm tra |
