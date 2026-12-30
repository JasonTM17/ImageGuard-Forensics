# ImageGuard Forensics

[![Trạng thái CI nhánh main](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml) · [Python ≥ 3.13](pyproject.toml) · [MIT](LICENSE) · [Điều kiện sử dụng mô hình](docs/third-party-models.md)

**Phân tích dấu hiệu chỉnh sửa ảnh, định vị vùng nghi vấn và sàng lọc khuôn mặt trên video, camera hoặc màn hình cuộc họp.**

[Chạy thử](#chạy-thử) · [Bài thực hành](docs/first-analysis.md) · [Kiến trúc](docs/architecture.md) · [Hướng dẫn sử dụng](docs/user-guide.md) · [Thư viện tài liệu](docs/README.md) · [English](docs/README.en.md)

ImageGuard là ứng dụng desktop viết bằng Python và PySide6. Bạn có thể mở ảnh để xem vùng bị sao chép, quét video để tìm mốc cần xem lại hoặc dùng CLI để lấy báo cáo JSON. Với mỗi cảnh báo, hãy kiểm tra phương pháp đã chạy, vùng ảnh liên quan và cảnh báo về chất lượng đầu vào.

![Giao diện phân tích với lớp màu phủ lên ảnh đường phố và bảng kết quả bên phải](docs/report/figures/v2/fig_10_gui_analyze_current.png)

> [!IMPORTANT]
> Vùng màu cho biết nơi cần kiểm tra. Họa tiết lặp, nén lại hoặc khuôn mặt quá nhỏ có thể làm sai lệch kết quả. Không dùng một điểm số để kết luận ảnh là thật, giả hay xác định danh tính người tham gia.

## Bắt đầu theo nhu cầu

| Bạn muốn | Lộ trình |
| --- | --- |
| Thử ứng dụng ngay sau khi clone | [Cài đặt](#chạy-thử) → [Chạy ảnh mẫu](docs/first-analysis.md) → [Xem lịch sử](docs/database.md) |
| Chuẩn bị demo đồ án | [Slide](docs/report/Slide_Bao_cao_ImageGuard_Forensics.pptx) → [Kịch bản thực hành](docs/demo-script.md) → [Câu hỏi phản biện](docs/report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md) |
| Đánh giá một thuật toán | [Dữ liệu](docs/dataset-strategy.md) → [Phép đo](docs/evaluation-methodology.md) → [Ca phát hiện sai](docs/failure-cases.md) |
| Đóng góp mã nguồn | [Kiến trúc](docs/architecture.md) → [JSON](docs/forensic-report-schema.md) → [Kiểm thử và CI](docs/testing-strategy.md) |

## Chọn luồng phân tích

| Câu hỏi | Bắt đầu từ đâu | Kết quả cần xem |
| --- | --- | --- |
| Một vùng ảnh có bị sao chép sang chỗ khác? | [Keypoint và Block](docs/algorithms/comparison.md) | Cặp vùng tương ứng, hình dạng mặt nạ và cấu trúc lặp tự nhiên |
| Ảnh JPEG có vùng nén khác thường? | [ELA và các tín hiệu bổ trợ](docs/algorithms.md) | Sai khác sau nén lại, biên tương phản mạnh và lịch sử xuất ảnh |
| Đoạn nào của video cần xem lại? | [Quét video](docs/video-deepfake-scan.md) | Mốc thời gian, vùng mặt, phương pháp có dữ liệu |
| Hai camera có ghi nhận cùng một biểu cảm? | [Thu nhận camera](docs/camera-dialog.md) | Cặp khung, góc nhìn và độ lệch thời điểm |
| Có cảnh báo khi đang họp? | [Meeting Guard](#giám-sát-cuộc-họp) | Nguồn đang chia sẻ, thời điểm và khung được đánh dấu |
| Cần theo dõi cả thư mục? | [Ingest](docs/ingest.md) | Nhật ký tiếp nhận và báo cáo từng ảnh |

## Chạy thử

Ví dụ dưới đây dùng Windows PowerShell, Git và Python 3.13. Xem [khai báo phụ thuộc](pyproject.toml) và [môi trường đã kiểm tra](docs/environment.md). Nếu đã clone, mở PowerShell tại thư mục chứa `pyproject.toml` và bỏ qua hai dòng đầu.

```powershell
git clone https://github.com/JasonTM17/ImageGuard-Forensics.git
Set-Location ImageGuard-Forensics
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[dev,lama]"
& $py -m imageguard
```

Giữ cửa sổ PowerShell này để dùng tiếp biến `$py`. Sau khi cài đặt, có thể mở lại GUI bằng [run_app.bat](run_app.bat).

### Phép thử đầu tiên không cần trọng số AI

Mở tab **Phân tích**, chọn một ảnh JPEG, bật Keypoint, Block và ELA rồi chạy phân tích. Đổi lớp hiển thị để so sánh từng phương pháp. Để kiểm tra CLI ngay sau khi clone, dùng ảnh PNG có sẵn trong repo.

```powershell
$anh = ".\docs\report\figures\chuyen_sau\03_so_khop_diem_va_khoi.png"
& $py -m imageguard analyze $anh --methods keypoint,block --no-persist
```

Tìm `overall_verdict` trong JSON. Cờ `--no-persist` bỏ qua lưu báo cáo vào lịch sử. Ảnh ví dụ là bảng ghép có nhiều vùng lặp lại, phù hợp để kiểm tra lệnh và định dạng đầu ra. Khi đánh giá thuật toán, hãy thay bằng từng tệp gốc riêng biệt.

### Mô hình và dữ liệu tùy chọn

Gói `lama` cài ONNX Runtime. Trọng số nằm riêng trong `models/`. Xem [điều kiện sử dụng mô hình](docs/third-party-models.md) trước khi tải. Chạy các lệnh sau nếu cần cả Effort, TruFor và SBI.

```powershell
& $py scripts\download_models.py --include-optional
& $py scripts\download_models.py --include-optional --verify-only
```

[Script tải mô hình](scripts/download_models.py) hỗ trợ `--only` để giới hạn dung lượng tải. Nếu thiếu thành phần, kiểm tra cảnh báo của từng bộ dò trước khi diễn giải kết quả. [Dữ liệu nghiên cứu](scripts/download_research_data.py) là gói riêng, không bắt buộc cho phép thử ảnh ở trên.

## Cách đọc báo cáo

Đọc `overall_verdict` cùng `limitations` trước khi xem điểm. Khi một phương pháp không thể chạy, hãy ghi lại điều kiện còn thiếu. Không thay điểm `null` bằng 0.

| Giá trị trong JSON | Bạn nên làm gì? |
| --- | --- |
| `suspicious_indication` | Mở vùng đánh dấu hoặc khung hình liên quan để kiểm tra nguyên nhân |
| `no_indication` | Ghi rõ đã dùng phép thử nào và trên đầu vào nào |
| `inconclusive` | Tìm thêm bằng chứng hoặc nguồn có chất lượng tốt hơn |
| `not_applicable` | Kiểm tra điều kiện áp dụng của phương pháp, chẳng hạn ELA trên PNG |
| `error` | Xem lỗi của phương pháp trước khi sử dụng kết quả chung |

Trong [bài thực hành](docs/first-analysis.md), bạn sẽ đọc JSON bằng PowerShell, đối chiếu điểm Keypoint với diện tích mặt nạ Block và tìm `report.json` theo mã lần chạy.

## Đọc kết quả qua hình ảnh

### Sao chép vùng ảnh

![Từ trái sang phải là ảnh gốc, ảnh đã dán, mặt nạ SIFT hoặc ORB và mặt nạ DCT](docs/report/figures/chuyen_sau/03_so_khop_diem_va_khoi.png)

1. So sánh hai cột đầu. Viền xanh ở cột hai đánh dấu vùng đã dán trong ví dụ.
2. Đọc hai cột cuối độc lập. Keypoint tìm các điểm đặc trưng tương ứng. Block so sánh đặc trưng DCT của các khối ảnh. Hai mặt nạ đỏ có thể phủ diện tích khác nhau.
3. Đối chiếu cả vùng nguồn và vùng đích. Với cửa sổ, gạch lát hoặc hoa văn lặp, nhiều vùng giống nhau có thể xuất hiện ngay từ lúc chụp.
4. Nếu chỉ Keypoint báo nghi vấn, xem [quy tắc kiểm tra chéo](docs/architecture.md#tổng-hợp-kết-quả) trước khi trích kết luận.

### Định vị vùng cắt ghép

![Bốn cột gồm ảnh gốc, ảnh đã ghép, vùng TruFor tô màu và mặt nạ đối chiếu](docs/report/figures/chuyen_sau/05_dinh_vi_cat_ghep_trufor.png)

Trong ví dụ này, vật thể hình tròn xuất hiện ở cột thứ hai. Cột thứ ba là vùng [TruFor](src/imageguard/forensics/ml/splicing_trufor.py) đánh dấu. Cột cuối đối chiếu vùng dự đoán màu đỏ với đường viền xanh của vùng tham chiếu. Hãy nhìn cả phần tô thừa lẫn phần bị bỏ sót dọc theo biên.

Nếu đã có trọng số TruFor và được phép sử dụng theo [giấy phép mô hình](docs/third-party-models.md), chạy lệnh dưới trên **tệp ảnh cần kiểm tra riêng**. Thay đường dẫn ví dụ bằng tệp của bạn.

```powershell
& $py -m imageguard analyze ".\anh-can-kiem-tra.jpg" --methods splicing_trufor --no-persist
```

### Sàng lọc video

Thay đường dẫn bằng video bạn có quyền phân tích. Ví dụ giới hạn số khung quét để xem nhanh.

```powershell
& $py -m imageguard video ".\clip.mp4" --methods deepfake_effort,deepfake_physics,deepfake_screen --max-frames 48
```

![Hai bản video webcam tại giây thứ nhất, bên phải có khung mặt và dòng cảnh báo tương ứng](docs/report/figures/chuyen_sau/02_doi_chieu_video_deepfake.png)

Trong ví dụ, hãy tua tới giây 1,0 rồi xem thêm các khung trước và sau để kiểm tra chuyển động, ánh sáng và độ nét. CLI trả `VideoScanReport` dạng JSON, không ghi lịch sử ảnh. Dùng `suspicious_timestamps_s` để định vị. Một đoạn rất ngắn có thể nằm giữa hai lần lấy mẫu.

### Đối chiếu tín hiệu vùng mặt

![Ảnh webcam gốc, ảnh đã ghép mặt và bản đồ tín hiệu CFA và SRM](docs/report/figures/chuyen_sau/04_ban_do_dau_hieu_cfa_srm.png)

So ba cột ở cùng vị trí trên khuôn mặt. Vùng sáng ở cột phải biểu diễn tín hiệu mạnh hơn trên bản đồ. Ánh sáng, nén và xử lý của camera có thể thay đổi tín hiệu. Khi có video gốc, hãy đối chiếu các khung lân cận và xem [cách bộ dò xử lý từng vùng mặt](src/imageguard/forensics/ml/deepfake_physics.py).

## Camera và cuộc họp

### Đối chiếu hai camera

Mở **Phân tích** → `Ctrl+Shift+D`. Nếu vừa cắm USB, chọn **Dò thiết bị**. Dùng `F8` để xem thử và dừng camera. Chọn hai thiết bị vật lý khác nhau, đặt cùng hướng về người đã đồng ý tham gia.

- **Quét Deepfake 2 camera** lấy một cặp ảnh. Ảnh trái là nguồn chính. Kiểm tra cả hai mặt có đủ rõ và cùng thời điểm hay không trước khi so độ mở mắt, miệng.
- **Quét liên tục 2 camera** dùng các cặp khung mới. Nhấn **Dừng quét** hoặc `Esc` để nhả thiết bị trước khi đổi nguồn.

### Giám sát cuộc họp

Chỉ giám sát khi được phép. Nếu không cần giữ hình, bỏ chọn **Lưu khung nghi vấn**. Nhật ký và điểm vẫn có thể được lưu.

1. Mở Meet bằng Chrome hoặc Edge. Trong ImageGuard, nhấn `Ctrl+Shift+M`, chọn **Tab Meet chạy nền** và **Bắt đầu giám sát**.
2. Trên trang chia sẻ, bấm **Chọn tab Meet**, chọn đúng thẻ rồi bấm **Chia sẻ**. Kiểm tra bộ đếm khung tăng trước khi chuyển tab.
3. Giữ cả hai thẻ mở. Dùng **Xem kết quả** để chọn một dòng cảnh báo và **Xem trực tiếp** để quay lại nguồn.
4. Dừng chia sẻ trước khi chuyển thẻ đã chọn sang nội dung khác. Trang nhận không xác minh được URL của thẻ. Khi thiếu khung mới, ứng dụng chờ nguồn tab.

<details>
<summary>Xem giao diện Meeting Guard và cách đọc một dòng cảnh báo</summary>

![Giao diện giám sát với vùng xem trước, lựa chọn nguồn, bộ dò và bảng kết quả theo thời gian](docs/assets/meeting_guard_ui.png)

Đây là ảnh minh họa một phiên giám sát. Đọc cột thời gian và trạng thái ở bảng dưới, sau đó đối chiếu khung mặt trong vùng xem trước với nguồn đang chọn bên phải. Một khuôn mặt có thể được kiểm tra qua nhiều vùng cắt trong cùng một khung hình. Các lần cắt đó không tạo thêm quan sát độc lập.

</details>

Xem [luồng dữ liệu cục bộ](docs/architecture.md#giám-sát-tab) và [kịch bản kiểm tra Meet với OBS](docs/report/Huong_dan_Test_Meet_That.md).

## Kiến trúc tổng quan

```mermaid
flowchart TB
    A["GUI PySide6"] --> I["Phân tích ảnh"]
    B["CLI"] --> I
    C["Ingest thư mục"] --> I
    A --> V["Quét video"]
    B --> V
    A --> M["Meeting Guard"]
    I --> R["ForensicReport"]
    R -->|Khi lưu| D[("SQLite và tệp kết quả")]
    V --> T["Mốc thời gian"]
    M --> F["Cảnh báo theo khung"]
```

[Kiến trúc chi tiết](docs/architecture.md) giải thích ranh giới giữa UI và engine, cách tổng hợp kết quả, lưu báo cáo và xử lý khi nguồn hình gián đoạn.

### Từ câu hỏi đến mã nguồn

| Muốn thay đổi hoặc kiểm tra | Bắt đầu ở | Tài liệu liên quan |
| --- | --- | --- |
| Cú pháp lệnh và mã thoát | [cli.py](src/imageguard/cli.py) | [Hợp đồng JSON](docs/forensic-report-schema.md) |
| Điều kiện mở ảnh và giới hạn tài nguyên | [core/io.py](src/imageguard/core/io.py) | [Xử lý lỗi](docs/security-error-handling.md) |
| Chọn bộ dò và tổng hợp kết quả | [AnalysisService](src/imageguard/services/analysis_service.py) · [Fusion](src/imageguard/forensics/fusion.py) | [Quy tắc kiểm tra chéo](docs/architecture.md#tổng-hợp-kết-quả) |
| Tìm lại kết quả đã lưu | [Storage](src/imageguard/storage/) | [Sơ đồ dữ liệu và truy vấn SQLite](docs/database.md) |
| Gửi khung hình đến thiết bị ảo | [Bộ phát](src/imageguard/evaluation/virtual_camera.py) | [Thời hạn giữ khung](docs/architecture.md#camera-ảo-và-thời-hạn-giữ-khung) |

## Phạm vi đánh giá

Trong [đợt đánh giá CASIA trên 103 cặp](docs/casia-formal-evidence-summary.md), Keypoint báo nghi vấn ở 94 ảnh chỉnh và 22 ảnh gốc. Block ở ngưỡng cơ sở `.01` báo nghi vấn ở 37 ảnh chỉnh và 0 ảnh gốc. Vì vậy, chỉ nhìn số cảnh báo sai sẽ bỏ qua số ảnh chỉnh mà Block không phát hiện được.

Đợt đo này đánh giá từng phương pháp trên tập đã sàng lọc. Kết quả không đại diện cho bộ tổng hợp trong GUI, Deepfake hay cuộc họp trực tiếp. Xem thêm [các ca sai](docs/failure-cases.md) và [giới hạn](docs/limitations.md).

## Khắc phục nhanh

| Hiện tượng | Kiểm tra đầu tiên |
| --- | --- |
| PowerShell không nhận `$py` | Khai báo lại biến ở thư mục repo hoặc dùng trực tiếp `.\.venv\Scripts\python.exe` |
| GUI không mở | Chạy `& $py scripts\verify_env.py --check` rồi xem [hướng dẫn Windows](docs/troubleshooting.md) |
| Bộ dò AI không khả dụng | Kiểm tra trọng số bằng `--verify-only` với cùng lựa chọn mô hình lúc tải |
| Camera đen hoặc bận | Dừng phiên F8, đóng ứng dụng đang giữ camera, dò lại thiết bị |
| Tab không gửi thêm hình | Kiểm tra quyền chia sẻ và thẻ nguồn. Không suy ra cuộc họp an toàn từ khoảng trống dữ liệu |

## Nghiên cứu và phát triển

- [Báo cáo PDF](docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.pdf) · [Slide](docs/report/Slide_Bao_cao_ImageGuard_Forensics.pptx) · [Kịch bản demo](docs/demo-script.md)
- [Danh mục tài liệu](docs/README.md) · [Kiểm thử](docs/testing-strategy.md) · [Quy trình CI](.github/workflows/ci.yml)
- [Đóng góp](CONTRIBUTING.md) · [Bảo mật](SECURITY.md) · [Giấy phép MIT](LICENSE)
