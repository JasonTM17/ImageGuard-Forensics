# ImageGuard Forensics

[![Trạng thái CI nhánh main](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml) · [Python ≥ 3.13](pyproject.toml) · [MIT](LICENSE) · [Điều kiện sử dụng mô hình](docs/third-party-models.md)

**Phân tích dấu hiệu chỉnh sửa ảnh, định vị vùng nghi vấn và sàng lọc khuôn mặt trên video, camera hoặc màn hình cuộc họp.**

[Mô tả kỹ thuật](#mô-tả-kỹ-thuật) · [Chạy thử](#chạy-thử) · [Bài thực hành](docs/first-analysis.md) · [Kiến trúc](docs/architecture.md) · [Hướng dẫn sử dụng](docs/user-guide.md) · [Thư viện tài liệu](docs/README.md) · [English](docs/README.en.md)

ImageGuard là ứng dụng desktop hỗ trợ kiểm tra dấu hiệu chỉnh sửa ảnh và video. Với một ảnh đơn, bạn có thể tìm các vùng có cấu trúc trùng lặp, xem cặp điểm tương ứng và đối chiếu bản đồ bất thường. Với video hoặc cuộc họp, bạn có thể tìm khung hình và khuôn mặt cần xem lại. CLI xuất JSON để đối chiếu kết quả giữa các lần chạy.

![Giao diện phân tích với lớp màu phủ lên ảnh đường phố và bảng kết quả bên phải](docs/report/figures/v2/fig_10_gui_analyze_current.png)

> [!IMPORTANT]
> Vùng màu cho biết nơi cần kiểm tra. Họa tiết lặp, nén lại hoặc khuôn mặt quá nhỏ có thể làm sai lệch kết quả. Không dùng một điểm số để kết luận ảnh là thật, giả hay xác định danh tính người tham gia.

## Mô tả kỹ thuật

ImageGuard xử lý hai câu hỏi khác nhau. **Phát hiện** cho biết phép thử nào tìm thấy dấu hiệu đáng xem lại. **Định vị** cho biết dấu hiệu nằm ở vùng ảnh, khuôn mặt hoặc thời điểm nào. Một bộ dò có thể trả điểm cho cả ảnh mà không tạo được mặt nạ đủ tin cậy để khoanh vùng.

Ứng dụng dùng **Python, PySide6, NumPy và OpenCV**. Giao diện và CLI cùng gọi [dịch vụ phân tích](src/imageguard/services/analysis_service.py) cho ảnh tĩnh. Phần tính toán nằm trong [forensics](src/imageguard/forensics/) và có thể chạy độc lập với giao diện Qt. Các mô hình học sâu tùy chọn chạy qua ONNX Runtime. Phép thử Keypoint, Block và ELA chạy được khi chưa tải trọng số.

| Dấu hiệu cần tìm | Phương pháp | Bằng chứng cần kiểm tra |
| --- | --- | --- |
| Một chi tiết xuất hiện ở nhiều vị trí trong cùng ảnh | SIFT hoặc ORB, ghép cặp và kiểm tra hình học bằng RANSAC | Cặp điểm, số cặp phù hợp với phép biến đổi, mặt nạ hai phía |
| Một vùng được dịch sang vị trí khác | DCT trên khối chồng lấn và bỏ phiếu theo vectơ dịch | Hướng dịch lặp lại, số phiếu và tỷ lệ diện tích mặt nạ |
| Nén JPEG không đồng đều | ELA ở nhiều mức chất lượng | Bản đồ sai khác sau nén lại và phân vị thứ 99 của cường độ sai khác |
| Vùng ảnh có dấu hiệu cắt ghép | TruFor, kết hợp thông tin màu và dấu vết nhiễu | Điểm toàn ảnh, bản đồ bất thường và độ tin cậy theo điểm ảnh |
| Bất thường trên khuôn mặt | Định vị bằng YuNet, đối chiếu tín hiệu xử lý ảnh và các bộ phân loại được chọn | Vị trí mặt, điểm theo phương pháp, chất lượng vùng cắt và mốc thời gian |

<details>
<summary><strong>1. Từ tệp ảnh đến hệ tọa độ của mặt nạ</strong></summary>

[Hàm mở ảnh](src/imageguard/core/io.py) kiểm tra kích thước tệp, chữ ký định dạng và kích thước khai báo trong phần đầu ảnh trước khi giải mã toàn bộ. Cấu hình mặc định giới hạn tệp ở **100 MiB** và ảnh ở **80 triệu pixel**. Ứng dụng tính SHA-256 trên chuỗi byte gốc và áp dụng hướng xoay EXIF cho ảnh dùng để phân tích.

Hai thông tin này phục vụ hai việc riêng. SHA-256 giúp đối chiếu tệp đầu vào giữa các lần chạy. Kích thước sau xoay là mốc để căn mặt nạ lên ảnh hiển thị. Khi thuật toán dùng bản thu nhỏ, mặt nạ được đưa về kích thước ảnh sau xoay. Phóng mặt nạ lên không khôi phục được chi tiết đã mất trong lúc thu nhỏ.

Ví dụ, nếu một vùng chỉ rộng 8 pixel trên ảnh có cạnh dài 3.072 pixel, khi thu cạnh đó về 768 pixel, vùng này chỉ còn rộng khoảng 2 pixel. Đây là một lý do để xem lại ảnh ở độ phân giải ban đầu khi nghi có chỉnh sửa nhỏ.

</details>

<details>
<summary><strong>2. Copy-move bằng điểm đặc trưng và kiểm tra hình học</strong></summary>

[Keypoint](src/imageguard/forensics/keypoint/pipeline.py) tìm các điểm đặc trưng trên ảnh xám rồi mô tả vùng lân cận của từng điểm. SIFT là lựa chọn mặc định. Có thể chọn ORB trong cấu hình. Việc đối chiếu diễn ra **trong cùng một ảnh**, nên không cần ảnh gốc tham chiếu để tìm ứng viên.

1. [Bộ ghép cặp](src/imageguard/forensics/keypoint/matchers.py) loại chính điểm truy vấn và so khoảng cách đến hai ứng viên gần nhất. Với ngưỡng mặc định, ứng viên đầu phải thỏa `d₁ < 0,8 × d₂`. Cặp quá gần nhau về vị trí cũng bị loại.
2. [Bước xác minh](src/imageguard/forensics/keypoint/geo_verify.py) dùng RANSAC để tìm phép biến đổi affine giải thích được nhiều cặp. Các cặp còn lại có thể được nhóm theo độ dịch chuyển để kiểm tra thêm những vùng sao chép độc lập.
3. Điểm số đếm các cặp phù hợp với hình học đã ước lượng. Khi có đủ đặc trưng, dưới 4 cặp tương ứng với `no_indication`, từ 4 đến 9 cặp là `inconclusive`, từ 10 cặp trở lên đạt ngưỡng nghi vấn ban đầu.

**Ngoại lệ quan trọng.** Nếu có dưới 50 điểm đặc trưng, phương pháp có thể thiếu dữ liệu để kết luận. Nếu mặt nạ phủ hơn một nửa ảnh, hệ thống chuyển kết quả Keypoint về `inconclusive` vì họa tiết lặp tự nhiên có thể tạo rất nhiều cặp khớp. Mặt nạ bao gồm cả hai phía của cặp, nên không tự xác định được phía nào được sao chép trước.

</details>

<details>
<summary><strong>3. Copy-move bằng khối DCT và bỏ phiếu theo độ dịch chuyển</strong></summary>

[Block](src/imageguard/forensics/block/pipeline.py) dùng bản làm việc có cạnh dài tối đa 768 pixel theo cấu hình mặc định. [Bộ trích đặc trưng](src/imageguard/forensics/block/dct_blocks.py) trượt cửa sổ 16 × 16 pixel từng bước một pixel, loại khối quá phẳng và giữ 24 hệ số DCT đầu theo thứ tự zigzag sau lượng tử hóa. Cách biểu diễn này ưu tiên các thành phần tần số thấp.

[Bộ bỏ phiếu](src/imageguard/forensics/block/voting.py) sắp xếp các vector đặc trưng, tìm những khối tương tự và xét độ dịch giữa từng cặp. Ví dụ, từ tọa độ (40, 60) đến (120, 90), độ dịch là (80, 30). Nếu nhiều cặp lân cận cùng cho độ dịch này, chúng cung cấp bằng chứng về một vùng được dịch chuyển nhất quán.

Theo cấu hình mặc định, một độ dịch cần ít nhất 8 phiếu. Sau khi dựng mặt nạ, điểm Block bằng **số pixel thuộc mặt nạ chia cho tổng số pixel ảnh**. Mặt nạ khác rỗng nhưng phủ dưới 1% cho kết quả chưa đủ bằng chứng. Từ 1% trở lên đạt ngưỡng nghi vấn của Block. Phép xoay, lật hoặc đổi tỷ lệ có thể làm mất sự tương ứng giữa các khối.

</details>

<details>
<summary><strong>4. Phân biệt dấu vết nén JPEG, cắt ghép và bất thường trên mặt</strong></summary>

- [ELA](src/imageguard/forensics/auxiliary/ela.py) nén lại JPEG ở các mức chất lượng 75, 85, 90 và 95, khuếch đại sai khác rồi tổng hợp thành bản đồ. Phân vị thứ 99 mô tả phần có sai khác lớn. Biên chữ và vật thể tương phản cao cũng dễ nổi bật. ELA chỉ cung cấp tín hiệu bổ trợ.
- [TruFor](src/imageguard/forensics/ml/splicing_trufor.py) tách điểm phát hiện toàn ảnh khỏi thông tin định vị. Khi đọc bản đồ, đối chiếu vùng bất thường với độ tin cậy ở chính vùng đó. Tỷ lệ diện tích được tô và điểm phát hiện toàn ảnh là hai đại lượng khác nhau.
- [Phân tích từng khuôn mặt](src/imageguard/forensics/ml/deepfake_physics.py) khảo sát các dấu vết như nội suy màu, nhiễu dư và chênh lệch phổ tần số giữa các vùng. Trên ảnh nhiều người, cần giữ liên kết giữa điểm và khung bao của từng mặt. Với nguồn họp, [bước đối chiếu](src/imageguard/forensics/video/meeting.py) dùng vị trí chồng lấp để tránh ghép nhầm bằng chứng của hai người.
- [Quét video](src/imageguard/forensics/video/scan.py) phân bố các mốc lấy mẫu trên chiều dài tệp khi biết tổng số khung. Nếu một khung mờ, bộ quét có thể tìm khung nét hơn trong phạm vi cho phép. Hãy dùng thời điểm thực tế trong báo cáo để tua lại. Một đoạn chỉnh sửa ngắn giữa hai mốc có thể bị bỏ qua.

</details>

<details>
<summary><strong>5. Tổng hợp bằng chứng và tái kiểm tra kết quả</strong></summary>

[Hàm tổng hợp](src/imageguard/forensics/fusion.py) xét trạng thái của từng phương pháp. Điểm Keypoint là số cặp, điểm Block là tỷ lệ diện tích và điểm ELA là cường độ sai khác. Lấy trung bình ba số này sẽ làm mất ý nghĩa của từng phép đo.

Ví dụ, Keypoint có 12 cặp đã xác minh và mặt nạ nhỏ hơn 50%, còn Block có đủ khối để đối chiếu nhưng không tìm thấy vùng phù hợp. Nếu chỉ xét hai kết quả khả dụng này, chính sách `any` giữ cảnh báo Keypoint. Chính sách `corroborated` chuyển kết quả chung về `inconclusive` do thiếu bằng chứng hỗ trợ. Kết quả riêng của hai phương pháp vẫn được giữ để kiểm tra lại.

Các ngưỡng trên mô tả [cấu hình mặc định](configs/thresholds.yaml). Khi trích kết quả, ghi cả `image_sha256`, `report_id`, `thresholds_hash`, chính sách tổng hợp và phiên bản mô hình. [Bài thực hành](docs/first-analysis.md) hướng dẫn cách đọc các trường này và tìm mặt nạ tương ứng trong [kho kết quả](docs/database.md).

</details>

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
