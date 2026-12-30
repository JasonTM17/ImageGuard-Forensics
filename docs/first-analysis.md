# Thực hành đọc báo cáo đầu tiên

[Trang dự án](../README.md) · [Tra cứu JSON](forensic-report-schema.md) · [Lịch sử và SQLite](database.md)

Bài thực hành dùng một ảnh PNG có sẵn, không cần camera hay trọng số ONNX. Sau khi hoàn thành, bạn có thể kiểm tra một lệnh có thành công hay không, giải thích vì sao hai phương pháp trả điểm khác nhau và tìm lại đúng tệp kết quả.

## 1. Nhận diện đầu vào

![Bảng ghép gồm ảnh gốc, ảnh đã dán và hai bản đồ định vị](report/figures/chuyen_sau/03_so_khop_diem_va_khoi.png)

Ảnh trên có kích thước **1.990 × 640 pixel**. Đây là một tệp duy nhất chứa bốn cột. Khi đưa cả bảng vào ứng dụng, các chi tiết giống nhau giữa các cột cũng tạo ra cặp khớp. Đây là lý do có thể nhận cảnh báo ngay cả khi chỉ muốn minh họa thuật toán.

Muốn đánh giá độ chính xác định vị, cần đưa vào từng ảnh độc lập và so với mặt nạ tham chiếu cùng kích thước. Xem [quy trình đánh giá](evaluation-methodology.md).

Hoàn thành [cài đặt](../README.md#chạy-thử), mở PowerShell ở thư mục chứa `pyproject.toml` và chạy các khối lệnh dưới đây trong cùng một phiên.

```powershell
$py = ".\.venv\Scripts\python.exe"
$anh = ".\docs\report\figures\chuyen_sau\03_so_khop_diem_va_khoi.png"
if (!(Test-Path -LiteralPath $py)) { throw "Chưa tìm thấy Python trong .venv" }
if (!(Test-Path -LiteralPath $anh)) { throw "Kiểm tra lại thư mục gốc của repo" }
& $py -m imageguard analyze --help
```

## 2. Đọc kết quả mà không ghi lịch sử

```powershell
$raw = & $py -m imageguard analyze $anh --methods keypoint,block --no-persist
$exitCode = $LASTEXITCODE
if ($exitCode -ne 0) { throw "Phân tích thất bại ($exitCode) $raw" }
$report = ($raw -join [Environment]::NewLine) | ConvertFrom-Json
$report | Select-Object image_name, image_width, image_height, overall_verdict
$report.methods | Format-Table method, verdict, score, has_mask
$report.methods | Select-Object method, score_definition | Format-List
$report.limitations
```

Đọc toàn bộ stdout rồi mới chuyển sang JSON. Một báo cáo có nhiều dòng. Giữ riêng stderr vì lỗi cú pháp có thể xuất hiện ở đó.

### Một lần chạy trên ảnh minh họa

| Trường `method` | `verdict` quan sát được | `score` | Ý nghĩa |
| --- | --- | ---: | --- |
| `copy_move_keypoint` | `suspicious_indication` | 2.597 | Số cặp điểm còn lại sau khi kiểm tra hình học bằng RANSAC |
| `copy_move_block` | `suspicious_indication` | 0,363 | Tỷ lệ diện tích mặt nạ trên toàn bộ bảng ghép, khoảng 36,3% |
| `exif_audit` | `inconclusive` | `null` | Phần kiểm tra siêu dữ liệu được thêm mặc định. Không có điểm số để so sánh |

Các số trên minh họa cách đọc kết quả trên đúng tệp này. Phiên bản OpenCV, cấu hình và tiền xử lý có thể ảnh hưởng đến số cặp khớp. **36,3% là diện tích mặt nạ**, không phải xác suất ảnh đã chỉnh sửa. Xem [Keypoint](algorithms/02-keypoint.md) và [Block DCT](algorithms/03-block.md) để hiểu cách tạo từng loại bằng chứng.

### Chọn bước tiếp theo

```mermaid
flowchart TD
    A["Chạy analyze"] --> B{"Mã thoát"}
    B -->|2| C["Đọc stderr và kiểm tra tham số"]
    B -->|1| D["Đọc code, message và detail"]
    B -->|0| E["Đọc overall_verdict và limitations"]
    E --> F{"Phương pháp cần xem có áp dụng được?"}
    F -->|Không| G["Kiểm tra định dạng, chất lượng và mô hình"]
    F -->|Có| H["Đối chiếu điểm, vùng ảnh và bằng chứng"]
```

Khi tích hợp với chương trình khác, xử lý thêm trường hợp tiến trình dừng bất thường hoặc stdout rỗng. Không tự gán `no_indication` cho một lần chạy bị lỗi.

## 3. Kiểm tra một phương pháp không áp dụng được

Giữ nguyên PNG và chỉ yêu cầu ELA. Lệnh này vẫn có thể chạy thành công dù phép thử JPEG không phù hợp.

```powershell
$rawEla = & $py -m imageguard analyze $anh --methods ela --no-persist
if ($LASTEXITCODE -ne 0) { throw "Không đọc được báo cáo ELA" }
$ela = ($rawEla -join [Environment]::NewLine) | ConvertFrom-Json
$ela.methods | Where-Object method -eq "ela" | Format-List verdict, score, limitations
$ela.overall_verdict
```

Trên ảnh mẫu, ELA trả `not_applicable` và báo cáo chung trả `inconclusive`. Muốn khảo sát dấu vết nén JPEG, hãy dùng tệp JPEG cần kiểm tra ngay từ đầu. Việc đổi PNG sang JPEG sẽ tạo thêm một lần nén do chính bạn thực hiện.

## 4. Lưu một lần chạy và tìm lại bằng chứng

Bước này **ghi dữ liệu** vào `data/` khi chạy từ mã nguồn tại thư mục gốc. Tham số `--fusion-policy corroborated` bật kiểm tra chéo khi Keypoint là phương pháp duy nhất báo nghi vấn. Với ảnh mẫu, cả Keypoint và Block cùng báo nghi vấn nên kết quả chung vẫn là `suspicious_indication`.

```powershell
$rawSaved = & $py -m imageguard analyze $anh --methods keypoint,block --fusion-policy corroborated
if ($LASTEXITCODE -ne 0) { throw "Không tạo được báo cáo" }
$saved = ($rawSaved -join [Environment]::NewLine) | ConvertFrom-Json
$saved | Select-Object report_id, image_sha256, thresholds_hash, overall_verdict, limitations
$folder = Join-Path ".\data\artifacts" $saved.report_id
$jsonPath = Join-Path $folder "report.json"
if (!(Test-Path -LiteralPath $jsonPath)) { throw "Kiểm tra limitations và quyền ghi thư mục data" }
$disk = Get-Content -LiteralPath $jsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($disk.report_id -ne $saved.report_id) { throw "Sai lần phân tích" }
if ($disk.image_sha256 -ne (Get-FileHash -LiteralPath $anh -Algorithm SHA256).Hash) {
    throw "Nội dung ảnh hiện tại khác ảnh trong báo cáo"
}
Get-ChildItem -LiteralPath $folder | Select-Object Name, Length
```

| Tệp cần mở | Câu hỏi cần trả lời |
| --- | --- |
| `report.json` | Phiên bản công cụ, phương pháp và giới hạn nào đi kèm kết luận? |
| `copy_move_keypoint_pairs.png` | Các cặp khớp nằm trong cùng một cột hay nối hai cột khác nhau? |
| `copy_move_keypoint_mask.png` và `copy_move_block_mask.png` | Hai phương pháp có cùng đánh dấu một vùng không? |
| Các tệp kết thúc bằng `_heat.png` | Tín hiệu tập trung ở đâu so với đường biên và họa tiết lặp? |

Tệp hình chỉ xuất hiện nếu phương pháp tạo ra dữ liệu tương ứng và thao tác lưu thành công. Với `--no-persist`, `has_mask=true` cho biết kết quả có mặt nạ trong bộ nhớ, không đảm bảo có PNG trên đĩa.

## 5. Ghi nhận kết quả để người khác kiểm tra lại

Lưu mã lần chạy, tên tệp và SHA-256, `thresholds_hash`, lệnh đã dùng, phiên bản công cụ và giới hạn của từng phương pháp. Ghi riêng chính sách fusion trong biên bản vì [JSON cấp gốc](forensic-report-schema.md) không có trường `fusion_policy`.

> **Ví dụ nhận xét.** Keypoint và Block cùng phát hiện các vùng tương ứng trên bảng ghép bốn cột. Các cột lặp lại cùng cảnh nên cần kiểm tra từng ảnh gốc riêng trước khi xác định vùng chỉnh sửa.

Trước khi chia sẻ kết quả, rà lại tên tệp, siêu dữ liệu và vùng ảnh có thể nhận ra người tham gia. Chỉ gửi những bằng chứng được phép chia sẻ.
