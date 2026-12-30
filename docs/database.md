# Lịch sử phân tích và lưu trữ bằng chứng

[Kiến trúc](architecture.md) · [Thực hành](first-analysis.md) · [Hợp đồng JSON](forensic-report-schema.md)

Một ảnh có thể được phân tích nhiều lần. Khi cần mở lại kết quả, hãy dùng **mã lần chạy**. Khi cần tìm các lần chạy trên cùng nội dung, hãy dùng **SHA-256 của tệp**. Tên tệp có thể thay đổi khi sao chép hoặc trùng với tên của một ảnh khác.

## Hai nơi lưu dữ liệu

| Nơi lưu | Nội dung | Khi nào cần đọc |
| --- | --- | --- |
| `data/imageguard.db` | Chỉ mục SQLite cho ảnh, lần chạy, kết quả phương pháp và đường dẫn tệp | Tra lịch sử, lọc kết quả, so sánh nhiều lần chạy |
| `data/artifacts/<report_id>/` | Báo cáo JSON, hình ảnh đầu ra và bản Markdown nếu đã xuất | Xem lại vùng nghi vấn hoặc trích bằng chứng cho báo cáo |

Khi chạy từ mã nguồn, [data_root()](../src/imageguard/core/paths.py) tính `data/` từ thư mục làm việc. Khi chạy bản PyInstaller, thư mục này nằm cạnh tệp thực thi. Nếu lịch sử trông trống sau khi chuyển cách khởi chạy, kiểm tra vị trí này trước.

**Ví dụ** — chạy lần A với Keypoint và Block, sau đó chạy lần B chỉ với ELA trên cùng một PNG. Nếu cả hai được lưu, bạn có một bản ghi ảnh, hai lần chạy và hai thư mục báo cáo. Một lần chạy thêm với `--no-persist` vẫn có `report_id` trong JSON nhưng không thêm lịch sử.

## Quan hệ dữ liệu

Sơ đồ chỉ hiển thị các cột phục vụ tra cứu. Xem [mô hình SQLAlchemy](../src/imageguard/storage/models.py) để tra kiểu và ràng buộc đầy đủ.

```mermaid
erDiagram
    image_assets ||--o{ analyses : "có lần chạy"
    analyses ||--o{ method_results : "ghi kết quả"
    analyses ||--o{ artifacts : "tham chiếu"
    image_assets {
        int id PK
        string sha256 UK
        string file_name
        int width
        int height
    }
    analyses {
        string id PK
        int image_id FK
        datetime created_at
        string overall_verdict
        string config_hash
    }
    method_results {
        int id PK
        string analysis_id FK
        string method
        string verdict
        float score
    }
    artifacts {
        int id PK
        string analysis_id FK
        string kind
        string method
        string rel_path
    }
```

- `image_assets.sha256` là khóa duy nhất theo nội dung tệp. Ảnh được nén lại có thể có giá trị khác dù trông giống hệt.
- `analyses.id` tương ứng với `report_id` trong JSON. `analyses.config_hash` và `thresholds_hash` cùng lấy từ bản chụp cấu hình ngưỡng.
- `method_results.score` có thể là `NULL`. Đọc cùng `score_definition`, `evidence_json` và `limitations_json` trước khi diễn giải.
- `artifacts.rel_path` tương đối với thư mục gốc của [ArtifactStore](../src/imageguard/storage/artifacts.py). [Repository](../src/imageguard/storage/repository.py) kiểm tra đường dẫn trước khi lưu tham chiếu.

### Thực nghiệm và phiên bản lược đồ

`experiments` và `experiment_results` mô tả đợt đánh giá theo tập dữ liệu, tập con và phương pháp. Khóa ngoại `experiment_results.experiment_id` trỏ đến **khóa số** `experiments.id`. Cột `experiments.experiment_id` là mã văn bản của thí nghiệm. Không ghép hai bảng chỉ vì tên cột giống nhau.

Bảng `meta` giữ `schema_version`. [Khởi tạo SQLite](../src/imageguard/storage/db.py) bật khóa ngoại theo kết nối, cấu hình WAL và kiểm tra phiên bản lược đồ. Nếu phiên bản không khớp, giữ lại cơ sở dữ liệu cùng thư mục kết quả và xác định phiên bản ứng dụng đã tạo chúng trước khi chuyển đổi. Không sửa riêng giá trị phiên bản để bỏ qua kiểm tra.

## Tra cứu chỉ đọc

Sau [bước lưu báo cáo](first-analysis.md#4-lưu-một-lần-chạy-và-tìm-lại-bằng-chứng), mở đúng tệp SQLite ở chế độ chỉ đọc. Ví dụ dưới dùng SQLite CLI nếu máy có cài công cụ này.

```powershell
sqlite3 -readonly .\data\imageguard.db
```

### Tìm các lần chạy gần nhất

```sql
SELECT a.id AS report_id, a.created_at, i.file_name, i.sha256,
       a.overall_verdict, a.config_hash
FROM analyses AS a
JOIN image_assets AS i ON i.id = a.image_id
ORDER BY a.created_at DESC, a.id DESC
LIMIT 10;
```

Đối chiếu `report_id` với JSON. Để lọc đúng một tệp, thêm `WHERE i.sha256 = :sha256` trước `ORDER BY` và truyền tham số từ trình điều khiển SQLite.

### Đối chiếu phương pháp và tệp hình

Hai truy vấn sau dùng cùng tham số `:report_id`. Trong SQLite CLI, có thể đặt giá trị bằng `.parameter set :report_id 'UUID'` sau khi thay `UUID` bằng mã lấy ở truy vấn đầu. Trong Python, truyền `{"report_id": saved_id}` vào `connection.execute`.

```sql
SELECT method, verdict, score, score_definition, limitations_json
FROM method_results
WHERE analysis_id = :report_id
ORDER BY method;
```

```sql
SELECT kind, method, rel_path
FROM artifacts
WHERE analysis_id = :report_id
ORDER BY method, kind;
```

Tách hai truy vấn giúp tránh đếm trùng. Chẳng hạn, nếu ghép ba kết quả phương pháp với sáu tệp chỉ theo mã lần chạy, bạn sẽ nhận 18 dòng dù chỉ có ba phương pháp.

## Từ lúc ghi đến lúc xóa

1. [AnalysisService](../src/imageguard/services/analysis_service.py) giữ chỗ cho mã lần chạy mới, liên kết bản ghi ảnh, ghi kết quả và lưu tệp. Nếu một bước thất bại, dịch vụ cố thu hồi dữ liệu vừa ghi cho mã đó. SQLite và hệ thống tệp không chia sẻ một giao dịch.
2. [HistoryService](../src/imageguard/services/history_service.py) đọc thông tin phương pháp và tham chiếu từ SQLite. [ReportService](../src/imageguard/services/report_service.py) đọc `report.json` để xuất Markdown hoặc JSON. Vì vậy, một dòng lịch sử có thể còn hiển thị dù tệp báo cáo đã bị di chuyển.
3. Khi xuất Markdown, bản `report.md` được ghi trong thư mục báo cáo. Nếu chọn nơi xuất khác, dịch vụ còn ghi bản ở đích được chọn. Kiểm tra các bản đã xuất riêng khi quản lý dữ liệu nhạy cảm.
4. Khi xóa qua lịch sử, dịch vụ dọn tệp trước rồi xóa bản ghi lần chạy. Nếu tệp đang bị khóa, đóng trình xem và thử lại từ ứng dụng. Không xóa toàn bộ thư mục `data/` để xử lý một lần chạy lỗi.

## Khi kết quả không như mong đợi

| Hiện tượng | Kiểm tra |
| --- | --- |
| Có JSON ở terminal nhưng không thấy trong lịch sử | Xem cờ `--no-persist`, `limitations` và thư mục làm việc |
| Có hàng lịch sử nhưng không xuất được Markdown | Kiểm tra `report.json` theo đúng mã lần chạy và quyền đọc |
| Có báo cáo nhưng thiếu mặt nạ | Kiểm tra `has_mask`, trạng thái từng phương pháp và các hàng `artifacts` |
| Tên ảnh giống nhau nhưng điểm khác | So SHA-256, cấu hình, chính sách fusion và phiên bản mô hình |

Các kiểm thử liên quan gồm [nhận diện nội dung trùng](../tests/test_persistence.py), [thu hồi khi lưu lỗi](../tests/test_analysis_persist_recovery.py), [lỗi lưu một phần](../tests/test_storage_partial_failures.py) và [đọc lại kết quả](../tests/test_persisted_result_fidelity.py).
