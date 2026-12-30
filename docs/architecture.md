# Kiến trúc xử lý và lưu trữ

[Trang dự án](../README.md) · [Danh mục tài liệu](README.md) · [Quyết định thiết kế](decisions.md)

Điểm bắt đầu khi đọc mã là **đơn vị phân tích**. Ảnh tĩnh có một báo cáo cho mỗi lần chạy. Video có nhiều kết quả gắn thời điểm. Phiên họp nhận khung mới khi nguồn đang hoạt động. Cả ba có thể dùng chung bộ dò, nhưng từng luồng có cách tổng hợp và lưu dữ liệu riêng.

## Ranh giới thành phần

```mermaid
flowchart TD
    UI["PySide6 và worker"] --> S["AnalysisService"]
    CLI["CLI analyze"] --> S
    IN["Ingest và nhật ký tiếp nhận"] --> S
    S --> C["Core • mở ảnh và cấu hình"]
    S --> E["Forensics • các bộ dò"]
    E --> F["Fusion • tổng hợp trạng thái"]
    F --> R["ForensicReport"]
    R -->|Lưu lịch sử| DB[("SQLite")]
    R -->|Lưu tệp| FS["ArtifactStore"]
    R -->|Xuất| MD["JSON hoặc Markdown"]
```

Sơ đồ mô tả luồng dữ liệu ảnh. Dịch vụ phân tích điều phối cả bộ dò và bước tổng hợp. Một bộ dò riêng lẻ không quyết định nơi lưu kết quả.

| Ranh giới | Trách nhiệm và lý do tách | Điểm vào mã nguồn |
| --- | --- | --- |
| Giao diện | Luồng GUI quản lý widget. Worker chuyển kết quả về giao diện để tác vụ dài có thể báo tiến độ và nhận yêu cầu hủy. | [UI](../src/imageguard/ui/) · [Thiết kế tương tác](ui-design.md) |
| Đầu vào | CLI cho phép chạy không cần mở cửa sổ. Ingest theo dõi ảnh đã ghi xong và giữ nhật ký tiếp nhận độc lập. | [CLI](../src/imageguard/cli.py) · [Ingest](../src/imageguard/ingest/) |
| Điều phối | Một yêu cầu gắn đầu vào với danh sách phương pháp, cấu hình và chính sách tổng hợp. | [AnalysisService](../src/imageguard/services/analysis_service.py) · [Giao diện dịch vụ](service-interface.md) |
| Miền dữ liệu | Dùng cùng kiểu ảnh, kết quả và lỗi giữa các bộ dò để giữ cách diễn giải nhất quán. | [Core](../src/imageguard/core/) · [Kiểu dữ liệu](../src/imageguard/core/models.py) |
| Phân tích | Tách thuật toán khỏi Qt để có thể kiểm thử trên cùng dữ liệu qua CLI. | [Forensics](../src/imageguard/forensics/) · [Ngưỡng](../configs/thresholds.yaml) |
| Lịch sử và xuất báo cáo | Tách truy vấn các lần chạy khỏi việc dựng tài liệu cho người đọc. | [HistoryService](../src/imageguard/services/history_service.py) · [ReportService](../src/imageguard/services/report_service.py) |
| Thực nghiệm | Tập đánh giá, nhãn tham chiếu và chỉ số được quản lý riêng để phép đo có thể đối chiếu với cấu hình ban đầu. | [Evaluation](../src/imageguard/evaluation/) · [Phương pháp đo](evaluation-methodology.md) |

## Vòng đời một ảnh

```mermaid
sequenceDiagram
    participant U as GUI hoặc CLI
    participant S as AnalysisService
    participant C as Core
    participant D as Bộ dò
    participant F as Fusion
    participant P as Kho lưu
    U->>S: AnalysisRequest
    S->>C: safe_open
    alt Tệp không đọc được
        C-->>S: Lỗi đầu vào
        S-->>U: ErrorResult
    else Đọc được ảnh
        C-->>S: ImageDocument
        loop Mỗi phương pháp đã chọn
            S->>D: Ảnh và cấu hình
            D-->>S: AlgorithmResult
        end
        S->>F: Kết quả và chính sách
        F-->>S: Trạng thái, tín hiệu, cảnh báo
        opt Bật lưu
            S->>P: Lưu báo cáo và tệp liên quan
        end
        S-->>U: ForensicReport
    end
```

Đây là đường chạy thông thường và nhánh lỗi mở tệp. Phân biệt ba tình huống khi xử lý tự động.

- **Không mở được ảnh** — kiểm tra `code`, `message` và `detail` của lỗi trước khi chạy lại. Không có cơ sở để phân loại nội dung.
- **Một bộ dò gặp lỗi** — đọc cảnh báo và các phương pháp còn khả dụng. Một báo cáo hợp lệ có thể thiếu kết quả của bộ dò bạn quan tâm nhất.
- **Không lưu được** — kiểm tra cảnh báo lưu trữ và lịch sử. Có JSON trên màn hình chưa đủ để chứng minh tệp kết quả đã được ghi đầy đủ.

Xem [cấu trúc báo cáo](forensic-report-schema.md) và [xử lý lỗi](security-error-handling.md). Khi dùng CLI, kiểm tra mã thoát trước rồi mới đọc nội dung JSON. Mã thoát thành công cũng có thể đi kèm cảnh báo nghi vấn.

## Tổng hợp kết quả

[Verdict](../src/imageguard/core/enums.py) dùng chung cho kết quả phương pháp và báo cáo. [Hàm combine](../src/imageguard/forensics/fusion.py) tổng hợp trạng thái. Điểm của các phương pháp có định nghĩa khác nhau nên không thể lấy trung bình rồi đọc thành xác suất ảnh giả.

| Giá trị JSON | Diễn giải | Hành động |
| --- | --- | --- |
| `suspicious_indication` | Có tín hiệu thỏa điều kiện cảnh báo | Kiểm tra vùng, cặp điểm hoặc khung hình tạo cảnh báo |
| `no_indication` | Chưa thấy dấu hiệu theo phép thử đã chạy | Ghi rõ phạm vi và những phép thử còn thiếu |
| `inconclusive` | Dữ liệu hoặc mức đồng thuận chưa đủ | Thử nguồn ít nén hơn hoặc một phương pháp bổ sung |
| `not_applicable` | Phương pháp không áp dụng cho đầu vào | Kiểm tra định dạng và điều kiện áp dụng |
| `error` | Phép thử không hoàn tất | Đọc cảnh báo, kiểm tra tài nguyên và thử lại |

Hai trạng thái cuối có ý nghĩa đặc biệt ở cấp phương pháp. Fusion bỏ qua `not_applicable` và chuyển `error` thành cảnh báo. Nếu không còn kết quả dùng được, kết luận chung là `inconclusive`.

**Ví dụ kiểm tra chéo** — giả sử chỉ chạy Keypoint và Block. Keypoint báo nghi vấn, Block trả `no_indication`.

| Chính sách | Kết quả chung trong ví dụ | Lý do |
| --- | --- | --- |
| `any` | `suspicious_indication` | Một phương pháp khả dụng đã báo nghi vấn |
| `corroborated` | `inconclusive` | Có ít nhất hai kết quả dùng được và Keypoint đứng riêng, thiếu bằng chứng hỗ trợ |

Quy tắc thứ hai tập trung vào cảnh báo đơn lẻ của Keypoint. Đây không phải biểu quyết đa số. Nếu Block lỗi, điều kiện có hai phương pháp khả dụng trong ví dụ không còn đúng. Xem [kiểm thử fusion](../tests/test_fusion.py) và [phân tích ngoại tuyến](fusion-offline-analysis.md).

## Dữ liệu sau khi lưu

```mermaid
flowchart LR
    A["Ảnh theo SHA-256"] --> B["Lần chạy A"]
    A --> C["Lần chạy B"]
    B --> D["Thư mục A"]
    C --> E["Thư mục B"]
    D --> F["report.json"]
    D --> G["Mặt nạ, bản đồ nhiệt hoặc cặp điểm nếu có"]
```

Cùng nội dung ảnh có thể được phân tích lại bằng cấu hình khác. SHA-256 giúp tìm lại bản ghi ảnh. `report_id` phân biệt từng lần phân tích. Khi dẫn chứng một kết quả, giữ cả mã báo cáo và thông tin cấu hình.

- [SQLite](../src/imageguard/storage/repository.py) quản lý ảnh, lần chạy và tham chiếu tới tệp. [ArtifactStore](../src/imageguard/storage/artifacts.py) quản lý dữ liệu theo thư mục `data/artifacts/<report_id>/`.
- Khi ghi dở dang, dịch vụ cố thu hồi bản ghi và thư mục mà lần chạy vừa tạo. Nếu thu hồi thất bại, giữ mã báo cáo để đối chiếu với [lược đồ lưu trữ](database.md) trước khi dọn thủ công.
- [Enhancement](../src/imageguard/enhancement/) tạo ảnh dẫn xuất để quan sát. Giữ ảnh gốc riêng. Lọc nhiễu hoặc tăng nét có thể thay đổi chính dấu vết đang cần kiểm tra.

## Video và camera

[VideoDeepfakeScanner và các hàm quét](../src/imageguard/forensics/video/scan.py) làm việc theo thời gian. Đọc các mốc trong báo cáo cùng với giới hạn khung, chất lượng mặt và phương pháp khả dụng. Khi đối chiếu hai video, hãy xác nhận chúng cùng cảnh và cùng thời điểm trước khi so điểm.

| Nguồn | Đơn vị cần giữ khi xem lại | Nguy cơ diễn giải sai |
| --- | --- | --- |
| Tệp video | Tên tệp, thời điểm, khung, phương pháp | Khoảng giữa hai mẫu chưa được kiểm tra đầy đủ |
| Camera kép | Cặp ảnh, thứ tự chính/phụ và bố cục | Lệch thời điểm chớp mắt hoặc khác góc có thể tạo sai khác |
| Phiên họp | Nguồn chia sẻ, khung mới và vị trí mặt | Nhiều vùng cắt từ một khung vẫn chỉ là một quan sát |

Với ảnh ghép camera, giữ thông tin bố cục khi lưu. Hai nguồn có thể khác chiều rộng, nên chia đôi ảnh theo tọa độ giữa có thể cắt sai vùng. Xem [hướng dẫn camera](user-guide.md) và [quét video](video-deepfake-scan.md).

## Camera ảo và thời hạn giữ khung

Trong chế độ ghép mặt trực tiếp, ảnh xem trước và ảnh chuyển đến thiết bị ảo có mục đích khác nhau. Khi mất dấu, người vận hành có thể cần nhìn thấy chuyển động để chỉnh lại vị trí. Đầu ra camera ảo chỉ được dùng khung ghép hợp lệ hoặc bảng chờ.

```mermaid
flowchart TD
    A["Kết quả dựng hình"] --> B{"Có khung ghép mới hợp lệ?"}
    B -->|Có| C["Gửi khung ghép mới"]
    B -->|Không| D{"Còn được phép giữ khung cũ?"}
    D -->|Có| E["Dùng lại đúng khung đã ghép"]
    D -->|Không| F["Gửi bảng chờ"]
    C --> G["Bộ phát kiểm tra hạn trước khi gửi"]
    E --> G
    G -->|Hết hạn| F
    G -->|Còn hạn| H["Gửi đến thiết bị ảo"]
```

[LiveDemoStudioDialog](../src/imageguard/ui/widgets/live_demo_dialog.py) kiểm tra lại nguồn, thời điểm ghép và dữ liệu dựng hình trước khi cho phép giữ một khung. Ngân sách giữ tối đa là **250 ms**. Khung có thể bị loại sớm hơn nếu đổi nguồn, dữ liệu dựng hình đã cũ hoặc camera báo ảnh đen.

Ví dụ, nếu khung được ghép tại mốc 0 ms rồi được dùng lại ở mốc 180 ms, thời gian còn lại tối đa là 70 ms. [Bộ phát](../src/imageguard/evaluation/virtual_camera.py) kiểm tra hạn trước khi gửi, kể cả sau khi mở thiết bị chậm. Mỗi lần gửi lại vẫn dùng hạn ban đầu. Đây là giới hạn trong ứng dụng, không phải cam kết về độ trễ hiển thị ở máy người nhận.

Xem [kiểm thử chuyển trạng thái](../tests/test_live_3d_e2e_pipeline.py) và [kiểm thử làm mới thiết bị](../tests/test_latest_virtual_camera.py) để phân biệt một lần dựng hình với nhiều lần gửi.

## Giám sát tab

```mermaid
sequenceDiagram
    participant T as Tab chia sẻ
    participant L as TabReceiver
    participant M as Meeting Guard
    participant V as Kiểm tra vùng mặt
    T->>L: Gửi hình qua 127.0.0.1
    M->>L: Yêu cầu khung mới
    alt Có khung mới
        L-->>M: Khung hình
        M->>V: Đối chiếu vùng mặt khi áp dụng
        V-->>M: Dấu hiệu và cảnh báo
    else Chưa có khung mới
        M->>M: Chờ nguồn tab
    end
```

[Trang chia sẻ](../src/imageguard/ui/widgets/meeting_tab_page.py) và [bộ nhận cục bộ](../src/imageguard/ui/widgets/meeting_tab.py) tách việc lấy hình khỏi [hộp thoại giám sát](../src/imageguard/ui/widgets/meeting_guard_dialog.py). Sơ đồ chỉ áp dụng cho nguồn tab. Chọn toàn màn hình sẽ thay đổi phạm vi nội dung có thể bị ghi nhận.

[Kiểm tra theo mặt](../src/imageguard/forensics/video/meeting.py) đối chiếu các vùng chồng lấp. Trong bố cục nhiều người, thứ tự mặt có thể thay đổi giữa các lần dò. Vì thế cần kiểm tra vùng nào tạo ra tín hiệu trước khi ghép bằng chứng. Với mặt sát mép, phần ảnh phải bù ngoài biên có thể khiến phép đối chiếu kém tin cậy.

## Kiểm tra khi thay đổi hệ thống

Từ thư mục gốc, với môi trường đã cài theo [README](../README.md), có thể kiểm tra hợp đồng CLI và luật tổng hợp trước khi chạy toàn bộ bộ kiểm thử.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_cli_help_contract.py tests/test_fusion.py
```

Đối chiếu [chiến lược kiểm thử](testing-strategy.md) với [workflow CI](../.github/workflows/ci.yml). Kiểm thử tự động của CLI và fusion không xác nhận quyền chia sẻ tab, khả năng mở camera thật hoặc hiệu năng GPU. Các tình huống này cần [kịch bản kiểm tra trực tiếp](report/Huong_dan_Test_Meet_That.md).
