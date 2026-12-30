# Kiểm thử và đọc kết quả GitHub Actions

[Trang dự án](../README.md) · [Kiến trúc](architecture.md) · [Workflow CI](../.github/workflows/ci.yml) · [Lịch sử chạy](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml)

Để kiểm tra một phiên bản, tìm lần chạy có **đúng mã commit** rồi mở từng job. Một lần đóng gói thành công chỉ chứng minh ứng dụng khởi động được trong điều kiện của phép thử. Luồng phân tích, xử lý lỗi và giao diện có các phép thử riêng.

## Bốn job trên GitHub

Workflow chạy khi có pull request hoặc khi push vào `main`. Các job chạy song song nên một job có thể đã báo lỗi trong lúc những job còn lại vẫn đang chạy.

| Job | Môi trường | Phạm vi kiểm tra |
| --- | --- | --- |
| `test` | Windows, Python 3.14 | Ruff, pytest và báo cáo độ phủ theo dòng của `imageguard` |
| `test-py313` | Windows, Python 3.13 | Ruff và pytest ở phiên bản Python tối thiểu của dự án |
| `test-linux` | Ubuntu 24.04, Python 3.13 | Thư viện Qt hệ thống, Ruff và pytest trên Linux |
| `package-smoke` | Windows, Python 3.13 | [Đóng gói PyInstaller](../scripts/build_app.ps1), kiểm tra tệp XML Haar Cascade và khởi động bản đóng gói |

Job đóng gói yêu cầu đúng một tệp XML nhận diện mặt chính diện có nội dung. Bản đóng gói phải bắt đầu với thư mục dữ liệu chưa có `imageguard.db`, tạo cơ sở dữ liệu trong vòng 30 giây và vẫn chạy tại thời điểm kiểm tra. Xem [hướng dẫn đóng gói](packaging.md) khi cần đối chiếu bản phát hành.

## Chạy kiểm thử trên Windows

Dùng bản sao sạch trong thư mục thử nghiệm riêng, không chép `data/`, `models/` hay môi trường ảo đang dùng. Mở PowerShell tại thư mục chứa `pyproject.toml`. Ví dụ dùng Python 3.13 và Qt không hiển thị cửa sổ.

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[dev,lama]"
$env:QT_QPA_PLATFORM = "offscreen"
& $py -m ruff check src tests scripts
& $py -m pytest -q -ra
```

Tùy chọn `-ra` liệt kê nguyên nhân bỏ qua hoặc lỗi ở cuối phiên. Khi cần tái hiện chính xác một job, dùng phiên bản Python và các gói đã ghim trong bước cài đặt của [ci.yml](../.github/workflows/ci.yml). Job đo độ phủ còn cài `pytest-cov`.

### Chọn phép thử theo phần đã sửa

| Khi thay đổi | Bắt đầu ở | Điều cần bảo toàn |
| --- | --- | --- |
| Luật tổng hợp | [Fusion](../tests/test_fusion.py) | Phân biệt lỗi, thiếu bằng chứng và cảnh báo có căn cứ |
| Nhập lệnh và giao diện | [CLI](../tests/e2e/test_cli_process.py) · [GUI](../tests/e2e/test_gui_flow.py) | Đầu ra có thể đọc lại và trạng thái UI phản ánh kết quả |
| Nhiều khuôn mặt | [Meeting](../tests/test_meeting_accuracy.py) · [Physics](../tests/test_deepfake_physics.py) | Nếu bỏ qua mặt quá nhỏ ở giữa, bằng chứng vẫn trỏ đúng chỉ số phát hiện ban đầu |
| Đổi nguồn và mất dấu | [Studio](../tests/test_live_demo_studio.py) · [Đồng bộ khung](../tests/test_live_frame_sync_regression.py) | Kết quả của nguồn cũ không được ghi đè nguồn mới |
| Phát camera ảo | [Hai pipeline](../tests/test_live_3d_e2e_pipeline.py) · [Bộ phát](../tests/test_latest_virtual_camera.py) | Khung gốc không bị phát thay cho khung ghép. Khung hết hạn phải chuyển về bảng chờ |

Ví dụ chạy riêng hai phép thử camera ảo. Dấu nháy giữ nguyên tên phép thử khi truyền cho PowerShell.

```powershell
& $py -m pytest -q "tests/test_live_3d_e2e_pipeline.py::test_virtual_camera_never_publishes_raw_face_in_either_pipeline" "tests/test_latest_virtual_camera.py::test_obs_refresh_stops_at_deadline_and_resumes_without_reopening"
```

## Chẩn đoán lỗi chỉ xuất hiện trên CI

1. **Chọn đúng bước lỗi.** Nếu Ruff dừng trước pytest, xem vị trí vi phạm trong log Ruff. Nếu pytest đã chạy, lấy tên đầy đủ sau `FAILED`, kể cả tham số như `[v1]`.
2. **Đối chiếu tài nguyên.** Runner không tải toàn bộ trọng số AI. Trong kiểm thử bằng dữ liệu tổng hợp, mô phỏng cả trạng thái sẵn sàng lẫn bộ dò tương ứng trong phạm vi một phép thử. Giữ kiểm tra tính toàn vẹn khi chạy ứng dụng thật.
3. **Tách thời điểm xử lý và thời điểm gửi.** Một lần cập nhật giao diện có thể tương ứng với nhiều lần gửi lại cùng một khung cho thiết bị. Kiểm tra thứ tự chuyển trạng thái riêng với nhịp làm mới của bộ phát.
4. **So sánh các môi trường.** Nếu chỉ Windows hoặc Linux lỗi, kiểm tra đường dẫn, tên tệp, thư viện Qt và quyền hệ thống. Nếu cùng một phép thử lỗi ở mọi job, kiểm tra đầu vào chung trước.
5. **Xác nhận sau khi sửa.** Chạy lại phép thử đã thất bại cùng nhóm liên quan, sau đó kiểm tra cả bốn job trên commit mới. Lưu mã commit và liên kết lần chạy khi trích kết quả.

## Giới hạn của kết quả

Qt offscreen kiểm tra hành vi widget và tín hiệu trong môi trường tự động. Camera mô phỏng kiểm tra thứ tự dữ liệu trong ứng dụng. Muốn đánh giá độ trễ thực tế, chất lượng ảnh, quyền chia sẻ tab hay tương thích với OBS, cần [kiểm tra trên thiết bị và cuộc họp được phép](report/Huong_dan_Test_Meet_That.md).

Độ phủ cho biết phần mã đã được thực thi. Để đánh giá độ chính xác phát hiện và định vị, xem [phương pháp đánh giá](evaluation-methodology.md), [dữ liệu CASIA](casia-formal-evidence-summary.md) và [các trường hợp sai](failure-cases.md).

<details>
<summary>Số liệu lịch sử trước đây</summary>

## Kiểm thử (2026-12-03)

- Toàn bộ suite: **2.395 passed, 9 skipped** (Qt offscreen, Windows), `ruff check src tests scripts` **0 lỗi**. Số liệu lịch sử/độ phủ bên dưới giữ nguyên làm mốc so sánh; lượt này chưa đo lại coverage.
- Bổ sung regression: `test_video_scan.py::test_sharpness_retry_never_consumes_planned_frame`, `test_face_swap_demo.py::test_classical_mask_never_pastes_source_background`, `test_neural_swap.py::test_neural_swap_identity_and_pose_transfer`, `test_deepfake_physics.py`, `test_multi_camera_forensics.py`.

## Độ phủ kiểm thử (đo ngày 2026-11-24, CI trên commit `c034a92`)

Chạy bằng `QT_QPA_PLATFORM=offscreen` và `pytest --cov=src/imageguard --cov-report=term-missing` (số đo CI `windows-latest` job `test`/`test-py313`):

- **Tổng hợp:** **1759 passed, 5 skipped** trên cả Python 3.14 và 3.13 (exit 0; local dev máy có thể 1699 passed/5 skipped — 4 skip do thiếu quyền symlink Windows chỉ hiện ngoài runner CI); độ phủ mã nguồn giữ **94%** (`10347` statements, `651` missed — tăng từ `9979`/`593` ở vòng 3 và `90%` / `1547 passed` ở baseline; vòng 4 thêm 20 regression test cho 16 defect được sửa theo 3 audit độc lập).
- **Nhóm trọng yếu đạt độ phủ cao:** `__main__.py`, `core/io.py`, `core/preprocess.py`, `core/config.py`, `core/models.py`, `core/paths.py`, `enhancement/nafnet.py`, `evaluation/enhance_metrics.py`, `forensics/fusion.py`, `forensics/localize/fusion_masks.py`, `forensics/keypoint/viz.py`, `forensics/auxiliary/ela.py`, `ingest/camera.py`, `ingest/commands.py`, `ingest/custody.py`, `ipkit/_util.py`, `services/analysis_service.py`, `services/evaluation_service.py`, `services/history_service.py`, `storage/db.py`, `storage/models.py`, `storage/repository.py`, `ui/app.py`, `ui/screens/stats.py`, `ui/widgets/image_canvas.py`, `ui/widgets/verdict_panel.py` (100%); `ipkit/edges.py` (99%); `cli.py`, `evaluation/enhance_ops.py`, `evaluation/metrics.py`, `forensics/auxiliary/splicing.py`, `forensics/block/pipeline.py`, `ui/widgets/camera_dialog.py` (98%); `evaluation/nafnet_arm.py`, `evaluation/robustness.py`, `forensics/keypoint/pipeline.py`, `services/report_service.py`, `ui/widgets/sample_dialog.py` (97%); `evaluation/blind_kernel.py` & `forensics/localize/heatmap.py` (95%); `core/metadata.py` & `ipkit/features_basic.py` (94%); `enhancement/derive.py` & `ui/screens/history.py` (91%); `evaluation/enhance_study.py`, `evaluation/modelbench.py`, `evaluation/synthforge.py`, `storage/artifacts.py`, `ui/screens/analyze.py`, `ui/screens/enhance.py` (90%).


</details>
