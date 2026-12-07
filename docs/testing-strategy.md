# Testing Strategy

## Trạng thái mới nhất (2026-12-03)

- Toàn bộ suite: **2.395 passed, 9 skipped** (Qt offscreen, Windows), `ruff check src tests scripts` **0 lỗi**. Số liệu lịch sử/độ phủ bên dưới giữ nguyên làm mốc so sánh; lượt này chưa đo lại coverage.
- Bổ sung regression: `test_video_scan.py::test_sharpness_retry_never_consumes_planned_frame`, `test_face_swap_demo.py::test_classical_mask_never_pastes_source_background`, `test_neural_swap.py::test_neural_swap_identity_and_pose_transfer`, `test_deepfake_physics.py`, `test_multi_camera_forensics.py`.

## Kim tự tháp

- **Unit** (đa số): models/limits/config, metrics R1–R5, matching stages,
  fusion rules, artifact-store guards — nhanh, deterministic, không I/O nặng.
- **Integration**: safe_open pipeline, AnalysisService round-trip
  (analyze→persist→reopen→delete), eval runner end-to-end trên synth set
  nhỏ, UI worker contract.
- **UI smoke** (pytest-qt, offscreen QPA): shell, open-preview, error path,
  disclaimer presence — không pixel-diff.

## Nguyên tắc

1. **Determinism**: mọi fixture sinh bằng seed cố định (`np.random.Generator(PCG64)`);
   synthforge deterministic — cùng seed cùng bytes.
2. **Fixture thật > mock**: test detector trên ảnh forge thật (synthforge),
   không mock AlgorithmResult.
3. **Contract tests**: mọi `AlgorithmResult` có score → `score_definition`;
   banned-wording test cho disclaimer/UI strings.
4. **Windows quirks regression**: unicode path (imencode+write_bytes),
   tên dir dành riêng (aux→auxiliary), console cp1252.
5. **Empty-mask honesty**: R1–R5 có test riêng — không bao giờ để empty
   prediction âm thầm thành F1=1.

## Chạy

PowerShell (Windows, khuyến nghị — không cần activate venv):

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PYTHONPATH = '<repo>\src'
& '<python>' -m pytest -x -q -p no:cacheprovider
```

Ví dụ dùng venv trong repo:

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -x -q -p no:cacheprovider
```

Gate mỗi phase: full suite xanh; `ruff check` sạch trên phạm vi thay đổi;
chỉ merge/push sau khi gate pass trên nhánh feature tương ứng.

## CI (GitHub Actions)

Trên `pull_request` và `push` vào `main`, workflow `ci` chạy song song 4 job không dùng `continue-on-error` (đều là gate bắt buộc khi chạy CI):
- `test`: `windows-latest`, Python 3.14, cài `.[dev,lama]`, chạy `ruff check src tests scripts` và `pytest -q` với `QT_QPA_PLATFORM=offscreen`.
- `test-py313`: `windows-latest`, Python 3.13, chạy full `pytest -q` với `QT_QPA_PLATFORM=offscreen`.
- `package-smoke`: `windows-latest`, Python 3.13, đóng gói PyInstaller (`scripts/build_app.ps1`) và smoke test khởi chạy `ImageGuard.exe` ở chế độ `offscreen`.
- `test-linux`: `ubuntu-24.04`, Python 3.13, cài thư viện Qt hệ thống, chạy Ruff và toàn bộ `pytest -q` với `QT_QPA_PLATFORM=offscreen`. Xem thêm [kiểm tra cloud 2026-11-27](cloud_stability_2026-11-27.md) về hồi quy đường dẫn Windows trên Linux, model JSON và vòng đời Qt worker.

## Độ phủ kiểm thử (đo ngày 2026-11-24, CI trên commit `c034a92`)

Chạy bằng `QT_QPA_PLATFORM=offscreen` và `pytest --cov=src/imageguard --cov-report=term-missing` (số đo CI `windows-latest` job `test`/`test-py313`):

- **Tổng hợp:** **1759 passed, 5 skipped** trên cả Python 3.14 và 3.13 (exit 0; local dev máy có thể 1699 passed/5 skipped — 4 skip do thiếu quyền symlink Windows chỉ hiện ngoài runner CI); độ phủ mã nguồn giữ **94%** (`10347` statements, `651` missed — tăng từ `9979`/`593` ở vòng 3 và `90%` / `1547 passed` ở baseline; vòng 4 thêm 20 regression test cho 16 defect được sửa theo 3 audit độc lập).
- **Nhóm trọng yếu đạt độ phủ cao:** `__main__.py`, `core/io.py`, `core/preprocess.py`, `core/config.py`, `core/models.py`, `core/paths.py`, `enhancement/nafnet.py`, `evaluation/enhance_metrics.py`, `forensics/fusion.py`, `forensics/localize/fusion_masks.py`, `forensics/keypoint/viz.py`, `forensics/auxiliary/ela.py`, `ingest/camera.py`, `ingest/commands.py`, `ingest/custody.py`, `ipkit/_util.py`, `services/analysis_service.py`, `services/evaluation_service.py`, `services/history_service.py`, `storage/db.py`, `storage/models.py`, `storage/repository.py`, `ui/app.py`, `ui/screens/stats.py`, `ui/widgets/image_canvas.py`, `ui/widgets/verdict_panel.py` (100%); `ipkit/edges.py` (99%); `cli.py`, `evaluation/enhance_ops.py`, `evaluation/metrics.py`, `forensics/auxiliary/splicing.py`, `forensics/block/pipeline.py`, `ui/widgets/camera_dialog.py` (98%); `evaluation/nafnet_arm.py`, `evaluation/robustness.py`, `forensics/keypoint/pipeline.py`, `services/report_service.py`, `ui/widgets/sample_dialog.py` (97%); `evaluation/blind_kernel.py` & `forensics/localize/heatmap.py` (95%); `core/metadata.py` & `ipkit/features_basic.py` (94%); `enhancement/derive.py` & `ui/screens/history.py` (91%); `evaluation/enhance_study.py`, `evaluation/modelbench.py`, `evaluation/synthforge.py`, `storage/artifacts.py`, `ui/screens/analyze.py`, `ui/screens/enhance.py` (90%).
