# UI Design — ImageGuard Desktop (PySide6)

## Nguyên tắc

1. **Engine Qt-free**: `imageguard.forensics/*` không import Qt. UI gọi
   service (`AnalysisService`, `HistoryService`, `ReportService`) và engine
   tăng cường Qt-free (`imageguard.enhancement.derive`) — thay UI toolkit
   không đụng engine. Tab Tăng cường gọi `derive` (Qt-free, không DB) thay vì
   `AnalysisService`.
2. **UI thread không bao giờ chạy forensics**: mọi phân tích qua
   `QThreadPool` (maxThreadCount=1 — serialize để giới hạn RAM) +
   `QRunnable`. Rule cứng: worker không chạm QWidget; dữ liệu đi qua signals.
3. **Cancel là cooperative**: `threading.Event`, engine check giữa các stage
   (không kill thread — kill thread giữa native OpenCV call = crash).
4. **QImage phải `.copy()`**: QImage giữ pointer vào buffer ndarray; ndarray
   bị GC → dangling pointer → crash ngẫu nhiên. Mọi bridge numpy→Qt đều copy.
5. **Wording trung thực**: phần lớn nhãn/text UI tập trung `ui/strings.py`
   (một số thông báo dialog viết trực tiếp trong screen) — "dấu hiệu" không
   "kết luận"; verdict không dùng đỏ/xanh tuyệt đối (đỏ = phán có tội, xanh =
   minh oan — cả hai overclaim). Test `test_strings_no_forbidden_wording`
   quét các hằng chuỗi in hoa trong `strings.py`.
6. **Disclaimer nằm trong báo cáo**: câu lưu ý (dấu hiệu, không phải kết luận)
   đi kèm `ForensicReport` và báo cáo Markdown; cửa sổ chính không có thanh
   disclaimer riêng.

## Cấu trúc shell — 5 tab

```
ui/
  app.py           QApplication + build_services() wire DI
  main_window.py   QTabWidget: Analyze | Enhance | History | Stats | Settings
  strings.py       nhãn/text UI chính (integrity-tested)
  workers.py       WorkerSignals + AnalysisWorker; EnhanceSignals + EnhanceWorker
  widgets/
    image_canvas.py    QGraphicsView: zoom(wheel)/pan(drag)/fit + overlay alpha
    verdict_panel.py   VerdictBanner + MethodCard
  screens/
    analyze.py     open(drag-drop/picker) → preview+EXIF → methods → run/cancel
                   → Markdown export sau khi có ForensicReport
    enhance.py     open → operator+params → run/cancel → blend slider → export PNG
    history.py     lọc lượt đã lưu theo tên ảnh, kết quả, thời gian → chi tiết và xuất
    stats.py       số lượt và tỷ lệ theo kết quả → mở cùng bộ lọc trong Lịch sử
    settings.py    chọn và lưu phương pháp mặc định cho tab Phân tích
```

Thứ tự tab (theo `main_window.py`): Phân tích → Tăng cường → Lịch sử →
Thống kê → Cài đặt. Smoke test: `tests/test_ui_smoke.py` assert `tabs.count() == 5`.
Tab Cài đặt dùng chung tên và mô tả với tab Phân tích. Ứng dụng lưu phương pháp
mặc định và tùy chọn kiểm tra khuôn mặt, kiểm tra chéo trong `data/preferences.ini`.
Hộp thoại `SampleGalleryDialog` xem trước mẫu tổng hợp bằng bộ sinh ảnh của dự án.
Tệp ảnh được lưu khi người dùng chọn mẫu.

## Data flow

```
AnalyzeScreen._run()
  → AnalysisRequest(path, methods)  (AnalysisWorker tự tạo cancel Event)
  → AnalysisWorker(QRunnable) ──pool──▶ thread
       │  signals.progress(frac, stage)  ← progress_cb từ service
       │  signals.result(ForensicReport|ErrorResult)
       ▼
  _on_result(): banner(verdict+signals) + MethodCard/method
               + overlay dropdown (mask đỏ blend / heatmap colormap)
               + hiện nút Xuất báo cáo (Markdown) → ReportService
```

- `ErrorResult` từ `safe_open` hiển thị trong `lbl_err` — KHÔNG dialog crash.
- Method `NOT_APPLICABLE` (ELA trên PNG) vẫn render `MethodCard` kèm limitation.
- `AnalysisService` persist history; `HistoryService` list/get/delete, delete
  gỡ artifacts trên đĩa.

## Enhance tab

`EnhanceScreen` (`screens/enhance.py`) chỉ để xem: Unsharp mask / CLAHE /
Non-local means (+ NAFNet tùy chọn). Không gọi `AnalysisService`, không ghi
database, không kết luận. `EnhanceWorker` (`workers.py`) chạy trên `make_pool()`
(maxThreadCount=1), gọi `imageguard.enhancement.derive.derive` (Qt-free,
database-free) và check `threading.Event` trước khi emit `result`;
`finished` luôn emit để UI dựng lại trạng thái kể cả khi cancel.

- View: ảnh gốc là base pixmap, ảnh tăng cường là overlay; slider 0–100 chỉ
  đổi opacity của overlay — không ghi pixel, không chạy lại operator.
- Cancel ở **Analyze** khác **Enhance** một cách có chủ đích: kết quả phân
  tích đã `persist` xong trước thời điểm banner dựng — triệt tiêu hiển thị
  sẽ tạo row lịch sử "vô hình" (đã lưu mà người dùng không thấy). Phương
  pháp bị hủy giữ nguyên kết quả-cancel chuẩn của service (INCONCLUSIVE +
  limitation "cancelled"); trạng thái "Đang dừng/Đã hủy" hiển thị kèm.
  Quyết định ghi ngày 2026-11-24 sau audit vòng 4.
- Ảnh tăng cường phục vụ quan sát. Phân tích dấu hiệu dùng tệp ảnh gốc.
- Xuất: PNG + `.json` sibling (`derive.write_sibling`) ghi `derived`,
  `parent_sha256`/`derived_sha256`/`method`/`params`/`model_sha256` (null với
  operator cổ điển, hash ONNX với NAFNet)/`created_utc`; đích trùng file gốc bị
  từ chối, đích đã tồn tại phải xác nhận ghi đè.

## Lịch sử và Thống kê

`HistoryScreen` truy vấn theo bộ lọc và đọc từng trang trước khi hiển thị kết quả.
`StatsScreen` tổng hợp một lần truy vấn cho khoảng đang xem. Nút **Xem lượt**
chuyển kết quả và mốc thời gian của lần tổng hợp đó sang bộ lọc Lịch sử.

## Overlay rendering

- **Mask**: `bgr[mask>0] = (0,0,255)` blend 0.6/0.4 với gốc.
- **Heatmap**: `render_heatmap` (colormap) resize về base, alpha=0.55.
- **Pairs** (keypoint): ảnh `pairs_image` làm overlay, alpha=1.0.

## Tests

- `test_ui_smoke.py` — offscreen QPA: shell **5 tab**, disclaimer hiện diện,
  open-preview thành công, file hỏng → lỗi thân thiện, history rỗng,
  wording integrity.
- `test_worker_contract.py` — result/progress signals, cancel cooperative,
  pool serialize (order [0,1]), file corrupt → result signal không failed.
- `test_enhance_derive.py` — engine: JSON sibling keys, `model_sha256` null,
  no absolute path, source-path refusal.
