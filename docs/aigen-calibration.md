# Hiệu chuẩn `aigen_cues` trên bộ ảnh có nhãn

`aigen_cues` là cue AUX (tối đa `INCONCLUSIVE`, không bao giờ `SUSPICIOUS`).
Ngưỡng mặc định trong `configs/thresholds.yaml` là **chưa hiệu chuẩn** trên bộ
lớn. Script này đo phân bố cue trên hai thư mục ảnh thật/ảnh sinh do người
dùng cung cấp và xuất báo cáo — **không tự sửa YAML**.

## Chạy

```powershell
.\.venv\Scripts\python.exe scripts\calibrate_aigen_cues.py `
  --real data\aigen\real --fake data\aigen\fake `
  --out data\aigen_calibration.json
```

Ảnh được đọc qua `safe_open` (giới hạn byte/pixel), hỗ trợ PNG/JPEG/WebP/BMP/TIFF.
Tên tệp chỉ lưu basename trong báo cáo; lỗi đọc được đếm riêng.

## Đọc kết quả

- `per_cue`: ROC-AUC + ngưỡng Youden cho `aigen_index`, `spectral_peaks`,
  `slope_out` (độ lệch khỏi dải dốc phổ bình thường) và `residual_anom`.
- `operating_points`: với `support_flags = 1/2/3`, tỉ lệ ảnh giả/ảnh thật bị
  bật cue (verdict `INCONCLUSIVE`).
- `recommendation`: điểm có TPR cao nhất trong trần FPR ≤ 10 %, chỉ là gợi ý;
  `apply = false` luôn được ghi.

## Giới hạn

- Nhãn do người dùng cung cấp; script không xác minh nguồn/generator.
- Ảnh cùng nguồn có thể làm AUC lạc quan — cần tách nhóm nguồn khi đánh giá.
- `aigen_cues` không phải xác suất; operating point không chuyển giao nguyên
  sang miền khác (JPEG mạnh, chụp lại màn hình, diffusion mới).
- Muốn đổi ngưỡng shipped, sửa `configs/thresholds.yaml` có chủ đích và ghi
  lại cohort/ngày; không dùng script này để tự động ghi đè.
