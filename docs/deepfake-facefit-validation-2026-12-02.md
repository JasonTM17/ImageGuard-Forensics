# Đối chứng Face-Fit & Chuyên sâu Nhận diện — 2026-12-02 (ca trực tiếp)

Tài liệu này ghi lại **kết quả đo trực tiếp trong ca làm việc 2026-12-02** trên
môi trường thật: hai camera cục bộ (webcam laptop `dev0`, camera USB `dev1`),
bộ model ONNX đã pin SHA-256, và đúng pipeline shipped (không script ngoại lệ).
Mọi số là **thực đo**, không phải giá trị tham chiếu từ tài liệu cũ.

## 1. Engine gắn mặt — "sát khuôn mặt" đến đâu?

Pipeline neural full-face (HyperSwap-256 + ArcFace w600k + 2DFAN-4 refine 68
điểm + One-Euro lọc rung mốc + BiSeNet/XSeg mask ngữ nghĩa + hòa trộn kim tự
tháp Laplacian 4 tầng + local shading CIELab) đo trên ảnh camera thật
`data/captures/camera_dev0_20261124T133733Z_bd08a084.png`, mặt nguồn
`data/deepfake-coc-pilot/case-03.png`:

| Chỉ số | boost=1 | boost=2 | Ý nghĩa |
| --- | --- | --- | --- |
| cos_src (swapped↔nguồn) | **+0,656** | +0,647 | danh tính nguồn chuyển giao thật |
| cos_tgt (swapped↔đích cũ) | +0,116 | +0,119 | mặt đích đã bị thay, không "gắn như không gắn" |
| Landmark drift | 6,2 px (2,1% chéo mặt) | 6,2 px | mặt ghép bám đúng vị trí/pose khuôn mặt đích |
| Mask phủ | 13,3% khung (trọn mặt) | 13,4% | phủ trọn vùng mặt, không ellipse co |
| SSIM khung | 0,982 | 0,983 | nền ngoài mặt không bị xáo |
| Semantic mask | Bật (BiSeNet+XSeg) | Bật | tóc/tai/cổ/nền giữ nguyên theo giải phẫu |

Regression test `tests/test_neural_swap.py::test_neural_swap_identity_and_pose_transfer`
giữ các ngưỡng (cos_src > 0,30; drift < 15% chéo mặt; SSIM > 0,90) cho mọi lượt sửa sau này.

## 2. Detector chuyên sâu — `deepfake_physics` đo độc lập

Kiểm chứng bằng chứng độc lập (không dùng script nội bộ của người sửa) trên:

**CHÂN THẬT** — 5 khung burst webcam `data/captures/camera_burst_dev0_*`:

| Khung | verdict | cfa_kv_gap | cd_srm_ratio |
| --- | --- | --- | --- |
| f00…f02 (5 ảnh) | `no_indication` 5/5 | 0,009–0,017 | 1,06–1,20 |

**CHÂN GIẢ** — 5 ảnh neural full-face do chính pipeline ca này sinh (cross-swap
case-03 → burst dev0, 2 ảnh boost + 3 ảnh stride):

| Ảnh | verdict | cfa_kv_gap | cd_srm_ratio | grid |
| --- | --- | --- | --- | --- |
| probe/scratch ×5 | `suspicious_indication` 5/5 | 0,159–0,286 | 2,28–2,65 | 0,69–0,81 |

Khoảng cách quyết định ≥5,8× giữa hai lớp trên `cfa_kv_gap` khớp nguồn ngưỡng
`calibrated:native-cfa-srm-20261202` trong `configs/thresholds.yaml` — và đúng
kịch bản yếu trước đây: GenConViT chỉ đạt 0,05–0,53 trên swap full-face neural
(tài liệu cũ), còn `deepfake_physics` đạt **0,83–0,85** vì vết Bayer CFA/SRM bên
trong vùng ghép không thể bị xoá bởi blending chất lượng cao trên pixel gốc
chưa warp.

## 3. Đối chứng khép kín trên CAMERA SỐNG (yêu cầu: webcam + USB)

### dev0 — webcam laptop, burst 6 khung, engine NEURAL

| Chân | nghi vấn | deepfake_physics TB | deepfake (cues) | GenConViT | CoC |
| --- | --- | --- | --- | --- | --- |
| Gốc | **0/6 (0%)** | 0,091 | 0,176 | 0,152 | 0,001 |
| Deepfake | **6/6 (100%)** | **0,827** | 0,202 | 0,054 | 0,001 |

Kết luận đo được: trên cùng cảm biến/cùng phiên, bộ nhận diện vật lý tách hai
chân rõ ràng (0,091 → 0,827) và bắt 100% khung trong khi lane ML cũ chỉ đạt
0,054 — xác nhận tính "chuyên sâu để nhận diện" của lane mới ngay cả khi
deepfake đã bám sát khuôn mặt tới mức classifier đa miền không còn tín hiệu.

### dev1 — camera USB (720p)

Vòng burst ca này (15:36 & 15:47 UTC): **không có mặt người trong khung** tại
thời điểm chạy ("không khung camera nào có mặt để gắn", ghi nguyên văn vào
`failures` của payload) — camera USB quay vào vùng không có mặt; đây là hiện
trường, không phải lỗi code. Probe trực tiếp 6 khung: 0 mặt, luma 45.6 → kết
luận đúng: cần người ngồi thẳng camera USB rồi chạy
`python scripts\demo_camera_deepfake.py --camera 1 --engine neural`.

Bằng chứng lane USB trên **chính footage dev1 đã quay trước đó** với engine
NEURAL full-face hiện tại (`demo_video_deepfake.py data/camera_demo/dev1_recorded.mp4 --engine neural`, 10 khung):

| Chân | overall | nghi vấn | Physics TB | Cues TB | GenConViT TB |
| --- | --- | --- | --- | --- | --- |
| Gốc (mp4 cũ) | no_indication | 0/10 | 0,000 | 0,221 | 0,022 |
| Deepfake neural (re-encode mp4v) | no_indication | 0/10 | 0,000 | 0,236 | 0,040 |

**Phát hiện khoa học (ghi trung thực):** clip ghép bị **re-encode mp4v (4:2:0)**
làm sập mọi dấu vết vật lý — `chroma_420_detected=True`, tỷ lệ Color-Difference
SRM đảo chiều (0,80–0,88 < 1: mặt ghép trơn sắc độ hơn nền sau lượng tử hóa
DCT), `cfa_kv_gap` ~0. Guard 4:2:0 của `deepfake_physics` **chủ động abstain**
(không đẩy SUSPICIOUS từ pixel đã nén nặng) nên verdict `no_indication` là hành
vi thiết kế, không phải bằng chứng ảnh sạch. Đối chứng chéo: cũng pipeline
trên clip **FFV1 lossless** quay live dev0 (mục 3.4) physics đạt **0,819 ·
10/10 khung** — tức lane USB chỉ mất tín hiệu ở khâu nén, không phải ở khâu ghép.
Hàm ý thực nghiệm cho báo cáo: khi nghiệm thu video, **giữ nguồn lossless
(`.mkv` FFV1 như `record_device_video` mặc định hiện tại)** hoặc dùng burst ảnh
PNG gốc — không qua re-encode mp4v.

Bằng chứng USB engine cũ từ ca sáng (`data/camera_demo/dev1/camera_control.json`):
gốc 1/4 → deepfake 4/4 khung nghi vấn.

### Quay video thật → gắn deepfake từng khung → quét lại (kịch bản đồ án)

`demo_camera_video_deepfake.py --camera 0 --record-seconds 12 --fps 8 --engine neural`
(clip FFV1 lossless 720p, nguồn `case-03.png`, 10 khung lấy mẫu/chân):

| Chân | overall | khung nghi vấn | Physics TB | Cues TB | GenConViT TB | CoC TB |
| --- | --- | --- | --- | --- | --- | --- |
| Gốc (thật) | suspicious* | 2/10 | 0,234 | 0,169 | 0,586 | 0,000 |
| Deepfake neural | suspicious | **10/10** | **0,819** | 0,188 | 0,429 | 0,002 |

\* Hai khung "gốc" bị đánh nghi vấn đến từ **lane GenConViT** (TB 0,586 trên
người thật đang di chuyển — đúng giới hạn drift domain đã ghi trong tài liệu);
lane vật lý phân tách sạch (0,234 vs 0,819). Số liệu lưu tại
`data/camera_demo/camera_video_control.json` + `dev0_video/`.

Ghi chú vận hành: hai lần quay đầu (5 s/8 s @ 12 fps) fail sàn khung tối thiểu
vì webcam laptop chỉ cấp thực ~3,4 fps ở 720p thiếu sáng khi máy đang bận;
`record_device_video` đã sửa để **đo tốc cấp khung thực tế của thiết bị** và
tính sàn trên tốc độ đó (không nới lỏng guard camera chết). Đây là lỗi thật
trên phần cứng thật, sửa tận gốc thay vì retry mù.

## 4. Cách tái hiện toàn bộ số liệu trên

```powershell
# 1) Face-fit + tách lớp physics (in đúng bảng mục 1–2, không mở camera):
.\.venv\Scripts\python.exe scripts\verify_facefit_physics.py

# 2) Đối chứng khép kín camera sống (webcam 0 + USB 1):
python scripts\demo_camera_deepfake.py --camera 0 1 --frames 6 --engine neural

# 3) Kịch bản quay video → gắn deepfake → quét:
python scripts\demo_camera_video_deepfake.py --camera 0 1 --record-seconds 12 --fps 8
```

## 5. Giới hạn (không overclaim)

- Số liệu là **kịch bản tự tạo để kiểm chứng** trên chính máy quay — không phải
  benchmark trên dataset độc lập, không khẳng định với mọi deepfake ngoài đời.
- `deepfake_physics` đo trên pixel gốc; ảnh/video đã qua nén 4:2:0 mạnh bị hạ
  trần verdict (cơ chế guard đã ghi trong code + limitations JSON).
- dev1 thiếu mặt tại thời điểm chạy ⇒ lane USB "sống" của engine NEURAL chưa
  đo lại được trong ca này; bằng chứng USB gần nhất là từ engine cũ.
- AUC hiệu chuẩn video (`data/video_demo/video_calibration.json`) vẫn là số của
  pipeline cũ; cần chạy lại `scripts/calibrate_video_deepfake.py` trên tập video
  lớn hơn trước khi trích dẫn AUC cho lane physics.
