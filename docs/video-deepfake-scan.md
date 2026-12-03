# Quét Deepfake trên Video — từng khung + cảnh báo

> Tính năng: mở **file video** (mp4/avi/mkv/mov/webm…), bắt **từng khung ảnh**
> chia đều thời lượng, chạy bộ dò deepfake (heuristic 6 trụ cột, GenConViT-ED,
> CoC Xception, ensemble) trên từng khung, rồi tổng hợp **cảnh báo dấu hiệu**
> kèm mốc thời gian và verdict sàng lọc thận trọng cho cả video.

## Khi nào dùng

- Có một video nghi chứa deepfake (ghép mặt / thay mặt) cần sàng lọc nhanh.
- Muốn chứng minh trực quan trong demo: video có mặt người thật vs video có
  vùng mặt tổng hợp — xem điểm từng khung nhảy thế nào theo thời gian.

## Cách chạy

### CLI (JSON ra stdout, không lưu DB)

```powershell
# Mặc định: deepfake cues + GenConViT + CoC, lấy mẫu 48 khung chia đều
.\.venv\Scripts\python.exe -m imageguard video <đường-dẫn-video>

# Tự chọn bộ dò + số khung
.\.venv\Scripts\python.exe -m imageguard video <video> `
  --methods deepfake,deepfake_ml,deepfake_screen,deepfake_ensemble --max-frames 24
```

Exit khác 0 = lỗi mở/đọc video (`ErrorResult` JSON có `code` + `message`),
không phải verdict forensics.

### GUI

Tab **Phân tích** → **Quét video Deepfake…**:

1. **Chọn video…** → chọn file.
2. Chọn **bộ dò** (method cần model ONNX tự tắt + ghi chú nếu chưa cài model)
   và **số khung lấy mẫu** (8–600, mặc định 48).
3. **Quét video** — khung xem trước vẽ hộp mặt từng khung (cam = khung nghi
   vấn), bảng thêm hàng từng khung với điểm số và cảnh báo ngay khi quét xong.
4. Kết thúc: banner tổng hợp `susp/n khung có dấu hiệu (x%) — verdict` và
   nút **Xuất báo cáo (JSON)**.

Hủy giữa chừng: trả report một phần với `cancelled: true` + limitation ghi rõ
số khung đã quét.

## Contract JSON (`kind: video_deepfake_scan`)

| Trường | Ý nghĩa |
| --- | --- |
| `overall_screening` | `suspicious_indication` / `inconclusive` / `no_indication` / `not_applicable` cho **toàn video** |
| `sampled_frames` | số khung thực sự đã phân tích (≤ `--max-frames`) |
| `suspicious_frames`, `suspicious_ratio`, `suspicious_timestamps_s` | số/tỉ lệ/mốc giây của các khung có method kết luận đẩy SUSPICIOUS |
| `face_coverage` | tỉ lệ khung lấy mẫu có ≥1 mặt (YuNet) |
| `per_method` | thống kê từng method: n, scored, max/mean score, suspicious/inconclusive/errors |
| `frame_results[]` | từng khung: `frame_index`, `timestamp_s`, `frame_sha256`, `face_boxes`, `verdict`, `warnings[]`, `methods[]` (verdict + score từng bộ dò) |
| `limitations[]` | mọi nhược cảnh đã biết (lấy mẫu, model thiếu, khung hỏng…) |
| `disclaimer` | sàng lọc dấu hiệu — không phải phán quyết "video chứa deepfake" |

Verdict tổng theo luật thận trọng:

1. ≥1 khung có method **kết luận được** (`deepfake_physics` / `deepfake_ml` /
   `deepfake_screen` / `deepfake_ensemble`) trả SUSPICIOUS → `suspicious_indication`.
2. Không khung nào có mặt và mọi method trả NOT_APPLICABLE → `not_applicable`.
3. Có khung INCONCLUSIVE / lỗi / huỷ sớm → `inconclusive`.
4. Còn lại → `no_indication`.

Method heuristic `deepfake` (cues) theo contract AUX **không bao giờ** tự đẩy
SUSPICIOUS — nó chỉ góp chỉ số điểm trên từng khung. Với demo quay video kiểm
chứng (`scripts/demo_camera_video_deepfake.py`), mặc định sử dụng codec
lossless **FFV1 (`.mkv`)** + GFPGAN 512px (dùng `--no-lossless` nếu cần `.mp4`)
để bảo toàn độ nét từng pixel và dấu vết CFA/Chroma-Lattice cho `deepfake_physics`.

## Đánh giá trên video deepfake THẬT (SDFVD, có nhãn)

Để biết hiệu quả trên deepfake ngoài kịch bản tự tạo, dùng script tải mẫu từ
dataset công khai **SDFVD** (`Hemgg/SDFVD-video-dataset`, không gated — 53
video thật nguồn Pexels + 53 video giả face-swap Remaker AI, khớp đôi theo
nguồn `Real/vN` ↔ `Fake/vsN`). Mẫu pin size + SHA-256; không commit, chỉ lưu
`data/external/deepfake_videos/` (gitignored):

```powershell
.\.venv\Scripts\python.exe scripts\fetch_deepfake_video_samples.py          # tải & verify
.\.venv\Scripts\python.exe scripts\fetch_deepfake_video_samples.py --check  # chỉ verify sha256
.\.venv\Scripts\python.exe scripts\fetch_deepfake_video_samples.py --scan   # quét labeled
```

Kết quả thực đo trên 4 cặp video đầu (12 khung/video, GenConViT + cues):

| Cặp | Real (verdict / GenConViT TB) | Fake (verdict / GenConViT TB) |
| --- | --- | --- |
| v13 | no_indication / 0,049 | no_indication / 0,030 — **bỏ sót** |
| v14 | suspicious 2/12 / 0,414 | inconclusive / 0,457 — **bỏ sót** |
| v16 | inconclusive / 0,177 | **suspicious 12/12 / 0,819** |
| v17 | no_indication / 0,040 | **suspicious 1/12 / 0,249** |

Đọc số liệu **trung thực**: GenConViT bắt 2/4 video giả thương mại, bỏ sót
2/4 (vs13/vs14), và báo nhầm 1/4 video thật (v14, 2/12 khung). Deepfake
face-swap thương mại hiện đại khó hơn hẳn kịch bản Poisson tự tạo — đây là
số liệu nên trình bày trong phản biện kèm nguyên nhân: GenConViT train trên
bộ cũ (DFDC/FF++/Celeb-DF), drift domain với Remaker AI; không dùng nó để
khẳng định "phát hiện mọi deepfake". Evidence JSON đầy đủ:
`data/video_demo/sdfvd_video_scan.json` (mỗi lần `--scan` ghi lại).

## Hiệu chuẩn ngưỡng model trên dữ liệu có nhãn (calibration)

Ngưỡng mặc định của bộ dò là `provisional` — script calibration đo đúng thứ
khoa học cần: **ROC-AUC từng detector + ngưỡng tối đa Youden J** trên các
video real/fake đã biết nhãn, rồi xuất JSON để scanner dùng:

```powershell
# đo AUC + ngưỡng trên SDFVD (8 video) + clip tự quay (4 video)
.\.venv\Scripts\python.exe scripts\calibrate_video_deepfake.py

# quét với ngưỡng đã hiệu chuẩn (không sửa thresholds.yaml)
.\.venv\Scripts\python.exe -m imageguard video <clip.mp4> `
  --calibration data\video_demo\video_calibration.json
```

- Nguồn nhãn tự động: `sdfvd_real_vN.mp4`=real / `sdfvd_fake_vsN.mp4`=fake;
  `devN_recorded.mp4`=real / `devN_video/*_deepfake.mp4`=fake.
- Output: `AUC`, `threshold`, `TPR/FPR/J`, `recommended_overrides` (kẹp trong
  range khai báo của `thresholds.yaml`; **bỏ qua detector có AUC < 0,6** —
  ngưỡng Youden trên detector không phân biệt được hai lớp chỉ là nhiễu).
- Kết quả đo trên bộ 12 video sau khi nâng cấp clip tự quay sang **Neural
  Full-Face (`hyperswap_1a_256` + BiSeNet + XSeg + Laplacian Pyramid)**
  (`data/video_demo/video_calibration.json`): GenConViT **AUC 0,6688** (144
  khung) với J tối đa tại ngưỡng **0,4512** (TPR 40,28% / FPR 8,33%); CoC
  AUC 0,6063 nhưng ngưỡng tối ưu 0,0001 (FPR 58,33%) → bị bỏ khỏi override.
  *(So sánh: khi ghép bằng Poisson cổ điển ở vòng cũ, GenConViT đạt AUC
  0,8151 do biên ghép lộ; khi chuyển sang neural full-face, GenConViT giảm
  mạnh trên camera USB nét vì drift domain — minh chứng thực nghiệm cho
  kết luận của Shiohara & Yamasaki CVPR 2022 và Park & Owens CVPR 2025.)*
- Giới hạn ghi trong file: frame cùng video tương quan → AUC cấp khung lạc
  quan; cỡ mẫu nhỏ — minh hoạ quy trình, không phải benchmark.

## Hai engine gắn mặt: Classical Laplacian và NEURAL Full-Face (AI)

- **Classical (`--engine poisson`)** (fallback khi thiếu model ONNX): YuNet
  5 mốc → ước lượng affine similarity → oval giải phẫu xoay theo góc nghiêng
  hai mắt, giới hạn trong vùng mặt hợp lệ của `source_bbox` (chống vệt cắt
  cạnh) + lọc cổ áo không phải da ở cằm bằng YCrCb + khớp màu CIELab + hòa
  trộn đa băng tần **Laplacian Pyramid** 4 tầng (Burt & Adelson, 1983).
  GUI F5 bật `preserve_glasses=True`: dùng BiSeNet class 6 (`eye_g`) + dark
  pixels để đặt lại **khung kính của ảnh đích** lên mặt đã ghép, lens vẫn
  trong suốt; nhờ đó gọng kính không còn bị cắt đôi. Thiếu BiSeNet hoặc
  vòng video (tắt overlay để giữ tốc độ) thì temple vẫn có thể lộ.
- **NEURAL (`--engine auto/neural`, mặc định khi đã tải model)**: ONNX offline
  (tải một lần bằng `scripts/download_neural_swap.py`, pin SHA-256):
  - **HyperSwap 256 (`hyperswap_1a_256.onnx`, ưu tiên)** hoặc **InSwapper 128
    (`inswapper_128_fusion.onnx`, fallback)** + **ArcFace `w600k_r50.onnx`**
    + tùy chọn **GFPGAN 1.4**: chuẩn hóa RGB đúng spec model, bỏ Sobel edge
    attenuation (gây rò mặt đích) và bỏ double-masking ở HyperSwap; sửa
    pixel-boost `inswapper` thành **strided sub-pixel tiling**
    (`aligned[ty::boost, tx::boost]`, nâng cosine danh tính nguồn trên `dev1`
    từ `-0,092` lên `+0,655`–`+0,875`).
  - **Phân đoạn ngữ nghĩa & tách vật che (`bisenet_resnet_34.onnx` +
    `xseg_1.onnx`)**: BiSeNet 19 lớp (Yu et al., ECCV 2018) giữ trọn vùng
    trán/má/cằm/hàm và loại tóc/tai/cổ/áo/nền; XSeg (FaceShifter HEAR-Net
    principle, Li et al., CVPR 2020) giữ nguyên gọng kính, tóc mái và tay/điện
    thoại che trước mặt.
  - **Hòa trộn Laplacian Pyramid 4 tầng** (Burt & Adelson, ACM TOG 1983): chuyển
    sáng/màu mượt không để lộ viền ghép.
- **Chọn ảnh mặt nguồn**: `--source-face <ảnh>` (CLI) hoặc combo "Khuôn mặt
  nguồn" + **Chọn tệp…** trong Phòng trình diễn (GUI, áp dụng cho Live
  Viewfinder, F5 và F9).
- Thực đo `hyperswap_1a_256` + BiSeNet + XSeg + Laplacian trên 2 camera:
  `dev0` (webcam) `cos_src = +0,643` (`cos_tgt = +0,112`, ~1,7s/khung),
  GenConViT phát hiện **2/6 khung** (TB 0,195 → **0,530**); `dev1` (USB 720p)
  `cos_src = +0,614` (`cos_tgt = +0,151`, ~1,3s/khung), GenConViT chỉ tăng
  `0,128 → 0,211` (0/6 khung vượt 0,7 — minh hoạ trực tiếp giới hạn cross-generator
  của classifier thế hệ 2023–2024).

## Sharpness-aware sampling (lọc khung mờ)

Scanner đọc thêm tối đa `video_scan.sharpness_retries` khung kế khi khung
mục tiêu có Laplacian variance < `video_scan.min_sharpness` (mặc định 35 —
đồng bộ ngưỡng "mờ" của camera) và chọn khung nét nhất; nếu vẫn mờ thì ghi
limitation rõ ràng. Cấu hình tập trung trong `configs/thresholds.yaml` mục
`video_scan`; mỗi `FrameScanResult` có trường `sharpness` để truy vết.

## Quay video trực tiếp từ Camera rồi gắn Deepfake & quét lại (video thật)

Luồng đúng kịch bản "vừa quay vừa gắn deepfake rồi cho model phân tích video":
quay `--record-seconds` giây từ từng camera → tổng hợp bản gắn mặt Deepfake
**từng khung** → chạy `VideoDeepfakeScanner` trên CẢ hai bản và đối chiếu.

```powershell
.\.venv\Scripts\python.exe scripts\demo_camera_video_deepfake.py `
  --camera 0 1 --record-seconds 6 --fps 15 --max-frames 12
```

Kết quả **thực đo trên máy** (6s @ 15fps mỗi camera, 12 khung lấy mẫu):

| Camera | Ghép được | Bản gốc | Bản gắn Deepfake | GenConViT TB |
| --- | --- | --- | --- | --- |
| dev 0 (webcam) | 80/90 khung | suspicious 1/12 (8,3%) | **suspicious 9/12 (75%)** | 0,115 → **1,000** |
| dev 1 (USB) | 90/90 khung | no_indication 0/12 (0%) | **suspicious 8/12 (66,7%)** | 0,020 → **0,731** |

Đọc trung thực: model **phát hiện được** deepfake ở cấp video trên cả hai
camera (verdict tổng `suspicious_indication`, cảnh báo kèm mốc giây), nhưng
không đạt 100% khung — khung mờ do chuyển động và ~10% khung webcam không
bám được mặt (giữ nguyên) pha loãng tỉ lệ. Đây là dữ liệu để trả lời phản
biện và là cơ sở cho kế hoạch cải thiện: quét dày hơn (max-frames 24–48),
lọc khung sắc nét (Laplacian) trước khi chấm, và temporal voting theo tỉ lệ
khung nghi vấn. Evidence: `data/camera_demo/dev<idx>_video/` (2 video + JSON
+ Markdown + plate) và `data/camera_demo/camera_video_control.json`.

## Đối chứng trực tiếp trên CAMERA SỐNG — hỗ trợ ĐA CAMERA & camera USB

Luồng một-lệnh cho demo: **bật camera → chụp burst N khung người thật → gắn
mặt Deepfake từng khung → bộ dò nhận diện từng khung gốc vs từng khung giả →
bảng + evidence pack.** Cùng một cảm biến, cùng ánh sáng, chỉ khác vùng mặt
được ghép — chênh lệch điểm chính là bằng chứng bộ dò bắt được dấu hiệu.

Đa camera: `--camera` nhận một hay nhiều device (0 = webcam, ≥1 = camera
USB ngoài); mỗi camera chạy một vòng đối chứng độc lập với evidence subdir
`dev<index>/`; **một camera lỗi/bận không huỷ camera còn lại** (ghi vào
`failures`). `--probe` dò thiết bị + chẩn đoán quang học (độ nét, phơi sáng)
từng cổng trước khi chạy.

```powershell
# dò camera trước (xem thiết bị nào mở được + cảnh báo ánh sáng/tiêu cự)
.\.venv\Scripts\python.exe scripts\demo_camera_deepfake.py --probe

# webcam đơn
.\.venv\Scripts\python.exe scripts\demo_camera_deepfake.py --camera 0 `
  --frames 5 --interval 0.5

# đa camera: webcam + camera USB ngoài
.\.venv\Scripts\python.exe scripts\demo_camera_deepfake.py --camera 0 1
```

Kết quả **thực đo trên webcam máy** (burst 5 khung, GenConViT + CoC + cues):

| Chân | Khung nghi vấn | cues TB | GenConViT TB | CoC TB |
| --- | --- | --- | --- | --- |
| khung gốc (người thật) | **0/5 (0%)** | 0,135 | 0,092 | 0,061 |
| khung gắn mặt deepfake | **5/5 (100%)** | 0,488 | **1,000** | **0,950** |

Evidence pack tại `data/camera_demo/`: PNG từng khung gốc
(`camera_orig_f*.png`) + từng khung giả (`camera_deepfake_f*.png`) để mở lên
soi mắt, `camera_control.md` (bảng điểm từng khung), `camera_control.json`,
`camera_control_plate.png` (plate hai cột cho slide); đa camera có thêm
`camera_multi_control.{md,json}` bảng gộp chéo các thiết bị.

Engine: `src/imageguard/evaluation/camera_deepfake_demo.py` (Qt-free, tái
dùng burst reader `ingest.camera` + face-swap `face_swap_demo`); test
offline-safe patch burst reader (`tests/test_camera_deepfake_demo.py`) —
gồm test một camera bận không huỷ camera kia.

GUI đã có sẵn **hai bản tương tác** trong *Phòng trình diễn trực tiếp
(Ctrl+Shift+D)*: **Chụp && Đối chứng Khép kín (F5)** — từng-khung-đơn, và
**Đối chứng Burst đa Camera (F9)** — N khung × mọi camera đang mở được
(checkbox số khung 3–12, tự probe thiết bị, bảng `dev X: gốc a/n vs
deepfake b/n`, cards cập nhật khung đầu, camera lỗi không huỷ camera
còn lại, evidence lưu `data/camera_demo/dev<idx>/`); script CLI là bản
headless cho server/CI.

## Đối chứng khép kín cấp video (để demo/báo cáo có số liệu)

Để **chứng minh** bộ dò phản ứng đúng với deepfake (không chỉ nói "nó chạy"),
dùng kịch bản đối chứng trên chính video đầu vào:

1. quét bản **gốc** (chân thật),
2. gắn mặt Deepfake vào TỪNG khung có mặt (YuNet + CIELab + Poisson — tái
   dùng `face_swap_demo`), ghi thành `<video>_deepfake.mp4`,
3. quét lại bản **ghép** ( chân deepfake),
4. xuất **evidence pack** vào `data/video_demo/`: JSON (`*_control.json`),
   Markdown (`*_control.md`, bảng so sánh điểm từng bộ dò + mốc cảnh báo),
   plate hai cột cho slide (`*_control_plate.png`) và video deepfake.

CLI một lệnh:

```powershell
.\.venv\Scripts\python.exe scripts\demo_video_deepfake.py <video.mp4> `
  [--source-face data\deepfake-coc-pilot\case-03.png] --max-frames 16
```

GUI: trong hộp thoại quét video, nút **Đối chứng khép kín (gốc vs Deepfake)…**
(mặc định dùng ảnh mặt nguồn CoC case-03 nếu có, không thì hỏi chọn ảnh).

Ví dụ kết quả thực đo (video 10s từ burst webcam thật, 12 khung lấy mẫu):

| Chân | Verdict | Khung nghi vấn | GenConViT TB | CoC TB |
| --- | --- | --- | --- | --- |
| gốc | suspicious_indication | 2/12 (16,7%) | 0,305 | 0,001 |
| deepfake | suspicious_indication | **12/12 (100%)** | **1,000** | **0,980** |

Sự tách biệt điểm 0,3 → 1,0 / 0,001 → 0,98 là bằng chứng trực quan cho
demo; **không** phải benchmark độ chính xác (xem limitations trong report
Markdown — kịch bản tự tạo, điểm heuristic chưa hiệu chuẩn). Chân gốc có
2/12 khung nghi vấn là hành vi thật của GenConViT trên khung webcam nén —
nói rõ điều này khi bảo vệ thể hiện tính trung thực của phép đo.

## Engine & kiến trúc

- `src/imageguard/forensics/video/scan.py` — `VideoDeepfakeScanner` Qt-free,
  chạy được headless (CLI, test) lẫn GUI-worker.
- Lấy mẫu khung: chia đều `[0, total-1]` bằng linspace (luôn có khung đầu &
  cuối, khung trùng lặp gộp); đọc tuần tự bằng `grab()` + `read()` thay vì
  `CAP_PROP_POS_FRAMES` vì seek theo codec không tin được trên Windows/mp4v.
- Mỗi khung dựng `ImageDocument` **in-memory** (không ghi đĩa), sha256 của
  pixel khung dùng định danh trong report.
- Method ONNX thiếu model/hỏng sha256 → **tự bỏ khỏi danh sách** + limitation
  (không ERROR từng khung); mọi method đều bị bỏ → `UNSUPPORTED_FORMAT` với
  hướng dẫn cài model.
- Hủy: cooperative `threading.Event`, kiểm tra giữa các khung và giữa các
  method; report một phần vẫn hợp lệ để xem những gì đã quét.
- GUI worker theo RULE CỨNG của `workers.py`: không chạm QWidget, mọi cập
  nhật qua signal (`progress`, `frame_done`, `finished`).

## Giới hạn đã biết (không overclaim)

- **Lấy mẫu không phải toàn bộ**: 48/600 khung mặc định; khung deepfake ngắn
  hạn (chèn 2-3 khung) có thể bị bỏ sót.
- Điểm từng method trên khung video mang artifacts nén video (H.264 block,
  keyframe) — điểm số không phải xác suất đã hiệu chuẩn.
- CoC Xception đúng domain **quay lại màn hình**; dùng trên video gốc không
  qua màn hình sẽ cho điểm thấp (thiên về negative) — đã ghi trong
  `docs/third-party-models.md`.
- Chưa có đánh giá định lượng trên bộ video có nhãn; verdict tổng là luật
  sàng lọc minh bạch, không phải xác suất.
