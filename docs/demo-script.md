# Kịch bản trình diễn bảo vệ đồ án — ImageGuard Forensics (10–12 phút)

Tài liệu hướng dẫn **trình diễn trực tiếp trước hội đồng** trên **Windows** cho hệ thống **ImageGuard Forensics** (phiên bản hoàn thiện 2026-12-03), bao phủ trọn vẹn: tiền kiểm phần cứng/ONNX, Phòng trình diễn Camera trực tiếp (`LiveDemoStudioDialog`), Đối chứng Video khép kín (`VideoDeepfakeDialog`), Đối chiếu Đa Camera (`deepfake_multicam`), Phân tích pháp y ảnh tĩnh (Deepfake + Copy-Move + Splicing), Lịch sử/Báo cáo, Tab Tăng cường và bộ Q&A bám sát số liệu thực đo.

> **Ranh giới khoa học bắt buộc nêu trước hội đồng:** Ứng dụng chỉ **sàng lọc dấu hiệu kỹ thuật** (`Có dấu hiệu nghi vấn` / `Không thấy dấu hiệu` / `Không đủ bằng chứng`), **không khẳng định ảnh giả** và **không chứng minh ảnh nguyên bản** ([`README.md`](../README.md), [`limitations.md`](limitations.md)). Các kịch bản gắn mặt Deepfake tích hợp sẵn dùng để **tạo đối chứng khép kín** kiểm chứng phản ứng bộ dò — không phải benchmark độ chính xác trên dataset ngoài.

---

## 0. Chuẩn bị trước giờ bảo vệ (3 phút trước khi lên trình chiếu)

### 0a. Kiểm tra tự động 1-click (khuyến nghị)

Nháy đúp **`Chay_Demo_Bao_Ve.bat`** ở thư mục gốc repo. File batch sẽ tự động:
1. Kích hoạt `.venv\Scripts\python.exe` với `PYTHONUTF8=1`.
2. Chạy `scripts\demo_preflight.py` (3–5 giây) để xác minh thư viện cốt lõi (`Python`, `OpenCV`, `NumPy`, `ONNX Runtime`, `PySide6`), chữ ký SHA-256 của các model phân tích chính (`YuNet`, `GenConViT-ED`, `CoC Xception`), hiện diện tệp `NAFNet` cùng 7 model Neural Face-Swap (`ArcFace w600k_r50`, `InSwapper-128`, `HyperSwap-256`, `BiSeNet-19`, `XSeg`, `2DFAN-4`, `GFPGAN 1.4`), dò cổng Camera 0..3 và kho ảnh mặt nguồn.
3. Nếu preflight đạt, tự mở giao diện desktop `ImageGuard Forensics`.

### 0b. Tiền kiểm qua PowerShell (có tùy chọn smoke-live camera thật)

```powershell
# Kiểm tra nhanh môi trường, model ONNX và camera phần cứng:
.\.venv\Scripts\python.exe -u scripts\demo_preflight.py

# Tùy chọn: chụp thử 1 khung camera thật → gắn mặt InSwapper-128 → chạy đủ 5 bộ dò:
.\.venv\Scripts\python.exe -u scripts\demo_preflight.py --smoke-live --camera 0

# Tùy chọn: tái lập nhanh bảng định lượng Face-Fit & Physics (không cần mở camera):
.\.venv\Scripts\python.exe scripts\verify_facefit_physics.py
```

**Checklist ánh sáng & bố trí phần cứng:**
- Ngồi đối diện webcam laptop (`dev0`), đủ ánh sáng (tránh ngược sáng; cảnh báo phơi sáng HUD hiển thị ngay trên viewfinder nếu `clip_high` cao hoặc tối).
- Nếu có **Camera USB ngoài (`dev1`)**, đặt chếch nhẹ cùng nhìn vào người trình bày để chạy đối chứng Đa Camera (`F10`) và Burst đa camera (`F9`).

---

## 1. Mở đầu & Kiến trúc hệ thống (≈1 phút)

Trình bày nhanh 3 điểm kiến trúc trên màn hình chính (`Tab Phân tích`):
1. **Engine pháp y tách rời hoàn toàn khỏi UI**: phân tích chạy nền qua `QThreadPool` (không khóa giao diện Qt), hỗ trợ hủy hợp tác, lưu lịch sử SQLite + artifacts cục bộ.
2. **Đa lớp bổ trợ lẫn nhau** cho Deepfake:
   - `deepfake_physics` (**Vật lý cảm biến CFA/SRM/FFT + 4:2:0 temporal**): đo trực tiếp trên pixel cảm biến gốc chưa warp với mặt nạ giải phẫu BiSeNet-19 (`Bayer CFA KV gap`, `Color-Diff SRM`, `Chroma Grid`, `X-ray seam`, `BAG 8×8`, `2D-FFT slope`, và nhánh `Haar DWT / DCT-8 / rPPG` trên video nén 4:2:0).
   - `deepfake_ml` (**GenConViT-ED**) & `deepfake_screen` (**CoC Xception** chuyên miền quay lại màn hình).
   - `deepfake_ensemble` (**Tổng hợp**): kết hợp trọng số chuẩn hóa cùng cơ chế **xác nhận vật lý (`physics_corroborator`)** — khi `deepfake_physics` bắt được đứt gãy cảm biến trên ảnh số lossless, nó tự động promote verdict kèm `mask` & `heatmap` mà không bị gate miền quay màn hình của CoC chặn nhầm.
   - `deepfake_multicam` (**Đối chiếu Đa Camera**): đo **ArcFace Identity Cosine** (`w600k_r50`) chéo giữa 2 cảm biến độc lập + đồng bộ biểu cảm 68 điểm (**2DFAN-4**: `ΔEAR`, `ΔMAR`) + sàng lọc từng luồng để quy kết chính xác camera bị can thiệp.
3. **Nhánh Tăng cường / Siêu phân giải tách biệt**: chỉ phục vụ quan sát (`ENHANCE_BANNER`), **không** đưa pixel đã tăng cường quay lại bộ dò verdict.

---

## 2. Trình diễn trực tiếp Camera & Deepfake — `LiveDemoStudioDialog` (≈4 phút)

Từ tab **Phân tích**, bấm nút **"Trình diễn trực tiếp (Camera & Deepfake)…"** (hoặc phím tắt **`Ctrl+Shift+D`**).

### Bảng phím tắt nhanh trên phòng trình diễn

| Phím tắt | Chức năng | Điểm nhấn kỹ thuật khi thuyết minh |
| --- | --- | --- |
| **`F8`** | Bật / Dừng Camera trực tiếp | Xem trực tiếp với HUD 5 mốc YuNet + chẩn đoán quang học (`Luma`, `Sharp`, cảnh báo cháy sáng); có thể bật xem thử gắn mặt trực tiếp. |
| **`F5`** | Chụp & Đối chứng Khép kín (Ảnh gốc vs Gắn Deepfake) | Chụp PNG lossless từ cảm biến → gắn mặt Neural (`InSwapper-128` boost=2 hoặc `HyperSwap-256`) giữ nguyên gọng kính BiSeNet → chấm cả 2 ảnh → xem 3 chế độ lớp phủ (`mask` / `heatmap` CFA/SRM / `diff`) → xuất Plate 3 cột `.png`. |
| **`F6`** | Kiểm chứng Quay màn hình qua USB | Đưa camera USB hướng vào video/ảnh phát trên màn hình → kiểm chứng chuyên miền **CoC Xception + 2D FFT**. |
| **`F7`** | Chụp & Tạo Copy-Move trên ảnh thật | Nhân bản tự động vùng giàu kết cấu trên khung camera thật → chứng minh **SIFT Keypoint + Block-DCT + ELA** bắt đúng cặp dịch chuyển. |
| **`F9`** | Đối chứng Burst đa Camera (N khung) | Quét đồng loạt mọi camera đang mở (webcam + USB), tạo bảng tỉ lệ khung nghi vấn + Plate đối chứng vào `data/camera_demo/`. |
| **`F10`** | Đối chứng Tráo mặt 2 Camera (`ArcFace + CFA/SRM`) | Chụp đồng bộ 2 camera → giữ nguyên Camera chính, tráo mặt Camera phụ → đối chiếu chéo danh tính ArcFace (`cos_id` thật cao → khi tráo rơi gần 0) và quy kết đúng luồng nghi vấn bằng tiếng Việt. |

### Kịch bản thao tác chuẩn (F8 → F5 → F10)

1. **Bật viewfinder (`F8`)**: chọn **Mặt nguồn** ở danh sách (có ảnh thu nhỏ đối chiếu), chọn engine mặc định **`Neural AI — Khớp mặt tối đa (InSwapper-128)`** (preset `identity`, boost=2). Giải thích nhanh lý do chọn `identity` thay vì `reconstruction` (`HyperSwap-256`): trên 6/6 cặp thực đo (3 mặt nguồn × 2 camera), InSwapper-128 cho độ khớp danh tính `cos_src` cao hơn (+0,039 đến +0,212) và phủ toàn mặt rộng hơn (77–78%) trong khi nền/tóc ngoài mặt chỉ biến đổi 1–2%.
2. **Chạy đối chứng khép kín (`F5`)**:
   - Nếu người trình bày **đeo kính**, chỉ rõ trên ảnh sau gắn: **gọng kính vẫn nguyên vẹn** (`glasses_rim_preserved=True` nhờ BiSeNet lớp 6 + loại trừ hình học 2 mắt để mắt mặt nguồn sắc nét, không bị đè đồng tử người đích; còn trên fallback cổ điển dùng `glasses_mode="full"`).
   - Chỉ vào dải chỉ số ở dưới: **Physics CFA/SRM** nhảy rõ giữa ảnh gốc (~0,00–0,09) và ảnh ghép (~0,83–0,97), đồng thời **Face-Fit ArcFace** (`cos_src` cao / `cos_tgt` thấp, drift vài px, `SSIM` nền >0,97).
   - Chuyển dropdown **Lớp phủ** giữa **Vùng nghi vấn (`mask`) → Bản đồ nhiệt (`heatmap` CFA/SRM) → Bản đồ sai khác (`diff`)** để hội đồng thấy vùng sáng tập trung khít khuôn mặt, còn nền/tóc/gọng kính tối sạch.
   - Bấm **"Lưu ảnh ghép đối chứng (.png)"** để lưu Plate 3 cột (tự thích ứng tỉ lệ 16:9 HD, không viền đen thừa).
   - Bấm **"Mở ảnh Deepfake vào Phân tích"** để chuyển sang tab chính xem thẻ chi tiết `MethodCard` (8 chỉ số vật lý Bayer CFA, Color-Diff SRM, Chroma Grid, X-ray seam, BAG 8×8, 2D-FFT và trạng thái `physics_corroborator` trên `DeepfakeEnsemble`).
3. **Chạy đối chứng Đa Camera (`F10`)** *(khi cắm đủ 2 camera)*:
   - Chỉ vào **Cặp 2 Camera THẬT** (`cos_id` cao, trạng thái *Khớp danh tính 2 cảm biến*, luồng nghi vấn: *Không có*) đối lập với **Cặp 2 Camera tráo mặt Camera phụ** (`cos_id` giảm mạnh xuống dưới ngưỡng, trạng thái *Lệch danh tính giữa 2 cảm biến*, quy kết chính xác luồng camera phụ kèm 2 ảnh plate tại `data/camera_demo/cross_camera/`).
4. *(Tùy chọn nếu có thời gian)* Bấm **`F6`** (quay màn hình) hoặc **`F7`** (Copy-Move trên ảnh thật) để minh họa tính đa năng trên cùng phòng trình diễn.

---

## 3. Trình diễn Video Deepfake — `VideoDeepfakeDialog` (≈2,5 phút)

Từ tab **Phân tích**, bấm nút **"Quét video Deepfake…"**.

1. **Chọn clip video ngắn** (ví dụ clip 3–8 giây đã chuẩn bị sẵn trong `data/camera_demo/` hoặc `data/video_demo/`). Ngay khi chọn file, hộp thoại hiển thị:
   - Thông số thực của clip (`số khung · thời lượng @ FPS · độ phân giải`).
   - Ô **"Giới hạn khung demo"** (mặc định **`36` khung** — đủ vượt ngưỡng **24 khung** cho phân tích nhịp màu/vi cấu trúc temporal 4:2:0 nhưng chỉ mất ~1 phút trên CPU thay vì 7–10 phút nếu chạy hết clip 300 khung; đặt `0` nếu muốn tổng hợp toàn bộ clip).
   - Dòng **ước lượng thời gian chạy CPU** và cảnh báo màu hổ phách nếu thời gian dự kiến ≥ 2 phút để người trình bày không bao giờ bị kẹt trên sân khấu.
2. **Luồng A — Quét video sẵn có**: chọn các bộ dò (`deepfake_physics`, `deepfake`, `deepfake_ml`, `deepfake_screen`, `deepfake_ensemble`) → bấm **"Quét video"**. Khi bảng điền xong từng khung, **click vào một hàng cảnh báo** để xem lại khung + hộp mặt ngay trên khung preview, hoặc bấm **"Xuất báo cáo (JSON)"**.
3. **Luồng B — Đối chứng khép kín cấp Video**: chọn **Mặt nguồn**, chọn **Engine ghép** (`InSwapper-128` / `HyperSwap-256` / `Classical`), kiểm tra **Giới hạn khung demo** (ví dụ `24`–`36` khung) → bấm **"Đối chứng khép kín (gốc vs Deepfake)…"**.
   - Hệ thống tự chạy trên nền: quét chân gốc → gắn mặt từng khung xuất FFV1 lossless `.mkv` (giữ nguyên vi cấu trúc cảm biến, tránh nén 4:2:0 xóa CFA) → quét chân deepfake → hiển thị trực tiếp **Plate đối chứng 3 cột** và bảng 2 chân tiếng Việt ngay trong hộp thoại, đồng thời lưu đủ Evidence Pack (`*_control.json`, `*_control.md`, `*_control_plate.png`, `*_deepfake.mkv`) vào `data/video_demo/`.

---

## 4. Tạo mẫu kiểm thử, Copy-Move, Báo cáo & Tăng cường (≈2 phút)

1. **Bộ tạo kịch bản ảnh mẫu (`SampleGeneratorDialog`)**:
   - Bấm **"Tạo kịch bản ảnh mẫu…"** trên tab Phân tích: hỗ trợ 6 kịch bản (`Copy-Move`, `Splicing`, `Deepfake/AI`, `Ảnh sạch đối chứng`, `Face-Swap Neural/Classical` chạy nền không khóa giao diện, `Live Copy-Move`).
   - Tạo nhanh kịch bản Copy-Move hoặc Face-Swap → app tự nạp vào tab **Phân tích** và tự tích các bộ dò tương ứng → bấm **`F5`** để chạy phân tích.
2. **Lịch sử, Thống kê & Xuất Markdown**:
   - Mở tab **Lịch sử** → mở lại một bản ghi đã lưu; mở tab **Thống kê** → xem tổng hợp phiên từ SQLite.
   - Bấm **"Xuất báo cáo (Markdown)"** → mở file `.md` chỉ vào khối trích dẫn giới hạn khoa học và bảng điểm từng phương pháp (không có "xác suất giả mạo").
3. **Tab Tăng cường & `ipkit` (≈30 giây)**:
   - Bấm **"Đưa sang Tăng cường / Siêu phân giải →"** → chạy **CLAHE** hoặc **Hiệu chuẩn Cảm biến & Khớp màu Camera** (hoặc **NAFNet** nếu muốn minh họa AI khử mờ) → kéo thanh trộn 0–100%.
   - Chỉ thẳng vào **banner cố định**: bản tăng cường chỉ để quan sát, **không phải bằng chứng** và **không đưa ngược vào bộ dò verdict**.

---

## 5. Lệnh CLI dự phòng (khi không có camera hoặc cần tái lập nhanh)

```powershell
# 1) Tái lập định lượng Face-Fit (InSwapper-128 vs HyperSwap-256) & tách lớp Physics:
.\.venv\Scripts\python.exe scripts\verify_facefit_physics.py

# 2) Kiểm toán % pixel thay đổi theo 9 vùng giải phẫu 68 điểm (cả 2 camera + plate):
.\.venv\Scripts\python.exe scripts\verify_fullface_zones.py

# 3) Đối chứng trên ảnh USB lossless & đa camera chéo (không cần ngồi trước camera):
.\.venv\Scripts\python.exe scripts\verify_usb_stills_control.py

# 4) Đối chứng Burst + Cross-Camera trực tiếp từ CLI:
.\.venv\Scripts\python.exe scripts\demo_camera_deepfake.py --camera 0 1 --frames 6 --engine neural --cross-camera

# 5) Đối chứng Video sẵn có (có giới hạn 36 khung đầu để chạy nhanh):
.\.venv\Scripts\python.exe scripts\demo_video_deepfake.py <clip.mp4> --max-frames 16 --max-synth-frames 36 --engine neural

# 6) Quay video trực tiếp từ camera → gắn Deepfake từng khung (FFV1 lossless) → quét lại:
.\.venv\Scripts\python.exe scripts\demo_camera_video_deepfake.py --camera 0 --record-seconds 12 --fps 8 --engine neural

# 7) Phân tích ảnh tĩnh qua CLI (Copy-Move / Deepfake JSON):
.\.venv\Scripts\python.exe -m imageguard analyze <duong_dan_anh.png> --methods keypoint,block,ela --no-persist
```

---

## 6. Dòng thời gian gợi ý (10–12 phút)

| Thời gian | Phần trình diễn |
| --- | --- |
| 0:00–1:00 | Mở đầu, ranh giới khoa học, kiến trúc đa tầng (`Chay_Demo_Bao_Ve.bat` đã mở sẵn) |
| 1:00–5:00 | `LiveDemoStudioDialog`: `F8` viewfinder → `F5` Face-Swap (InSwapper-128 + giữ kính + heatmap/diff + Plate) → `F10` Đa Camera ArcFace |
| 5:00–7:30 | `VideoDeepfakeDialog`: Quét video theo khung + Đối chứng khép kín cấp Video (giới hạn 36 khung, FFV1 lossless, Plate 3 cột) |
| 7:30–9:30 | Tab Phân tích (`MethodCard` 8 chỉ số vật lý & Ensemble), Lịch sử/Thống kê/Xuất Markdown, Tab Tăng cường (tách khỏi verdict) |
| 9:30–12:00 | Tóm tắt số liệu thực đo, giới hạn khoa học ([`limitations.md`](limitations.md)) & Q&A hội đồng |

---

## 7. Gợi ý trả lời hội đồng — Q&A bám sát số liệu thực đo

Mọi con số dưới đây trích trực tiếp từ [`docs/deepfake-facefit-validation-2026-12-02.md`](deepfake-facefit-validation-2026-12-02.md), [`docs/limitations.md`](limitations.md) và kết quả kiểm chứng thực tế trên assets repo — **không tự suy diễn hoặc phóng đại**.

1. **Ứng dụng có kết luận "giả mạo tuyệt đối" hay "nguyên bản tuyệt đối" không?**
   Không. Hệ thống chỉ đưa ra *dấu hiệu nghi vấn* (`suspicious_indication`), *không thấy dấu hiệu* (`no_indication`), hoặc *không đủ bằng chứng* (`inconclusive`). Điểm số `[0, 1]` của từng bộ dò là chỉ số heuristic chưa hiệu chuẩn xác suất và luôn đi kèm `score_definition` + `limitations` trong UI, JSON và báo cáo Markdown.

2. **Tại sao chọn `InSwapper-128` (`identity`) làm mặc định thay vì `HyperSwap-256` (`reconstruction`)?**
   Thực đo đối đầu trên 6 cặp (3 mặt nguồn × 2 camera `dev0`/`dev1`) cho thấy `InSwapper-128` (boost=2) khớp danh tính nguồn cao hơn ở **6/6 ca** (`cos_src` đạt **0,607–0,760** so với **0,487–0,721** của HyperSwap-256; chênh +0,039 đến +0,212), đồng thời phủ toàn mặt rộng hơn (**77–78%** diện tích vùng mặt, ngoài mặt chỉ đổi **1–2%**). Trên `dev0` với bảo toàn gọng kính loại trừ hình học 2 mắt, cấu hình `identity` boost=2 đạt `cos_src = 0,7651`, `cos_tgt = 0,0573`, trôi mốc `6,08 px (1,34%)` và `SSIM` nền `0,984`. `HyperSwap-256` vẫn giữ dưới preset `reconstruction` khi ưu tiên độ tái tạo self-swap.

3. **Xử lý người đeo kính khi gắn mặt như thế nào?**
   Trên engine neural, bộ phân đoạn **BiSeNet-19** trích lớp kính (`eye_g`) kết hợp **loại trừ hình học 2 vùng mắt** (`_extract_glasses_rim_512`) để giữ nguyên vành gọng kính của người đích mà không đè lên đồng tử của mặt nguồn (`glasses_rim_preserved=True`). Trên engine classical fallback, chế độ `glasses_mode="full"` giảm tỉ lệ hỏng pixel vùng gọng kính từ **85,8% / 90,2%** (khi tắt) và **57,8% / 59,9%** (chế độ `dark` cũ) xuống còn **16,4% / 18,6%** (~3,3×).

4. **Nếu Deepfake ghép rất sát mặt đến mức GenConViT không nhận ra, hệ thống phát hiện bằng cách nào?**
   Đó chính là vai trò của **`deepfake_physics` (CFA/SRM/FFT)**. Trên burst 6 khung webcam `dev0` ghép neural lossless, `GenConViT-ED` chỉ đạt TB **0,054**, nhưng `deepfake_physics` tách sạch hai chân: thật **0/6** (TB **0,091**) vs deepfake **6/6** (TB **0,827**); kiểm chứng khung đơn đạt **0,000** (thật) vs **0,9385** (ghép) và tự promote `DeepfakeEnsemble`. Trên ảnh lossless từ camera USB `dev1`, physics đạt **0,0** (thật) vs **0,975** (ghép neural). Nguyên nhân vật lý: mạng neural tái tạo vùng mặt trên miền màu RGB nên phá vỡ mối tương quan lưới lọc màu **Bayer CFA** và vi nhiễu **Color-Diff SRM** trên pixel cảm biến gốc — điều mà hậu xử lý hòa trộn màu không xóa nổi trên ảnh không nén mất mát.

5. **Giới hạn lớn nhất của `deepfake_physics` là gì?**
   **Nén mất mát nặng dạng JPEG / MP4 4:2:0 trên ảnh đơn tĩnh.** Khi nén ảnh USB `dev1` xuống JPEG `q60–q80`, `cfa_kv_gap` của ảnh ghép tụt từ **0,558** (lossless) xuống **0,037–0,154**, giao thoa với ảnh thật (**0,009–0,122**). Đây là giới hạn vật lý của dữ liệu (nén 4:2:0 xóa chính dải tần số cao chứa vết CFA). Trên video nén 4:2:0, hệ thống bổ sung nhánh luma (`Haar DWT`, `DCT-8`) và dao động liên khung (**cần tối thiểu 24 khung** để tránh báo nhầm do nhiễu rPPG); tuy nhiên trên ảnh tĩnh nén mạnh, `NO_INDICATION` không chứng minh ảnh sạch. Khuyến nghị vận hành: lưu/quay bằng định dạng lossless (**PNG**, **FFV1 `.mkv`**).

6. **Vì sao nhánh `physics_corroborated_ml_thresh` để mặc định TẮT (`1,01`) trong `DeepfakeEnsemble`?**
   Nhánh này cho phép promote khi physics im và GenConViT ≥ `0,70`. Thực đo cho thấy nó an toàn trên ảnh số trực tiếp (**0/40** khung camera thật nén bị gắn cờ, nâng độ phủ swap nén từ 2/10 lên 5/10 nhờ thêm lượt crop ALIGNED), nhưng khi kiểm trên **16 ảnh pilot CoC quay màn hình**, báo nhầm trên ảnh thật tăng từ **0/8 lên 4/8 (50%)**. Do đó hệ thống giữ mặc định tắt để bảo vệ tỉ lệ báo nhầm thấp, chỉ bật có chủ đích khi chắc chắn đầu vào là ảnh số trực tiếp.

7. **Cơ chế đối chiếu Đa Camera (`deepfake_multicam`) giải quyết bài toán gì?**
   Ngay cả khi kẻ tấn công chèn deepfake lên một luồng camera, bộ tráo mặt khó đồng bộ danh tính thật trên hai cảm biến góc nhìn khác nhau cùng lúc. Thực đo giữa webcam `dev0` và USB `dev1`: cặp thật cho `cos_id = 0,860` (`no_indication`), còn khi tráo 1 camera thì `cos_id` rơi xuống **0,087** (và **−0,0047** trên cấu hình `identity` boost=2), kết hợp sàng lọc CFA/SRM từng luồng để quy kết đúng luồng nghi vấn. Giới hạn đã ghi: hai thiết bị USB hiện đọc tuần tự (không đồng bộ phần cứng mức micro giây) và cần khai báo đúng bố cục `dual_side_by_side`.

8. **Kết quả trên bài toán Copy-Move truyền thống là bao nhiêu?**
   Theo [`docs/limitations.md`](limitations.md), trên cohort **103 cặp CASIA đã sàng lọc** (từ 144 cặp intake, 34 cặp held-aside, dùng oracle mask tác giả): **Keypoint (SIFT/ORB)** bắt 94 suspicious / 9 inconclusive trên ảnh chỉnh, 22 FP / 59 inconclusive trên ảnh gốc (Macro IoU ~0,461); **Block (DCT)** bắt 37 suspicious / 3 inconclusive trên ảnh chỉnh và **0 FP** trên 103 ảnh gốc (Macro IoU ~0,289 — không suy ra FPR luôn bằng 0 trên mọi nguồn ảnh). **ELA** chỉ có ý nghĩa mạnh với JPEG; **Block DCT** yếu khi biến đổi xoay/phóng to lớn.

9. **Tại sao `INCONCLUSIVE` xuất hiện nhiều ở một số bộ dò? Có phải lỗi không?**
   Không phải lỗi — đó là cơ chế **abstain có chủ đích** khi thiếu vùng mặt đạt chất lượng, ảnh bị nén 4:2:0 làm mất tín hiệu vật lý, vùng ảnh phẳng ít texture (59/103 ảnh gốc CASIA ở Keypoint), hoặc tín hiệu các thành viên mâu thuẫn nhau trong vùng xám.

10. **Tab Tăng cường (CLAHE, NAFNet…) hay `ipkit` có làm sai lệch kết quả phân tích không?**
    Hoàn toàn không. Tab Tăng cường và `ipkit` bị cô lập về mặt kiến trúc (có test kiểm tra import boundary), không gọi `AnalysisService` và không bao giờ đưa pixel đã tăng cường vào tính toán verdict.
