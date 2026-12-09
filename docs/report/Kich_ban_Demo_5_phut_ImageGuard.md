# Kịch bản Trình diễn Trực tiếp 5 Phút — ImageGuard Forensics (Camera USB & Deepfake)

Tài liệu tóm tắt thao tác thực hành tại buổi báo cáo trước giảng viên (**PGS.TS. Hoàng Văn Dũng**), tối ưu cho cấu hình phần cứng đã gắn sẵn **`[0] Integrated Webcam`** và **`[1] USB Camera`** (tránh chọn `[2]` là *OBS Virtual Camera*).

---

## 0. Kiểm tra trước giờ lên trình bày (30 giây)

Nháy đúp **`Chay_Demo_Bao_Ve.bat`** ngay tại thư mục gốc `D:\ImageGuard_Forensics` để tự động kiểm tra nhanh phần cứng/ONNX rồi mở GUI, hoặc mở PowerShell chạy:

```powershell
.\.venv\Scripts\python.exe scripts\demo_preflight.py --smoke-live --camera 0
.\.venv\Scripts\python.exe -m imageguard gui
```

**Phím tắt thao tác một tay khi đang cầm Camera USB:**
- Trên **Tab Phân tích:** `Ctrl+Shift+D` (Mở Phòng trình diễn trực tiếp), `Ctrl+Shift+C` (Mở Chụp từ Camera), `F5` (Chạy phân tích).
- Trong **Phòng trình diễn trực tiếp (`LiveDemoStudioDialog`):** `F8` (Bật/Dừng Camera trực tiếp), `F5` (Đối chứng Face-Swap khép kín), `F6` (Kiểm chứng Quay màn hình qua USB), `F7` (Chụp & Tạo Copy-Move trên ảnh thật), `F9` (Đối chứng Burst đa Camera N khung), `F10` (Tráo mặt 2 camera).

**Kiểm tra nhanh trên bảng preflight:**
- Màn hình mở đầu chỉ in các dòng `[PASS]` / `[WARN]`. Bước dò cổng `0..3` tắt log OpenCV (`OPENCV_LOG_LEVEL=SILENT` và `cv2.setLogLevel(0)`), nên không còn `[WARN]` / `[ERROR] Camera index out of range`.
- Đủ **15 mô hình ONNX** được kiểm tra SHA-256/kích thước ngay khi preflight: **6 mô hình phân tích/tăng cường** (`YuNet`, `GenConViT-ED`, `CoC Xception`, `Effort CLIP ViT-L/14`, `TruFor Splicing`, `NAFNet` + tùy chọn `SBI`) và **8 mô hình Neural Face-Swap** (`ArcFace w600k_r50`, `InSwapper-128`, `HyperSwap 1c-256`, `FaceDancer HQ-256`, `BiSeNet-19`, `XSeg`, `2DFAN-4`, `GFPGAN 1.4`) đều báo `[PASS]`.
- Hai thiết bị `[0] Integrated Webcam` và `[1] USB Camera` báo `[PASS]` (nếu `[WARN] bão hòa >= 5%`, xoay nhẹ Camera USB tránh đèn trần rọi thẳng vào trán).
- **Lưu ý kỹ thuật:** Hệ thống luôn đọc camera tuần tự qua `CAP_DSHOW` để tránh treo `CAP_MSMF` và tránh nghẽn băng thông USB 2.0. Khi chuyển từ Webcam `0` sang Camera USB `1`, ứng dụng tự nhả thiết bị trước đó.

---

## Phút 0:00 – 1:00 | Tổng quan kiến trúc & Nguyên tắc tách biệt Pháp y — Tăng cường

1. Mở phần mềm (`Tab Phân tích`), chỉ rõ 5 màn hình chính: **Phân tích · Tăng cường (Chỉ xem) · Lịch sử · Thống kê · Cài đặt**.
2. Nhấn mạnh nguyên tắc cốt lõi của đề tài: mọi thao tác khôi phục/làm nét trong *Tab Tăng cường* (`Unsharp`, `CLAHE`, `NLM`, `Super-Res IBP`, `Cam Calibrate`, `Freq Sharpen`, `NAFNet`) không bao giờ ghi đè ảnh gốc và không tham gia suy luận pháp y.

---

## Phút 1:00 – 2:30 | Demo 1: Camera USB trực tiếp & Phòng trình diễn khép kín Deepfake (`LiveDemoStudioDialog`)

1. Tại *Tab Phân tích*, nhấn nút ***Trình diễn trực tiếp (Camera & Deepfake)…***.
2. Chọn **`[1] USB Camera`** (hoặc **`[0] Integrated Webcam`**), nhấn **Bật Camera trực tiếp**:
   - Đưa khuôn mặt vào chính diện vùng xanh lá (`5 điểm mốc YuNet` màu vàng bám theo mắt–mũi–miệng).
   - Chỉ cho thầy xem thanh thông số thời gian thực phía dưới: `FPS`, độ sáng `Luma`, tỷ lệ bão hòa `Clip%` và độ nét `Laplacian` (đây là các toán tử Xử lý ảnh Chương 2–5 chạy trực tiếp qua `ipkit`).
   - Có thể bật nhanh hộp kiểm **Gắn Deepfake trực tiếp lên khung Camera** vài giây để minh họa ghép mặt mượt **`16–18 fps`** trên CPU nhờ `FaceTrackerCompositor` (tách nhịp bám 5 mốc khỏi nhịp suy luận neural).
3. Chọn ảnh mẫu chân dung nam tự nhiên **`portrait_p15`** cùng **`HyperSwap-256`** (`reconstruction`, đồng bộ hình ảnh đối chứng trong `ADR-054`: `cos_src = 0,728–0,740`, `SSIM = 0,991–0,993`) để trình diễn gương mặt ghép chân thật nhất; trường hợp cần tối đa hóa độ khớp danh tính `cos_src` trên benchmark chuyển sang preset **`Neural AI — Khớp mặt tối đa (InSwapper-128)`** (`identity`, boost=2, cao hơn HyperSwap `+0,039..+0,212` trên 6/6 cặp). Nếu người trình bày đeo kính: gọng được giữ tự nhiên bằng mặt nạ **BiSeNet lớp kính (`eye_g`)** loại trừ hai elip mắt (bảo toàn cả kính gọng trong).
4. Bấm **F5**. Chờ xong, chỉ vào **hai thẻ so sánh song song** (cặp `portrait_p15 + HyperSwap-256` trên Webcam `dev0`, 6 khung PNG):
   - **Ảnh gốc:** `0/6` khung nghi vấn (`deepfake_physics = 0,000`, `deepfake_effort = 0,449–0,468`).
   - **Ảnh sau gắn Deepfake:** `6/6` khung nghi vấn (`deepfake_physics = 0,963–1,000`, `deepfake_effort = 0,962–0,981`). Dù blending full-face làm giảm dấu vết mạng CNN thế hệ cũ, `deepfake_physics` (CFA/SRM) và `deepfake_effort` (CLIP ViT-L/14 SVD) cùng bắt **100%**. Bản đồ nhiệt nằm gọn trên khuôn mặt, gọng kính / tóc / nền giữ nguyên sạch.
5. Kéo **thanh rèm** trên cùng một khung (`Gốc | Deepfake`, `Gốc | CFA/SRM`, `Deepfake | CFA/SRM`) để hội đồng thấy mắt, mũi, hàm và gọng kính khớp từng vạch pixel. Bấm **Mở thư mục kết quả** để Explorer mở đúng thư mục Plate + Markdown + JSON. Cùng nút này có sau **F9**, **F10** và sau **Đối chứng Video**.
6. **Đối chứng Burst đa Camera (F9)** — nâng cấp của bước 3 lên cấp *N khung × nhiều cảm biến*:
   - Chọn số khung (mặc định 5/camera), bấm ***Đối chứng Burst đa Camera (N khung)*** — hệ thống tự dò mọi camera đang mở được (`Webcam [0]` + `USB [1]`), chụp burst từng camera, gắn mặt Deepfake lên TỪNG khung rồi dò lại.
   - Hai thẻ so sánh cập nhật theo khung đầu tiên; dòng tổng hợp dạng `dev 0: gốc 0/5 (0,0%) vs deepfake 5/5 (100,0%) khung nghi vấn` hiện ngay dưới.
   - Bằng chứng chi tiết từng khung lưu tại `data/camera_demo/dev<index>/` (PNG gốc + PNG gắn, `camera_control.md` bảng điểm từng khung, plate slide) — mở nhanh khi cần trả lời phản biện "điểm nhảy thế nào theo từng khung".
   - Nếu một camera đang bận/che, hệ thống ghi lỗi riêng thiết bị đó và camera còn lại vẫn chạy trọn — minh họa tính chịu lỗi của pipeline.
7. **F10 — tráo một camera.** ArcFace `w600k_r50` cộng 68 điểm 2DFAN-4. Cặp thật webcam↔USB đã đo `cos_id = 0,860` (`no_indication`); khi tráo một luồng, `cos_id` rơi xuống `0,087` (và `−0,0047` với `identity` boost=2). Plate đa camera xuất trong `data/camera_demo/cross_camera/`.

---

## Phút 2:30 – 3:30 | Demo 2: Camera USB cầm tay — Quay màn hình (`CoC`), Dual-Camera & Live Copy-Move

1. **Kịch bản 2A — Quay lại màn hình điện thoại qua Camera USB (minh họa đúng miền `CoC Xception`):**
   - Mở một ảnh/video Deepfake trên màn hình điện thoại, cầm **Camera USB `[1]`** hướng vào màn hình điện thoại và bấm **Kiểm chứng Quay màn hình qua USB (CoC + FFT)** trong `LiveDemoStudioDialog`.
   - Hệ thống tự chụp khung hình từ Camera USB, chạy `CoC Xception`, `GenConViT-ED` và phân tích phổ `2D FFT` để chứng minh độ nhạy của `CoC Xception` trên đúng ảnh chụp lại từ màn hình.
2. **Kịch bản 2B — Chụp đối chứng 2 Camera (Webcam + USB) & Hiệu chuẩn Camera:**
   - Nhấn **Chụp đối chứng 2 Camera (Webcam + USB)** → hệ thống chụp tuần tự `Webcam [0]` rồi `USB Camera [1]`, gắn PNG chunk `ImageGuard.CaptureLayout`.
   - Bấm **Mở ảnh Dual-Camera vào Phân tích** để xem hai mô hình ONNX tự khóa về `NOT_APPLICABLE` (chống báo nhầm chéo), hoặc **Hiệu chuẩn Camera (Tăng cường)** → `cam_calibrate` để kéo cân bằng sáng nửa USB về khớp Webcam.

---

## Phút 3:30 – 4:30 | Demo 3: Tạo Copy-Move ngay trên ảnh Camera USB & Kiểm chứng SIFT / Block-DCT

1. **Cách nhanh ngay tại phòng bảo vệ (Live Copy-Move):** Hướng Camera USB xuống mặt bàn/tài liệu có hoa văn hoặc ảnh vừa chụp → bấm **Chụp & Tạo Copy-Move trên ảnh thật** trong `LiveDemoStudioDialog` (hoặc dùng **Mục 6** trong *Tạo kịch bản ảnh mẫu…*). Hệ thống tự trích vùng giàu gradient kết cấu, nhân bản dịch vị trí và cho `SIFT Keypoint + RANSAC` cùng `Block-DCT` bắt ngay cặp vùng sao chép (vẽ các đường nối khớp màu xanh trên ảnh đối chứng).
2. **Đối chứng ảnh chuẩn nghiên cứu (`CoMoFoD` / Cắt ghép / Batch):** Mở thêm mẫu thực tế **`028_F.png`** (hoặc ảnh cắt ghép khác nguồn với `TruFor`), thử preset **Mặc định (3)** (`SIFT Keypoint`, `Block-DCT`, `ELA` kèm JPEG Ghost) hoặc bật **Xác nhận chéo Keypoint** (`--fusion-policy corroborated` để hạ cảnh báo SIFT đơn độc). Chuyển đổi mục **Lớp phủ (Overlay)** (*Mặt nạ vùng* / *Mặt nạ hợp nhất* / *Cặp khớp điểm* / *Bản đồ nhiệt*, kèm thanh **Colorbar TruFor `[0,00..1,00]`**), kéo thanh **Rèm so sánh** trước/sau ngay trên canvas, thử nút **Quét thư mục…** xuất nhanh CSV/JSON, rồi xuất **Báo cáo Markdown (`report.md`)** và **JSON (`report.json`)**.

---

## Phút 4:30 – 5:00 | Tab Lịch sử, Thống kê, Cài đặt & Tổng kết

1. Chuyển nhanh qua 3 tab quản trị:
   - **Tab Lịch sử:** Phiên vừa phân tích được lưu trong `SQLite WAL` cùng mã băm `SHA-256`.
   - **Tab Thống kê:** Thống kê tổng hợp số lượng ca và phân bố kết luận.
   - **Tab Cài đặt:** Cây tham số tập trung `configs/thresholds.yaml` dạng chỉ đọc có nguồn trích dẫn khoa học từng ngưỡng.
2. **Câu chốt khi thầy hỏi về giới hạn:** *"Hệ thống xuất kết luận sàng lọc dấu hiệu kỹ thuật theo hợp đồng 5 trạng thái (`NOT_APPLICABLE / ERROR / NO_INDICATION / INCONCLUSIVE / SUSPICIOUS_INDICATION`) để hỗ trợ chuyên gia kiểm chứng, tuyệt đối không khẳng định xác suất thật/giả tuyệt đối. Về miền vật lý: `deepfake_physics` đọc nhiễu cảm biến Bayer CFA nên video/ảnh nén `4:2:0` mạnh làm mất vết CFA; hệ thống khắc phục lỗ hổng này bằng **`deepfake_effort` (ICML 2025 CLIP ViT-L/14 SVD)** đạt **`Video AUC = 1,0000`** trên 12 clip webcam `4:2:0`, **`AUC = 0,9864`** trên `JPEG Q60` (`0/39 FPR`, tối đa 4 khuôn mặt kèm mặt nạ BiSeNet-19), kết hợp **`splicing_trufor` (tiled 1:1)** định vị cắt ghép liên ảnh (`Mean Pixel F1 = 0,9910`) và kiểm toán `EXIF thumbnail / DQT / C2PA marker (non-cryptographic) / JPEG Ghost`. Ở nhánh nghiên cứu, `SBI + NPR` (`EfficientNet-B0` 6 kênh) đạt `AUC = 0,8500` trên ảnh nén/mờ số thuần nhưng vẫn giữ ở chế độ tùy chọn để tránh lệch miền trên webcam mờ (`0,5324`) và ảnh màn hình CoC (`0,5625`)."*

---

## Demo bổ sung: Giám sát họp trực tuyến (khi thầy yêu cầu "ứng dụng meeting")

Nếu hội đồng hỏi trực tiếp kịch bản "một người bật camera với mặt đã bị tráo, phía
bên kia dùng app desktop để cảnh báo", chạy thêm 2–3 phút:

1. Trước buổi demo, sinh bằng chứng và video mô phỏng:
   `.\.venv\Scripts\python.exe scripts\demo_meeting_guard.py`
   → `data/meeting_guard_demo/` (PASS/FAIL + `meeting_demo_deepfake.mp4`).
2. Mở video `meeting_demo_deepfake.mp4` toàn màn hình (giả lập người tham gia).
3. Trong ImageGuard: tab **Phân tích** → **Giám sát họp trực tuyến (Deepfake)…**
   (`Ctrl+Shift+M`) → nguồn **Màn hình cuộc họp** → chọn màn hình → **Bắt đầu**.
4. Chờ cảnh báo: banner cam, âm báo, bảng theo giây. Dừng → **Mở thư mục bằng chứng**
   để chỉ JSON/Markdown/PNG.
5. Nếu muốn mô phỏng đúng "bật camera": dùng OBS virtual camera phát video trên, rồi
   chọn nguồn **Camera trực tiếp** trong app.

Toàn bộ kịch bản 7 phút, 8 ứng dụng và bản đồ môn Xử lý ảnh:
[`docs/ung-dung-thuc-tien.md`](../ung-dung-thuc-tien.md) mục 7.

Nếu cần test **Google Meet thật** (bạn phát mặt deepfake qua OBS Virtual Camera,
máy bên kia dùng app kiểm tra): xem
[`Huong_dan_Test_Meet_That.md`](Huong_dan_Test_Meet_That.md).

---

## Xử lý sự cố nhanh nếu xảy ra lúc demo

| Tình huống | Cách xử lý ngay (≤ 5 giây) |
| :--- | :--- |
| Camera USB `[1]` tối đen hoặc chưa lên hình | Bấm **Dò thiết bị** hoặc rút/cắm lại USB, chuyển qua **`[0] Integrated Webcam`** để không gián đoạn demo. |
| Hiện khung vàng *Vùng sáng bị bão hòa (≥5%)* | Nghiêng nhẹ Camera USB tránh ánh đèn chiếu thẳng vào trán để tránh báo nhầm `INCONCLUSIVE` trên `GenConViT-ED`. |
| Không phát hiện được mặt khi nhấn *Đối chứng Khép kín* | Giữ khuôn mặt thẳng, cách camera 40–60 cm trong vùng khung xanh lá YuNet trước khi bấm chụp. |
| Hội trường ngược sáng hoặc lỏng cáp USB | Mở `demo_backup/`: clip gốc rõ mặt khoảng 4 giây, Plate 3 cột CFA/SRM và Plate Đa Camera đã xuất sẵn. |
