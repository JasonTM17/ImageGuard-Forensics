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
- Trong **Phòng trình diễn trực tiếp (`LiveDemoStudioDialog`):** `F8` (Bật/Dừng Camera trực tiếp), `F5` (Đối chứng Face-Swap khép kín), `F6` (Kiểm chứng Quay màn hình qua USB), `F7` (Chụp & Tạo Copy-Move trên ảnh thật), `F9` (Đối chứng Burst đa Camera N khung).

**Kiểm tra nhanh trên bảng preflight:**
- Cả 4 mô hình ONNX (`YuNet`, `GenConViT-ED`, `CoC Xception`, `NAFNet`) đều báo `[PASS]`.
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
   - Có thể bật nhanh hộp kiểm **Gắn Deepfake trực tiếp lên khung Camera** vài giây để minh họa ghép mặt theo thời gian thực.
3. Nhấn tắt hộp kiểm live-swap, giữ **`CoC Deepfake mẫu (case-03)`** + chế độ hòa trộn **`Poisson + Làm mịn da`**, rồi bấm nút xanh ***Chụp và Đối chứng Khép kín: Ảnh gốc so với Gắn Deepfake***.
4. Chờ thanh tiến trình đạt `100%` (~7–8 giây), chỉ vào **hai thẻ so sánh song song**:
   - **Bên trái (Ảnh gốc Camera):** `GenConViT-ED ≈ 0,009–0,08`, `CoC Xception ≈ 0,01`, `Ensemble` thấp (âm tính trên vùng mặt; chú ý ảnh PNG không có EXIF JPEG nên tổng thể ở trạng thái *Không đủ bằng chứng* / *Không phát hiện dấu hiệu*).
   - **Bên phải (Ảnh sau gắn Face-Swap):** Các thẻ nhảy vọt lên **`GenConViT-ED ≈ 1,0000`**, **`CoC Xception ≈ 0,994–0,998`**, **`Ensemble ≈ 0,86` (`Có dấu hiệu nghi vấn`)** kèm **lớp phủ đỏ** định vị chính xác vùng mặt đã hoán đổi.
5. Nhấn **Lưu ảnh ghép đối chứng (.png)** (tùy chọn) hoặc bấm **Mở ảnh Deepfake vào Phân tích** để quay về màn hình chính xem chi tiết từng *MethodCard*.
6. **Đối chứng Burst đa Camera (F9)** — nâng cấp của bước 3 lên cấp *N khung × nhiều cảm biến*:
   - Chọn số khung (mặc định 5/camera), bấm ***Đối chứng Burst đa Camera (N khung)*** — hệ thống tự dò mọi camera đang mở được (`Webcam [0]` + `USB [1]`), chụp burst từng camera, gắn mặt Deepfake lên TỪNG khung rồi dò lại.
   - Hai thẻ so sánh cập nhật theo khung đầu tiên; dòng tổng hợp dạng `dev 0: gốc 0/5 (0,0%) vs deepfake 5/5 (100,0%) khung nghi vấn` hiện ngay dưới.
   - Bằng chứng chi tiết từng khung lưu tại `data/camera_demo/dev<index>/` (PNG gốc + PNG gắn, `camera_control.md` bảng điểm từng khung, plate slide) — mở nhanh khi cần trả lời phản biện "điểm nhảy thế nào theo từng khung".
   - Nếu một camera đang bận/che, hệ thống ghi lỗi riêng thiết bị đó và camera còn lại vẫn chạy trọn — minh họa tính chịu lỗi của pipeline.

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
2. **Đối chứng ảnh chuẩn nghiên cứu (`CoMoFoD`):** Mở thêm mẫu thực tế **`028_F.png`**, chạy preset **Mặc định (3)** (`SIFT Keypoint`, `Block-DCT`, `ELA`), chuyển đổi mục **Lớp phủ (Overlay)** giữa *Mặt nạ vùng* / *Cặp khớp điểm* / *Bản đồ nhiệt* và xuất **Báo cáo Markdown**.

---

## Phút 4:30 – 5:00 | Tab Lịch sử, Thống kê, Cài đặt & Tổng kết

1. Chuyển nhanh qua 3 tab quản trị:
   - **Tab Lịch sử:** Phiên vừa phân tích được lưu trong `SQLite WAL` cùng mã băm `SHA-256`.
   - **Tab Thống kê:** Thống kê tổng hợp số lượng ca và phân bố kết luận.
   - **Tab Cài đặt:** Cây tham số tập trung `configs/thresholds.yaml` dạng chỉ đọc có nguồn trích dẫn khoa học từng ngưỡng.
2. **Câu chốt khi thầy hỏi về giới hạn:** *"Hệ thống xuất kết luận sàng lọc dấu hiệu kỹ thuật theo hợp đồng 5 trạng thái (`NOT_APPLICABLE / ERROR / NO_INDICATION / INCONCLUSIVE / SUSPICIOUS_INDICATION`) để hỗ trợ chuyên gia kiểm chứng, tuyệt đối không khẳng định xác suất thật/giả tuyệt đối."*

---

## Xử lý sự cố nhanh nếu xảy ra lúc demo

| Tình huống | Cách xử lý ngay (≤ 5 giây) |
| :--- | :--- |
| Camera USB `[1]` tối đen hoặc chưa lên hình | Bấm **Dò thiết bị** hoặc rút/cắm lại USB, chuyển qua **`[0] Integrated Webcam`** để không gián đoạn demo. |
| Hiện khung vàng *Vùng sáng bị bão hòa (≥5%)* | Nghiêng nhẹ Camera USB tránh ánh đèn chiếu thẳng vào trán để tránh báo nhầm `INCONCLUSIVE` trên `GenConViT-ED`. |
| Không phát hiện được mặt khi nhấn *Đối chứng Khép kín* | Giữ khuôn mặt thẳng, cách camera 40–60 cm trong vùng khung xanh lá YuNet trước khi bấm chụp. |
