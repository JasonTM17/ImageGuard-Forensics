# Hướng dẫn test Google Meet thật: một bên phát mặt Deepfake, bên kia dùng ImageGuard kiểm tra

Kịch bản bạn hỏi:

1. Bạn (máy A) vào Google Meet với **camera đã bị deepfake**.
2. Người bên kia (máy B) **nhìn thấy khuôn mặt deepfake** trong ô video của bạn.
3. Máy B dùng **ImageGuard → Giám sát họp trực tuyến** để chấm khuôn mặt đó và cảnh báo.

Điểm quan trọng: ImageGuard **không cần API của Google Meet**. Nó phát một camera ảo
(hoặc chụp đúng màn hình mà máy B đang nhìn) rồi chấm bằng model. Vì vậy cái model
thấy chính là cái người bên kia thấy, sau khi Meet nén.

## Cách nhanh nhất — app tự phát Virtual Camera (không cần OBS)

Máy đã cài `pyvirtualcam` và driver **OBS Virtual Camera** (kiểm tra:
`python scripts\send_deepfake_camera.py --probe`).

1. Mở ImageGuard → `Ctrl+Shift+D` (**Phòng trình diễn trực tiếp**).
2. Chọn **Khuôn mặt nguồn** (danh sách mẫu hoặc **Chọn tệp…**).
3. Tick **Gắn Deepfake trực tiếp lên khung Camera** và **Phát lên Virtual Camera
   cho Meet**.
4. Bấm **Bật Deepfake Camera cho Meet** (một nút tự bật cả hai).
5. Trong Google Meet → biểu tượng camera → chọn **OBS Virtual Camera**.
6. Bấm **Kiểm tra Deepfake bằng model** ngay trong studio: app đọc tối đa 3
   khung khác nhau từ OBS Virtual Camera (đúng thứ Meet nhận), chấm mặt chính
   bằng `deepfake_effort` (quyết định) + `deepfake_physics` (tham khảo) rồi tổng
   hợp median/đa số khung; nhãn ghi rõ `(khung OBS · k/n khung)` kèm verdict
   từng model, còn nếu không đọc lại được sẽ ghi `(trước OBS)`.

> Nếu Meet đang giữ **Integrated Webcam**, hãy đổi Meet sang **OBS Virtual Camera**
> trước, rồi mới bật camera trực tiếp trong app (để app mở được webcam chính).
> Hoặc dùng clip có sẵn: `python scripts\send_deepfake_camera.py` — script phát clip
> lên OBS Virtual Camera, không cần mở webcam.
> **Nếu trên Meet vẫn thấy mặt thật (nhất là kèm nhãn 1080p) dù Live đang phát OBS 1280×720:**
> rất có thể Google Meet đang chọn **Integrated Webcam** hoặc camera ảo điện thoại thay vì
> **OBS Virtual Camera**. Mở biểu tượng camera trong Meet và chọn đúng **OBS Virtual Camera**
> (không chọn `A05s… Windows Virtual Camera`). App không bao giờ gửi khung raw lên OBS; khi
> guard ngắn ≤250ms OBS sẽ giữ khung đã ghép gần nhất thay vì bảng chờ.

**Vì sao video trực tiếp mượt hơn live-swap?**

| Chế độ | Đường đi | FPS thực tế |
| --- | --- | --- |
| **Video trực tiếp** (`send_deepfake_camera.py` / `Chay_Deepfake_Meet.bat`) | decode clip → gửi thẳng OBS | **24 fps** (ổn định, CPU thấp) |
| **Live camera + swap** (`send_live_deepfake_camera.py`) | webcam → detect → model swap → compositor → OBS | ~10–12 fps hiển thị; mặt cập nhật ~2 fps trên CPU |

Vì vậy khi cần demo **FPS mượt**, dùng video trực tiếp; khi cần **mặt của bạn
theo thời gian thực**, dùng live-swap và chấp nhận lag CPU (hoặc GPU).

**Clip tự nhiên từ chính cảnh của bạn (CPU, không ghost):**

```powershell
.\.venv\Scripts\python.exe scripts\offline_swap_clip.py `
  --video data\clips\real_camera_20261205T192428.mp4 `
  --face data\demo_output\sources\portrait_p15.jpg `
  --max-frames 120 --out data\meeting_guard_demo\me_clip_p15.mp4
```

Sau đó phát clip kết quả bằng `send_deepfake_camera.py --video <clip> --fps 30`.
Đo thực tế ~1,6 s/khung; clip 4 giây mất ~3 phút nhưng chuyển động tự nhiên, giữ
kính, không ghost.

---

## 0. Chuẩn bị

| Thứ cần có | Ghi chú |
| --- | --- |
| Máy A + **OBS Studio** | Phát clip deepfake qua **OBS Virtual Camera** |
| Clip deepfake | `data/video_demo/webcam_face_deepfake.mp4` (clip mặt đã tráo, có sẵn trong repo) |
| Máy B + **ImageGuard** | Windows, đã cài `.venv` + model (xem README) |
| Tài khoản Meet | 2 tài khoản (A và B) hoặc 1 tài khoản + khách |
| Mạng | Meet 720p, bitrate càng cao càng dễ phát hiện |

**Vì sao dùng clip có sẵn:** engine đã chấm clip này **8/8 khung suspicious**
(Effort mean **0,995**), nên đây là mẫu dương tính mạnh để test đường truyền.
Clip thật để đối chứng: `data/camera_demo/dev0_recorded.mkv` — sau nén VP9 800 kbps
cho **0/8** khung nghi vấn.

---

## 1. Máy A — phát mặt deepfake vào Meet

1. Mở **OBS Studio** → **Sources** → **+** → **Media Source** → chọn
   `data/video_demo/webcam_face_deepfake.mp4`.
2. Tick **Loop**, **Restart when activated**; bấm **Fit to screen** để clip phủ kín
   canvas 1280×720.
3. Góc phải OBS → **Start Virtual Camera**.
4. Vào **meet.google.com** → Join → **Settings → Video** → chọn
   **OBS Virtual Camera**.
5. Kiểm tra ô self-preview của bạn trong Meet: phải thấy đúng khuôn mặt deepfake.
   Nếu thấy đen/“No camera”, xem mục 5.

> **Bên kia có thấy không?** Có. Khi bạn chọn OBS Virtual Camera, Meet gửi đúng luồng
> OBS cho tất cả người tham gia. Máy B sẽ thấy khuôn mặt deepfake trong ô video của
> bạn, không phải camera thật.

### 1B. Nếu muốn mặt deepfake **live** thay vì clip có sẵn

1. Trong ImageGuard: `Ctrl+Shift+D` → chọn camera → tick **Gắn Deepfake trực tiếp
   lên khung Camera** → chọn **Mặt nguồn** → tắt HUD cho sạch hình.
2. Chất lượng ghép mặt bật **mask XSeg + pha Laplacian** (khít viền, khớp màu với da
   thật); checkbox *Phục hồi mặt (GPEN/GFPGAN)* **mặc định tắt** để giữ nhịp mượt — khi
   bật sẽ ưu tiên GPEN-BFR-256 nếu có weights, nếu không fallback GFPGAN 1.4 và áp trực
   tiếp lên crop đã căn (trên CPU mỗi lần ghép ~0,7 s, riêng lần restore ~3–4 s — mặt
   vẫn bám chuyển động nhờ tracker; xem `data/live_swap_compare/` ảnh 1=cũ vs 4=mới).
   Chọn pipeline **3D Toàn Mặt (v2)** trong studio để dùng căn tư thế 3D metric + ghép
   đồng bộ khung; **Cổ điển (v1)** giữ đường căn 2D tương thích cũ.
3. Ưu tiên phát thẳng: tick **Phát lên Virtual Camera cho Meet** trong studio rồi
   chọn **OBS Virtual Camera** trong Meet — app tự gửi khung đã ghép, không cần OBS
   chụp cửa sổ app (tránh trường hợp OBS bắt cả preview đang chuyển tiếp làm mặt bị
   "ma kép"/lệch như khi Window Capture cả cửa sổ).
4. Nếu vẫn dùng OBS Window Capture: crop cửa sổ app thật chặt vào vùng preview khuôn
   mặt, tắt mọi overlay/HUD.

Cách này cho bên kia thấy mặt bạn được tráo **theo thời gian thực**. Cách dùng clip ở
mục 1 ổn định hơn khi demo và có điểm phát hiện cao hơn; dùng live khi muốn trình diễn
“tôi đang là người bị tráo mặt”.

---

## 2. Máy B — dùng ImageGuard kiểm tra

1. Mở ImageGuard → tab **Phân tích** → **Giám sát họp trực tuyến (Deepfake)…**
   (`Ctrl+Shift+M`).
2. Nguồn: **Cửa sổ cuộc họp (Google Meet)** — app tự dò cửa sổ có "Google Meet"
   trong tiêu đề và chọn sẵn cửa sổ đó; nếu mở app trước khi vào họp thì bấm
   **↻ Làm mới**. Cách này chỉ chụp đúng cửa sổ Meet, không cần kéo cửa sổ
   ImageGuard tránh che ô video và không dính nội dung màn hình khác. Nếu không
   thấy cửa sổ trong danh sách, dùng nguồn **Màn hình cuộc họp** thay thế.
3. Chu kỳ: **3 giây** khi demo, **8–15 giây** khi dùng thật.
4. Bật **Lưu khung nghi vấn** + **Âm báo** → **Bắt đầu giám sát**.
5. Phóng to ô video của A (nếu Meet đang ở chế độ lưới) để khuôn mặt chiếm ít nhất
   ~1/3 chiều cao ô. Với nguồn cửa sổ, ImageGuard có thể để đè lên cửa sổ Meet
   mà không ảnh hưởng khung chụp.

**Kết quả mong đợi:**

- Lần quét đầu (~7–8 giây do nạp model): nếu thấy dấu hiệu, banner **vàng** “Có dấu
  hiệu nghi vấn (1/3 lần quét gần nhất) — cần thêm một lần quét để xác nhận”.
- Lần quét thứ 2 trong 3 lần gần nhất cũng nghi vấn → banner **đỏ** “CẢNH BÁO: dấu
  hiệu Deepfake được xác nhận” + tiếng bíp; bảng có 2 dòng nghi vấn; ảnh khung được
  lưu.
- Bấm **Dừng** → **Mở thư mục bằng chứng**:
  `data/meeting_guard/session-*/meeting_guard.json` có `suspicious_scans`, `alert_scans`,
  điểm từng bộ dò, `per_face_scores`; `meeting_guard.md` để đọc nhanh.

> Nếu chỉ 1 lần nghi vấn rồi các lần sau sạch, app **không** xác nhận đỏ — đây là
> chủ ý để giảm báo nhầm trên feed nén thấp.

---

## 3. Cách test trên **một laptop** (không có máy B)

1. Vẫn làm mục 1 (OBS Virtual Camera + Meet tài khoản A). Trong ô self-preview
   của Meet, bấm **Ghim video của tôi** để khuôn mặt deepfake chiếm phần lớn
   cửa sổ.
2. Mở thêm một cửa sổ **Incognito** (hoặc trình duyệt khác), đăng nhập tài khoản B,
   join cùng cuộc họp. Ở cửa sổ B, **không** chọn OBS Virtual Camera (chọn webcam
   thật hoặc tắt camera).
3. Mở ImageGuard → **Giám sát họp trực tuyến** → nguồn **Cửa sổ cuộc họp** →
   chọn cửa sổ Meet (tự dò theo tiêu đề; bấm ↻ Làm mới nếu cần). App chấm đúng
   ô video đó: nó sẽ thấy mặt A (deepfake) và/hoặc mặt B (thật); nó chỉ cần
   **một** mặt nghi vấn để cảnh báo. Cột "Ghi chú" không nói ai;
   `per_face_scores` trong JSON có toạ độ từng mặt.
4. Không cần kéo cửa sổ ImageGuard đi chỗ khác — nguồn cửa sổ chỉ chụp đúng
   cửa sổ Meet đã chọn.

> Trên một máy, Meet có thể làm mờ/tối ưu ô không active; hãy click vào cửa sổ
> Meet trước khi quét để ô video nét nhất. Cửa sổ bị thu nhỏ sẽ không chụp được
> lần quét đó (app báo lỗi và thử lại sau 5 giây).

---

## 4. Vì sao vẫn có thể ra `INCONCLUSIVE`?

Meet/WebRTC nén 4:2:0 và có thể hạ độ phân giải/bitrate. Mô phỏng VP9 của repo:

| Nguồn | Bitrate | Kết quả |
| --- | --- | --- |
| Clip tráo mặt | 300 kbps | **8/8** suspicious, Effort mean 0,995 |
| Clip tráo mặt | 800 kbps | **8/8**, Effort mean 0,995 |
| Camera thật | 800 kbps | **0/8** |
| Camera thật | 1500 kbps | **0/8** |
| Camera thật | 300 kbps | 1/8 khung nghi vấn → video `inconclusive` |

Bằng chứng đầy đủ: `data/meeting_guard_demo/meet_vp9_evidence.json` và
`meet_vp9_evidence.md` (sinh bằng ffmpeg + engine thật).

**Đã kiểm chứng thêm:** phát clip lên **OBS Virtual Camera**, đọc lại đúng camera ảo
bằng OpenCV rồi chấm bằng `deepfake_effort` → **`suspicious_indication`, score
0,9943** (`data/meeting_guard_demo/vcam_selfcheck.json`, ảnh `vcam_readback.png`).
Nghĩa là engine nhận ra chính khung mà Meet sẽ nhận.

Nếu ô video quá nhỏ, mặt bị mờ, hoặc Meet hạ bitrate mạnh, model có thể trả
`INCONCLUSIVE` — đây là “không đủ bằng chứng”, **không phải** “an toàn”. Cách tăng
độ nhạy khi test: phóng to ô video, bật 720p, dùng clip tráo mặt rõ, đặt chu kỳ 3s,
đợi ít nhất 2–3 lần quét.

Nếu banner báo **“Không thấy khuôn mặt…”**: app đã tự thử lại ở độ phân giải gấp đôi
nhưng vẫn không thấy mặt — kiểm tra (a) đã vào phòng họp và camera đang bật chưa (trang
chủ Meet không có ô video nào), (b) đã chọn đúng cửa sổ Meet trong combo chưa (bấm ↻
Làm mới), (c) ghim/phóng to ô video của người cần quan sát để mặt đủ lớn.

---

## 5. Xử lý sự cố

| Hiện tượng | Cách xử lý |
| --- | --- |
| Danh sách cửa sổ không thấy Meet | Vào phòng họp trước rồi bấm **↻ Làm mới**; tab Meet phải đang mở (tiêu đề có "Google Meet"); không dùng cửa sổ thu nhỏ |
| Nguồn cửa sổ báo "Không chụp được nguồn" | Cửa sổ Meet vừa bị đóng/thu nhỏ giữa phiên — mở lại cửa sổ, bấm Dừng rồi Bắt đầu; hoặc đổi sang nguồn Màn hình cuộc họp |
| Meet không thấy “OBS Virtual Camera” | Bật Virtual Camera **trước** khi mở/refresh Meet; đóng bớt tab; khởi động lại Chrome |
| Máy B thấy ô đen | Kiểm tra OBS đang ở cảnh có clip; bấm **Start Virtual Camera**; thử **Stop/Start** |
| Clip không lặp | Trong Media Source tick **Loop**; hoặc dùng file mp4 H.264 |
| App không cảnh báo | Ô video quá nhỏ; chu kỳ 8s + mới quét 1 lần; model chưa nạp xong lần đầu; xem banner/status |
| App báo nghi vấn trên người thật | Feed quá thấp (300 kbps); xác minh thủ công; app chỉ xác nhận đỏ khi 2/3 lần gần nhất |
| Camera báo bận | Máy B không cần camera; dùng nguồn **Màn hình cuộc họp** |

---

## 6. Ranh giới & đạo đức

- Chỉ test với **khuôn mặt của bạn** hoặc người đã đồng ý; không dùng để lừa đảo.
- Ứng dụng chỉ **sàng lọc dấu hiệu**, không khẳng định danh tính/AI, không thay thế
  giám định. Cảnh báo phải được xác minh qua kênh khác.
- Ghi hình/ chụp màn hình cuộc họp cần tuân thủ quy định dữ liệu cá nhân của tổ chức.

---

## 7. Câu chốt khi thầy hỏi

> “Bên A bật camera qua OBS Virtual Camera, nên bên B nhìn thấy đúng mặt đã tráo.
> Bên B mở ImageGuard, chọn nguồn **Cửa sổ cuộc họp (Google Meet)** — app tự dò
> đúng cửa sổ Meet theo tiêu đề và chụp đúng cửa sổ đó bằng `PrintWindow`; ô video
> được chấm bằng `deepfake_effort` và xác nhận khi 2/3 lần quét gần nhất có dấu
> hiệu. Đây là kiểm tra đúng cái người dùng nhìn thấy, không cần quyền truy cập
> Meet.”
