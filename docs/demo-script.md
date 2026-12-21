# Kịch bản trình diễn bảo vệ đồ án — ImageGuard Forensics (10–12 phút)

Tài liệu hướng dẫn **trình diễn trực tiếp trước hội đồng** trên **Windows** cho hệ thống **ImageGuard Forensics** (phiên bản hoàn thiện 2026-12-03), bao phủ trọn vẹn: tiền kiểm phần cứng/ONNX, Phòng trình diễn Camera trực tiếp (`LiveDemoStudioDialog`), Đối chứng Video khép kín (`VideoDeepfakeDialog`), Đối chiếu Đa Camera (`deepfake_multicam`), Phân tích pháp y ảnh tĩnh (Deepfake + Copy-Move + Splicing), Lịch sử/Báo cáo, Tab Tăng cường và bộ Q&A bám sát số liệu thực đo.

> Ứng dụng chỉ sàng lọc dấu hiệu kỹ thuật (`Có dấu hiệu nghi vấn` / `Không thấy dấu hiệu` / `Không đủ bằng chứng`), không khẳng định ảnh giả và không chứng minh ảnh nguyên bản ([`README.md`](../README.md), [`limitations.md`](limitations.md)). Các kịch bản gắn mặt Deepfake tích hợp sẵn chỉ dùng để kiểm tra phản ứng của bộ dò trên mẫu đối chứng.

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
3. **Nhánh Tăng cường / Siêu phân giải** phục vụ quan sát. Bộ dò dấu hiệu dùng ảnh gốc.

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

Khi chọn gắn mặt trực tiếp ở chế độ **Nhanh** với HyperSwap, cửa sổ sẽ nạp trước mô hình khi đang chờ. Webcam chỉ mở khi bạn bấm bật. Nếu bật ngay, lần ghép đầu vẫn cần thời gian khởi động. Bấm **Dừng Camera** sẽ giải phóng phiên đang chạy.

Khi tắt phục hồi mặt, chế độ này bỏ qua bước dò kính trên ảnh nguồn để giảm thời gian chuẩn bị. Ứng dụng vẫn kiểm tra kính trên hình webcam. Đặt `IMAGEGUARD_LIVE_EMBEDDING_ONLY=0` trước khi mở Studio để đối chiếu với cách nạp cũ.

Ở chế độ **Nhanh** với AI, Studio chỉ hiện mặt ghép khi đã căn được mặt mẫu theo lưới mặt và chiều sâu ước tính từ camera. Khi bạn quay đầu, ứng dụng dùng bề mặt 3D để hiệu chỉnh vùng còn nhìn thấy ở cả hai góc. Nếu mất bám, cửa sổ hiện hình camera và báo đang căn mặt. Camera ảo dùng hình chờ trong lúc đó. Cửa sổ thông thường không tự lưu ảnh chẩn đoán.

Khi thử quay đầu, hãy giữ cả hai mắt trong tầm nhìn của camera. Studio ước tính góc quay từ hai mắt, mũi và hai khóe miệng. Nếu mặt quay quá xa hoặc mũi lệch quá nhiều so với hai mắt trên hình, Studio sẽ bỏ qua lần cập nhật mặt đó, kể cả khi vùng bị che vẫn giữ nguyên.

Cuộn trang qua ô chọn mô hình sẽ giữ nguyên lựa chọn. Chế độ Nhanh có thể dùng mô hình AI khác nếu thiếu mô hình ưu tiên. Nếu không có mô hình AI phù hợp, Studio báo lỗi. Bạn vẫn có thể tự chọn chế độ ghép cổ điển từ danh sách.

Khi đeo kính, hãy chớp mắt rồi nghiêng đầu và quan sát mép dưới hai tròng kính. Khi nhận ra cả hai viền gọng tối màu và xác định được các điểm mốc trên mặt thật lẫn mặt ghép, chế độ **Nhanh** giữ gọng kính thật và có thể ghép mắt, lông mày từ ảnh mẫu vào những phần gọng không che. Khi bạn chớp mắt, ứng dụng lấy hình mí mắt khép từ webcam. Nếu kính bị che, hình bị nhòe hoặc thiếu điểm mốc, bạn có thể thấy mắt thật. Để tắt bước ghép này, đặt `IMAGEGUARD_LIVE_MODEL_EYES=0` trước khi mở ứng dụng. Khi quay nghiêng, nếu chưa nhận ra gọng, ứng dụng tìm lại ở vị trí sống mũi và cân sáng riêng cho bước dò. Gọng bị khuất, sáng màu hoặc không vành vẫn có thể bị bỏ sót.

Khi bạn vừa bắt đầu quay đầu, Studio kiểm tra lại cả hai viền kính theo sống mũi để hạn chế mắt mẫu nhảy về mắt thật. Nếu quay quá nhanh, gọng vẫn có thể lệch và mắt ghép có thể mở sai lúc. Đặt `IMAGEGUARD_LIVE_TURN_BRIDGE=0` trước khi mở ứng dụng để tắt riêng bước kiểm tra ở góc quay vừa phải.

Khi nhận ra gọng kính tối màu và có lưới khuôn mặt của cùng khung hình, ứng dụng lọc phần tóc thừa trên trán phía trên lông mày. Bộ lọc có thể nhầm bóng đổ với tóc và làm khuôn mặt bớt giống ảnh mẫu một chút, nên nếu cần tắt, hãy đặt `IMAGEGUARD_LIVE_KEEP_HAIRLINE=0` trước khi mở ứng dụng.

Khi bạn bật camera ngay sau khi mở Studio, chế độ **Nhanh** có thể nạp mô hình trong lúc chờ camera mở. Tính năng này áp dụng khi đã chọn ảnh mẫu, bật ghép mặt bằng HyperSwap, tắt phục hồi mặt và dùng chế độ tự động hoặc CUDA. Nếu chưa nạp sẵn, ứng dụng chờ có hình trước khi xử lý ảnh mẫu. Để so sánh thời gian chờ, đặt `IMAGEGUARD_LIVE_WEIGHT_PREFETCH=0` trước khi mở ứng dụng.

Trên CUDA, HyperSwap còn có thể chạy thử bằng ảnh trống trong lúc chuẩn bị bộ bám mặt. Bước này chỉ chạy khi chưa chạy thử trước đó và đang tắt phục hồi mặt. Đặt `IMAGEGUARD_LIVE_KERNEL_PREFETCH=0` để tắt riêng bước chạy thử.

Khi bạn cười làm hai khóe miệng nâng lên và các điểm mốc khớp nhau, ứng dụng ghép chi tiết môi từ ảnh mẫu dọc theo viền môi trên và môi dưới, đồng thời giữ lại răng thật. Để tắt riêng bước này, đặt `IMAGEGUARD_LIVE_MODEL_SMILE=0` trước khi mở ứng dụng.

Khi quay đầu, nhìn phần nối từ tròng kính ra tai phía gần camera. Nếu nhận ra cả hai gọng và xác định được hướng nghiêng, ứng dụng giữ thêm phần càng kính thật để hạn chế viền kép trên má. Đặt `IMAGEGUARD_LIVE_KEEP_TEMPLES=0` trước khi mở ứng dụng để tắt riêng bước này.

Nếu mốc khuôn mặt về trong lúc ứng dụng đang ước lượng chuyển động, ứng dụng dùng ngay mốc, hướng đầu và độ sâu của đúng khung đó. Bước này không đợi thêm. Nếu kết quả về sau khi đã gửi ảnh đi ghép, kính vẫn có thể bị lệch trong một khung. Đặt `IMAGEGUARD_LIVE_LATE_MESH=0` để tắt bước kiểm tra lại.

Khi điện thoại che một tròng kính, ứng dụng có thể dựa vào gọng còn thấy rõ để giữ vùng mắt thật. Nếu đã nhận ra kính rồi mất dấu mặt lâu, cửa sổ xem trước sẽ tạm hiện hình camera. Camera ảo hiện màn hình chờ. Hạ vật che xuống để ứng dụng bắt lại mặt và tự ghép tiếp.

Khi mở mắt sau một lần chớp, bạn có thể thấy tròng mắt bị kéo thành vệt. Nếu nhận ra kính và phát hiện các điểm ảnh trong mí bị ép quá mỏng và chồng lên nhau hoặc đảo chiều, ứng dụng sẽ căn lại mắt mẫu theo hai khóe và đường mí hiện tại. Đặt `IMAGEGUARD_LIVE_EYE_TEXTURE=0` trước khi mở ứng dụng để tắt riêng bước này.

Để so sánh trước khi mở ứng dụng, đặt `IMAGEGUARD_LIVE_FOLLOW_BRIDGE=0` để tắt bước dò lại khi quay nghiêng hoặc `IMAGEGUARD_LIVE_KEEP_LENSES=0` để trở về cách chỉ giữ nét gọng.

Khi vừa mất dấu khuôn mặt một khung nhưng hai mắt vẫn gần vị trí cũ, Studio dò lại hai gọng kính ngay trên ảnh đang ghép. Nếu kịp nhận ra cả hai gọng, ứng dụng giữ mắt và kính thật trong khung đó. Kết quả về trễ sẽ bị bỏ qua.

Khi bạn cúi đầu nhanh, mép dưới kính có thể bị nhòe. Nếu vừa thấy rõ kính và vẫn nhận ra cầu kính cùng bốn cạnh dọc trên ảnh hiện tại, Studio giữ vùng mắt thật trong thời gian ngắn. Ảnh webcam bị nhòe thì mắt và kính cũng sẽ nhòe theo. Đặt `IMAGEGUARD_LIVE_BLURRED_RIMS=0` để tắt riêng bước này.

Khi bạn quay đầu, Studio kiểm tra thêm càng kính, cạnh gọng và viền dưới trên ảnh hiện tại. Cách này chỉ dùng trong nửa giây kể từ khi thấy rõ kính và cần có mốc mặt của đúng khung hình. Đặt `IMAGEGUARD_LIVE_PROFILE_RIMS=0` để tắt riêng bước này.

Khi quay gần ngang và mất mốc 3D, cửa sổ xem trước có thể hiện ảnh webcam thật trong lúc chờ bắt lại mặt. Khi đó Studio gửi màn hình chờ đến camera ảo. Đặt `IMAGEGUARD_LIVE_EXTREME_TURN=0` để tắt riêng bước kiểm tra góc quay này.

Studio mặc định dò kính song song với bước ghép màu. Khi có đủ mốc mặt nhưng kết quả dò kính về trễ, Studio kiểm tra trực tiếp trên cùng ảnh để giữ kính.

Để đối chiếu, đặt `IMAGEGUARD_LIVE_RECHECK_LENSES` trước khi mở ứng dụng. Giá trị `tracked` dùng cấu hình mặc định của Studio. Giá trị `parallel` chỉ dò song song khi thiếu mốc. Giá trị `1` dò tuần tự và `0` tắt bước dò lại khi thiếu mốc. Đặt `IMAGEGUARD_LIVE_COMPACT_LENSES=0` để tính đường bao tròng kính bằng toàn bộ điểm thay cho hai điểm ngoài cùng trên mỗi hàng.

Ứng dụng mặc định dùng lại khoảng cách theo từng trục khi tính lưới căn mặt để giảm bộ nhớ tạm. Để đo đối chứng với cách tính cũ, đặt `IMAGEGUARD_TPS_SHARED_AXES=0` trước khi mở ứng dụng. Bỏ biến này hoặc đặt thành `1` rồi mở lại để khôi phục mặc định.

Để thử giảm thời gian dò mặt trên webcam 1280 × 720, đặt `IMAGEGUARD_LIVE_MESH_WINDOW=1` trước khi mở ứng dụng. Sau khi bắt được mặt phía trước, bộ dò chỉ thu nhỏ vùng quanh mặt và giữ nguyên tọa độ của toàn khung. Thử nghiệm này mặc định tắt vì sai số lông mày tăng khi phát lại đoạn vừa nói vừa quay đầu.

Ở chế độ Nhanh với HyperSwap, phần da ghép được làm nét nhẹ trên kênh độ sáng để bù độ mềm của ảnh sinh 256 px khi tắt phục hồi mặt. Bước này không tạo thêm mô hình; đặt `IMAGEGUARD_LIVE_SHARPEN=0` trước khi mở ứng dụng để so sánh với cách cũ. Bước dò lưới trên ảnh sinh chạy song song với khớp màu nên không chặn tuần tự nữa; đặt `IMAGEGUARD_LIVE_FIT_ASYNC=0` nếu cần đo lại cách chạy cũ.

Cửa sổ xem trước được ưu tiên phần lớn chiều ngang (khoảng 960 × 540 ở cửa sổ 1400 × 860, đủ 1280 × 720 khi phóng to) thay vì bị cột đối chứng ép còn 626 × 352. Có thể kéo vách ngăn giữa hai cột; cột phải vẫn cuộn được.

Khi gắn mặt, đưa tay chạm má rồi lướt ngón tay qua miệng theo cả hai hướng. Quan sát xem đầu ngón có bị ảnh môi phủ lên và môi có hiện lại ngay khi ngón đi qua không. Hạ tay vài giây rồi thử lại để kiểm tra lúc tay vừa trở lại trước mặt.

Studio nhận tối đa hai bàn tay. Mặc định ứng dụng thử dò mỗi hai khung, tăng lên mỗi khung khi tay che mặt và bộ dò rảnh. Sau 20 lần dò liên tiếp không thấy tay, Studio chỉ giảm xuống mỗi bốn khung nếu ước tính bốn khung nằm trong thời gian bám tay. Với thời gian mặc định 250 ms, điều này cần ít nhất 16 FPS. Có thể đặt `IMAGEGUARD_LIVE_HANDS_EVERY` để chỉ định nhịp khi đang thấy tay.

Studio không chờ bộ dò tay. Khi kết quả chưa về, ứng dụng ước lượng chuyển động các khớp ngón từ lần dò gần nhất rồi lấy điểm ảnh tay từ khung webcam hiện tại. Kết quả lưu tạm hết hạn sau 250 ms tính từ lúc bắt đầu dò, kể cả khi hoàn thành trễ. Tay di chuyển quá nhanh, thiếu sáng hoặc nằm ngoài khung có thể làm mất dấu ngón. Chế độ xem trực tiếp thông thường không tự lưu các ảnh đối chiếu.

Để bật nhận diện tay trên máy khác, đặt [mô hình Hand Landmarker của Google](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) vào `models/hand_landmarker.task`. Ứng dụng kiểm tra SHA-256 trong `live_hands.py` trước khi nạp và vẫn chạy khi thiếu mô hình. Có thể đặt `IMAGEGUARD_LIVE_HANDS=0` trước khi khởi động để đối chiếu với bản bỏ qua bước giữ tay.

Khi bạn quay nghiêng nhiều mà mô hình chưa tạo được ảnh mới, chế độ Nhanh có thể tạm dừng ghép. Cửa sổ hiển thị hình webcam thật và camera ảo hiện màn hình chờ. Quay mặt về phía camera để tiếp tục. Ứng dụng bỏ qua kết quả tính từ khung hình chụp trước lúc tạm dừng. Khi bắt lại khuôn mặt, nếu ảnh 3D đã chậm ít nhất 8 khung và đã chờ ghép từ 250 ms, ứng dụng sẽ đợi ảnh mới hơn để tránh nháy lại biểu cảm cũ.

Để so sánh khi kiểm thử, đặt `IMAGEGUARD_LIVE_PROFILE_GUARD=0` trước khi mở ứng dụng để tắt cơ chế này. Khi có mốc của khung hiện tại, ứng dụng tạm dừng nếu góc quay ngang ước tính từ 45° và đã qua ít nhất 250 ms kể từ khi mô hình trả kết quả đang dùng. Nếu mất hướng mặt hiện tại, ứng dụng ngừng dùng ảnh có dữ liệu độ sâu khi ảnh đó đã chậm từ 8 khung webcam trở lên.

**Xem lại lỗi trên video mẫu.** Khi đã có bộ video kiểm thử, chạy các lệnh sau từ thư mục dự án trong môi trường Python của ứng dụng. Chọn thư mục kết quả mới cho mỗi lần đo.

```powershell
python tools/benchmark.py --case speech-turn --trace --output data/live_benchmark/kiem-tra-cu-dong
python tools/debug_overlay.py data/live_benchmark/kiem-tra-cu-dong/overlay/speech-turn
```

Phím mũi tên chuyển ảnh, **D** ẩn hoặc hiện mốc, **M** đổi vùng xem. Khi có lớp `hand_change`, vùng tô màu cho biết điểm ảnh thực sự thay đổi khi giữ tay. Ô bên phải hiện ảnh trước bước này. Nếu ứng dụng tạm ngừng ghép, xem lý do và tình trạng lưới của khung đó. Tệp lưu kèm có thể chứa ảnh gốc, ảnh ghép, mốc, hướng mặt và độ sâu tương đối. Giữ các tệp này trên máy.

Chế độ `--trace` lưu tối đa 24 mẫu, ưu tiên cả thời điểm tạm ngừng và ghép lại. Đo tốc độ bằng lượt riêng bỏ `--trace` vì lưu các lớp ảnh làm tăng thời gian xử lý.

**Tìm lúc mày hoặc mắt bị giật.** Sau lượt đo tốc độ, xem `quality.region_flicker_luma` trong `baseline.json`. Mỗi bên mày, mỗi mắt và miệng có số đo riêng. So sánh nhóm chuyển sang ảnh mặt mới `changed` với nhóm dùng lại ảnh mặt `reused`. Nhóm `unknown` thiếu dữ liệu thời gian để xác nhận ảnh nguồn. Xem `quality.temporal_pairs` để tìm số khung, khoảng thời gian và vùng thay đổi nhiều nhất.

Phép đo lấy hai ảnh hiển thị liên tiếp đã chọn, căn vùng theo mốc camera rồi tính mức thay đổi độ sáng còn lại sau khi trừ thay đổi trên ảnh gốc. Giá trị lớn cũng có thể do màu hoặc ánh sáng. Đơn vị là mức xám, không phải khoảng lệch tính bằng điểm ảnh. Xem số cặp hợp lệ `n` trước khi so sánh. Vùng ra ngoài khung, thiếu mốc hoặc hai khung có vị trí mặt không tương ứng sẽ bị bỏ qua. Các chỉ số biểu cảm và độ trễ vẫn được tính riêng.

**Khi mắt chớp chậm dù hình chạy mượt**, mở `baseline.json` của lượt đo tốc độ. Mỗi đoạn có hai đồng hồ cùng dừng khi ứng dụng cập nhật ảnh xem trước trong Qt.

- `capture_to_pasted_ms` tính từ lúc đọc khung nền hiện tại. `crop_capture_to_pasted_ms` tính từ lúc đọc khung mà mô hình đã dùng để tạo mặt. Mặt có thể dùng lại ảnh cũ dù các mốc đã theo chuyển động mới.
- `crop_return_to_pasted_ms` cho biết thời gian từ lúc mô hình trả kết quả đến lúc cập nhật ảnh, kể cả những lần dùng lại. Đây là số đo trong ứng dụng, chưa tính thời gian màn hình hiển thị thực tế.
- `pasted_unique_fps` đếm các khung nền khác nhau đã ghép. `fresh_crop_fps` đếm số khung nguồn khác nhau tạo ra mặt đã hiển thị mỗi giây. Cả hai chỉ đếm trong khoảng phát video. Mặt tạo khi khởi động được tính vào độ trễ nếu còn hiện trong video, được đếm riêng ở `crop_warmup_pastes` và không tính vào tốc độ tạo mặt mới.
- Độ trễ dùng lần ghép đầu trên mỗi khung nền. Nếu ứng dụng ghép lại trên cùng khung nền với ảnh mặt mới, ảnh mới vẫn được tính vào `fresh_crop_fps`. Nếu `crop_unmatched_pastes` khác 0, một số lần ghép đầu thiếu mốc thời gian đáng tin cậy và bị loại khỏi số đo của mặt. Xem `first_swaps` để đối chiếu khung hiện tại với `crop_source_index`.

1. **Bật viewfinder (`F8`)**: chọn **Mặt nguồn** ở danh sách (có ảnh thu nhỏ đối chiếu), chọn engine mặc định **`Neural AI — Khớp mặt tối đa (InSwapper-128)`** (preset `identity`, boost=2). Giải thích nhanh lý do chọn `identity` thay vì `reconstruction` (`HyperSwap-256`): trên 6/6 cặp thực đo (3 mặt nguồn × 2 camera), InSwapper-128 cho độ khớp danh tính `cos_src` cao hơn (+0,039 đến +0,212) và phủ toàn mặt rộng hơn (77–78%) trong khi nền/tóc ngoài mặt chỉ biến đổi 1–2%.
2. **Chạy đối chứng khép kín (`F5`)**:
   - Nếu người trình bày **đeo kính**, chỉ rõ trên ảnh sau gắn: **gọng kính vẫn nguyên vẹn** (`glasses_rim_preserved=True` nhờ BiSeNet lớp 6 + loại trừ hình học 2 mắt để mắt mặt nguồn sắc nét, không bị đè đồng tử người đích; còn trên fallback cổ điển dùng `glasses_mode="full"`).
   - Đọc kết quả của **Ảnh gốc** và **Ảnh ghép thử nghiệm**. Khi cần trình bày số liệu kỹ thuật, bấm **Mở thư mục kết quả** và mở `closed_loop.json`.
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
   - Khi so sánh hai bản, chỉ rõ bản gốc là đầu vào của bộ dò dấu hiệu.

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
| 0:00–1:00 | Mở đầu, cách đọc kết quả và kiến trúc đa tầng (`Chay_Demo_Bao_Ve.bat` đã mở sẵn) |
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
