# ImageGuard Forensics

Ứng dụng **desktop** (Python + PySide6) phân tích **dấu hiệu nghi vấn** trên ảnh số, luồng thu nhận đa camera và **file video**. Trọng tâm: phát hiện copy-move (keypoint SIFT/ORB, block DCT), ELA cho JPEG, các tín hiệu phụ (noise/local-MAD, tần số, splicing), phát hiện dấu hiệu Deepfake/AI 6 trụ cột hỗ trợ Dual-Camera Cross-Sensor, **cue ảnh sinh bởi AI (phổ lưới upsampling, dốc phổ, nhiễu dư)**, **quét Deepfake từng khung trên video kèm cảnh báo mốc thời gian**, thu nhận trực tiếp từ Webcam/USB/IoT Camera kèm chẩn đoán quang học, module Khôi phục & Hiệu chuẩn Camera (Super-Resolution, Match Histogram, lọc tần số FFT), fusion verdict 5 trạng thái thận trọng và khung đánh giá có seed cố định.

> Công cụ chỉ báo *dấu hiệu có thể liên quan tới chỉnh sửa copy-move hoặc bất thường nén/metadata*, không khẳng định ảnh giả hay chứng minh ảnh nguyên bản. ELA/EXIF/noise là bằng chứng khám phá. Khi không đủ tín hiệu, kết quả là `INCONCLUSIVE`. Báo cáo tổng hợp mang tính *gợi ý điều tra*, không thay thế phân tích chuyên gia.

Báo cáo cuối kỳ chính thức: [`docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.docx`](docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.docx).

### Ứng dụng thực tiễn: Giám sát họp trực tuyến (Meeting Guard — 12/2026)

Kịch bản trung tâm của đồ án: một người tham gia cuộc họp bật camera với khuôn mặt
đã bị tráo (face-swap); phía bên kia mở **Giám sát họp trực tuyến** trên ứng dụng
desktop để nhận cảnh báo dấu hiệu Deepfake kèm bằng chứng. Cùng một engine, bốn bề
mặt: ảnh tĩnh, file video, camera trực tiếp và màn hình cuộc họp.

- **Tab Meet chạy nền (Chrome / Edge)** — mở Meet trong trình duyệt mặc định.
  Trong ImageGuard bấm `Ctrl+Shift+M`, chọn **Tab Meet chạy nền** → **Bắt đầu
  giám sát**. Trên trang ImageGuard vừa mở, bấm **Chọn tab Meet** rồi chọn
  đúng thẻ cuộc họp và **Chia sẻ**. Khi số khung đã gửi tăng, bạn có thể
  chuyển tab. Giữ cả hai thẻ mở. Không cần cài tiện ích hoặc bật mic.
  Chỉ hình ảnh của tab được chia sẻ đi qua địa chỉ cục bộ `127.0.0.1`.
  Trang này không kiểm tra được địa chỉ của thẻ bạn chọn. Dừng chia sẻ trước
  khi dùng chính thẻ đó để mở nội dung khác. Dừng từ trình duyệt hoặc ImageGuard.
  Nếu không nhận được hình mới, giám sát chờ và không chuyển sang chụp màn hình.
  Bỏ chọn **Lưu khung nghi vấn** nếu chỉ muốn lưu nhật ký và điểm.
- Dùng **Xem kết quả** và **Xem trực tiếp** để chuyển chế độ. Bấm một dòng
  trong bảng để xem ảnh đánh dấu trong 3 giây. Chu kỳ quét tính từ đầu lần
  quét trước. Nếu AI chạy lâu hơn chu kỳ, lần sau chờ xử lý xong rồi lấy hình mới.
  Với nguồn tab, hai khung giống hệt nhau không tự xác nhận một cảnh báo.
- **Ba nguồn khác** gồm **Cửa sổ cuộc họp (Google Meet)** — tự dò cửa sổ Google Meet/Zoom/Teams
  theo tiêu đề, chọn sẵn cửa sổ họp và chỉ chụp đúng cửa sổ đó bằng
  `PrintWindow(PW_RENDERFULLCONTENT)` (bắt được cả cửa sổ trình duyệt tăng tốc GPU,
  nơi `QScreen.grabWindow` cho khung đen); *Màn hình cuộc họp* (chụp toàn màn hình
  đang hiển thị cuộc họp); hoặc *Camera trực tiếp* (webcam/USB/virtual camera — OBS
  Virtual Camera cho phép mở song song để tự kiểm tra luồng camera chính). Mỗi chu
  kỳ 3–60 giây chấm một khung bằng `deepfake_effort + deepfake_physics +
  deepfake_screen`. Trên ảnh số, khi điểm Effort chưa rõ hoặc nghi vấn, ứng dụng
  kiểm tra lại cùng vùng mặt với ảnh lật ngang và khung cắt sát hơn. Điểm gốc
  vẫn hiển thị. Vùng cắt cần bù ảnh ngoài biên không đủ để Effort tự cảnh báo.
  CoC chỉ được xác nhận khi cùng vùng mặt chồng lấp được Effort ủng hộ; nếu
  CoC nghi vấn nhưng Effort sạch, thiếu vùng mặt hoặc vùng sát mép không có
  bằng chứng ổn định, kết quả là chưa đủ bằng chứng và có cảnh báo. Nếu Effort
  cùng vùng chỉ ở mức chưa đủ kết luận (không sát mép), CoC vẫn giữ dấu hiệu
  nghi vấn nhưng kết quả ghi rõ chưa đồng thuận. Bằng chứng từng mặt được đối
  chiếu theo vùng chồng lấp, không gộp theo chỉ số mặt hay tên tệp.
  Trên nguồn số, **Đối chiếu AI theo mặt** bật mặc định khi dùng Effort.
  GenConViT và SBI kiểm tra từng vùng mặt. Nếu cả hai đều cho điểm thấp,
  ứng dụng hạ nghi vấn riêng của Effort xuống mức chưa đủ bằng chứng.
  Với mặt đủ lớn, rõ và có điểm cao ở nhiều cách cắt, ứng dụng có thể kiểm tra
  thêm vùng mặt cắt sát, vùng rộng hơn và bản nén JPEG 90 theo cả hai chiều.
  Nếu tín hiệu vẫn mạnh, ứng dụng ghi riêng dấu hiệu này trong kết quả đối
  chiếu và giữ nguyên điểm từng bộ dò. Sáu lần kiểm tra vẫn chỉ là một khung.
  Với mặt lớn sát mép có điểm định vị từ 0,85 đến dưới 0,90, ứng dụng
  dò lại ở độ phân giải thấp hơn và yêu cầu đúng một vùng trùng khớp.
  Nếu điểm ban đầu dưới 0,85, riêng việc đổi vùng cắt và nén lại
  không đủ để nâng kết quả thành nghi vấn.
  Nếu điểm giảm xuống vùng thấp khi cắt sát và thiếu bằng chứng khác,
  ứng dụng giữ kết quả ở mức chưa đủ bằng chứng.
  Với mặt nhỏ có cạnh ngắn dưới 128 pixel, khi có đủ điểm đối chiếu, ứng
  dụng yêu cầu GenConViT và SBI cùng ủng hộ mới giữ nghi vấn từ Effort.
  Vùng nhỏ hơn ngưỡng phân tích kết cấu (mặc định 64 pixel ở cạnh ngắn)
  không thể tự kích hoạt cảnh báo vật lý khi bật đối chiếu.
  Với mặt sát mép, bước kiểm tra bổ sung dịch ô cắt vào trong hình để
  chỉ dùng điểm ảnh quan sát được. Khi Effort còn phân vân và có tín hiệu
  từ SBI cùng bộ dò vật lý tại vùng đó, ứng dụng có thể thử nén lại vùng
  mặt ở chất lượng JPEG 90 trong bộ nhớ và kiểm tra cả hai chiều ảnh.
  Các quy tắc này còn thử nghiệm. Khi ô họp cắt mất mặt, hãy đổi bố cục
  hoặc ghim video để thấy đủ khuôn mặt trước khi đánh giá.
  Hai điểm cao ở hai khuôn mặt khác nhau không được cộng chung. Khi thiếu
  mô hình phụ, ứng dụng giữ kết quả chính và ghi rõ phần chưa kiểm tra.
  Có thể tắt bước này khi máy chậm. **Xem kết quả** hiển thị khung quét
  mới nhất ở kích thước lớn, trong khi tác vụ giám sát vẫn chạy.
  Nguồn camera đọc trên luồng nền và dừng nếu mất tín hiệu 10 giây.
  Một khung nghi vấn cho cảnh báo sớm. Cảnh báo đỏ cần vùng mặt chồng lấp trong
  ít nhất 2/3 lần quét gần nhất. Quy tắc vị trí không xác định danh tính khi
  người tham gia đổi chỗ. Kết quả lưu trong `data/meeting_guard/`.
- **Nút:** *Giám sát họp trực tuyến (Deepfake)…* trên tab Phân tích (`Ctrl+Shift+M`).
- **Làm việc khi đang giám sát trên Windows.** Giám sát và Camera (`Ctrl+Shift+D`)
  mở độc lập. Bạn có thể chuyển tab trong ứng dụng và thu nhỏ mỗi cửa sổ xuống
  thanh tác vụ. Nếu dùng nguồn **Cửa sổ** thay cho chia sẻ tab, kéo tab Meet ra cửa sổ riêng
  trước khi chọn nguồn, giữ tab Meet hiển thị trong cửa sổ đó và để cửa sổ mở
  phía sau. Khi thu nhỏ cửa sổ nguồn hoặc đổi tab làm thay đổi tiêu đề Meet,
  giám sát tạm chờ. Mở lại đúng cửa sổ và tab để tiếp tục. Nếu tiêu đề đổi hẳn,
  dừng phiên, bấm **Làm mới** và chọn lại nguồn. Ứng dụng nhận diện theo
  tiêu đề cửa sổ, không phân biệt được hai tab trùng tiêu đề.
- **Đối chứng video.** Khi mở một video có sẵn bản đối ứng, bấm
  **Xem ngay cặp gốc / ghép** để phát đồng bộ hai bản mà không chạy AI.
  Chọn **Rèm kéo** để xem chồng hình hoặc bấm **So sánh cặp Gốc ↔ Deepfake** để chấm điểm.
  **Đối chứng khép kín** tạo thêm một bản ghép để thử bộ dò. Khi mở bản
  ghép có cặp, kiểm tra tên video gốc hiện trên nút trước khi bấm. Bạn có
  thể phát và tua bản gốc trong khi quét. Thanh trạng thái cho biết khung
  đang xử lý và số giây đã chạy. Mỗi lần đối chứng từ giao diện lưu vào một
  thư mục riêng trong `data/video_demo/` để giữ nguyên các kết quả cũ.
- **Đối chiếu hai camera.** Khi danh tính khớp, ứng dụng yêu cầu cả dấu vết
  vật lý và AI cùng nghi vấn trên một camera trước khi cảnh báo. Nếu hai
  camera lệch danh tính, riêng điểm lệch chưa cho biết bên nào bị chỉnh sửa.
- **Camera và đối chứng.** Bấm `F8` để bật hoặc dừng xem camera. Chọn ảnh
  nguồn và tích **Ghép mặt trực tiếp** để thử hiệu ứng. Với **Nhanh** và
  Neural AI, **Phục hồi mặt** tăng độ tương phản cục bộ trên từng mặt mới
  ghép, không chờ GFPGAN. Bật **Giữ gọng kính** để bảo vệ viền kính.
  Với **3D Toàn Mặt (v2)**, khi quay nghiêng và nhận ra gọng tối, ứng dụng
  giữ cả mắt và kính từ cùng khung camera. Khi nhìn thẳng, mắt ghép hiện lại.
  Khi bật thêm **Nhanh**, khung xem trước dùng hòa trộn trực tiếp, giữ làm
  nét và cân sáng cơ bản, bỏ lớp hạt ảnh và bước chiếu sáng 3D bổ sung.
  Ở chế độ này, **CUDA bắt buộc** cho phép theo dõi lưới mặt và tư thế song
  song khi đủ ba đồ thị CUDA. Đặt `IMAGEGUARD_LIVE_PARALLEL_MESH=0` nếu
  cần chạy tuần tự.
  Trên Windows, **Nhanh** + **Neural AI** + **CUDA bắt buộc** khi mở camera
  USB 720p `4C4A:4A55` với phơi sáng tự động mặc định sẽ thử dùng mức 0
  của trình điều khiển để tăng tốc độ thu. Ảnh có thể tối hơn. Khi dừng,
  ứng dụng trả lại phơi sáng tự động. Đặt `IMAGEGUARD_LIVE_USB_EXPOSURE=0`
  trước khi mở ứng dụng để giữ nguyên phơi sáng. FPS thu và FPS ghép mới
  được hiển thị riêng.
  **Chụp quét 2 cam gốc** kiểm tra hai ảnh gốc. Để thử ghép khi
  quét liên tục, chọn **Quét liên tục 2 camera** rồi **Gắn Deepfake Camera phụ**.
  Khi trình diễn hai camera, khung phải hiển thị kết quả của model trên đúng
  ảnh gốc dùng cho thanh so sánh. Tên model và bộ xử lý hiện cạnh FPS.
  Với **CUDA bắt buộc**, nếu chưa xác nhận được CUDA cho model ghép, khung
  phải sẽ báo lỗi. FPS phụ thuộc vào thời gian ghép từng ảnh.
  Với **Đối chứng Tráo mặt 2 Camera (ArcFace)**, Neural AI làm nét vùng mặt
  ghép trên ảnh camera phụ và bỏ bước nắn TPS để hạn chế viền kính kép.
  Bật **Phục hồi mặt** để dùng thêm GFPGAN nếu có. Ảnh gốc được giữ nguyên.
  Khi trình diễn, ưu tiên **Tự động GPU** nếu TensorRT còn đang tối ưu.
  Muốn dùng **TensorRT FP16**, chọn ảnh nguồn, bật **Nhanh** và **Ghép
  mặt trực tiếp**, để **Phục hồi mặt** tắt. Có thể đợi nạp xong trước khi
  bật camera. Với HyperSwap, Studio chuẩn bị cả ảnh nguồn trong lúc chờ.
  Mô hình ghép vẫn chạy TensorRT. Hai bước phụ dò 68 mốc mặt và trích đặc
  trưng ArcFace dùng CUDA nếu có trong tiến trình ghép. Bộ đếm cộng thời gian
  xử lý qua từng bước. Dòng **Ghép mới** có thể hiện 0 FPS trong lúc nạp.
  Lần chạy TensorRT đầu tiên có thể mất nhiều phút cho từng mô hình.
  Khi chưa bật ghép mặt, chế độ xem thường bỏ qua khởi tạo mô hình tư thế 3D. Khi chọn
  TensorRT, đường ghép mặt vẫn biên dịch TensorRT trong tiến trình mô hình
  riêng; bộ theo dõi tư thế 3D phụ trong tiến trình giao diện không tạo phiên
  TensorRT mà dùng lưới 3D MediaPipe. Nếu sau
  10 giây chưa có khung đầu, kiểm tra quyền camera và các ứng dụng đang dùng
  webcam. Bấm **Mở rộng đối chứng** để xem hai ảnh trên toàn chiều rộng,
  sau đó bấm **Hiện lại camera** để trở về bố cục chia đôi.
- **Một click để trình diễn:** `Chay_Demo_Meeting.bat` tự sinh video mô phỏng, mở video
  và mở GUI; sau đó bấm `Ctrl+Shift+M` → chọn nguồn → *Bắt đầu giám sát*.
- **Đối chứng tái lập:** `python scripts\demo_meeting_guard.py` — ghép ảnh gốc/ảnh
  tráo mặt vào khung họp mô phỏng, chấm bằng engine thật, in `PASS/FAIL` và xuất
  `data/meeting_guard_demo/` (ảnh gốc: `inconclusive`, Effort 0,5652; ảnh tráo mặt:
  `suspicious_indication`, Effort 0,9616).
- **Test Google Meet thật (OBS Virtual Camera, 1–2 máy):**
  [`docs/report/Huong_dan_Test_Meet_That.md`](docs/report/Huong_dan_Test_Meet_That.md).
- **Gắn mặt Deepfake vào Meet:** `Ctrl+Shift+D` → chọn **Khuôn mặt nguồn** →
  **Bật Deepfake Camera cho Meet** (tự phát lên OBS Virtual Camera) → trong Meet chọn
  **OBS Virtual Camera** → **Kiểm tra Deepfake bằng model**. Hoặc phát clip có sẵn:
  `python scripts\send_deepfake_camera.py`.
  Khi phát trực tiếp, ứng dụng giữ kích thước đầu ra trong một phiên và
  gửi lại hình đã ghép tối đa 250 ms khi thiếu khung mới. Khi mất dấu hoặc
  hết hạn, OBS nhận bảng chờ thay cho camera gốc. Dừng rồi bật lại nếu muốn
  đổi độ phân giải đầu ra. Ở chế độ hai camera, lệch danh tính có thể xuất
  hiện nếu hai máy quay hai người khác nhau. Chỉ quy kết một camera khi bằng
  chứng vật lý nghi vấn ở đúng một luồng; nếu thiếu bằng chứng hoặc cả hai
  luồng đều nghi vấn, kết quả ghi chưa phân tách rõ. Chỉ dùng để đối chiếu cùng
  một người và kiểm tra thêm trước khi kết luận.
- **Toàn bộ ứng dụng, 8 bối cảnh, bản đồ môn Xử lý ảnh và kịch bản demo 7 phút:**
  [`docs/ung-dung-thuc-tien.md`](docs/ung-dung-thuc-tien.md).

> Cảnh báo chỉ là **dấu hiệu kỹ thuật** trên một khung; không khẳng định người trong
> cuộc họp là AI. Luôn xác minh qua kênh liên lạc khác trước khi chuyển tiền.


### Nâng cấp chuyên sâu SOTA 2025–2026 (12/2026 — ADR-040 → ADR-054)

- **Tier-1 End-to-End & Pháp y Metadata nâng cao (`ADR-054`):** nối `--fusion-policy {any,corroborated}` từ Engine tới CLI/GUI (*Kiểm tra chéo vùng sao chép*); bổ sung kiểm toán `EXIF thumbnail` (SSIM/MSE/tỷ lệ), bảng lượng tử `JPEG DQT`, phát hiện marker `C2PA/JUMBF` và `compute_jpeg_ghost` trong `ELA`; thêm *Rèm so sánh* trước/sau, `Colorbar TruFor [0,00..1,00]`, hộp thoại *Quét thư mục…* (`BatchFolderDialog`, xuất CSV/JSON) trên `AnalyzeScreen`; làm mới `BiSeNet` bất đồng bộ (`async_mask=True`) và `unload_swap_sessions()` giải phóng VRAM trong `LiveDemoStudioDialog`.

Hệ thống Pháp y ảnh mù 4 tầng & Đối chứng Face-Swap khép kín đã được kiểm toán thực nghiệm trên phần cứng thật (RTX 3060 Laptop 6GB + CPU `.venv`) và nâng cấp toàn diện:

1. **Nhận diện Deepfake 4 lớp chuyên biệt + Đa khuôn mặt + Khoanh vùng giải phẫu BiSeNet:**
   - **`deepfake_effort` (Effort — Yan et al., ICML 2025 Spotlight, CLIP ViT-L/14 SVD ONNX FP16):** Lấp lỗ hổng video nén 4:2:0 và ảnh nén mạng xã hội (`JPEG Q85/Q75/Q60`) nơi dấu vết Bayer CFA bị phá hủy. Hỗ trợ **quét đa khuôn mặt (`max_faces = 4`)**, chống răng cưa `INTER_AREA`, khoanh vùng chọn lọc bằng **BiSeNet-19 + heatmap INFERNO** chỉ tô đỏ đúng khuôn mặt vượt ngưỡng (`fake_thresh = 0,78`).
     - **Video webcam 4:2:0 (12 clip, 144 khung):** **Video AUC = `1,0000`**, Frame AUC = `0,9597`, **0/6 báo nhầm (0,00% FPR)**.
     - **Chịu nén mạng xã hội (`Cam_4Gen`, 21 thật + 21 giả HyperSwap):** `RAW_PNG` **20/21 (95,2%)**, `JPEG Q85` **19/21 (90,5%)**, `JPEG Q75` **20/21 (95,2%)**, `JPEG Q60` **17/21 (81,0%, AUC = `0,9864`)** — giữ chặt **0/84 báo nhầm (0,00% FPR)**.
   - **`deepfake_physics` (Bayer CFA / KV-SRM / 2D-FFT):** `AUC = 1,0000` (21/21 TPR, 0/21 FPR) trên ảnh camera gốc chưa nén; tích hợp phủ quyết chéo cùng `deepfake_effort` trên `VideoDeepfakeScanner` (**5/5 video giả bắt trúng, 0/5 video thật báo nhầm**).
   - **`deepfake_screen` (CoC Xception) & `deepfake_ensemble`:** `AUC = 0,9844` trên miền chụp lại màn hình (`CoC_Pilot`); khử trùng lặp suy luận thành viên theo khung qua `member_cache`.
   - **`deepfake_sbi` (Self-Blended Images EfficientNet-B0):** Detector tùy chọn tự huấn luyện, pin SHA-256.
2. **Định vị cắt ghép (Splicing) phi khuôn mặt mức pixel — `splicing_trufor` (TruFor — Guillaro et al., CVPR 2023, ONNX FP16, ADR-050):**
   - Kiến trúc hai luồng **RGB + Noiseprint++ (CMX SegFormer-B2)** xuất đồng thời điểm mức ảnh `det_score` và bản đồ xác suất mức pixel `(H, W)` (`models/splicing_trufor.onnx`, 132,5 MB, SHA-256 pinned, bucket tỉ lệ cố định tránh CUDA JIT).
   - **Kiểm chứng thực nghiệm (`fake_thresh = 0,65`):** **0/24 (0,00% FPR)** trên ảnh gốc đa nguồn (`max = 0,5996`), **Image AUC = `1,0000` (`20/20` TPR)** và **Mean Pixel F1 = `0,9910`** trên cắt ghép liên ảnh kèm nén JPEG Q85 (Copy-Move cùng ảnh phối hợp `keypoint`/`block`, xóa AI LaMa phối hợp `noise_local`).
3. **Hạ tầng suy luận đa Execution Provider & Face-Swap Realtime 720p (`12,9–19,8 FPS` GPU):**
   - Thống nhất `ort_runtime.py` & `neural_swap.py` hỗ trợ **TensorRT FP16 (có disk engine cache)**, **CUDA (`HEURISTIC`)**, **DirectML (`DmlExecutionProvider` cho GPU AMD/Intel Windows)**, **CoreML** và **CPU**, bật `ORT_ENABLE_ALL`.
   - Nâng cấp **`HyperSwap 1c-256`**, **`FaceDancer HQ-256`** (`17,15–19,77 FPS`), **`InSwapper-128`** (`12,85 FPS`), tối ưu `_match_local_shading` (11×) + `cv2.blendLinear` SIMD (15,5×) + **`AsyncRealtimeSwapper`**.
4. **Đồng bộ biểu cảm cổng MAR & Khung hiệu chuẩn Gates C/E:**
   - `expression_sync.py`: `neutralize_donor_mouth_liveportrait` (`MAR MAE -67,7%`) & `sync_mouth_expression_gated` (`MAR MAE -48,7%`, `MAR corr +0,960`).
   - `benchmark_calibration.py` + `scripts/eval_forensics_benchmark.py`: Brier Score, Wilson 95% CI, Cluster Bootstrap 95% CI, Temperature Scaling ECE, Pixel F1/IoU và bộ nạp manifest chuẩn **`FaceForensics++` / `DFDC` / `WildDeepfake` / `ModelForge`**.

### Phần Deepfake hiện làm được gì?

Đây là nhánh **sàng lọc dấu hiệu trên vùng mặt bằng xử lí ảnh cổ điển**;
ngoài pipeline cổ điển đã có các model học sâu tùy chọn GenConViT và CoC
Xception. Điểm 0–1 vẫn là chỉ số chưa hiệu chuẩn, không phải xác suất ảnh giả. Không tìm thấy mặt, ROI quá
nhỏ/thiếu tương phản hoặc không có nền đối chiếu thì không cấp điểm.

Bản sửa 2026-11-27 chuẩn hóa phép đo phổ theo kích thước ROI, yêu cầu nhiều
nhóm dấu hiệu cùng hỗ trợ, phân biệt rõ cờ bất thường với thiếu dữ liệu,
và bỏ việc cộng điểm do mặt đứng yên/ảnh tham chiếu. Chế độ hai camera dùng
khai báo bố cục và ranh giới rõ ràng; ảnh ngang rộng không tự bị chia đôi.

Lượt cải thiện tiếp theo bổ sung kiểm chứng hai mắt cho fallback màu da,
ưu tiên ROI đủ chất lượng và kiểm tra phơi sáng/căn dịch nhỏ khi so mốc.
Dependency được giới hạn `opencv-python>=4.10,<5` để giữ API Haar Cascade;
trên build thiếu cascade, báo cáo hiện rõ khả năng detector bị giảm.

Có thể **học trọng số từ dữ liệu có nhãn của nhóm** bằng logistic regression
trên 13 đặc trưng DIP, không cần GPU hoặc thư viện học sâu. Dùng
`scripts/train_deepfake_model.py`, đánh giá mô hình cố định trên test bằng
`scripts/evaluate_deepfake_cues.py --model ...`, rồi bấm **Chọn mô hình vùng mặt…**
trong giao diện. Mặc định vẫn dùng heuristic; repo không kèm trọng số Deepfake
đã huấn luyện. Quy trình học giữ các frame cùng nguồn trong cùng fold,
chuẩn hóa riêng trên fold train và kiểm tra trùng nguồn/ảnh khi chạy test.

### Cue ảnh sinh bởi AI (`aigen_cues`) và Quét video Deepfake

Hai nhánh sàng lọc mới (2026-12-02):

- **`aigen_cues` — dấu hiệu ảnh tổng hợp full-image (GAN/diffusion)**, thuần
  Xử lý ảnh số, không cần model: (1) đỉnh phổ lưới upsampling trên profile
  vành median/top-percentile, (2) dốc phổ cao tần, (3) nhiễu dư đồng nhất
  (thiếu PRNU). Theo contract AUX **không bao giờ trả SUSPICIOUS** — chỉ
  `INCONCLUSIVE` (có cue bật, cần đối chiếu) / `NO_INDICATION` /
  `NOT_APPLICABLE`. Đối chứng: 5 khung webcam thật → `no_indication` (0 cue);
  ảnh mô phỏng lưới GAN (zero-stuff/checkerboard) → `inconclusive` với cue
  phổ bật (đỉnh đo 8–56σ vs ảnh thật 3–7σ). Ngưỡng mặc định chưa hiệu chuẩn
  trên bộ lớn — xem section `aigen_cues` trong `configs/thresholds.yaml`.
  Chạy một ảnh:
  `python -m imageguard analyze <ảnh> --methods aigen_cues --no-persist`.
  Nếu muốn lane ML cho ảnh sinh AI, thêm model classifier ONNX nhỏ (kiểu
  UniFD) theo đúng pattern GenConViT/CoC hiện có — không cần VLM lớn.
- **Quét video Deepfake từng khung** — mở file video, bắt từng khung chia đều
  thời lượng, chạy bộ dò (cues + GenConViT + CoC + ensemble) trên từng khung,
  cảnh báo dấu hiệu kèm mốc giây và verdict tổng thận trọng. CLI:
  `python -m imageguard video <video> [--methods ...] [--max-frames N]` in
  JSON (`kind: video_deepfake_scan`); GUI: nút **Quét video Deepfake…** trên
  tab Phân tích với khung xem trước + bảng cảnh báo từng khung + xuất JSON.
  Chi tiết contract: [`docs/video-deepfake-scan.md`](docs/video-deepfake-scan.md).
  Method ONNX chưa cài model tự bị bỏ khỏi quét kèm limitation — không lỗi
  từng khung.
- **Đối chứng Deepfake trực tiếp trên CAMERA SỐNG — đa camera & USB** —
  `python scripts\demo_camera_deepfake.py --probe` dò thiết bị + chẩn đoán
  quang học; `--camera 0 1` chạy vòng đối chứng độc lập trên nhiều camera
  (webcam + camera USB ngoài), mỗi camera một evidence subdir, camera lỗi
  không huỷ camera còn lại. **Hai engine gắn mặt**: Classical Laplacian
  (fallback) hoặc **NEURAL Full-Face HyperSwap-256 + ArcFace + BiSeNet/XSeg +
  Laplacian Pyramid** (`--engine neural`, tải một lần bằng
  `scripts/download_neural_swap.py`; CPU ~1,2–1,7 s/khung; licence nghiên cứu
  phi thương mại) — chọn được ảnh mặt nguồn bằng `--source-face` hoặc combo
  "Khuôn mặt nguồn → Chọn tệp…" trong GUI. Đo trên webcam thật (script
  `verify_facefit_physics.py`, 03/12): `cos_src` 0,573 / `cos_tgt` 0,144,
  landmark drift 6,2 px, SSIM khung 0,970; ảnh gốc
  0/6 nghi vấn so với deepfake 6/6. **Kiểm toán TOÀN MẶT theo vùng**
  (`scripts/verify_fullface_zones.py`, 03/12): trên capture live cả hai
  camera, mọi vùng giải phẫu đều đổi — trán 34–40%, mày 79–91%, mắt 95–98%,
  mũi 74–77%, má 58–85%, miệng 81–89%, viền hàm 68–76% (cả mặt 68–77%),
  ngoài mặt chỉ 1,1–1,2%; plate heatmap + regression `test_fullface_zones.py`.
  **Lỗi "chỉ phủ nửa mặt" của engine
  classical đã được sửa** bằng mask source-space + khớp tông da median; fallback
  vẫn có thể lộ gọng kính nên dùng neural cho demo — chi tiết:
  [`docs/deepfake-facefit-validation-2026-12-02.md`](docs/deepfake-facefit-validation-2026-12-02.md).
- **Hai lane chuyên sâu mới (02/12/2026)** — `deepfake_physics` (Bayer CFA
  KV SRM gap, color-difference SRM, 2D-FFT slope, chroma-lattice, tự nhận
  4:2:0) và `deepfake_multicam` (đối chiếu 2 cảm biến, ArcFace cross-camera
  cosine, 68-point EAR/MAR/yaw). Trên mẫu thử cục bộ: ảnh camera thật
  `no_indication` (0 % FPR), ảnh HyperSwap/GFPGAN `suspicious`; hai camera
  thật cùng người `cos_id` 0,632–0,677, một camera bị gắn mặt còn 0,125.
  Đây là đối chứng trên mẫu nhỏ, không thay thế benchmark. Bản 03/12 bổ sung
  nhánh luma 4:4:4 (Haar HH/DCT-8) + temporal shimmer/pulse cho MP4/JPEG
  4:2:0: `dev0_recorded` mp4v thật 0/10 khung nghi vấn, HyperSwap 8/10,
  Poisson 10/10 — mở khóa giới hạn nén trước đây (ảnh đơn nén mạnh vẫn khó).
- **Quay video trực tiếp từ camera rồi gắn Deepfake & quét lại** — đúng
  kịch bản "vừa quay vừa gắn deepfake rồi cho model phân tích video":
  `python scripts\demo_camera_video_deepfake.py --camera 0 1 --record-seconds 6`
  quay clip thật → gắn mặt deepfake từng khung → quét cả hai bản.
  Thực đo: webcam gốc 1/12 → **9/12 khung nghi vấn (GenConViT 0,115 → 1,000)**;
  USB gốc 0/12 → **8/12 (0,020 → 0,731)** — phát hiện được ở cấp video, kèm
  số liệu trung thực về khung mờ/không bám mặt để trả lời phản biện.
- **Hiệu chuẩn model trên dữ liệu có nhãn** —
  `scripts/calibrate_video_deepfake.py`: đo ROC-AUC + ngưỡng Youden cho
  GenConViT/CoC trên 12 video real/fake (SDFVD + clip tự quay), xuất
  `video_calibration.json`; quét lại với `--calibration` mà không đổi
  thresholds.yaml. Scanner cũng có **sharpness-aware sampling**: né khung
  mờ (Laplacian) trước khi chấm điểm, ghi `sharpness` từng khung.
- **Đối chứng khép kín cấp video** (để demo có số liệu chứng minh): cùng một
  video, quét bản gốc → tổng hợp gắn mặt Deepfake từng khung → quét lại bản
  ghép, xuất evidence pack JSON + Markdown + plate slide vào
  `data/video_demo/`. Một lệnh:
  `python scripts\demo_video_deepfake.py <video> --max-frames 16`, hoặc nút
  **Đối chứng khép kín** trong hộp thoại quét video. Đối chứng thực: điểm
  GenConViT TB 0,305 (gốc) → **1,000** (deepfake, 12/12 khung), CoC
  0,001 → 0,980.
- **Đánh giá trên video deepfake thật có nhãn (SDFVD)** —
  `scripts/fetch_deepfake_video_samples.py` tải 4 cặp video thật/giả
  (53+53 clip dataset SDFVD, face-swap Remaker AI, pin SHA-256), `--scan`
  quét labeled và ghi evidence JSON. Kết quả trung thực ghi trong
  [`docs/video-deepfake-scan.md`](docs/video-deepfake-scan.md): GenConViT
  bắt 2/4 video giả, bỏ sót 2/4, báo nhầm 1/4 video thật — dùng làm minh hoạ
  giới hạn drift domain, không phải benchmark độ chính xác.

Đã [đối chứng nhánh DIP trên ảnh quay lại màn hình có nhãn](docs/deepfake-evaluation.md#đối-chứng-dip-trên-caught-on-camera-2026-11-28).
Mô hình DIP thử nghiệm báo nhầm nhiều hơn nên không thay trọng số mặc định.
Kết quả này chưa đo chất lượng trên webcam trực tiếp hay của toàn bộ hệ thống.

**Bộ nhận diện tổng hợp `deepfake_ensemble`** chạy cues/DIP đã học,
GenConViT-ED và CoC Xception rồi gộp điểm fake bằng trung bình có trọng số
(cấu hình ở section `deepfake_ensemble` trong `configs/thresholds.yaml`, xem
`src/imageguard/forensics/ml/deepfake_ensemble.py`). Chấm điểm từng detector và
ensemble trên bộ có nhãn bằng `scripts/evaluate_deepfake_ensemble.py` (coverage,
verdict lúc chạy, ca từ chối đánh giá và AUC điểm). Đã
[đối chứng trên 716 ảnh test](docs/deepfake-evaluation.md#đối-chứng-đầy-đủ-716-ảnh-test-2026-11-28-đã-kiểm-chứng-độc-lập):
trên miền quay lại màn hình, ensemble hiện tại đánh đổi bất lợi cho sàng lọc:
chỉ bắt thêm 3,4% ảnh giả so với CoC Xception riêng nhưng báo nhầm ảnh thật
tăng từ 3,3% lên 35,3%. Chạy một ảnh:
`python -m imageguard analyze <ảnh> --methods deepfake_ensemble --no-persist`.
Để chạy GenConViT, CoC, NAFNet hoặc LaMa, cài thêm `pip install -e ".[lama]"` và tải trọng số từ GitHub Release `models-v0.2` bằng `python scripts/download_models.py` (xem chi tiết [hướng dẫn model](docs/third-party-models.md)). Với ảnh ghép hai camera,
hãy phân tích từng khung riêng để dùng hai model này.

## Quick start (Windows / PowerShell)

```powershell
cd <thư-mục-repo>
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,lama]"

# Chạy GUI (khuyến nghị)
.\.venv\Scripts\python.exe -m imageguard
# hoặc
.\run_app.bat

# Kiểm tra môi trường (chỉ đọc)
.\.venv\Scripts\python.exe scripts\verify_env.py --check

# Tải & kiểm tra SHA-256 các file trọng số ONNX tùy chọn vào models/ (nếu chưa có)
.\.venv\Scripts\python.exe scripts\download_models.py

# Tải dữ liệu tổng hợp & báo cáo benchmark sạch bản quyền (từ Release research-data-v0.2)
.\.venv\Scripts\python.exe scripts\download_research_data.py

# Kiểm tra phần cứng Camera USB/Webcam + ONNX & chạy GUI trình diễn một chạm
.\Chay_Demo_Bao_Ve.bat
# Một chạm cho kịch bản "bật camera trong meeting": mở video mô phỏng + GUI
.\Chay_Demo_Meeting.bat
# Một chạm: phát clip Deepfake 24 fps lên OBS Virtual Camera cho Meet
.\Chay_Deepfake_Meet.bat
# hoặc chạy smoke test khép kín camera thật trước khi lên trình bày:
.\.venv\Scripts\python.exe scripts\demo_preflight.py --smoke-live --camera 0
```

### Trình diễn trực tiếp Camera USB & Đối chứng khép kín (`LiveDemoStudioDialog`)

**Dùng riêng camera USB.** Mở tab Phân tích, nhấn `Ctrl+Shift+D`, chọn **USB Camera** ở **Camera chính** rồi nhấn `F8`. Nếu vừa cắm USB, nhấn **Dò thiết bị** trước khi chọn. Nhấn lại `F8` để dừng.

**Quét Deepfake 2 camera (`deepfake_multicam`).** Chọn webcam ở **Camera chính** và USB ở **Camera phụ** hoặc đảo lại. Đặt cả hai hướng về cùng một người, giữ yên rồi nhấn **Quét Deepfake 2 camera**. Mỗi lần bấm phân tích một cặp ảnh. Ảnh bên trái đến từ camera chính. ArcFace đo độ giống khuôn mặt. Khi có đủ điểm mốc, ΔEAR và ΔMAR cho biết độ mở mắt và miệng chênh nhau bao nhiêu giữa hai ảnh.

Nếu hai khung giống hệt nhau hoặc một camera thấy nhiều người, hãy chọn lại nguồn hoặc điều chỉnh góc quay. Khi danh tính khớp nhưng chỉ AI báo nghi vấn và tín hiệu vật lý chưa xác nhận, kết quả đối chiếu là **Không đủ bằng chứng**.

**Quét liên tục 2 camera.** Chọn hai thiết bị vật lý rồi nhấn **Quét liên tục 2 camera**. Cửa sổ riêng hiển thị hai luồng, tự chọn cặp ảnh mới và chạy lại bộ dò khi lượt trước hoàn tất. Chế độ này dừng phiên F8, không ghi hình và không phát sang OBS. Nhấn **Dừng quét** hoặc Esc để nhả thiết bị trước khi đổi nguồn.

Ảnh xem trước có thể mới hơn kết quả. Xem số thứ tự cặp, thời gian phân tích và tuổi ảnh dưới kết quả. Ứng dụng bỏ qua lượt đọc lệch quá 150 ms hoặc ảnh cũ hơn 1 giây tại lúc chọn cặp. Đây là ngưỡng vận hành theo đồng hồ máy tính. Nếu một camera đen hoặc mất tín hiệu, hãy kiểm tra nắp che, ánh sáng và kết nối. Nếu thiết bị đã ngắt, dừng quét rồi dò lại. Dấu gạch ngang biểu thị chỉ số chưa có. Cảnh báo chỉ hỗ trợ sàng lọc.

**Kiểm tra tốc độ và tín hiệu.** FPS dưới từng khung đo số ảnh khác nhau đã đưa lên màn hình mỗi giây. Thời gian phân tích ghi riêng ở dòng kết quả. Nếu một nguồn chỉ trả ảnh đen, mở nắp che, kiểm tra ánh sáng và thử lại bằng **Dò thiết bị**. Nếu vẫn đen, dừng phiên rồi kiểm tra đúng nguồn trong ứng dụng Camera của Windows. Một vài điểm sáng trên ảnh đen không đủ để xác nhận có hình.

**Trình diễn gốc / ghép.** Chọn ảnh khuôn mặt nguồn và mô hình ghép trong Studio rồi mở **Trình diễn gốc / ghép**. Chọn **Hai camera** để so USB gốc bên trái với ảnh ghép từ laptop bên phải. Nếu tên thiết bị không có chữ USB, hãy chọn nguồn gốc ở ô Camera chính. Kiểm tra tên ở đầu hai khung. Khi webcam laptop bị che, chọn **Một camera** để xem cùng một ảnh USB trước và sau khi ghép. Chế độ này chỉ có một góc nhìn.

Nhấn **F11** để trình chiếu. Kéo thanh bên dưới để lộ một phần ảnh trước khi ghép trên khung bên phải. **Đặt lại** đưa khung phải về toàn ảnh ghép. Bộ dò luôn nhận bản ghép đầy đủ. Mô hình tạo khuôn mặt ở nền, bộ theo dõi căn chỉnh khuôn mặt đó lên các khung hình mới giữa hai lượt tạo. Tốc độ phụ thuộc thiết bị và mô hình. Khi chưa có mặt phù hợp, khung ghép sẽ chờ. Dùng **Dừng quét** hoặc **Esc** để kết thúc. Đây là mô phỏng cục bộ có chủ đích. Nhãn mô phỏng độc lập với nhận định của bộ dò.

**Mô phỏng bằng F10.** Chọn thêm ảnh nguồn rồi nhấn `F10` để ghép mặt trên ảnh phụ và so với cặp ban đầu. Khi chỉ cần sàng lọc hình thu trực tiếp, dùng nút quét phía trên.

Số mili giây hiển thị là khoảng cách giữa hai lần máy hoàn tất đọc hình. Hai cảm biến có thể phơi sáng ở các thời điểm khác nhau. Khi thu tuần tự hoặc người trong ảnh đang chuyển động, hãy chụp lại trước khi diễn giải khác biệt về biểu cảm. Nếu một nguồn trả ảnh đen, kiểm tra nắp che và phím khóa webcam hoặc chuyển sang xem riêng nguồn còn lại.

Nút **Trình diễn trực tiếp (Camera & Deepfake)…** (`Ctrl+Shift+D`) trên tab Phân tích mở phòng trình diễn hai khung dành cho phần cứng Camera USB gắn ngoài và Webcam tích hợp:
- **Xem trực tiếp (`F8`):** Quét tên thiết bị hệ thống qua `QMediaDevices`, đọc tuần tự bằng `CAP_DSHOW`, hiển thị khung mặt + 5 điểm mốc `YuNet`, chỉ số `FPS / Luma / Độ nét Laplacian` và cảnh báo phơi sáng bão hòa (`>= 5%`) hoặc quá tối/mờ.
- **Đối chứng Face-Swap (`F5`):** Chụp khung gốc trực tiếp từ camera, tổng hợp ghép mặt (`YuNet + CIELab + Poisson Seamless Cloning`) trên chính khung đó và chạy đối chứng 4 bộ dò trước/sau kèm lớp phủ vùng mặt nghi vấn và xuất ảnh `.png`.
- **Kiểm chứng Quay màn hình qua USB (`F6`):** Hướng Camera USB vào màn hình điện thoại/máy tính phát Deepfake để đánh giá trực tiếp `CoC Xception`, `GenConViT-ED` và phổ `2D FFT`.
- **Chụp & Tạo Copy-Move trên ảnh thật (`F7`):** Tự động nhân bản vùng giàu kết cấu gradient trên ảnh vừa chụp (`live_tamper_demo.py`, cũng có tại Mục 6 hộp thoại *Tạo kịch bản ảnh mẫu…*) để `SIFT Keypoint + RANSAC` và `Block-DCT` bắt trực tiếp.

Yêu cầu: Python ≥ 3.13 (phát triển trên 3.14). Không cần kích hoạt venv thủ công nếu gọi trực tiếp `\.venv\Scripts\python.exe`.

### Phân tích nhanh (CLI, JSON)

```powershell
.\.venv\Scripts\python.exe -m imageguard analyze <đường-dẫn-ảnh> `
  [--methods keypoint,block,ela] [--no-persist]

# Quét Deepfake từng khung trên file video (JSON ra stdout, không lưu DB; mặc định 5 bộ dò gồm deepfake_effort)
.\.venv\Scripts\python.exe -m imageguard video <đường-dẫn-video> `
  --methods deepfake_physics,deepfake,deepfake_ml,deepfake_effort,deepfake_screen --max-frames 48

# Sàng lọc cue ảnh sinh bởi AI trên một ảnh
.\.venv\Scripts\python.exe -m imageguard analyze <ảnh> --methods aigen_cues --no-persist
```

Stdout là `ForensicReport` JSON (cùng cấu trúc artifact khi bật persist). Exit khác 0 = lỗi mở/đọc file (`ErrorResult`), không phải verdict forensics.

Chi tiết GUI, lịch sử, xuất Markdown: [`docs/user-guide.md`](docs/user-guide.md).

## Chỉ mục tài liệu (`docs/`)

| Tài liệu | Nội dung |
| --- | --- |
| [`docs/user-guide.md`](docs/user-guide.md) | Vận hành GUI/CLI, verdict, Enhance, ingest |
| [`docs/ung-dung-thuc-tien.md`](docs/ung-dung-thuc-tien.md) | Ứng dụng thực tiễn, Giám sát họp trực tuyến, 8 bối cảnh, bản đồ môn Xử lý ảnh & kịch bản demo 7 phút |
| [`docs/report/Huong_dan_Test_Meet_That.md`](docs/report/Huong_dan_Test_Meet_That.md) | Test Google Meet thật: một bên phát mặt Deepfake qua OBS Virtual Camera, bên kia dùng ImageGuard kiểm tra |
| [`docs/camera-dialog.md`](docs/camera-dialog.md) | Luồng hộp thoại camera, worker và hủy thao tác |
| [`docs/ui-design.md`](docs/ui-design.md) | Tab, worker, overlay, wording |
| [`docs/architecture.md`](docs/architecture.md) | Layer, data flow, cây thư mục |
| [`docs/testing-strategy.md`](docs/testing-strategy.md) | Kim tự tháp test, determinism, lệnh pytest |
| [`docs/environment.md`](docs/environment.md) | Phiên bản runtime đã xác minh |
| [`docs/performance.md`](docs/performance.md) | Thời gian wall-clock đo trên một máy |
| [`docs/packaging.md`](docs/packaging.md) | PyInstaller; giới hạn build `.exe` |
| [`docs/algorithms.md`](docs/algorithms.md) | Tổng quan thuật toán |
| [`docs/algorithms/02-keypoint.md`](docs/algorithms/02-keypoint.md) | Pipeline keypoint |
| [`docs/algorithms/03-block.md`](docs/algorithms/03-block.md) | Pipeline block DCT |
| [`docs/algorithms/comparison.md`](docs/algorithms/comparison.md) | So sánh method |
| [`docs/database.md`](docs/database.md) | SQLite, artifact store |
| [`docs/service-interface.md`](docs/service-interface.md) | Analysis / History / Eval services |
| [`docs/forensic-report-schema.md`](docs/forensic-report-schema.md) | Hợp đồng JSON stdout của lệnh `analyze` |
| [`docs/security-error-handling.md`](docs/security-error-handling.md) | safe_open, giới hạn tài nguyên |
| [`docs/dataset-strategy.md`](docs/dataset-strategy.md) | synthforge, CoMoFoD, split |
| [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md) | Metric R1–R5, runner |
| [`docs/deepfake-evaluation.md`](docs/deepfake-evaluation.md) | Manifest, huấn luyện DIP, grouped CV, test, coverage và chống rò rỉ dữ liệu |
| [`docs/third-party-models.md`](docs/third-party-models.md) | Danh mục đầy đủ model ONNX/PyTorch (Effort ICML 2025, SBI, GenConViT, CoC, HyperSwap 1c, FaceDancer, LivePortrait), SHA-256 & licence |
| [`docs/decisions.md`](docs/decisions.md) | Nhật ký quyết định kiến trúc (ADR-001 → ADR-055) kèm số liệu đo thực nghiệm |
| [`docs/deepfake-generalization-research.md`](docs/deepfake-generalization-research.md) | Nghiên cứu tổng quát hóa Deepfake (SBI, Effort, domain shift & Promotion Gate) |
| [`docs/video-deepfake-scan.md`](docs/video-deepfake-scan.md) | Quét Deepfake từng khung trên video: CLI/GUI, contract JSON, luật verdict |
| [`docs/aigen-calibration.md`](docs/aigen-calibration.md) | Hiệu chuẩn `aigen_cues` trên bộ ảnh thật/sinh có nhãn: AUC, Youden, operating point; không tự sửa YAML |
| [`docs/deepfake-facefit-validation-2026-12-02.md`](docs/deepfake-facefit-validation-2026-12-02.md) | Đối chứng ca trực 2026-12-02: đo face-fit (cos/drift/SSIM), vật lý detector trên swap neural, camera sống dev0/dev1 |
| [`docs/experiments.md`](docs/experiments.md) | Ghi chép thử nghiệm |
| [`docs/failure-cases.md`](docs/failure-cases.md) | Mẫu lỗi đã quan sát |
| [`docs/limitations.md`](docs/limitations.md) | Giới hạn đã biết, không thêm số mới |
| [`docs/ingest.md`](docs/ingest.md) | Quét thư mục, custody |
| [`docs/enhancement-study.md`](docs/enhancement-study.md) | Nghiên cứu tăng cường xem |
| [`docs/modelforge.md`](docs/modelforge.md) | Model-forge / ONNX (design) |
| [`docs/ml-extension.md`](docs/ml-extension.md) | Logistic DIP hiện có và hướng mạng sâu (design-only) |
| [`docs/splicing-study.md`](docs/splicing-study.md) | Splicing cues (exploratory) |
| [`docs/image-processing-toolkit.md`](docs/image-processing-toolkit.md) | Thư viện toán tử Xử lý ảnh số thuần NumPy (`ipkit`) phục vụ hiệu chuẩn & phân tích phụ trợ |
| [`docs/keypoint-calibration-study.md`](docs/keypoint-calibration-study.md) | Nghiên cứu offline false-cue keypoint (không đổi ngưỡng shipped) |
| [`docs/reading-list.md`](docs/reading-list.md) | Tài liệu tham khảo |
| [`docs/course-coverage.md`](docs/course-coverage.md) | Bản đồ đối chiếu thuật toán → mã nguồn, kiểm thử |
| [`docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.docx`](docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.docx) | Báo cáo cuối kỳ chính thức (tiếng Việt) |
| [`docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.pdf`](docs/report/Bao_cao_cuoi_ky_ImageGuard_Forensics.pdf) | Bản PDF xuất đồng bộ từ file Word báo cáo cuối kỳ |
| [`docs/report/Slide_Bao_cao_ImageGuard_Forensics.pptx`](docs/report/Slide_Bao_cao_ImageGuard_Forensics.pptx) | Bộ slide thuyết trình bảo vệ đồ án |
| [`docs/report/Kich_ban_Demo_5_phut_ImageGuard.md`](docs/report/Kich_ban_Demo_5_phut_ImageGuard.md) | Kịch bản trình diễn trực tiếp 5 phút (Camera USB & Deepfake) |
| [`docs/report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md`](docs/report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md) | Bộ 20 câu hỏi phản biện chuyên sâu & trả lời chuẩn số liệu |
| [`docs/demo-script.md`](docs/demo-script.md) | Kịch bản demo trực tiếp và Q&A hội đồng |
| [`docs/glossary.md`](docs/glossary.md) | Thuật ngữ và vị trí trong mã nguồn |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Khắc phục sự cố trên Windows |
| [`docs/fusion-offline-analysis.md`](docs/fusion-offline-analysis.md) | Đếm verdict gộp trên 103 cặp đã lưu (khám phá) |
| [`docs/casia-formal-evidence-summary.md`](docs/casia-formal-evidence-summary.md) | Tóm tắt redact sự kiện CASIA formal + SHA-256 artifact (ngoài repo) |
| [`docs/README.en.md`](docs/README.en.md) | English summary |

## Cấu trúc repo (rút gọn)

- `src/imageguard/` — engine forensics (Qt-free), services, UI PySide6, evaluation, ingest, enhancement
- `configs/thresholds.yaml` — ngưỡng thuật toán tập trung (không chỉnh trong scope tài liệu)
- `tests/` — pytest (+ pytest-qt offscreen)
- `data/` — runtime (artifacts, DB) — **gitignored**

## Giới hạn đã đo (không overclaim)

Các số dưới đây đến từ **một sự kiện đánh giá chính thức** trên cohort **103 cặp** ảnh CASIA đã sàng lọc (oracle mask tác giả, **không** phải ảnh chụp camera tùy ý). Đó là đo *dấu hiệu suspicious* theo oracle dataset, không chứng minh authentic/giả cho ảnh bất kỳ. Receipt aggregate redact và SHA-256 artifact: [`docs/casia-formal-evidence-summary.md`](docs/casia-formal-evidence-summary.md) (artifact đầy đủ giữ **ngoài** repo git).

| Phương pháp | Trên ảnh đã chỉnh (103) | Trên ảnh gốc (103) |
| --- | --- | --- |
| **Keypoint** | 94 coi suspicious (9 FN); 9 INCONCLUSIVE trên ảnh chỉnh | 22 FP suspicious; **59 INCONCLUSIVE** (trong 81 hàng “nonsuspicious” theo confusion) |
| **Block** | 37 coi suspicious; 66 không suspicious *(gồm 3 `INCONCLUSIVE` + 63 `NO_INDICATION` trên ảnh chỉnh — [`docs/fusion-offline-analysis.md`](docs/fusion-offline-analysis.md))* | 0 FP suspicious; 0 INCONCLUSIVE |

- Block: original FPR **0/103** trên mẫu này — *không* khẳng định FPR luôn bằng 0 mọi nguồn ảnh.
- Keypoint: edited recall ~**91,26%** trên cohort này; original FPR ~**21,36%** (22/103).
- Macro IoU (mask cue, 103 ảnh chỉnh): keypoint ~**0,461**; block ~**0,289** (baseline `.01`).
- **Verdict fusion trong app/UI** chưa được đánh giá trong sự kiện hai-method trên; người dùng GUI thấy kết quả tổng hợp khác pipeline đo từng method đơn lẻ.
- Qualification trên CoMoFoD dev **không** được coi là bằng chứng chuyển giao sang cohort CASIA trên.

Khi viết báo cáo, trích số từ [`docs/casia-formal-evidence-summary.md`](docs/casia-formal-evidence-summary.md) hoặc artifact đã lưu cục bộ, không suy diễn thêm.

## Giấy phép

MIT — xem [`LICENSE`](LICENSE).
