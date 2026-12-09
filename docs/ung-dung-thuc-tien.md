# Ứng dụng thực tiễn & kịch bản vận hành — ImageGuard Forensics

Tài liệu này trả lời trực tiếp yêu cầu: **chỉ rõ ứng dụng của đồ án** — không chỉ
thuật toán — gồm kịch bản "một người bật camera trong cuộc họp với khuôn mặt đã bị
tráo, phía bên kia dùng ứng dụng desktop để nhận cảnh báo", các ứng dụng chuyên sâu
theo từng bối cảnh, và bản đồ "môn Xử lý ảnh được dùng ở đâu, để làm gì".

> **Ranh giới bắt buộc:** ứng dụng chỉ **sàng lọc dấu hiệu kỹ thuật**. Nó không
> khẳng định một người là AI, không chứng minh ảnh/video nguyên bản, không thay thế
> giám định pháp y hay quyết định pháp lý. Mọi cảnh báo phải được xác minh qua một
> kênh liên lạc khác.

---

## 1. Câu chuyện mở đầu: cuộc họp có người bị tráo mặt

**Bối cảnh.** Cuộc gọi video 3–5 người. Một người xưng là CFO/đối tác, bật camera,
khuôn mặt và giọng nói giống hệt người thật. Trong cuộc gọi, người đó yêu cầu
chuyển tiền gấp, ký hợp đồng, hoặc cung cấp thông tin nội bộ. Đây không phải giả
thuyết: vụ Arup (Hồng Kông, 02/2024) mất **25 triệu USD** sau một cuộc gọi video
trong đó **mọi người trên màn hình đều là deepfake**; nhân viên tài chính đã thực
hiện 15 lệnh chuyển tiền trước khi phát hiện
([CNN](https://www.cnn.com/2024/02/04/asia/deepfake-cfo-scam-hong-kong-intl-hnk),
[FT](https://www.ft.com/content/b977e8d4-664c-4ae4-8a8e-eb93bdf785ea)).
Tại Việt Nam, Bộ Công an và công an nhiều tỉnh đã cảnh báo các cuộc gọi video
deepfake giả danh người thân, lãnh đạo, cán bộ cơ quan nhà nước để yêu cầu chuyển
tiền ([Bộ Công an, 02/2025](https://www.mps.gov.vn/bai-viet/canh-bao-toi-pham-cong-nghe-cao-gia-giong-noi-nhan-dien-khuon-mat-de-lua-dao-d2-t43422)).

**Vai trò của ImageGuard trong câu chuyện đó.**

| Thời điểm | Người bị gọi (phía được bảo vệ) | ImageGuard làm gì |
| --- | --- | --- |
| Trước cuộc gọi | Được mời họp qua link/lịch | Mở sẵn cửa sổ **Giám sát họp trực tuyến**, chọn màn hình hoặc camera |
| Khi đối tác bật camera | Nhìn thấy khuôn mặt "giống thật" | Mỗi chu kỳ chụp một khung, chấm bằng bộ dò Deepfake, hiển thị trạng thái |
| Khi có dấu hiệu | Có thể bị thuyết phục bởi áp lực thời gian | Banner **CẢNH BÁO**, âm báo, bảng cảnh báo theo giây, lưu khung + JSON/Markdown |
| Sau cuộc gọi | Cần bằng chứng để báo cáo | Mở thư mục bằng chứng: ảnh khung, điểm từng bộ dò, thời điểm, cấu hình |

**Điều ứng dụng KHÔNG làm:** không gọi tên người, không kết luận "giả", không tự
động chặn cuộc gọi, không thay người dùng quyết định chuyển tiền. Nó là **người
gác cổng** (guardrail) tạo ra một điểm dừng để con người xác minh.

---

## 2. Ứng dụng cốt lõi: Giám sát họp trực tuyến (Meeting Guard)

### 2.1. Ba nguồn, ba cách triển khai

| Cách | Khi nào dùng | Nguồn trong app | Ghi chú |
| --- | --- | --- | --- |
| **A. Cùng một máy** | Google Meet/Zoom/Teams và ImageGuard chạy trên cùng laptop | **Cửa sổ cuộc họp (Google Meet)** | Tự dò cửa sổ họp theo tiêu đề, chọn sẵn; chỉ chụp đúng cửa sổ đó nên không che ô video và không dính nội dung khác |
| **B. Toàn màn hình** | Cửa sổ họp chia đôi/ghim nhiều ô, hoặc không tìm thấy cửa sổ | **Màn hình cuộc họp** | Chụp toàn màn hình đã chọn; tự che vùng cửa sổ ImageGuard |
| **C. Camera trực tiếp** | Muốn kiểm tra chính luồng camera/virtual camera đang phát (OBS Virtual Camera mở được song song) | **Camera trực tiếp** | Chọn webcam, USB hoặc virtual camera (OBS/ManyCam) |
| **D. Hai máy** | Cuộc họp trên máy khác; máy giám sát chỉ nhìn thấy ô video qua cuộc họp | **Cửa sổ cuộc họp** hoặc **Màn hình cuộc họp** trên máy giám sát | Tái sử dụng đúng kịch bản "quay màn hình qua USB" đã có |

> **Mẹo thực dụng:** nguồn **Cửa sổ cuộc họp** là lựa chọn mặc định cho Google Meet:
> app liệt kê các cửa sổ đang mở, ưu tiên cửa sổ có "Google Meet" trong tiêu đề
> (tab trình duyệt), bấm *↻ Làm mới* sau khi vào họp nếu mở app trước. Nếu ứng dụng
> họp đang độc quyền webcam, hãy dùng **camera USB ngoài** hoặc nguồn **Cửa sổ/Màn
> hình cuộc họp**. Virtual camera (OBS) thường cho phép nhiều ứng dụng đọc cùng
> lúc — phù hợp để vừa phát deepfake vừa giám sát.
>
> Khi chọn nguồn màn hình, ứng dụng tự **che vùng cửa sổ của chính nó** trên ảnh
> đem chấm để tránh hiệu ứng "gương vô cực". Hãy đặt cửa sổ ImageGuard sang một bên,
> không che khuôn mặt người tham gia cần quan sát.

### 2.2. Một chu kỳ giám sát diễn ra thế nào

```
[Chụp màn hình/camera] → [YuNet: có mặt?] → [Bộ dò Deepfake trên khung]
        │                                            │
        │                                            ├─ deepfake_effort  (CLIP ViT-L/14 SVD)
        │                                            ├─ deepfake_physics (CFA/SRM/FFT)
        │                                            └─ deepfake_screen  (CoC Xception)
        ▼                                            ▼
[Preview + thời gian]                    [Verdict khung + điểm từng bộ dò]
                                                     │
                              ┌──────────────────────┼──────────────────────┐
                              ▼                      ▼                      ▼
                        CẢNH BÁO + âm báo      KHÔNG ĐỦ BẰNG CHỨNG      KHÔNG THẤY DẤU HIỆU
                              │                      │                      │
                              └──────────► lưu khung + JSON/Markdown ◄──────┘
```

- Mỗi chu kỳ chỉ chấm **một khung** (mặc định 8 giây/lần, chỉnh 3–60 giây). Đây là
  lựa chọn có chủ ý: trên máy đo (CPU, khung 1280×720, Effort + Physics + CoC), lần
  chấm đầu mất ~7–8 giây do nạp model; các lần sau chỉ ~1,3–1,5 giây. Cảnh báo sớm
  xuất hiện ~1,5 giây sau khung; cảnh báo đỏ cần 2/3 lần gần nhất nên trễ thêm một
  chu kỳ (~9,5 giây với chu kỳ 8 giây; ~4,5 giây nếu đặt 3 giây) — đủ nhanh cho một
  cuộc họp, nhưng không phải 30 fps.
- Preview vẫn cập nhật ~0,8 giây/lần để người dùng thấy nguồn đang được theo dõi.
- **Xác nhận cảnh báo theo luật 2/3:** lần quét nghi vấn đầu tiên chỉ hiện **cảnh
  báo sớm** (vàng); khi có **≥2 trong 3 lần quét gần nhất** vượt ngưỡng, banner đỏ +
  âm báo. Luật này giảm báo nhầm trên feed nén thấp: đo mô phỏng VP9 cho thấy feed
  **thật** 300 kbps có 1/8 khung nghi vấn, còn 800 kbps là 0/8; feed **tráo mặt**
  vẫn 8/8 ở cả 300 kbps và 800 kbps.
- Cảnh báo không chặn cuộc gọi; nó chỉ tạo tín hiệu để người dùng dừng lại.

### 2.3. Thao tác chuẩn (8 bước)

1. Mở tab **Phân tích** → nút **Giám sát họp trực tuyến (Deepfake)…**
   (`Ctrl+Shift+M`).
2. Chọn **Nguồn**: *Màn hình cuộc họp* hoặc *Camera trực tiếp*.
3. Chọn đúng **màn hình/camera**; với camera, kiểm tra preview có hình.
4. Chọn **bộ dò**: mặc định `Effort + Physics + CoC`. Có thể bỏ CoC nếu chỉ họp
   trên màn hình; thêm GenConViT nếu máy đủ nhanh.
5. Đặt **chu kỳ quét** 8–15 giây (CPU) hoặc 3–5 giây (GPU).
6. Bật **Lưu khung nghi vấn** và **Âm báo khi có cảnh báo**.
7. Bấm **Bắt đầu giám sát**; để cửa sổ ImageGuard hiện bên cạnh cửa sổ họp.
8. Khi họp xong, bấm **Dừng giám sát** → **Mở thư mục bằng chứng**.

### 2.4. Đọc kết quả: 5 trạng thái và hành động

| Trạng thái | Ý nghĩa | Hành động đúng |
| --- | --- | --- |
| `SUSPICIOUS_INDICATION` — **Có dấu hiệu nghi vấn** | ≥2/3 lần quét gần nhất vượt ngưỡng (lần đầu chỉ là cảnh báo sớm) | Dừng trao đổi tiền/thông tin; xác minh qua kênh khác; lưu bằng chứng |
| `INCONCLUSIVE` — **Không đủ bằng chứng** | Có tín hiệu nhưng chưa đủ/không đồng thuận, hoặc khung mờ/nén | Không coi là sạch; hỏi lại, đổi góc/ánh sáng, quét tiếp |
| `NO_INDICATION` — **Không thấy dấu hiệu** | Các bộ dò không vượt ngưỡng trên khung đó | Vẫn xác minh nếu có áp lực tiền bạc; một khung không đại diện cả cuộc họp |
| `NOT_APPLICABLE` — **Không áp dụng** | Không thấy khuôn mặt đủ chất lượng | Chỉnh khung hình/ánh sáng; không kết luận gì |
| `ERROR` — **Lỗi** | Model/thiết bị/khung lỗi | Kiểm tra model, camera; thử lại |

Màu trong app là **trung tính có chủ ý**: cam cho "nghi vấn", vàng đất cho "không
đủ bằng chứng", xám cho "không thấy dấu hiệu". Không dùng xanh "an toàn" tuyệt đối
và không dùng đỏ "kết tội".

### 2.5. Bằng chứng và quyền riêng tư

Mỗi phiên tạo một thư mục `data/meeting_guard/session-YYYYMMDD-HHMMSS/`:

```
meeting_guard.json   # nguồn, bộ dò, chu kỳ, từng lần quét, verdict, điểm, cảnh báo
                     # alert_scans = số cảnh báo đã xác nhận 2/3; suspicious_scans = mọi khung nghi vấn
meeting_guard.md     # bản đọc nhanh cho báo cáo/incident note
frames/
  scan_0003_suspicious_indication.png     # khung đã khoanh vùng mặt
```

- Ảnh chỉ được lưu khi bật giám sát và (mặc định) **chỉ lưu khung nghi vấn**; JSON
  vẫn ghi mọi lần quét; không ghi âm, không gửi cloud.
- Khung lưu là **toàn bộ màn hình** tại thời điểm nghi vấn, nên có thể chứa cửa sổ
  khác/ thông báo. Che hoặc đóng các cửa sổ nhạy cảm trước khi giám sát; đặt cửa sổ
  ImageGuard sang bên để không che vùng mặt cần quan sát.
- Không lưu đường dẫn tuyệt đối của máy vào JSON; chỉ tên nguồn và chỉ số camera.
- Trước khi dùng nơi làm việc: xin phép/ thông báo theo quy định nội bộ; đây là dữ
  liệu cá nhân (khuôn mặt) nên cần mục đích hợp pháp, thời hạn lưu và người được
  truy cập rõ ràng.

### 2.6. Sự cố thường gặp khi dùng thật

| Hiện tượng | Nguyên nhân thường gặp | Xử lý |
| --- | --- | --- |
| Camera báo "Không mở được camera" | Ứng dụng họp đang giữ webcam; cổng USB lỗi | Chọn **Màn hình cuộc họp**, hoặc camera USB ngoài/virtual camera |
| Preview màn hình đen | Cửa sổ họp dùng DRM/protected content, hoặc chọn sai màn hình | Chọn đúng màn hình; nếu vẫn đen, dùng nguồn camera |
| Không có cảnh báo dù video đang phát | Video đã hết trước chu kỳ; mặt quá nhỏ; model chưa cài | Cho video lặp/đủ dài; phóng to ô người tham gia; kiểm tra banner/model |
| Cảnh báo đến chậm vài giây | Lần chấm đầu nạp model (~8 giây); sau đó ~1,3–1,5 giây/khung trên CPU | Giữ chu kỳ 8–15 giây; bật cảnh báo; dùng GPU nếu muốn nhanh hơn |
| Cửa sổ app che mất một phần cuộc họp | App đặt trên vùng video | Kéo app sang bên; app tự che vùng của nó trên ảnh đem chấm |
| `INCONCLUSIVE` liên tục | Mặt mờ/nhỏ/ngược sáng; nén mạnh | Đổi ánh sáng/góc; dùng nguồn camera thay vì màn hình; xác minh thủ công |

### 2.7. Ai bật camera, ai mở ứng dụng?

| Tình huống thực tế | Ai mở ImageGuard | Chọn nguồn | App nhìn thấy gì |
| --- | --- | --- | --- |
| **Đối tác bật camera** trong cuộc gọi, bạn là người nhận | Bạn (phía được bảo vệ) | **Màn hình cuộc họp** | Ô video của đối tác trên Zoom/Meet/Teams |
| **Bạn là người trình bày**, muốn tự kiểm tra luồng camera/virtual camera trước khi gửi | Bạn | **Camera trực tiếp** | Đúng luồng camera mà ứng dụng họp đang lấy |
| Cuộc họp chạy trên **điện thoại/máy khác** | Bạn | **Camera trực tiếp** (USB hướng vào màn hình) | Màn hình điện thoại/máy kia |
| **Người khác kiểm tra hộ** (an ninh, đồng nghiệp) | Người đó | Màn hình hoặc camera | Cùng một cuộc họp, từ máy của họ |
| **Demo trên một laptop** | Bạn | **Màn hình cuộc họp** (video phát toàn màn hình) | Video họp mô phỏng |

Điểm mấu chốt: ứng dụng không cần quyền truy cập vào Zoom/Meet/Teams. Nó chỉ cần
**nhìn thấy đúng pixel mà người dùng đang nhìn** (màn hình) hoặc **đúng luồng camera
mà ứng dụng họp đang lấy** (camera/virtual camera).

---

## 3. Tám ứng dụng chuyên sâu

| # | Bối cảnh | Đầu vào | Chức năng dùng | Giá trị thực tế | Giới hạn cần nói |
| --- | --- | --- | --- | --- | --- |
| 1 | **Họp/gọi video** (CEO fraud, giả người thân) | Màn hình họp / camera | Meeting Guard: Effort + Physics + CoC | Tạo điểm dừng trước khi chuyển tiền; lưu bằng chứng | Chỉ 1 khung/chu kỳ; cảnh báo đỏ cần 2/3 lần gần nhất (thêm 1 chu kỳ); không chặn cuộc gọi |
| 2 | **eKYC / mở tài khoản từ xa** | Video selfie, giấy tờ | Deepfake + face ROI + multi-camera | Sàng lọc trước khi đẩy hồ sơ sang bước xác thực khác | Không phải sản phẩm liveness được chứng nhận; cần kết hợp challenge động |
| 3 | **Tuyển dụng/phỏng vấn từ xa** | Video phỏng vấn | Video scan + đa camera + ArcFace | Phát hiện ứng viên dùng mặt giả; so khớp danh tính giữa 2 cảm biến | Không nhận diện danh tính; cần chính sách nhân sự rõ ràng |
| 4 | **Ngân hàng/thanh toán** | Cuộc gọi xác nhận giao dịch | Meeting Guard + video scan | Chặn kịch bản "CFO gọi video yêu cầu chuyển tiền" | Không thay quy trình 4 mắt/callback; cảnh báo chỉ là một lớp |
| 5 | **Tố tụng/hoà giải trực tuyến** | Video lời khai, ảnh chứng cứ | Video scan + JSON/MD + SHA-256 | Ghi nhận dấu hiệu và thời điểm để chuyển giám định | Không phải kết luận pháp lý; cần chuỗi custody và giám định viên |
| 6 | **Báo chí/kiểm chứng UGC** | Ảnh/video mạng xã hội | ELA, EXIF/DQT/C2PA marker, aigen_cues, TruFor | Phân loại nhanh nguồn cần kiểm tra; định vị vùng ghép | Không chứng minh ảnh gốc; nén mạng xã hội xoá nhiều dấu vết |
| 7 | **Bảo hiểm/tranh chấp ảnh hiện trường** | Ảnh hiện trường, ảnh giám định | Keypoint, Block-DCT, ELA, noise, splicing | Chỉ ra vùng copy-move/cắt ghép cần xem lại | Ảnh chụp lại/scan giấy làm sai lệch tín hiệu |
| 8 | **Giáo dục/thi trực tuyến & bảo vệ gia đình** | Camera/màn hình buổi học, clip gửi | Meeting Guard + video scan | Cảnh báo khi có mặt giả trong lớp/gia đình | Không thay giám thị; tránh ghi hình trẻ em khi chưa đồng ý |

### 3.1. Ba bối cảnh nên kể trước hội đồng

**a) Chống lừa đảo chuyển tiền qua video call (ứng dụng "đắt" nhất).**
Kịch bản Arup cho thấy thiệt hại không nằm ở "ảnh đẹp hay xấu" mà ở **quyết định
chuyển tiền**. Meeting Guard biến một cuộc gọi trơn tru thành một quy trình có
điểm dừng: có cảnh báo → có bằng chứng → có câu hỏi xác minh. Giá trị kinh tế của
một cảnh báo đúng lớn hơn rất nhiều chi phí một lần quét.

**b) eKYC và phỏng vấn từ xa (ứng dụng "quy mô").**
Cùng một engine nhưng chạy trên ảnh/video có kiểm soát: chấm từng khung, tổng hợp
`k-of-N`, xuất JSON. Điểm mạnh của đồ án là **nhiều lớp độc lập** (vật lý cảm biến,
CLIP, CoC, đa camera) thay vì một mô hình hộp đen; điểm yếu là chưa hiệu chuẩn thành
xác suất và chưa được chứng nhận. Vì vậy nó phù hợp làm **lớp sàng lọc trước**, không
phải "cổng duy nhất".

**c) Báo chí/kiểm chứng thông tin (ứng dụng "giải thích được").**
Nhà báo không chỉ cần "fake 92%" mà cần **vùng nào, dấu hiệu nào, bằng chứng nào**.
Các nhánh ELA, DQT/EXIF thumbnail, TruFor pixel-mask, noise/CFA cho phép chỉ đúng
vùng nghi vấn và giải thích lý do — đúng tinh thần "forensics" hơn là "classifier".

---

## 4. Bản đồ "môn Xử lý ảnh" → sản phẩm

Bảng dưới đây trả lời câu "học môn Xử lý ảnh thì làm được gì trong đồ án?". Cột
**Người dùng thấy gì** là thứ xuất hiện trên giao diện/báo cáo, không phải code
nội bộ. Chi tiết file/test từng mục nằm ở [`course-coverage.md`](course-coverage.md).

| Chủ đề môn học | Ý tưởng cốt lõi | Nơi dùng trong đồ án | Người dùng thấy gì | Ứng dụng |
| --- | --- | --- | --- | --- |
| **Số hoá, lấy mẫu, lượng tử** | Ảnh là lưới điểm ảnh rời rạc | `image_canvas`, resize `INTER_AREA`, chuẩn hoá ROI 224 | Preview, toạ độ mặt, kích thước khung | Mọi pipeline |
| **Không gian màu** | RGB/BGR, Lab, YCbCr, HSV | Lab cho so khớp da; YCbCr cho 4:2:0; HSV cho mask | Heatmap, overlay, chỉ số màu | Deepfake, face-swap, nén |
| **Histogram & điểm ảnh** | Cân bằng, kéo giãn, gamma, LUT | CLAHE, histogram matching, chuẩn hoá sáng | Tab Tăng cường (chỉ xem) | Ảnh thiếu sáng, camera |
| **Lọc không gian** | Gaussian, median, unsharp | Gaussian cho noise/CFA; median cho muối tiêu; unsharp cho xem | Ảnh mượt/nét hơn, bản đồ nhiễu | Camera yếu, ảnh nén |
| **Miền tần số** | DFT/FFT, lọc thông thấp/cao | `ipkit.frequency`, `freq_view`, nhiễu Bayer, lưới upsampling | Phổ 2D, đỉnh lưới, "spectral peaks" | Ảnh GAN/AI, deepfake |
| **DCT & JPEG** | DCT 8×8, lượng tử, zigzag | Block copy-move, ELA, DQT, JPEG ghost | Vùng copy-move, bảng lượng tử bất thường | Ảnh sửa, ảnh mạng xã hội |
| **Hình thái học** | Erode/dilate/open/close | `ipkit.morphology`, mask cleanup, BiSeNet mask | Vùng mặt/mask gọn hơn | Face ROI, segmentation |
| **Biên & phân đoạn** | Sobel/Canny/Otsu, region growing | `ipkit.edges/segmentation`, mask Builder, TruFor | Đường biên, mask vùng ghép | Copy-move, splicing |
| **Đặc trưng cục bộ** | Harris, SIFT/ORB, HOG | Keypoint SIFT/ORB + BFMatcher; Harris/HOG trong ipkit | Cặp điểm khớp nối, đường nối | Copy-move |
| **Hình học & RANSAC** | Affine/homography, robust fit | `geo_verify`, RANSAC, clustering displacement | Cặp vùng sao chép được xác nhận | Copy-move |
| **Nhiễu & cảm biến** | AWGN, PRNU, CFA | `noise_map`, `noise_local`, CFA/SRM/FFT | Bản đồ nhiễu, `sensor_intact`, `cfa_kv_gap` | Ảnh camera gốc, deepfake |
| **Video & thời gian** | 4:2:0, temporal, rPPG | `VideoDeepfakeScanner`, shimmer/pulse, `k-of-N` | Bảng cảnh báo từng giây, verdict video | Video meeting/clip |
| **Học sâu & ONNX** | CNN/Transformer, suy luận | GenConViT, CoC, Effort CLIP, TruFor, SBI | Điểm từng model, mask/heatmap | Deepfake, splicing |
| **Đánh giá định lượng** | PSNR/SSIM/IoU/F1/AUC | `evaluation/*`, benchmark, calibration | Bảng điểm, CI, AUC trong báo cáo | Mọi kết luận khoa học |

### 4.1. Ba điều phải nói thật khi trình bày

1. **SIFT/ORB lấy từ OpenCV**, không phải tự viết. Phần "đồ án" nằm ở matching,
   RANSAC, mask, luật verdict, block-DCT tự viết và fusion.
2. **`ipkit` là toolkit học tập**, không tham gia verdict. Nó chứng minh hiểu lý
   thuyết (tự viết Gaussian, FFT, morphology, Otsu, HOG, SVM/MLP…) nhưng tách khỏi
   engine để không làm sai lệch kết quả.
3. **Tab Tăng cường chỉ để xem**, không đưa pixel đã tăng cường quay lại bộ dò.
   Đây là ranh giới pháp y quan trọng: không "làm đẹp" bằng chứng.

### 4.2. "Một engine, bốn sản phẩm"

Cùng một bộ dò được tái sử dụng qua bốn bề mặt:

| Bề mặt | Lệnh / nút | Kết quả |
| --- | --- | --- |
| Ảnh tĩnh | `python -m imageguard analyze <ảnh>` | JSON `ForensicReport` + overlay |
| Video | `python -m imageguard video <clip>` | JSON `video_deepfake_scan` + cảnh báo theo giây |
| Camera trực tiếp | **Trình diễn trực tiếp** (`Ctrl+Shift+D`) | Đối chứng khép kín, burst, đa camera |
| **Màn hình/camera cuộc họp** | **Giám sát họp trực tuyến** (`Ctrl+Shift+M`) | Cảnh báo thời gian thực + evidence pack |

![Cửa sổ Quét video Deepfake trong ImageGuard khi xem một tệp webcam gốc](report/figures/chuyen_sau/01_giao_dien_quet_video_webcam.png)

*Ảnh chụp cửa sổ Quét video Deepfake sau khi phân tích tệp webcam đã lưu.
Dòng được chọn mở lại khung hình ở mốc 2,4 giây.*

Đây là câu trả lời cho "ứng dụng của em đối với mọi thứ": **không phải một demo
một-lần**, mà là một engine có thể gắn vào nhiều điểm chạm trong quy trình.

---

## 5. Quy trình trước – trong – sau cuộc họp

### 5.1. Trước (5 phút)

- Xin phép/ thông báo ghi hình nếu tổ chức yêu cầu; xác định người được xem dữ liệu.
- Chạy `Chay_Demo_Bao_Ve.bat` hoặc `scripts/demo_preflight.py` để kiểm tra model/camera.
- Mở Meeting Guard, chọn nguồn, bấm thử 1 chu kỳ với một clip **thật** và một clip
  **deepfake** đã chuẩn bị (xem mục 7) để biết app hoạt động trên máy này.
- Đặt chu kỳ 8–15 giây; bật âm báo; đặt cửa sổ cạnh cửa sổ họp.

### 5.2. Trong (khi có cảnh báo)

1. **Dừng yêu cầu tài chính/quyết định** — không tranh luận với người trên màn hình.
2. **Gọi lại** bằng số điện thoại đã biết (không dùng số trong cuộc gọi/chat).
3. **Hỏi câu chỉ người thật biết** (sự kiện nội bộ, mã dự án, người liên hệ cũ).
4. **Yêu cầu chuyển động**: xoay đầu, đưa tay che mặt, đổi ánh sáng; quan sát biên
   mặt/tóc/tai và độ khớp khẩu hình.
5. **Xác minh chéo** qua email nội bộ/người thứ ba; yêu cầu giấy tờ nếu phù hợp.
6. **Ghi lại** thời điểm, người tham gia, yêu cầu, bằng chứng; báo bộ phận an ninh.

> Không đối chất kiểu "tôi biết anh là AI": điều đó chỉ khiến kẻ tấn công cắt cuộc
> gọi. Mục tiêu là **làm chậm quyết định** và chuyển sang kênh tin cậy.

### 5.3. Sau

- Mở **thư mục bằng chứng**, giữ nguyên ảnh gốc + JSON/MD; không chỉnh sửa ảnh.
- Ghi hash SHA-256 của tệp bằng chứng nếu cần chuyển cho bộ phận pháp chế.
- Viết incident note: thời gian, nguồn, bộ dò, verdict, hành động đã làm.
- Lưu theo thời hạn dữ liệu cá nhân của tổ chức; xoá khi hết mục đích.

---

## 6. Giới hạn khoa học & đạo đức (phải nói trước khi bị hỏi)

- **Năm trạng thái, không phải hai.** Không có "giả/ thật" tuyệt đối; luôn có
  `INCONCLUSIVE`. Điểm 0–1 của từng bộ dò là **chỉ số chưa hiệu chuẩn xác suất**.
- **Nén làm mất dấu vết.** Ảnh/video qua Zoom/Meet đã bị nén 4:2:0 và tái mã hoá;
  nhánh vật lý CFA/SRM yếu đi rõ rệt. Vì vậy Meeting Guard mặc định dùng
  `deepfake_effort` (CLIP ViT-L/14, huấn luyện trên 4:2:0) song song với physics.
- **Một khung không đại diện cả cuộc họp.** Kẻ tấn công có thể bật/tắt hiệu ứng,
  làm mờ, hoặc chuyển sang video tĩnh. Cảnh báo chỉ là một lần chấm.
- **Không định danh.** Ứng dụng không nhận diện "đây là ai"; nó chỉ đo dấu hiệu
  tổng hợp trên vùng mặt.
- **Thiên lệch và ánh sáng.** Da tối, ngược sáng, đeo khẩu trang, kính, camera yếu
  đều làm tăng `INCONCLUSIVE`/bỏ sót. Đây là giới hạn của dữ liệu và model, không
  phải "người đó đáng ngờ".
- **Không phải bằng chứng pháp lý.** Muốn dùng trước toà cần giám định viên, chuỗi
  custody, và công cụ được kiểm định; ứng dụng chỉ hỗ trợ sàng lọc.
- **Quyền riêng tư.** Khuôn mặt là dữ liệu cá nhân; cần mục đích hợp pháp, thông
  báo/đồng ý, thời hạn lưu, phân quyền. Không ghi âm, không cloud mặc định.

### 6.1. Con số nên dùng (đã đo trong repo)

| Hạng mục | Số liệu | Nguồn |
| --- | --- | --- |
| `deepfake_effort` trên video webcam 4:2:0 | **Video AUC = 1,0000**, Frame AUC = 0,9597, 0/6 FPR | `README.md` |
| Effort trên `Cam_4Gen` nén JPEG Q60 | 17/21 (81,0%), **AUC = 0,9864**, 0/84 FPR | `README.md` |
| `deepfake_physics` trên ảnh camera gốc | AUC = 1,0000 (21/21, 0/21) | `README.md` |
| `splicing_trufor` | 0/24 FPR, Image AUC = 1,0000, **Mean Pixel F1 = 0,9910** | `README.md` |
| Keypoint trên CASIA (103 cặp) | 94/103 ảnh chỉnh bị nghi vấn; 22/103 ảnh gốc báo nhầm | `README.md` |
| Block DCT trên CASIA | 37/103 ảnh chỉnh; **0/103 ảnh gốc báo nhầm** | `README.md` |

**Mô phỏng Meet/WebRTC (VP9 4:2:0, ffmpeg, 1280×720):**

| Nguồn | Kết quả | Ghi chú |
| --- | --- | --- |
| Clip tráo mặt, **300 kbps** | **8/8 khung suspicious**; Effort mean **0,995** | Physics tụt (0/8) vì nén mất CFA — Effort gánh |
| Clip tráo mặt, **800 kbps** | **8/8**; Effort mean **0,995** | Cùng kết luận |
| Clip camera **thật**, 300 kbps | Video `inconclusive`; **1/8 khung** nghi vấn (max 0,9185) | Vì sao dùng xác nhận 2/3 |
| Clip camera **thật**, 800 kbps | **0/8** nghi vấn; Effort mean 0,451 | Không báo nhầm |
| Clip camera **thật**, 1500 kbps | **0/8**; Effort mean 0,448 | `no_indication` |

Đây là mô phỏng nén, **không phải** đo trực tiếp trên Google Meet/Zoom; mạng thật có
thể khác. Bộ dò `deepfake_effort` là nhánh chính cho feed đã nén; `deepfake_physics`
gần như mất tín hiệu CFA sau VP9/4:2:0 — đúng như thiết kế.

**Số liệu của chính kịch bản meeting (một cặp ảnh, không phải benchmark):**

| Chân | Verdict | Effort | Physics |
| --- | --- | --- | --- |
| Ảnh gốc ghép vào khung họp | `inconclusive` | 0,5652 | 0,0302 |
| Ảnh tráo mặt ghép vào khung họp | `suspicious_indication` | **0,9616** | 0,5500 |

Sinh lại bằng: `python scripts/demo_meeting_guard.py` → `data/meeting_guard_demo/`.
Đây là **đối chứng chức năng**, không phải độ chính xác trên tập lớn; phải nói rõ
như vậy.

---

## 7. Kịch bản demo 7 phút (dành cho buổi bảo vệ)

### 7.1. Chuẩn bị

> **Test Google Meet thật (một bên phát mặt deepfake, bên kia dùng app kiểm tra):**
> quy trình từng bước với OBS Virtual Camera, 2 máy/2 tài khoản, bitrate và cách xử
> lý khi Meet nén mạnh nằm ở
> [`report/Huong_dan_Test_Meet_That.md`](report/Huong_dan_Test_Meet_That.md).

**Cách 0 — một click (khuyến nghị khi trình diễn):**

Nháy đúp **`Chay_Demo_Meeting.bat`** ở thư mục gốc. File này tự sinh video mô phỏng
(nếu chưa có), mở video, rồi mở GUI để bạn bấm `Ctrl+Shift+M`.

**Cách A — app tự phát mặt Deepfake lên Meet (không cần OBS):**

1. ImageGuard → `Ctrl+Shift+D` → chọn **Khuôn mặt nguồn**.
2. Tick **Gắn Deepfake trực tiếp lên khung Camera** + **Phát lên Virtual Camera
   cho Meet** → bấm **Bật Deepfake Camera cho Meet**.
3. Trong Meet chọn camera **OBS Virtual Camera**.
4. Bấm **Kiểm tra Deepfake bằng model** trong studio để tự kiểm tra.

Nếu chỉ muốn phát clip có sẵn: `python scripts\send_deepfake_camera.py`.

**Cách 1 — một máy, không cần virtual camera (dễ nhất):**

1. Chạy `python scripts/demo_meeting_guard.py` (một lần trước buổi demo) để sinh
   `data/meeting_guard_demo/meeting_demo_deepfake.mp4`.
2. Mở video đó bằng trình phát, để **toàn màn hình** (giả lập một người tham gia
   đang bật camera).
3. Mở ImageGuard → **Giám sát họp trực tuyến** → nguồn **Màn hình cuộc họp** →
   chọn màn hình đang phát video → **Bắt đầu**.

**Cách 2 — hai lớp, giống họp thật hơn:**

1. Dùng OBS/ManyCam phát `meeting_demo_deepfake.mp4` qua **virtual camera**.
2. Trong Zoom/Meet/Teams, chọn virtual camera làm camera của bạn (máy A).
3. Trên máy B (hoặc cùng máy), mở ImageGuard → nguồn **Camera trực tiếp** → chọn
   virtual camera (nếu cùng máy) hoặc **Màn hình** (nếu nhìn máy A).

**Dự phòng:** nếu camera/màn hình lỗi, mở sẵn
`data/meeting_guard_demo/meeting_guard_control_plate.png` và
`meeting_guard_demo.json` để trình bày bằng chứng; chạy lại script để tái lập.

### 7.2. Dòng thời gian

| Thời gian | Nội dung | Câu nói then chốt |
| --- | --- | --- |
| 0:00–0:45 | Vụ Arup + cảnh báo tại Việt Nam | "Thiệt hại không nằm ở ảnh, mà ở quyết định chuyển tiền" |
| 0:45–1:30 | Mở tab Phân tích, chỉ nút Meeting Guard | "Đây là ứng dụng: người bên kia dùng app desktop để cảnh báo" |
| 1:30–3:30 | Phát clip deepfake, bắt đầu giám sát, chờ cảnh báo | "Mỗi 8 giây app chấm một khung; cảnh báo kèm điểm từng bộ dò" |
| 3:30–4:15 | Chuyển sang clip thật/khung sạch | "Không báo nhầm; nhưng 'không thấy dấu hiệu' không phải giấy chứng nhận" |
| 4:15–5:15 | Mở thư mục bằng chứng: JSON/MD/PNG | "Có thời điểm, nguồn, bộ dò, điểm, khung đã khoanh" |
| 5:15–6:15 | Bảng 8 ứng dụng + bản đồ môn học | "Một engine, bốn bề mặt, tám bối cảnh" |
| 6:15–7:00 | Giới hạn + Q&A | "Sàng lọc, không phán quyết; xác minh qua kênh khác" |

### 7.3. Câu chốt khi thầy hỏi "ứng dụng của em là gì?"

> "Đồ án không chỉ là bộ phát hiện ảnh giả. Nó là một **engine sàng lọc dấu hiệu**
> gắn được vào bốn điểm chạm: ảnh tĩnh, video, camera trực tiếp, và **cuộc họp
> trực tuyến** — nơi thiệt hại thật xảy ra. Khi một người bật camera với khuôn mặt
> đã bị tráo, phía bên kia dùng app này để có một điểm dừng: cảnh báo, bằng chứng,
> và quy trình xác minh. Ứng dụng không nói 'người này là AI'; nó nói 'có dấu hiệu
> cần kiểm tra'."

---

## 8. Câu hỏi phản biện & trả lời

**1. Ứng dụng có chứng minh được người trong cuộc họp là AI không?**
Không. Nó đo dấu hiệu kỹ thuật trên một khung; kết quả có thể là nghi vấn, không đủ
bằng chứng, hoặc không thấy dấu hiệu. Kết luận "AI" cần con người xác minh và có thể
cần giám định.

**2. Tại sao không tích hợp thẳng vào Zoom/Teams?**
Không có quyền truy cập luồng video gốc của ứng dụng bên thứ ba. Chụp màn hình/camera
là cách hoạt động với mọi nền tảng, không cần plugin, và giữ dữ liệu cục bộ.

**3. Tại sao 8 giây/lần mà không realtime?**
Sau khi nạp model, một lần chấm 1280×720 với Effort + Physics + CoC mất ~1,3–1,5
giây trên CPU (lần đầu ~8 giây vì nạp model). Để chạy 30 fps sẽ cần nhanh hơn ~50
lần; thiết kế chọn chu kỳ 8 giây để không chiếm CPU liên tục. Cảnh báo sớm xuất
hiện ngay sau lần quét nghi vấn đầu; cảnh báo đỏ cần 2/3 lần gần nhất, nên trễ
thêm một chu kỳ (~9,5 giây với chu kỳ 8 giây; ~4,5 giây nếu đặt 3 giây). Trên GPU
có thể giảm chu kỳ.

**4. Nếu kẻ tấn công nén video hoặc làm mờ?**
Đó là lý do có `deepfake_effort` (huấn luyện 4:2:0/JPEG) song song với physics. Mô
phỏng VP9 4:2:0 của Meet: clip tráo mặt **8/8 khung suspicious** ở cả 300 kbps và
800 kbps (Effort mean 0,995); clip camera thật **0/8** ở 800 kbps và 1500 kbps
(Effort mean 0,45), còn 300 kbps có 1/8 khung nghi vấn. Vì vậy app dùng xác nhận
2/3 và vẫn có thể `INCONCLUSIVE`; "không thấy dấu hiệu" không phải giấy chứng nhận
sạch.

**5. Báo nhầm thì sao?**
Có thể, nhất là feed nén rất thấp. Vì vậy app không tự động chặn/kết tội; cảnh báo
chỉ mở quy trình xác minh; và **cảnh báo đỏ cần 2/3 lần quét gần nhất**. Bằng chứng
lưu lại để xem lại vì sao báo. Ngưỡng có thể hiệu chuẩn trên dữ liệu của tổ chức
(`scripts/calibrate_video_deepfake.py`).

**6. Ứng dụng có vi phạm quyền riêng tư?**
Nó chỉ chụp khi người dùng bật, lưu cục bộ, không ghi âm, không cloud. Nhưng khuôn
mặt là dữ liệu cá nhân: tổ chức phải có mục đích, thông báo/đồng ý, thời hạn lưu và
phân quyền. Đây là trách nhiệm của người triển khai, không phải của model.

**7. Khác gì các detector deepfake có sẵn?**
Khác ở ba điểm: (1) nhiều lớp độc lập, không một hộp đen; (2) có **định vị** vùng
nghi vấn (mask/heatmap) và **bằng chứng** (JSON/MD/PNG); (3) cùng engine phủ cả ảnh
tĩnh, video, camera, màn hình, copy-move và splicing — không chỉ face-swap.

**8. Đóng góp của môn Xử lý ảnh nằm ở đâu?**
Ở toàn bộ pipeline: lấy mẫu/lượng tử, không gian màu, lọc không gian, FFT, DCT/JPEG,
hình thái, biên/phân đoạn, SIFT/ORB/RANSAC, nhiễu/CFA, video temporal, và đánh giá
định lượng. Bảng mục 4 ánh xạ từng chủ đề sang sản phẩm; `course-coverage.md` ánh xạ
tới file và test.

**9. Nếu ứng dụng họp đang giữ webcam thì sao?**
Chọn nguồn **Cửa sổ cuộc họp** (tự dò cửa sổ Google Meet/Zoom/Teams) hoặc **Màn
hình cuộc họp**, hoặc dùng **camera USB ngoài**, hoặc virtual camera hỗ trợ nhiều
reader. Đây là lý do Meeting Guard có ba nguồn thay vì chỉ camera.

**10. Có thương mại hoá được không?**
Về kỹ thuật, có thể đóng gói; nhưng cần kiểm định, hiệu chuẩn, tuân thủ dữ liệu cá
nhân, và lưu ý giấy phép nghiên cứu phi thương mại của một số model (HyperSwap,
FaceDancer…). Đồ án hiện là nguyên mẫu nghiên cứu, không phải sản phẩm được chứng
nhận.

---

## 9. Cheat sheet 1 trang

**Năm câu chốt**

1. "Đây là **người gác cổng**, không phải quan toà."
2. "**Một engine, bốn bề mặt**: ảnh, video, camera, màn hình họp."
3. "Mỗi cảnh báo đi kèm **bằng chứng**: khung, thời điểm, bộ dò, điểm."
4. "**Đo được, không overclaim**: 5 trạng thái, có `INCONCLUSIVE`."
5. "Ứng dụng thật nằm ở **quyết định bị làm chậm lại** trước khi chuyển tiền."

**Năm con số**

- 25 triệu USD — thiệt hại vụ Arup (02/2024).
- Video AUC **1,0000** — Effort trên 12 clip webcam 4:2:0.
- **0/84** báo nhầm — Effort trên 4 mức nén `Cam_4Gen`.
- **0,9910** — Mean Pixel F1 của TruFor trên cắt ghép.
- **0,9616** — điểm Effort trên khung họp tráo mặt trong đối chứng của đồ án.

**Ba việc làm ngay khi có cảnh báo**

1. Dừng chuyển tiền/quyết định.
2. Gọi lại số đã biết + hỏi câu riêng.
3. Lưu bằng chứng, báo an ninh.

---

## Phụ lục: lệnh và tệp

```powershell
# Mở app
.\.venv\Scripts\python.exe -m imageguard gui

# Sinh bằng chứng meeting (PASS/FAIL + JSON/MD/plate/video)
.\.venv\Scripts\python.exe scripts\demo_meeting_guard.py

# Chạy test của tính năng
.\.venv\Scripts\python.exe -m pytest tests\test_meeting_guard.py -q

# Phân tích ảnh/video như cũ
.\.venv\Scripts\python.exe -m imageguard analyze <ảnh> --methods deepfake_effort,deepfake_physics --no-persist
.\.venv\Scripts\python.exe -m imageguard video <clip> --methods deepfake_physics,deepfake_effort --max-frames 48
```

| Tệp | Vai trò |
| --- | --- |
| `src/imageguard/ui/widgets/meeting_guard_dialog.py` | Giao diện Giám sát họp (2 nguồn, cảnh báo, evidence) |
| `src/imageguard/forensics/video/scan.py` | `FrameAnalyzer` — chấm một khung, tái dùng engine video |
| `src/imageguard/ui/screens/analyze.py` | Nút mở Meeting Guard + phím tắt `Ctrl+Shift+M` |
| `scripts/demo_meeting_guard.py` | Sinh bằng chứng + video họp mô phỏng + PASS/FAIL |
| `tests/test_meeting_guard.py` | Test engine một khung + dialog nguồn màn hình/camera |
| `data/meeting_guard_demo/` | Bằng chứng sinh bởi script (gitignored) |
| `data/meeting_guard/session-*` | Phiên giám sát thật (gitignored) |

---

## Tài liệu liên quan

- [`course-coverage.md`](course-coverage.md) — bản đồ chủ đề → file/test chi tiết.
- [`limitations.md`](limitations.md) — giới hạn đã biết.
- [`video-deepfake-scan.md`](video-deepfake-scan.md) — contract quét video.
- [`deepfake-facefit-validation-2026-12-02.md`](deepfake-facefit-validation-2026-12-02.md) — số đo face-fit.
- [`report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md`](report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md) — bộ Q&A phản biện.
- [`report/Kich_ban_Demo_5_phut_ImageGuard.md`](report/Kich_ban_Demo_5_phut_ImageGuard.md) — kịch bản demo camera 5 phút.
