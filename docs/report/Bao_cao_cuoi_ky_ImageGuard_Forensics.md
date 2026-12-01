<!-- TRANG BÌA CHÍNH THỨC (theo mẫu Tiểu luận cuối kỳ HCMUTE — Hệ Tiếng Việt) -->

<div align="center">

**TRƯỜNG ĐH CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH**  
**KHOA CÔNG NGHỆ THÔNG TIN**  
***

## TIỂU LUẬN CUỐI KỲ

**Môn học:** Xử lý ảnh  
**Tên tiểu luận:** **XÂY DỰNG HỆ THỐNG PHÁT HIỆN VÀ ĐỊNH VỊ DẤU HIỆU GIẢ MẠO ẢNH SỐ KẾT HỢP XỬ LÝ ẢNH CỔ ĐIỂN VÀ SÀNG LỌC ĐA CAMERA**

**Giảng viên:** PGS.TS. Hoàng Văn Dũng

**Danh sách sinh viên thực hiện:**

| Mã số SV | Họ và tên | Mức độ đóng góp (%) |
| :---: | :--- | :---: |
| 24110054 | Nguyễn Tiến Sơn | 34% |
| 24110051 | Trần Thị Ngọc Quyên | 33% |
| 24110032 | Trương Gia Kiệt | 33% |

*TP. Hồ Chí Minh, tháng 11 năm 2026*

</div>

---

# TÓM TẮT

**ImageGuard Forensics** là hệ thống phần mềm phân tích và định vị dấu hiệu giả mạo ảnh số trên máy tính cá nhân (*Desktop PySide6* và *CLI JSON*), kết hợp chặt chẽ giữa nền tảng Xử lý ảnh số kinh điển, thư viện tự cài đặt thuần NumPy (`imageguard.ipkit`), cơ chế thu nhận đa camera vật lý an toàn, mô-đun tổng hợp gắn khuôn mặt Deepfake phục vụ trình diễn kiểm chứng (`face_swap_demo`) và các mô hình sàng lọc Deepfake ngoại tuyến (`ONNX`). Thiết kế cốt lõi tách biệt hoàn toàn động cơ phân tích không phụ thuộc Qt khỏi giao diện đồ họa, áp dụng cổng kiểm soát an toàn đầu vào `safe_open()`, khóa 100% ngưỡng cấu hình theo chữ ký SHA-256 trong `configs/thresholds.yaml`, cô lập tuyệt đối nhánh *Tăng cường quan sát* lẫn mô-đun tạo kịch bản khỏi kết luận pháp y và chuẩn hóa hợp nhất quyết định bằng bộ luật 5 trạng thái tất định (`fusion.combine`).

Trên quy mô mã nguồn `30.265 LOC` (`137` tệp Python, `17` mô-đun `ipkit`), hệ thống vượt qua toàn bộ `2.290` ca kiểm thử tự động thực thi trong dự án (`9 skipped`, `ruff` 0 lỗi). Về mặt thực nghiệm, báo cáo trình bày đầy đủ cả kết quả chính thức trên cohort CASIA-CMFD `103` cặp (`v0.1`: `Keypoint SIFT` `94/103` edited recall, `IoU = 0,4607`; `Block-DCT` giữ `0/103` cảnh báo trên ảnh gốc và tuân thủ cổng khoa học `criterion-B FAIL`; đối chứng `v0.2` giữ `Block` đồng nhất 100% và giảm `Keypoint` `INCONCLUSIVE` ảnh gốc `60 → 34`, `FP 22 → 21` với `Macro IoU = 0,4623`), đối chứng toàn bộ **`400` ảnh `CoMoFoD-200`** (`Keypoint v0.2` giữ nguyên `168/200 = 84,0%` recall, cắt `FP` `88 → 74`, cắt `INCONCLUSIVE` ảnh gốc `98 → 63`), đối chứng `716` ảnh *Caught on Camera* (`CoC Xception` đạt `AUC = 0,9847`, dương tính giả `3,3%`; `C6_domain_gated` `v0.2` giảm `FP` ensemble xuống `3,89%`), nghiên cứu tăng cường cổ điển `N=24`, loạt kiểm chứng trên khung hình đa camera thật (`Webcam`, `USB`, `Dual-Camera`, `Burst`), `137` ảnh quay lại màn hình đa góc (`h0-v15`, `h0-v45`), `12` chuỗi video số `FF++/DFDC`, kiểm chứng khép kín **gắn khuôn mặt Face-Swap trực tiếp lên ảnh Webcam thật** (đưa điểm `GenConViT-ED` từ `0,0268` lên `0,9998` và `CoC Xception` lên `0,9910`) và đóng gói PyInstaller `ImageGuard.exe`.

**Từ khóa:** *ImageGuard Forensics*, xử lý ảnh số, Copy-Move Forgery Detection (`SIFT`, `Block-DCT`), Deepfake 6 trụ cột, Face-Swap kiểm chứng, `Caught on Camera`, `Dual-Camera`, `SQLite WAL`, `PySide6`.

---

# MỤC LỤC

- [MỤC LỤC](#mục-lục)
- [DANH MỤC CÁC CỤM TỪ / TỪ VIẾT TẮT](#danh-muc-cac-cum-tu--tu-viet-tat)
- [DANH SÁCH HÌNH VẼ](#danh-sach-hinh-ve)
- [DANH SÁCH BẢNG BIỂU](#danh-sach-bang-bieu)
- [PHẦN 1. MỞ ĐẦU](#phần-1-mở-đầu)
- [PHẦN 2. CƠ SỞ LÝ THUYẾT DÙNG ĐỂ THỰC HIỆN PROJECT](#phần-2-cơ-sở-lý-thuyết-dùng-để-thực-hiện-project)
- [PHẦN 3. PHÂN TÍCH, THIẾT KẾ GIẢI PHÁP](#phần-3-phân-tích-thiết-kế-giải-pháp)
- [PHẦN 4. THỰC NGHIỆM, ĐÁNH GIÁ, PHÂN TÍCH KẾT QUẢ](#phần-4-thực-nghiệm-đánh-giá-phân-tích-kết-quả)
- [PHẦN 5. KẾT LUẬN](#phần-5-kết-luận)
- [TÀI LIỆU THAM KHẢO](#tài-liệu-tham-khảo)

---

# DANH MỤC CÁC CỤM TỪ / TỪ VIẾT TẮT

**Bảng 0.1: Danh mục các cụm từ chuyên ngành và từ viết tắt sử dụng trong báo cáo.**

| Ký hiệu / Thuật ngữ | Diễn giải đầy đủ (Tiếng Anh / Tiếng Việt) | Ý nghĩa trong hệ thống |
| :--- | :--- | :--- |
| **AUC / ROC-AUC** | *Area Under the Receiver Operating Characteristic Curve* | Diện tích dưới đường cong ROC, đo khả năng xếp hạng tách biệt giữa hai lớp |
| **AUX_METHODS** | *Auxiliary Methods* | Nhóm phương pháp khám phá phụ trợ (`ela`, `exif_audit`, `noise`, `noise_local`, `freq`, `splicing`, `deepfake_cues`); tối đa trả `INCONCLUSIVE` |
| **BGR / RGB / YCrCb / HSV** | *Blue-Green-Red / Red-Green-Blue / Luminance-Chrominance / Hue-Saturation-Value* | Các không gian màu dùng cho giải mã ảnh (BGR mặc định OpenCV), lọc độ chói $Y$ và phân đoạn vùng da |
| **CI95** | *95% Confidence / Percentile / Cluster Bootstrap Interval* | Khoảng ước lượng độ bất định 95% (Wilson binomial hoặc bootstrap phân cụm theo video nguồn) |
| **CLAHE** | *Contrast Limited Adaptive Histogram Equalization* | Cân bằng histogram thích nghi cục bộ có giới hạn độ khuếch đại tương phản |
| **CMFD** | *Copy-Move Forgery Detection* | Bài toán phát hiện giả mạo sao chép – dán vùng nội ảnh |
| **CoC** | *Caught on Camera / ScreenDeepfakeBench* | Miền và mô hình Xception kiểm chứng deepfake phát qua màn hình bị camera quay lại |
| **DCT / DCT-II** | *Discrete Cosine Transform (Type-II)* | Biến đổi cosin rời rạc 2 chiều nền tảng nén JPEG và trích xuất đặc trưng khối $16\times 16$ |
| **DIP** | *Digital Image Processing* | Xử lý ảnh số cổ điển |
| **DoG** | *Difference of Gaussians* | Hiệu hai hàm Gaussian ở hai tỉ lệ kề nhau để tìm điểm cực trị không gian – tỉ lệ trong SIFT |
| **ELA** | *Error Level Analysis* | Phân tích mức độ sai số nén lại JPEG ở nhiều mức chất lượng |
| **EXIF** | *Exchangeable Image File Format* | Siêu dữ liệu (metadata) gắn kèm tệp ảnh số do thiết bị hoặc phần mềm khai báo |
| **FFT / DFT** | *Fast Fourier Transform / Discrete Fourier Transform* | Biến đổi Fourier rời rạc 2D và thuật toán tính nhanh |
| **FP / TP / TN / FN** | *False Positive / True Positive / True Negative / False Negative* | Bốn thành phần ma trận nhầm lẫn khi đối chứng trên tập có nhãn |
| **FPR / TPR** | *False Positive Rate / True Positive Rate* | Tỷ lệ báo nhầm trên ảnh gốc và tỷ lệ gắn cờ đúng trên ảnh đã chỉnh sửa |
| **GUI / CLI** | *Graphical User Interface / Command-Line Interface* | Giao diện người dùng đồ họa (PySide6) và giao diện dòng lệnh (`python -m imageguard`) |
| **HOG** | *Histogram of Oriented Gradients* | Biểu đồ phân bố hướng gradient chuẩn hóa theo ô và khối |
| **IBP** | *Iterative Back-Projection* | Chiếu ngược lặp khôi phục chi tiết tần số cao trong siêu phân giải cổ điển |
| **IoU / bF1@8** | *Intersection over Union / Boundary F1 Score (tolerance 8 px)* | Độ đo giao trên hợp mặt nạ định vị và F1 biên trong dung sai 8 pixel |
| **ipkit** | *Image Processing Toolkit (`imageguard.ipkit`)* | Thư viện 17 module thuần NumPy ánh xạ chương trình môn Xử lý ảnh |
| **k-NN** | *k-Nearest Neighbors* | Thuật toán k lân cận gần nhất |
| **LBP / LBPH** | *Local Binary Pattern / LBP Histogram* | Bộ mô tả vi kết cấu nhị phân 8 lân cận và biểu đồ phân bố theo lưới |
| **LOC** | *Lines of Code* | Tổng số dòng mã nguồn |
| **MAD** | *Median Absolute Deviation* | Độ lệch tuyệt đối trung vị, ước lượng phân tán bền vững trước ngoại lai |
| **MP** | *Megapixel* | Triệu điểm ảnh ($10^6$ pixel) |
| **NAFNet** | *Nonlinear Activation Free Network* | Mạng khử mờ tích chập tùy chọn trong tab Tăng cường (chỉ xem) |
| **NLM** | *Non-Local Means* | Bộ lọc khử nhiễu bảo toàn cấu trúc dựa trên độ tương đồng vùng lân cận |
| **ONNX** | *Open Neural Network Exchange* | Định dạng trao đổi mô hình học sâu chạy suy luận CPU qua `onnxruntime` |
| **ORB** | *Oriented FAST and Rotated BRIEF* | Bộ trích xuất – mô tả điểm đặc trưng nhị phân (dự phòng khi thiếu SIFT) |
| **ORM** | *Object-Relational Mapping* | Kỹ thuật ánh xạ bảng cơ sở dữ liệu SQLite sang đối tượng Python (SQLAlchemy 2.x) |
| **PSF / NSR** | *Point Spread Function / Noise-to-Signal Power Ratio* | Hàm trải điểm mô tả nhiễu mờ và tỷ số công suất nhiễu/tín hiệu trong lọc Wiener |
| **PSNR / SSIM** | *Peak Signal-to-Noise Ratio / Structural Similarity Index Measure* | Hai độ đo chất lượng khôi phục ảnh toàn cục theo sai số bình phương và tương đồng cấu trúc |
| **RANSAC** | *Random Sample Consensus* | Thuật toán lấy mẫu ngẫu nhiên đồng thuận để ước lượng mô hình trước điểm ngoại lai |
| **ROI** | *Region of Interest* | Vùng quan tâm (cụ thể là vùng khuôn mặt được định vị trong `deepfake_cues`) |
| **SAT** | *Summed-Area Table (Integral Image)* | Bảng diện tích cộng dồn cho phép tính tổng chữ nhật trong thời gian $O(1)$ |
| **SHA-256** | *Secure Hash Algorithm 256-bit* | Hàm băm mật mã kiểm toàn vẹn byte tệp ảnh, cấu hình và trọng số |
| **SIFT** | *Scale-Invariant Feature Transform* | Thuật toán trích xuất điểm đặc trưng bất biến tỷ lệ, xoay và độ sáng tuyến tính |
| **SSRF** | *Server-Side Request Forgery* | Lỗ hổng ép ứng dụng gửi yêu cầu HTTP trái phép vào mạng nội bộ hoặc metadata đám mây |
| **WAL** | *Write-Ahead Logging* | Cơ chế ghi nhật ký trước của SQLite giúp đọc ghi đồng thời an toàn |

---

# DANH SÁCH HÌNH VẼ

*(Được cập nhật tự động theo trường Word và khớp chính xác nhãn từng hình trong báo cáo.)*

---

# DANH SÁCH BẢNG BIỂU

*(Được cập nhật tự động theo trường Word và khớp chính xác nhãn từng bảng trong báo cáo.)*

---

# PHẦN 1. MỞ ĐẦU

## 1.1. Đặt vấn đề và phát biểu bài toán

Trong hệ sinh thái truyền thông số và trí tuệ nhân tạo tạo sinh hiện nay, hình ảnh số không còn mặc nhiên là bằng chứng phản ánh trung thực bối cảnh vật lý ngoài đời thực. Chỉ với các phần mềm chỉnh sửa ảnh thông dụng hoặc công cụ khuếch tán/biến áp nguồn mở, bất kỳ người dùng nào cũng có thể thực hiện hai nhóm thao tác làm sai lệch nội dung:
1. **Can thiệp cấu trúc nội dung cổ điển:** Sao chép và dán dịch một vùng trong chính bức ảnh để che lấp vật thể hoặc nhân bản đối tượng (*Copy-Move Forgery*), hoặc cắt ghép một phần từ bức ảnh ngoại lai đặt lên nền mới (*Image Splicing*) kèm pha trộn biên (*Poisson blending*), xoay, phóng đại hay nén lại JPEG nhằm xóa dấu vết.
2. **Can thiệp tạo sinh và giả mạo khuôn mặt hiện đại:** Thay thế hoặc tái tạo khuôn mặt (*Deepfake*), xóa/vá vùng ảnh bằng mạng khuếch tán/biến áp (*Generative Inpainting* như LaMa), hoặc trình chiếu ảnh/video Deepfake trên màn hình kỹ thuật số rồi dùng camera ghi hình lại (*Screen Recapture / Presentation Attack*) nhằm né tránh kiểm tra luồng camera trực tiếp.

Từ góc nhìn học thuật của môn **Xử lý ảnh số**, bài toán đặt ra không phải là xây dựng một bộ phân loại "hộp đen" đưa ra lời khẳng định cảm tính ("Ảnh thật 100%" hay "Ảnh giả 99%"), mà là:
- Khai thác tường minh các đặc trưng ở **miền không gian** (cường độ điểm ảnh, gradient, thống kê nhiễu phần dư, vi cấu trúc cục bộ), **miền tần số biến đổi** (`2D DFT/FFT`, `DCT-II`), **hình thái học** và **hình học đối chiếu** để phát hiện và định vị các **bất nhất vật lý – toán học** có thể giải thích từng bước;
- Giải quyết xung đột phương pháp luận phổ biến khi tích hợp tính năng cải thiện hình ảnh (*Image Enhancement*) và kiểm tra dấu hiệu giả mạo: nhiều hệ thống nghiệp dư cho người dùng làm nét/tăng sáng rồi chạy detector trên chính ảnh đã biến đổi đó, làm phát sinh dấu vết giả nhân tạo (*ringing*, méo phân bố gradient, sai lệch hệ số DCT) hoặc xóa nhòa dấu vết thật;
- Đánh giá định lượng bằng giao thức khoa học khắt khe: tách biệt tuyệt đối tập phát triển (`dev`) theo **nhóm video/cảnh nguồn** với tập kiểm thử độc lập (`test`), phân tách trạng thái không đủ cơ sở (`INCONCLUSIVE`) khỏi âm tính (`NO_INDICATION`), và công bố trung thực cả kết quả đạt ngưỡng lẫn các thử nghiệm thất bại hoặc đánh đổi bất lợi.

Xuất phát từ bài toán thực tiễn và yêu cầu học thuật đó, nhóm thực hiện đồ án **ImageGuard Forensics** — một hệ thống phần mềm phân tích dấu hiệu nghi vấn trên ảnh số hoạt động hoàn toàn ngoại tuyến (*offline-first*), kết hợp chặt chẽ các thuật toán Xử lý ảnh số cổ điển theo chương trình môn học (`Chương 2 – Chương 7`) [1, 2], thư viện thuật toán tự cài đặt thuần NumPy (`imageguard.ipkit`), phân hệ thu nhận đa camera có cô lập miền cảm biến, đối chứng học sâu ONNX tùy chọn (`GenConViT-ED`, `CoC Xception`) và cơ chế hợp nhất quyết định năm trạng thái minh bạch.

## 1.2. Mục đích, mục tiêu và yêu cầu kỹ thuật của hệ thống

Mục đích tổng quát của tiểu luận là nghiên cứu lý thuyết, thiết kế kiến trúc phần mềm chuẩn công nghiệp, hiện thực hóa đầy đủ các đường ống xử lý ảnh và đánh giá thực nghiệm trung thực một công cụ hỗ trợ **sàng lọc dấu hiệu bất thường trên ảnh số**, đáp ứng sáu mục tiêu cụ thể:

1. **Phát hiện và định vị Copy-Move đa phương thức:** Xây dựng song song hai thuật toán đại diện cho hai hướng tiếp cận kinh điển là nhánh dựa trên điểm đặc trưng thưa bất biến hình học (`copy_move_keypoint` dùng `SIFT/ORB` + Lowe Ratio Test $\rho=0{,}8$ [3] + xác minh hình học RANSAC affine 2 pha [4]) và nhánh khớp khối dày đặc trên miền tần số (`copy_move_block` dùng biến đổi `DCT-II` $16\times 16$ lượng tử hóa + lọc khối phẳng $\sigma < 5{,}0$ + sắp xếp từ điển + bỏ phiếu vector dịch [5, 6]).
2. **Xây dựng hệ thống tín hiệu khám phá phụ trợ và sàng lọc Deepfake 6 trụ cột:** Triển khai `ELA` đa mức chất lượng [7], `EXIF audit`, ước lượng bất nhất nhiễu phần dư toàn cục (`σ-MAD`), phát hiện vùng mịn nhân tạo bằng bộ lọc 2 tầng (`noise_local`), phân tích phổ `2D FFT` & blockiness (`freq`), đối chiếu giao thoa ghép vùng (`splicing`), và đường ống **6 trụ cột Xử lý ảnh** cho khuôn mặt (`deepfake_cues`) gồm định vị ROI 3 tầng + nhiễu/Otsu/CCL + LBP [8] + 2D FFT chuẩn hóa năng lượng + Canny–Hough [13, 14] + đối xứng HOG/7 Hu [9, 10].
3. **Thu nhận đa camera an toàn & đối chứng phiên:** Tích hợp hộp thoại chụp từ Webcam, Camera USB ngoài, chế độ song song hai camera (*Dual-Camera* có siêu dữ liệu tách cảm biến), Camera IP/IoT HTTP Snapshot có bảo vệ anti-SSRF, chụp chuỗi *Burst* 4–6 khung, đối chiếu mốc sạch cùng phiên hiệu lực 8 giờ và giám sát thư mục tự động (`ingest once` / `ingest watch` kèm nhật ký `custody.jsonl`).
4. **Thư viện giảng dạy thuần NumPy (`ipkit`) & phân hệ Tăng cường quan sát tách biệt:** Tự hiện thực hóa toàn bộ 17 mô-đun cốt lõi từ Chương 2 đến Chương 7 [1, 2] hoàn toàn bằng `NumPy` (cấm `cv2`/`scipy` trong `src/imageguard/ipkit/`) phục vụ đối chứng học thuật, chẩn đoán quang học camera và tăng cường xem thử (`unsharp`, `CLAHE`, `NLM`, `super_res` IBP [11], `cam_calibrate`, `freq_sharpen`, `NAFNet` [20]), bảo đảm nhánh tăng cường tách biệt hoàn toàn khỏi SQLite và kết luận pháp y.
5. **Kiến trúc tất định, an toàn dữ liệu và hợp đồng đầu ra chuẩn hóa:** Áp dụng cổng kiểm soát `safe_open()` chặn bom giải nén, tách lõi tính toán khỏi Qt (`Qt-free Engine`), quản lý toàn bộ tham số qua `configs/thresholds.yaml` có mã băm `thresholds_hash`, lưu trữ bền vững bằng SQLite WAL (7 mô hình ORM) cùng kho artifact tương đối, và cung cấp song song giao diện Desktop PySide6 lẫn CLI xuất JSON chuẩn hợp đồng.
6. **Kiểm định phần mềm & thực nghiệm đa chiều tích hợp kịch bản Face-Swap kiểm chứng:** Vận hành kiểm định tĩnh/động tự động (`verify_env.py`, `ruff`, `pytest`), thực nghiệm chính thức trên **CASIA-CMFD (103 cặp)** [15] và **Caught on Camera (716 ảnh test / 1.040 ảnh dev)** [17], đối chiếu số học FFT, nghiên cứu `modelforge` LaMa, nghiên cứu tăng cường cổ điển `N=24`, và tích hợp mô-đun gắn khuôn mặt Deepfake (`Face-Swap`) lên ảnh Webcam/USB thật ngay trong ứng dụng để kiểm chứng khép kín khả năng phát hiện khi trình diễn trước giảng viên.

## 1.3. Phạm vi, đối tượng nghiên cứu và ranh giới khoa học

- **Đối tượng xử lý:** Tệp ảnh tĩnh (JPEG, PNG lossless, BMP, TIFF, WebP) nằm trong giới hạn giải mã (`≤ 100 MB`, `≤ 80 MP`, cạnh $\in [64, 16.384]\text{ px}$) cùng khung hình thu nhận từ camera qua luồng `ingest/`. Với chế độ hai camera, hệ thống chỉ tách miền cảm biến khi tồn tại siêu dữ liệu tường minh `ImageGuard.CaptureLayout` (`dual_side_by_side` + `capture_split_x`), tuyệt đối không tự chia đôi các ảnh panorama thông thường. Hệ thống tập trung vào ảnh đơn (và burst ngắn 4–6 khung đo biến thiên tĩnh), **không phân tích luồng video liên tục hay nén H.264/HEVC**.
- **Ranh giới khoa học nghiêm ngặt (Scientific Boundary):**
  - Mọi đầu ra đều phản ánh **dấu hiệu nghi vấn kỹ thuật (`SUSPICIOUS_INDICATION`)**, **chưa ghi nhận dấu hiệu qua các phép đo đã chạy (`NO_INDICATION`)** hoặc **không đủ cơ sở kết luận (`INCONCLUSIVE`)**. Hệ thống **tuyệt đối không chứng minh một bức ảnh là giả hay xác thực ảnh nguyên bản**.
  - Mọi giá trị `score` bắt buộc gắn trường `score_definition` mô tả đơn vị vật lý/toán học; `score` **không phải xác suất Bayesian**.
  - Nhóm `AUX_METHODS` chỉ mang vai trò gợi ý khám phá (`tối đa INCONCLUSIVE`), không được phép tự nâng trạng thái tổng lên `SUSPICIOUS_INDICATION`.

## 1.4. Phân công công việc trong nhóm thực hiện

Đồ án do nhóm 3 sinh viên phối hợp triển khai theo tỷ lệ đóng góp đồng đều (~1/3 tổng khối lượng mỗi thành viên, tổng hợp 100%) như tóm tắt tại **Bảng 1.1**.

**Bảng 1.1: Phân công công việc chi tiết của nhóm 3 sinh viên thực hiện.**

| Mã số SV | Họ và tên | Tỷ lệ | Nhiệm vụ kỹ thuật và nội dung phụ trách chính |
| :---: | :--- | :---: | :--- |
| **24110054** | Nguyễn Tiến Sơn | **34%** | Thiết kế kiến trúc phân lớp (`core`, `services`, `storage`), cổng an toàn `safe_open()`, thuật toán `copy_move_keypoint` (`SIFT/ORB` + RANSAC 2 pha), `fusion.combine()`, CLI JSON contract, đóng gói và điều phối thực nghiệm CASIA / CoC. |
| **24110051** | Trần Thị Ngọc Quyên | **33%** | Hiện thực hóa `copy_move_block` (`Fridrich–Popescu`), bộ dò phụ trợ (`ela`, `noise`, `noise_local`, `freq`, `splicing`), đường ống 6 trụ cột `deepfake_cues`, thu nhận đa camera / Burst / SessionRef và biên soạn cơ sở lý thuyết, phân tích thực nghiệm. |
| **24110032** | Trương Gia Kiệt | **33%** | Xây dựng trọn bộ 17 mô-đun thuần NumPy `imageguard.ipkit` (Chương 2–7), phân hệ Tăng cường quan sát tách biệt (`cam_calibrate`, `freq_sharpen`, `super_res` IBP, `nafnet`), giao diện Desktop PySide6 (5 tab + 3 hộp thoại) và bộ kiểm thử hồi quy `pytest`. |

---

# PHẦN 2. CƠ SỞ LÝ THUYẾT DÙNG ĐỂ THỰC HIỆN PROJECT

## 2.1. Công cụ, ngôn ngữ lập trình, thư viện và môi trường vận hành

Hệ thống được phát triển bằng **Python (`>= 3.13`; kiểm chứng thực tế trên Python `3.14.2`)** với tổ chức mã nguồn phân rã thành **10 gói chức năng** gồm tổng cộng **137 tệp `.py` (`29.367` dòng mã LOC)** bên trong `src/imageguard/`, đi kèm **16 script đánh giá/vận hành** (`scripts/`) và **373 tệp kiểm thử tự động** (`tests/test_*.py`). Quy mô và thư viện nền tảng được thống kê tại **Bảng 2.1** và **Bảng 2.2**.

**Bảng 2.1: Danh mục công cụ, thư viện phần mềm và các mô hình ONNX tùy chọn (đính kèm SHA-256).**

| Thành phần / Thư viện | Phiên bản / Quy cách kiểm chứng | Vai trò chính trong hệ thống ImageGuard Forensics |
| :--- | :--- | :--- |
| **Python Runtime** | `3.14.2` (khai báo `>=3.13` trong `pyproject.toml`) | Ngôn ngữ triển khai toàn bộ lõi thuật toán, dịch vụ, thu nhận, lưu trữ, CLI và giao diện. |
| **OpenCV (`opencv-python`)** | `4.14.0` (kiểm chứng env & pytest) / `5.0.0` (khi đo benchmark) | Giải mã ảnh, `SIFT`/`ORB`, `BFMatcher`, `estimateAffine2D`, `boxFilter`, `medianBlur`, `Haar Cascade`, `YuNet`, `fastNlMeansDenoisingColored`. |
| **NumPy** | `2.5.4` (khai báo `>=2.0`) | Tính toán vector hóa cho `DCT-II` (`einsum`), `FFT 2D`, `MAD`, `lexsort`, và **toàn bộ 17 mô-đun thuần NumPy `ipkit`**. |
| **Pillow (`PIL`)** | `13.0.0` (khai báo `>=11.0`) | Thăm dò header ảnh trước decode (chống bom giải nén), trích xuất EXIF & chunk PNG `ImageGuard.CaptureLayout`. |
| **PySide6 (Qt 6)** | `6.12.0` (khai báo `>=6.10.1`) | Xây dựng ứng dụng Desktop 5 màn hình và 3 hộp thoại tương tác, quản lý worker bất đồng bộ qua `QThreadPool`. |
| **SQLAlchemy** | `2.1.6` (khai báo `>=2.0`) | Ánh xạ ORM 7 mô hình dữ liệu SQLite WAL (`SCHEMA_VERSION = 1`). |
| **PyYAML** | `6.0.3` (khai báo `>=6.0`) | Đọc tệp ngưỡng tập trung `configs/thresholds.yaml` và cấu hình giám sát thư mục `ingest`. |
| **ONNX Runtime** *(tùy chọn)* | `onnxruntime>=1.29` | Thực thi suy luận CPU cho mô hình ONNX (`CPUExecutionProvider`, tắt log thừa, chế độ tuần tự `ORT_SEQUENTIAL`). |
| **Ruff & Pytest** | Công cụ kiểm định phát triển | Kiểm tra chất lượng mã tĩnh (`ruff check`) và thực thi bộ 2.290+ bài test tự động (`pytest`). |

**Bảng 2.2: Thống kê quy mô cấu trúc mã nguồn `src/imageguard/` (137 tệp, 30.265 LOC).**

| Gói thành phần (`src/imageguard/`) | Số tệp `.py` | Số dòng mã (LOC) | Trách nhiệm kiến trúc chính |
| :--- | :---: | :---: | :--- |
| **`evaluation/`** | 24 | 7.653 | Sinh dữ liệu tổng hợp (`synthforge`, `modelforge`, `face_swap_demo`, `live_tamper_demo`), adapter CASIA/CoMoFoD, bộ đo R1–R5, nghiên cứu tăng cường & bootstrap. |
| **`ipkit/`** | 21 | 6.218 | Thư viện 17 mô-đun toán tử Xử lý ảnh thuần NumPy (không `cv2`) ánh xạ giáo trình Chương 2–7. |
| **`ui/`** | 22 | 5.528 | Giao diện Desktop PySide6 (5 màn hình `screens/`, hộp thoại camera & phòng trình diễn `widgets/`, luồng nền `workers.py`, lọc lỗi `error_redaction.py`). |
| **`forensics/`** | 35 | 5.804 | Lõi phát hiện giả mạo không Qt (`keypoint/`, `block/`, `auxiliary/`, `ml/`, `localize/`, `fusion.py`, `registry.py`). |
| **`ingest/`** | 9 | 2.421 | Thu nhận đa camera (kèm dò chi tiết & cảnh báo sáng), Burst 4–6 khung, Session Reference 8 giờ, kéo ảnh IP/IoT anti-SSRF, theo dõi thư mục & `CustodyLog`. |
| **`core/`** | 10 | 720 | Cổng an toàn `safe_open()`, cấu hình YAML snapshot, mô hình dữ liệu (`ForensicReport`, `AlgorithmResult`), enums, mã lỗi, giới hạn. |
| **`services/`** | 5 | 692 | Tầng điều phối `AnalysisService`, `HistoryService`, `ReportService`, `EvaluationService`. |
| **`storage/`** | 5 | 504 | SQLite WAL engine (`db.py`), 7 lớp ORM (`models.py`), `ArtifactStore` (đường dẫn tương đối) và repository. |
| **`enhancement/`** | 3 | 464 | Lớp điều phối tăng cường chỉ xem không Qt (`derive.py`) và bộ suy luận NAFNet ONNX (`nafnet.py`). |
| **Gốc (`cli.py`, `__main__.py`, `__init__.py`)** | 3 | 261 | Điểm vào thống nhất cho 4 lệnh con `gui`, `analyze`, `eval`, `ingest`. |
| **Tổng cộng** | **137** | **30.265** | Cộng thêm **16 script** trong `scripts/` (`4.536 LOC`) và **373 tệp** `test_*.py` trong `tests/` (`38.678 LOC`; tổng `375` tệp / `38.713 LOC`). |

Bên cạnh mã Python, hệ thống hỗ trợ **4 mô hình ONNX tùy chọn** đặt tại `models/` (bị loại khỏi kho Git, **tuyệt đối không tự tải qua mạng lúc chạy**, xác thực kích thước byte và mã băm **SHA-256** trước mọi phiên chạy; thiếu tệp trả `NOT_APPLICABLE`, sai hash báo `ERROR`):
1. **`face_detection_yunet_2023mar.onnx`** (`232.589 bytes`, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, giấy phép **MIT**, OpenCV Zoo [20]): Định vị hộp giới hạn khuôn mặt và 5 điểm mốc landmark; không trích vector định danh.
2. **`genconvit_ed_inference.onnx`** (`122.433.215 bytes` / `~117 MB`, SHA-256 `59605cda6b03322d1c2d892b4ba058d0a004b6c79b886fdbc2f420c897f7b9ae`, nguồn trọng số gốc **CC BY-NC 4.0 — phi thương mại** [16]): Phục vụ `deepfake_ml`, huấn luyện bởi Wodajo et al. (2025) trên DFDC / FaceForensics++ / Celeb-DF v2 / DeepfakeTIMIT.
3. **`coc_xception_screen_deepfake.onnx`** (`83.165.816 bytes` / `~79 MB`, SHA-256 `800dff109c5bbb165b9b0404e1e1207bc521ec75fc51926247cbae2abe271b1e`, giấy phép **CC BY-NC 4.0 — phi thương mại** [17]): Phục vụ `deepfake_screen`, chuyển từ `checkpoints/coc.pth` của *ScreenDeepfakeBench* chuyên cho deepfake quay lại từ màn hình.
4. **`deblurring_nafnet_2025may.onnx`** (`91.736.251 bytes`, SHA-256 `07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587`, giấy phép **MIT**, OpenCV Zoo [20]): Mạng khử mờ chỉ dùng trong Tab *Tăng cường (Chỉ xem)*.

*(Ngoài ra, nếu có tệp `lama_fp32.onnx` dung lượng `208.044.816 bytes` trong `models/`, mô hình này chỉ phục vụ sinh ảnh thử nghiệm tổng hợp trong `evaluation/modelforge.py`, không tham gia phát hiện giả mạo.)*

## 2.2. Nền tảng Xử lý ảnh số (Chương 2 – Chương 7)

Toàn bộ kiến thức lý thuyết môn **Xử lý ảnh số** [1, 2] được hệ thống hóa và ánh xạ trực tiếp thành **17 mô-đun thuần NumPy** trong gói `imageguard.ipkit`, làm cơ sở thuật toán cho cả nhánh chẩn đoán camera, tăng cường quan sát và sàng lọc dấu hiệu giả mạo (**Bảng 2.3**).

**Bảng 2.3: Ánh xạ nội dung bài giảng Xử lý ảnh (Chương 2 – Chương 7) sang thư viện `imageguard.ipkit` và ứng dụng thực tế.**

| Chương học | Nội dung lý thuyết trọng tâm [1, 2] | Mô-đun `ipkit` | Ứng dụng trực tiếp trong ImageGuard |
| :--- | :--- | :--- | :--- |
| **Chương 2** | Biến đổi cường độ điểm ($s = L-1-r$, log, gamma $cr^\gamma$, piecewise, bit-plane); Histogram (256-bin, CDF, *histogram equalization*, *histogram matching* theo tham chiếu, cân bằng cục bộ); Lọc không gian (tích chập 2D, lọc hộp, Gaussian, trung vị/min/max/midpoint, Laplacian sharpen, Unsharp Mask, High-Boost); Không gian màu (`BT.601`, `YCrCb`, `HSV`); Biến đổi hình học (`translate`, `scale`, `rotate`, `affine` ánh xạ ngược nội suy bilinear/nearest); Nhiễu (`salt_pepper`, `speckle`, `poisson`). | `intensity.py`, `histogram.py`, `spatial.py`, `color.py`, `geometry/`, `noise.py` | - Tiền xử lý và đồng bộ sáng hai camera qua `match_histogram`, `gamma_transform`, `contrast_stretch` trong `cam_calibrate`.<br>- Phân tích histogram tỉ lệ vùng tối ($<30$) & bão hòa sáng ($\ge 240$) trong chẩn đoán camera.<br>- Lọc `median_filter` và `highboost` nâng chi tiết trong `freq_sharpen` & `cam_calibrate`.<br>- Tạo nhiễu có kiểm soát phục vụ kiểm thử độ bền thuật toán. |
| **Chương 3** | Biến đổi Fourier rời rạc 2 chiều (`DFT/FFT` dịch tâm `fftshift`), Phổ biên độ logarit, Thiết kế bộ lọc thông thấp và thông cao (*Ideal*, *Butterworth* bậc $n$, *Gaussian*), Bộ lọc Laplacian miền tần số ($H(u,v) = -4\pi^2 D^2(u,v)$) và Khuếch đại tần số cao (*High-Boost*). | `frequency.py` | - Cơ sở toán học cho `FreqView` và Trụ cột 4 (`DeepfakeCues`) phân tích đỉnh tuần hoàn lưới *upsampling* & suy hao dải cao tần.<br>- Hàm `sharpen_frequency` thực thi trực tiếp bộ lọc thông cao Butterworth trong toán tử `freq_sharpen`. |
| **Chương 4** | Hình thái học ảnh xám và nhị phân: Phần tử cấu trúc (`rect`, `cross`, `ellipse`), Phép Co (`erode`), Giãn (`dilate`), Mở (`open_`), Đóng (`close_`), Gradient hình thái ($A \oplus B - A \ominus B$), Top-Hat ($A - (A \circ B)$); Thuật toán hình thái nhị phân (*Hit-or-Miss*, Trích biên $A \setminus (A \ominus B)$, Điền lỗ *region filling*, Thành phần liên thông 4/8, Bao lồi *convex hull*, Làm mảnh *thinning*, Khung xương Lantuejoul *skeleton*). | `morphology.py`, `morph_algos.py` | - Nối vùng và khử lỗ hổng mặt nạ sau `Copy-Move Keypoint` và `Block-DCT`.<br>- Trích biên hình thái (`boundary_extraction`) và phân tích thành phần liên thông (`connected_components`) trong Trụ cột 2 & Trụ cột 5 của `deepfake_cues`. |
| **Chương 5** | Phát hiện biên (`convolve2d`, đạo hàm bậc 1 `Sobel` / `Prewitt` / $|\nabla f|$, đạo hàm bậc 2 `Laplacian`), Phát hiện điểm/đường, Bộ dò biên đa giai đoạn **Canny**, Biến đổi **Hough** dò đường thẳng; Phân đoạn ảnh (Ngưỡng toàn cục tối ưu **Otsu** cực đại hóa phương sai giữa hai lớp $\sigma_B^2$, Phân ngưỡng thích nghi $O(HW)$ qua *Integral Image*, Ngưỡng lặp toàn cục, Lan tỏa vùng *Region Growing*, Phân cụm *K-Means*, *Watershed*). | `edges.py`, `threshold.py`, `segmentation.py` | - Chẩn đoán độ nét tiêu cự camera thời gian thực bằng `var(edges.laplacian)` và tách nền qua `threshold.otsu_threshold`.<br>- Dò biên Canny & đoạn thẳng ghép quanh mặt bằng `canny_edges` + `hough_lines` (Trụ cột 5).<br>- Phân đoạn vùng da mịn bất thường bằng ngưỡng Otsu (Trụ cột 2). |
| **Chương 6** | Trích xuất đặc trưng mô tả: Mô-men hình ảnh (thô, trung tâm, chuẩn hóa), **7 Bất biến mô-men Hu**, *Integral Image* (**SAT**) & đặc trưng *Haar-like*, **Local Binary Pattern (LBP/LBPH)** & khoảng cách histogram $\chi^2$, Bộ dò góc **Harris** ($R = \det M - k\cdot\mathrm{tr}(M)^2$), Vector mô tả **HOG** Dalal–Triggs, Phép chiếu giảm chiều **PCA** (SVD) và **Fisher LDA**. | `features_basic.py`, `features_harris.py`, `features_hog.py`, `features_projection.py` | - Kiểm chứng cặp hốc mắt đối xứng qua `SAT` trong định vị mặt fallback (Trụ cột 1).<br>- Đo suy giảm lỗ chân lông qua `lbph` & $\chi^2$ (Trụ cột 3 & đối chứng `SessionRef`).<br>- Đo bất đối xứng cấu trúc nửa mặt qua `hog_descriptor` & `hu_moments` (Trụ cột 6). |
| **Chương 7** | Nhận dạng mẫu và Phân lớp thuần NumPy: Bộ phân lớp *Minimum Distance*, *k-NN*, **LinearSVM / OneVsRestSVM** (hạ gradient hinge loss + L2), Mạng **MLP** lan truyền ngược, Khối tầng nền tảng CNN (`conv2d_valid`, `relu`, `max_pool2d`, `flatten`, `softmax`) và độ đo `accuracy_score`, `confusion_matrix`. | `classifiers.py` | - Nền tảng thực hành đầy đủ các mô hình nhận dạng mẫu của môn học hoàn toàn không phụ thuộc thư viện ML ngoài.<br>- Làm cơ sở thiết kế đối chứng với bộ phân loại hồi quy Logistic DIP 13 đặc trưng (`deepfake_model.py`). |

## 2.3. Cơ sở lý thuyết các phương pháp pháp y ảnh, khôi phục và sàng lọc AI

### 2.3.1. Cơ sở phát hiện sao chép nội ảnh (Copy-Move Forgery Detection)

Copy-Move Forgery xảy ra khi một vùng từ chính ảnh $I$ bị sao chép và dán sang vùng khác trên cùng ảnh $I$, thường đi kèm biến đổi affine (xoay, co giãn), làm mờ biên hoặc tái nén JPEG nhằm che giấu thao tác. Hệ thống khai thác hai biểu diễn toán học bổ trợ nhau:

- **Biểu diễn thưa bất biến hình học — Keypoint SIFT + Lowe Ratio Test + RANSAC Affine [3, 4]:**
  Thuật toán SIFT dựng kim tự tháp không gian tỉ lệ Gaussian $L(x,y,\sigma) = G(x,y,\sigma) * I(x,y)$ và xác định các điểm cực trị không gian – tỉ lệ qua toán tử **Difference of Gaussians (DoG)** xấp xỉ $\sigma^2 \nabla^2 G$:
  $$D(x,y,\sigma) = \big(G(x,y,k\sigma) - G(x,y,\sigma)\big) * I(x,y) = L(x,y,k\sigma) - L(x,y,\sigma)$$
  Mỗi keypoint được loại bỏ các điểm tương phản thấp hoặc nằm trên biên mảnh bằng phân tích ma trận Hessian $2\times 2$, gán hướng chính từ histogram hướng gradient cục bộ, và mô tả thành **vector đặc trưng 128 chiều** (lưới $4\times 4$ ô $\times$ 8 hướng gradient chuẩn hóa L2). Descriptor này bất biến trước phép tịnh tiến, xoay, đổi tỉ lệ và biến đổi độ sáng tuyến tính. Khi tự so khớp (*self-matching*) $N$ vector trong cùng ảnh qua tìm kiếm $k=3$ láng giềng gần nhất và bỏ qua điểm tự khớp (`queryIdx == trainIdx`), **kiểm định tỉ lệ Lowe (2004)** [3] chỉ giữ các cặp thỏa mãn:
  $$\frac{\|\mathbf{d}_1\|_2}{\|\mathbf{d}_2\|_2} < \rho \quad (\rho = 0{,}8)$$
  Với kết cấu tự nhiên có tính lặp (như hàng gạch, lá cây), láng giềng thứ nhất $\mathbf{d}_1$ và láng giềng thứ hai $\mathbf{d}_2$ đều có khoảng cách gần bằng nhau nên $\frac{\|\mathbf{d}_1\|_2}{\|\mathbf{d}_2\|_2} \approx 1 \ge \rho$ và bị triệt tiêu ngay lập tức. Cuối cùng, **RANSAC** [4] ước lượng mô hình biến đổi affine 2D (ma trận $2\times 3$ gồm 6 bậc tự do, đòi hỏi ít nhất 3 cặp không thẳng hàng):
  $$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}, \quad \|\mathbf{x}'_i - (\mathbf{A}\mathbf{x}_i + \mathbf{t})\|_2 < \varepsilon \quad (\varepsilon = 3{,}0\text{ px})$$
  Số vòng lặp lý thuyết để bảo đảm xác suất thành công $p=0{,}99$ với tỷ lệ điểm đúng $w$ và $n=3$ mẫu tối thiểu tuân theo công thức tham chiếu $N = \frac{\ln(1-p)}{\ln(1-w^n)}$.

- **Biểu diễn dày đặc miền tần số — Block-DCT (Fridrich & Popescu) [5, 6]:**
  Với những vùng ít chi tiết góc cạnh (mảng tường, mặt đường, vùng bóng đổ mịn), SIFT gần như không phát hiện keypoint. Phương pháp Block-DCT chia ảnh xám $H\times W$ thành $N_b = (H-B+1)(W-B+1)$ khối chồng lấn kích thước $B\times B$ ($B=16$, bước nhảy $1\text{ px}$). Mỗi khối $\mathbf{B}_{r,c}$ trải qua phép biến đổi cosin rời rạc hai chiều (**DCT-II trực giao**, $\mathbf{F} = \mathbf{D}\mathbf{B}_{r,c}\mathbf{D}^T$):
  $$F(u,v) = \alpha(u)\alpha(v)\sum_{x=0}^{B-1}\sum_{y=0}^{B-1} f(x,y)\cos\!\left[\frac{(2x+1)u\pi}{2B}\right]\cos\!\left[\frac{(2y+1)v\pi}{2B}\right]$$
  trong đó $\alpha(u) = \sqrt{1/B}$ khi $u=0$ và $\alpha(u) = \sqrt{2/B}$ khi $u > 0$. Năng lượng ảnh tập trung tại các tần số thấp (góc trên-trái ma trận $\mathbf{F}$). Hệ thống lượng tử hóa các hệ số theo hàm tăng tuyến tính với tổng tần số $Q(u,v) = 1 + \frac{u+v}{4}$ và trích $K=24$ hệ số đầu tiên theo đường quét **zigzag**:
  $$F_q(u,v) = \mathrm{round}\!\left(\frac{F(u,v)}{1 + (u+v)/4}\right)$$
  Việc lượng tử hóa đóng vai trò làm mượt có chủ đích để hai khối giống nhau sau nén JPEG hoặc nhiễu nhẹ vẫn rơi vào cùng giá trị nguyên. Sau đó, tập hợp các khối có $\sigma_b \ge \varepsilon_{\text{flat}} = 5{,}0$ được **sắp xếp từ điển (*lexicographic sort*)** với độ phức tạp $O(N_b \log N_b)$ thay vì $O(N_b^2)$, giúp các khối giống nhau nằm kề cận nhau để lọc bằng bỏ phiếu vector dịch chuyển $(\Delta y, \Delta x)$.

### 2.3.2. Phân tích sai số nén (ELA), Nhiễu phần dư, LBP, FFT, Canny–Hough và HOG/Hu

- **Error Level Analysis (ELA) [7]:** Dựa trên tính chất lượng tử hóa mất thông tin của chuẩn JPEG. Nếu nén lại ảnh ở mức chất lượng biết trước $q$, vùng ảnh có cùng lịch sử nén cũ sẽ xuất hiện sai khác điểm ảnh nhỏ hơn và ổn định hơn so với vùng mới chèn từ nguồn khác hoặc chưa từng nén JPEG. Hệ thống tính sai khác $\mathrm{ELA}(x,y) = \max_{q \in \{75, 85, 90, 95\}} |I(x,y) - R_q(I)(x,y)| \times 15$. Vì biên sắc tự nhiên cũng gây sai khác cao và thao tác lưu lại ảnh qua mạng xã hội làm triệt tiêu tín hiệu, ELA chỉ được xếp vào nhóm khám phá phụ trợ.
- **Thống kê nhiễu phần dư cảm biến & Bộ lọc 2 tầng (`MAD`):** Tách thành phần nhiễu cao tần bằng phần dư trung vị $r(x,y) = I(x,y) - \mathrm{median}_k(I)(x,y)$ ($k=5$). Trên từng khối $16\times 16$, độ lệch chuẩn phần dư $\sigma_b$ phản ánh cường độ nhiễu hạt cảm biến. Khác với kỳ vọng và độ lệch chuẩn cổ điển dễ bị phá vỡ bởi ngoại lai mạnh, **MAD** (*Median Absolute Deviation*) cung cấp ước lượng quy mô chuẩn hóa Gauss ($\Phi^{-1}(3/4) \approx 0{,}6745$, suy ra hệ số tỉ lệ $1/0{,}6745 \approx 1{,}4826$):
  $$\mathrm{MAD}(\sigma) = \mathrm{med}\big(|\sigma_b - \mathrm{med}(\sigma)|\big), \qquad z_b = \frac{|\sigma_b - \mathrm{med}_{5\times 5}(\sigma)|}{1{,}4826 \cdot \mathrm{MAD}_{5\times 5}(\sigma)}$$
  Khi thuật toán tô vá AI tạo sinh (*generative inpainting*) điền vào vùng bị xóa, vùng mới sinh thường trơn láng hơn nền camera thực, khiến $\sigma_{\text{roi}} \ll \sigma_{\text{bg}}$ và làm nhảy vọt chỉ số bất liên tục $z_b$ tại vòng biên ghép (*seam-ring*).
- **Local Binary Pattern (LBP) & khoảng cách histogram $\chi^2$ [8]:** Với mỗi điểm ảnh trung tâm $g_c$ và 8 điểm lân cận quanh ô $3\times 3$, mã kết cấu LBP 8 bit là:
  $$\mathrm{LBP}_8(x_c, y_c) = \sum_{p=0}^{7} s(g_p - g_c)\,2^p, \qquad s(u) = \begin{cases} 1, & u \ge 0 \\ 0, & u < 0 \end{cases}$$
  Sự suy giảm vi cấu trúc da/lỗ chân lông trên mặt nghi vấn so với nền đối chiếu được đo bằng khoảng cách Chi-bình phương trên histogram 16 bin chuẩn hóa:
  $$\chi^2(H_{\text{in}}, H_{\text{out}}) = \frac{1}{2}\sum_{i=0}^{15} \frac{\big(H_{\text{in}}(i) - H_{\text{out}}(i)\big)^2}{H_{\text{in}}(i) + H_{\text{out}}(i) + \epsilon}$$
- **Phổ 2D FFT, chuẩn hóa năng lượng đỉnh & độ suy hao hướng tâm:** Với ảnh vùng mặt $I_{\text{roi}}$ đã trừ trung bình và nhân với **cửa sổ Hann 2 chiều** $W(x,y) = w_H(x)w_H(y)$ (giảm hiệu ứng rò rỉ phổ chữ thập do biên rời rạc không tuần hoàn), phổ công suất là $P(u,v) = |\mathcal{F}\{W \cdot (I_{\text{roi}} - \bar{I}_{\text{roi}})\}(u,v)|^2$. Thay vì đếm tỉ lệ năng lượng trên số bin cố định (dễ thổi phồng điểm sai trên ROI nhỏ $32\times 32$ và bỏ sót lưới trên ROI lớn $256\times 256$), hệ thống đo tổng năng lượng dải cao tần chia cho phân bố **top $q=1\%$ bin lớn nhất** và chuẩn hóa theo công thức tham chiếu lý tưởng của phân phối mũ nhiễu trắng phức ($1 - \ln q$).
- **Biên ghép Canny–Hough [13, 14] & Đối xứng HOG / 7 Bất biến Hu [9, 10]:** Trích biên hình thái học $E_{\text{morph}} = A \setminus (A \ominus B)$ kết hợp biên gradient đa bước **Canny** ($T_{\text{low}}=20, T_{\text{high}}=60$) quanh vành 22% viền mặt rồi áp dụng **Hough Transform** $\rho = x\cos\theta + y\sin\theta$ nhằm bắt các đoạn biên thẳng gần ngang hoặc dọc ($\pm 12^\circ$). Trong khi đó, bất đối xứng chiếu sáng/biến dạng hai nửa khuôn mặt trái–phải được định lượng qua khoảng cách vector **HOG** ($8\times 8$, 9 bin) và 7 bất biến mô-men **Hu** ($I_1 \dots I_7$ dưới biến đổi $\mathrm{sign}(I_m)\log_{10}|I_m|$).

### 2.3.3. Cơ sở khôi phục ảnh, siêu phân giải IBP và các mạng đối chứng Deepfake (ONNX)

- **Wiener Deconvolution & Richardson–Lucy:** Theo mô hình suy giảm tuyến tính bất biến dịch chuyển $g(x,y) = (h * f)(x,y) + \eta(x,y)$, lọc Wiener trong miền tần số tối thiểu hóa sai số bình phương kỳ vọng MSE:
  $$\hat{F}(u,v) = \frac{H^*(u,v)}{|H(u,v)|^2 + \mathrm{NSR}}\, G(u,v)$$
  còn giải thuật lặp phi tuyến cực đại khả năng **Richardson–Lucy** cập nhật ảnh khôi phục không âm dưới giả định nhiễu Poisson:
  $$f^{(t+1)}(x,y) = f^{(t)}(x,y) \cdot \left[ h(-x,-y) * \frac{g(x,y)}{(h * f^{(t)})(x,y)} \right]$$
- **Siêu phân giải cổ điển Iterative Back-Projection (IBP) [11]:** Bắt đầu từ ước lượng nội suy Bicubic tại độ phân giải cao $\mathbf{H}^{(0)} = \uparrow_s^{\text{Bicubic}}(\mathbf{I}_{\text{LR}})$ ($s \in \{2,3,4\}$), mỗi vòng lặp $t$ mô phỏng suy giảm quang học bằng làm mờ Gaussian ($\sigma = 0{,}45 s$, kích thước nhân $2s+1$) rồi lấy mẫu xuống $\downarrow_s^{\text{AREA}}$, tính sai số chiếu ngược và hiệu chỉnh cộng dồn:
  $$\mathbf{e}^{(t)} = \mathbf{I}_{\text{LR}} - \downarrow_s^{\text{AREA}}\!\big(G_\sigma * \mathbf{H}^{(t)}\big), \qquad \mathbf{H}^{(t+1)} = \mathbf{H}^{(t)} + \alpha \cdot \uparrow_s^{\text{Bicubic}}(\mathbf{e}^{(t)})$$
  Cuối cùng, kết quả được đưa về đúng lưới $(H,W)$ bằng nội suy **Lanczos4** ($\mathbf{R} = \downarrow_s^{\text{Lanczos4}}(\mathbf{H}^{(T)})$) và trích chi tiết cao tần: $\mathbf{I}_{\text{out}} = \mathrm{clip}(\mathbf{I}_{\text{LR}} + \alpha \cdot (\mathbf{R} - G_{3\times 3, \sigma=0.8} * \mathbf{I}_{\text{LR}}), 0, 255)$. Thiết kế này giúp ảnh đầu ra đồng bộ từng pixel với ảnh nguồn để người dùng kéo thanh trượt hòa trộn 0–100% và đối chiếu PSNR/SSIM trực tiếp mà **tuyệt đối không làm giả mạo kết luận pháp y**.
- **Độ đo PSNR & SSIM [12]:** Đo chất lượng toàn cục sau lọc/khôi phục trên ảnh đồng kích thước:
  $$\mathrm{PSNR} = 10\log_{10}\!\left(\frac{255^2}{\mathrm{MSE}}\right), \qquad \mathrm{SSIM}(x,y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
  với $C_1=(0{,}01 \cdot 255)^2$, $C_2=(0{,}03 \cdot 255)^2$ tính bằng cửa sổ Gaussian $11\times 11$ ($\sigma=1{,}5$).
- **Mạng đối chứng GenConViT-ED [16] và CoC Xception [17]:**
  - *GenConViT-ED (`deepfake_ml`):* Nhận khung crop vùng mặt chặt từ YuNet, thu phóng về $224\times 224$ (`INTER_AREA`), chuyển `BGR → RGB`, chuẩn hóa ImageNet ($\mu=[0{,}485; 0{,}456; 0{,}406]$, $\sigma=[0{,}229; 0{,}224; 0{,}225]$) và đưa vào mạng ONNX thu 2 logits `[fake, real]`, áp dụng `sigmoid` để tính tỷ lệ $s_{\text{fake}} / (s_{\text{fake}} + s_{\text{real}})$.
  - *CoC Xception (`deepfake_screen`):* Dùng 5 điểm mốc *landmark* từ `YuNet` (hai mắt, mũi, hai khóe miệng) ước lượng ma trận tương đồng `cv2.estimateAffinePartial2D` ánh xạ về tọa độ chuẩn DeepfakeBench [18] kích thước $299\times 299$ BGR (scale margin $1{,}3$), chuẩn hóa đối xứng $(x/255 - 0{,}5)/0{,}5 \in [-1, 1]$ và lấy $\mathrm{softmax}(\text{logits})_1$. Nếu không đủ 5 landmark hoặc ước lượng affine suy biến, phương pháp chủ động trả không khả dụng chứ không hạ cấp về crop vuông sai miền.

---

# PHẦN 3. PHÂN TÍCH, THIẾT KẾ GIẢI PHÁP

## 3.1. Kiến trúc phân lớp và năm bất biến thiết kế

**ImageGuard Forensics** được tổ chức theo mô hình phân lớp đơn hướng từ giao diện xuống dịch vụ, lõi thuật toán và tầng dữ liệu nền (**Hình 3.1**). Mọi quyết định cấu trúc đều tuân thủ **năm nguyên tắc bất biến** đã được khóa bằng kiểm thử kiến trúc tự động:

1. **Động cơ tính toán hoàn toàn độc lập với Qt (*Engine Qt-free*):** Toàn bộ 8 gói nghiệp vụ (`core/`, `forensics/`, `services/`, `storage/`, `enhancement/`, `ingest/`, `ipkit/`, `evaluation/`) tuyệt đối không được phép `import PySide6`. Nguyên tắc này bảo đảm cùng một pipeline chạy y hệt trên máy chủ CLI *headless*, trong các batch đánh giá đa luồng và trong giao diện Desktop.
2. **Luồng giao diện sở hữu widget (*GUI Thread Ownership*):** Các worker chạy nền trên `QThreadPool` (được khóa giới hạn `maxThreadCount = 1` ở màn hình Phân tích và Tăng cường nhằm tránh xung đột cấp phát RAM khi OpenCV/ONNX mở nhiều luồng nội bộ) chỉ giao tiếp với luồng chính qua `Qt Signal` mang đối tượng kết quả `ForensicReport` / `ErrorResult` và ảnh `QImage.copy()` độc lập vùng nhớ.
3. **Tập trung cấu hình 100% trong `configs/thresholds.yaml`:** Cấm viết cứng tham số quyết định trong mã Python. Mọi mục trong YAML ghi rõ `{value, unit, source, range}`, được nạp thành `ThresholdSet` bất biến và tạo chữ ký SHA-256 rút gọn (`snapshot_hash()`, hiện hành `v0.2`: `086d677875f41da0`; đợt nền `v0.1`: `28ba982b7ffcbb4a`) gắn vào từng bản ghi để truy vết chính xác bộ ngưỡng đã chạy.
4. **Không phóng đại kết luận (*Anti-Overclaim & Isolation*):** Bộ quy tắc hợp nhất `fusion.combine()` bảo đảm `AUX_METHODS` tối đa trả `INCONCLUSIVE`; phân hệ `enhancement/` (Tab Tăng cường) và `ipkit/` bị cô lập hoàn toàn khỏi lịch sử SQLite và kết luận pháp y.
5. **Đường dẫn tương đối & Ẩn thông tin hệ thống (*Relative Paths & Redaction*):** CSDL SQLite chỉ lưu `basename` và đường dẫn tương đối tính từ `artifacts_root`; ngoại lệ hiển thị trên GUI đi qua bộ lọc `error_redaction.py` nhằm loại bỏ tên thư mục cá nhân trên máy người dùng.

![Hình 3.1: Kiến trúc phân lớp hệ thống ImageGuard Forensics gồm bốn tầng chính và năm phân hệ hỗ trợ.](figures/v2/fig_01_layer_architecture.png)

## 3.2. Luồng dữ liệu từ `safe_open()` đến hợp nhất 5 trạng thái (`fusion.combine`)

Một phiên phân tích đơn lẻ khởi phát từ `AnalysisService.analyze(AnalysisRequest)` theo trình tự tường minh tại **Hình 3.2**: nhận yêu cầu → kiểm soát đầu vào `safe_open()` → tải danh sách `Method` từ `registry.py` (tái sử dụng kết quả YuNet/ONNX trong phiên nếu cùng chạy nhiều mô hình ML/Ensemble) → tính `audit_exif()` → chạy tuần tự từng phương pháp có hỗ trợ cờ hủy hợp tác (`threading.Event`) và `progress_cb` → hợp nhất qua `fusion.combine()` → lưu SQLite WAL và `ArtifactStore` nguyên tử.

![Hình 3.2: Luồng dữ liệu đầu cuối từ thu nhận đa nguồn, kiểm soát safe_open, nhánh Conclusive/AUX đến bộ hợp nhất fusion.combine năm trạng thái và nhánh Tăng cường tách biệt.](figures/v2/fig_02_data_flow.png)

### 3.2.1. Cổng kiểm soát an toàn đầu vào `safe_open()`

Hàm `safe_open(path, cfg)` tại `src/imageguard/core/io.py` đóng vai trò tường lửa dữ liệu áp dụng chiến lược **kiểm tra "fail-fast" từ chi phí thấp tới chi phí cao** (**Bảng 3.1**), ngăn chặn hoàn toàn tình trạng treo ứng dụng hoặc tràn RAM khi gặp tệp giả mạo định dạng hay *decompression bomb*.

**Bảng 3.1: Bộ quy trình kiểm soát an toàn đầu vào `safe_open()` theo thứ tự fail-fast và các mã lỗi chuẩn `ErrorCode`.**

| Bước kiểm tra | Cơ chế kỹ thuật (`core/io.py`) | Ngưỡng đóng băng (`thresholds.yaml` / `limits.py`) | Mã lỗi trả về nếu vi phạm (`ErrorCode`) |
| :---: | :--- | :--- | :--- |
| **1. Tồn tại & Kiểm đường dẫn** | Kiểm tra tồn tại tệp thực `is_file()`; riêng `FolderIngestor` chặn symlink/junction (`_entry_is_link`) trước khi đẩy vào pipeline | Đường dẫn hợp lệ, không theo symlink khi quét thư mục | `PATH_INVALID`, `FILE_UNREADABLE` |
| **2. Kiểm tra dung lượng đĩa** | Đọc `stat().st_size` trước khi đọc nội dung byte vào RAM | `max_file_bytes = 104.857.600 bytes` (100 MB) | `FILE_TOO_LARGE` |
| **3. Nhận diện Magic Bytes** | Đọc chữ ký nhị phân đầu tệp (JPEG `FF D8`, PNG `89 50 4E 47`, BMP, TIFF, WebP `RIFF...WEBP`) | Bỏ qua phần mở rộng tên tệp giả mạo | `UNSUPPORTED_FORMAT` |
| **4. Thăm dò Header kích thước** | Mở luồng qua `PIL.Image.open()` đọc `(W, H)` chưa giải mã pixel | `max_pixels = 80.000.000 px`; `MAX_DECODE_SIDE = 16.384 px`; `min_side = 64 px` | `TOO_MANY_PIXELS`, `IMAGE_TOO_SMALL`, `DECODE_FAILED` |
| **5. Giải mã, EXIF & SHA-256** | Giải mã BGR `uint8`, xoay đúng hướng EXIF Tag 274 (`exif_transpose`), tính `sha256` trên raw bytes gốc (và đối chiếu `expected_image_sha256` nếu có từ `ingest`) | Tạo `work_max_side = 2048 px` / `aux_max_side = 4096 px` theo nhu cầu từng method | `DECODE_FAILED`, `HASH_MISMATCH` |
| **6. Đọc bố cục đa camera** | Trích PNG text chunk `ImageGuard.CaptureLayout` | Chỉ kích hoạt tách miền khi khai báo `dual_side_by_side` + `capture_split_x` hợp lệ | Bỏ qua nếu ảnh thường hoặc thiếu metadata |

### 3.2.2. Hợp đồng 5 trạng thái `Verdict` và quy tắc hợp nhất `fusion.combine()`

Hệ thống tuyệt đối không dùng ngưỡng mờ kiểu hộp đen hay lấy trung bình điểm thô giữa các phương pháp khác đơn vị (ví dụ số cặp SIFT so với diện tích Block-DCT hay tỉ lệ giao Splicing). Thay vào đó, hàm `fusion.combine(results, requested_methods)` (`src/imageguard/forensics/fusion.py`) thực thi chính xác 5 bước luật tất định trong **Bảng 3.2**, kèm tách riêng nhánh `screening_stack` cho bộ 3 sàng lọc Deepfake tự động.

**Bảng 3.2: Hợp đồng 5 trạng thái `Verdict` và quy tắc hợp nhất định lượng trong `fusion.combine()`.**

| Bước xét luật | Trạng thái (`Verdict`) / Nhãn giao diện | Điều kiện kích hoạt chính xác trong `fusion.py` | Ràng buộc và ngoại lệ thiết kế |
| :---: | :--- | :--- | :--- |
| **Bước 1** | `NOT_APPLICABLE` *(Không áp dụng)* | Phương pháp không áp dụng được cho tệp đầu vào (ví dụ: `ELA` trên ảnh PNG; `ONNX` khi thiếu tệp trọng số hoặc trên ảnh hai camera) | Bị loại khỏi tập `usable` trước khi tổng hợp; không làm hỏng trạng thái các method còn lại |
| **Bước 2** | `ERROR` *(Lỗi nội bộ)* | Ngoại lệ runtime cô lập trong một method hoặc tệp ONNX không khớp SHA-256 đã ghim | Tách khỏi `usable`, đưa cảnh báo chuẩn hóa vào `limitations[]` để pipeline tiếp tục chạy an toàn |
| **Bước 3** | `SUSPICIOUS_INDICATION` *(Có dấu hiệu nghi vấn)* | Có **ít nhất 1 detector thuộc nhóm Conclusive** (`copy_move_keypoint`, `copy_move_block`, `deepfake_ml`, `deepfake_screen`, `deepfake_ensemble`) trả `SUSPICIOUS_INDICATION` | Nhóm `AUX_METHODS` (`ela`, `exif_audit`, `noise_inconsistency`, `noise_local`, `frequency_analysis`, `splicing_cues`, `deepfake_cues`) bị **cấm tuyệt đối** trả trạng thái này |
| **Bước 4** | `NO_INDICATION` *(Không đủ bằng chứng nghi vấn)* | Tập `usable` có $\ge 1$ phương pháp và **100% phương pháp `usable`** trả `NO_INDICATION` | Chỉ có nghĩa chưa phát hiện bất thường theo ngưỡng đã cấu hình; không khẳng định ảnh nguyên bản |
| **Bước 5** | `INCONCLUSIVE` *(Không đủ cơ sở kết luận)* | Mọi trường hợp còn lại (tập `usable` rỗng hoặc chưa có detector Conclusive nào gắn cờ nhưng có $\ge 1$ phương pháp trả `INCONCLUSIVE`) | Nếu có $\ge 2$ phương pháp trong `AUX_METHODS` cùng trả `INCONCLUSIVE`, gắn thêm cờ cảnh báo `aux_corroboration` nhắc người thẩm định xem xét kỹ hơn |

## 3.3. Thiết kế chi tiết hai thuật toán phát hiện Copy-Move chủ đạo

Hai thuật toán Copy-Move được thiết kế song song theo sơ đồ khối tại **Hình 3.3** nhằm khắc phục điểm mù bổ sung nhau giữa miền không gian đặc trưng thưa và miền tần số dày đặc.

![Hình 3.3: Sơ đồ khối chi tiết hai thuật toán phát hiện Copy-Move chủ đạo: nhánh Keypoint (SIFT/ORB + RANSAC 2 pha) và nhánh Block-DCT (Fridrich–Popescu).](figures/v2/fig_03_copymove_pipelines.png)

### 3.3.1. Nhánh `copy_move_keypoint` (`src/imageguard/forensics/keypoint/`)

1. **Tiền xử lý (`pipeline.py`):** Chuyển ảnh sang xám, thu nhỏ bảo toàn tỉ lệ nếu cạnh dài vượt `work_max_side = 2048 px` và lưu hệ số thu phóng `scale` để chiếu ngược mặt nạ về tọa độ gốc.
2. **Trích xuất điểm đặc trưng & Cổng texture (`detectors.py`):** Trích `SIFT` 128 chiều (bản nền `v0.1` đặt `nfeatures = 0`; bản `v0.2` đặt **`nfeatures = 8000`** để khống chế bùng nổ điểm trên ảnh 2048 px; tự chuyển sang `ORB` chỉ khi thiếu SIFT). Nếu tổng số điểm $N_{\text{kp}} < k_{\min} = 50$, thuật toán kết luận thiếu kết cấu và dừng sớm với `INCONCLUSIVE`.
3. **Tự so khớp & Chuẩn hóa bán phẳng trục chi phối (`matchers.py`):** Dùng chunked `cv2.BFMatcher(norm).knnMatch(..., k=3)` bỏ chính nó (`queryIdx != trainIdx`, hỗ trợ dừng theo `cancel` giữa các chunk và giữ chính xác số học ở norm lớn), kiểm định Lowe Ratio Test $d_1 / d_2 < 0{,}8$ [3] và loại cặp quá gần $\|\mathbf{p}_j - \mathbf{p}_i\|_2 < 20\text{ px}$. Khi khử trùng lặp cặp đối xứng $(i, j) \leftrightarrow (j, i)$, bản `v0.2` căn theo **trục dịch chuyển chi phối** ($\Delta y > 0$ nếu chuyển dịch dọc chiếm ưu thế, ngược lại $\Delta x > 0$) để tránh xẻ đôi tập điểm khi copy theo phương dọc hoặc xoay.
4. **Xác minh hình học 2 pha (`geo_verify.py`):**
   - *Pha 1 (Global Affine RANSAC):* Chạy `cv2.estimateAffine2D(dst, src, method=cv2.RANSAC, ransacReprojThreshold=3.0)` yêu cầu tối thiểu `min_cluster = 3` inliers để bắt vùng sao chép tổng quát (có cả xoay và phóng đại/thu nhỏ); từ bản `v0.2`, kiểm tra thêm điều kiện kỳ dị SVD (`0.20 <= s2 <= s1 <= 5.0`, `s2/s1 >= 0.25`, `|det| >= 0.04`) và chặn suy biến điểm trụ (*hub-collapse span guard* từ 3 inliers).
   - *Pha 2 (Displacement Clustering trên tập phần dư Outliers):* Gom cụm tham lam các cặp ngoại lai còn sót lại theo khoảng cách vector dịch chuyển $(\Delta x, \Delta y)$ với bán kính dung sai $\mathrm{tol} = \max(3\varepsilon, 8{,}0) = 9{,}0\text{ px}$; mỗi cụm có $\ge 3$ cặp được chạy `estimateAffine2D` độc lập (kèm lọc SVD/hub tương tự) nhằm bắt thêm nhiều vùng sao chép tịnh tiến rời rạc trên cùng một ảnh. Ngoài ra, nếu ảnh mang bố cục `dual_side_by_side`, `analyze_dual_isolated()` bắt buộc tách đôi hai cảm biến tại `capture_split_x` để cấm so khớp chéo (trả `INCONCLUSIVE` an toàn nếu `split_x` quá hẹp).
5. **Dựng mặt nạ liên kết & Quy tắc texture lặp (`mask_builder.py`):** Tại cả hai đầu nguồn và đích của mỗi cặp đã xác minh, vẽ đốm Gaussian có $\sigma = \max(\text{kp.size}/2, 8{,}0)$ trong bán kính $r = \lfloor 2\sigma \rfloor$, chuẩn hóa bản đồ mật độ về $[0, 1]$, cắt ngưỡng `heat > 0.25` và nối vùng bằng phép đóng hình thái `MORPH_CLOSE` với kernel vuông cạnh $k = \max(5, \min(H, W)//40) \mid 1$. Để chống dương tính giả kinh điển trên tường gạch/rừng cây lặp tự nhiên, nếu diện tích mặt nạ vượt **50% ảnh**, thuật toán tự động hạ kết luận về `INCONCLUSIVE`. Ngược lại: `n_verified ≥ 10` $\rightarrow$ `SUSPICIOUS_INDICATION`; `[4, 10)` $\rightarrow$ `INCONCLUSIVE`; `< 4` $\rightarrow$ `NO_INDICATION`.

![Hình 3.4: Kết quả chạy thử nghiệm đường ống Copy-Move Keypoint (SIFT) trên ảnh tổng hợp (seed 20261112): ảnh gốc, ảnh bị chỉnh, cặp điểm xác minh và mặt nạ phủ hợp nhất.](figures/v2/fig_16_copymove_keypoint_grid.png)

### 3.3.2. Nhánh `copy_move_block` (`src/imageguard/forensics/block/`)

1. **Giới hạn kích thước riêng (`block.max_side = 768 px`):** Số lượng khối trượt chồng lấn là $N_b = (H - 15)(W - 15)$; nếu giữ ở 2048 px sẽ tạo $>4{,}1$ triệu khối, tiêu tốn hàng gigabyte cho ma trận 24 chiều. Cạnh làm việc được khóa tại $768\text{ px}$ ($\le 567.009$ khối).
2. **Lọc khối phẳng nhanh qua `boxFilter` (`dct_blocks.py`):** Tính song song độ lệch chuẩn $\sigma_b = \sqrt{\max(0, E[x^2] - E[x]^2)}$ bằng hai lần gọi `cv2.boxFilter(..., anchor=(0,0))`, loại toàn bộ khối có $\sigma_b < 5{,}0$ trước khi biến đổi DCT [5]. Nếu không còn khối nào đạt ngưỡng, trả `INCONCLUSIVE`.
3. **Biến đổi DCT-II vectorized & Lượng tử hóa:** Tạo ma trận cơ sở trực giao $\mathbf{D}$ kích thước $16\times 16$, tính DCT-II cho từng hàng khối qua phép nhân ten-xơ `np.einsum("ux,cxy,vy->cuv", D, blocks, D)`, lấy $K=24$ hệ số zigzag đầu chia bảng lượng tử $Q(u,v) = 1 + (u+v)/4$ rồi làm tròn `np.rint` thành số nguyên `int32`.
4. **Sắp xếp từ điển & Bỏ phiếu vector dịch (`voting.py`):** Sắp xếp mảng đặc trưng bằng `np.lexsort(feats.T[::-1])` ($O(N_b \log N_b)$), đối chiếu với `n_neighbors = 10` hàng xóm kề cận thỏa mãn $\|\mathbf{f}_i - \mathbf{f}_j\|_2 \le 0{,}95\sqrt{24}$ và khoảng cách không gian $\ge 32\text{ px}$. Vector dịch $(\Delta y, \Delta x)$ được chuẩn hóa không định hướng (nếu $\Delta y < 0$ hoặc $\Delta y = 0, \Delta x < 0$ thì đảo dấu) để gom phiếu nguồn–đích vào chung một bin, chỉ giữ các bin có số phiếu $\ge 8$. Mặt nạ nhị phân đi qua phép `MORPH_CLOSE` ($k = \max(3, B//2)\mid 1 = 9$) rồi `MORPH_OPEN` ($3\times 3$) trước khi phóng đại về kích thước ảnh gốc.

Ngoài hai bộ dò độc lập, phân hệ `localize/fusion_masks.py` cung cấp hàm `fuse_masks()` cho phép kết hợp mặt nạ theo hai chế độ `"any"` (*union* — `cv2.bitwise_or`) hoặc `"all"` (*intersection* — `cv2.bitwise_and`) sau khi nội suy `INTER_NEAREST` kèm đóng hình thái (`close_k=5`), phản ánh sự khác biệt giữa mặt nạ hữu cơ bám điểm của Keypoint và mặt nạ khối vuông dày đặc của Block-DCT (**Hình 3.5**, **Hình 3.6**).

![Hình 3.5: So sánh trực tiếp mặt nạ định vị vùng Copy-Move trên cùng ảnh tổng hợp giữa thuật toán Keypoint (hình dạng hữu cơ theo phân bố điểm đặc trưng) và Block-DCT (khối vuông sắc nét theo cửa sổ trượt 16×16).](figures/v2/fig_17_copymove_kp_vs_block.png)

![Hình 3.6: Minh họa tín hiệu bổ trợ trên cùng ảnh tổng hợp Copy-Move: bản đồ nhiệt mật độ Block-DCT (giữa) và phổ biên độ 2D FFT dạng logarit của FreqView (phải).](figures/v2/fig_18_freq_block_spectrum.png)

## 3.4. Thiết kế nhóm tín hiệu khám phá phụ trợ, Deepfake 6 trụ cột và Ensemble

### 3.4.1. Bộ tín hiệu phụ trợ (`ELA`, `EXIF`, `NoiseMap`, `NoiseLocal`, `FreqView`, `SplicingCues`)

Toàn bộ nhóm phương pháp phụ trợ làm việc ở cạnh dài tối đa `aux_max_side = 4096 px` và luôn tuân thủ giới hạn tối đa `INCONCLUSIVE`:
- **`ela`:** Sweep chất lượng `[75, 85, 90, 95]`, cực đại hóa sai số $\times 15$; phân vị `p99 ≥ 0.2` trả `INCONCLUSIVE`. Ảnh non-JPEG trả `NOT_APPLICABLE`.
- **`exif_audit`:** Kiểm tra thẻ `Software` (dấu hiệu phần mềm chỉnh sửa hoặc công cụ AI), sai lệch giữa `DateTime` và `DateTimeOriginal`, thiếu thông tin `Make`/`Model` hoặc xóa sạch metadata (`tag_count = 0`); phương pháp luôn xuất `score = None`.
- **`noise_inconsistency` & `noise_local`:** Từ phần dư trung vị $r = I - \mathrm{median}_5(I)$, `noise_inconsistency` gắn cờ mọi khối $16\times 16$ có $|\sigma_b - \mathrm{median}(\sigma)| > 3{,}0 \cdot \mathrm{MAD}(\sigma)$. Để giải quyết bài toán tô vá AI tạo sinh (vùng vá mịn hơn nền), `noise_local` kết hợp chỉ số biên nhảy vọt cục bộ $|z| = |\sigma_b - \mathrm{med}_{5\times 5}| / (1{,}4826\cdot \mathrm{MAD}_{5\times 5}) \ge 4{,}0$ với **bộ lọc 2 tầng** tách vùng trơn: giữ các khối $\sigma_b < 0{,}6\cdot\sigma_{\text{med}}$, gom thành phần liên thông $\ge 6$ khối và chỉ giữ cụm có trung bình $\bar{\sigma}_{\text{comp}} < 0{,}45\cdot\sigma_{\text{med}}$.
- **`freq_view` & `splicing_cues`:** `freq_view` xuất bản đồ phổ logarit `2D FFT` và đo *blockiness* chênh gradient lưới $8\times 8$ (`≥ 0.08`). `splicing_cues` giao mặt nạ `NoiseMap` với `ELA`; nếu đầu vào không phải JPEG (`ela.mask is None`), chủ động gắn `cue_unavailable=True` và trả `INCONCLUSIVE` không mặt nạ.

### 3.4.2. Đường ống 6 trụ cột Xử lý ảnh phát hiện bất thường vùng mặt (`deepfake_cues`)

Kiến trúc chi tiết của nhánh sàng lọc khuôn mặt cổ điển và kết hợp đa nguồn được minh họa tại **Hình 3.7**, cấu thành từ 6 trụ cột độc lập và quy chuẩn tham số hóa rõ ràng tại **Bảng 3.3**.

![Hình 3.7: Kiến trúc sàng lọc Deepfake toàn diện kết hợp cô lập hai camera, 6 trụ cột Xử lý ảnh số cổ điển, đối chứng phiên/Burst và Ensemble hai mạng ONNX.](figures/v2/fig_04_deepfake_6pillar_ensemble.png)

**Bảng 3.3: Chi tiết kỹ thuật, toán tử xử lý ảnh và ngưỡng đồng thuận của 6 trụ cột `deepfake_cues`.**

| Trụ cột | Kỹ thuật Xử lý ảnh cốt lõi | Chỉ số trích xuất (`evidence`) | Trọng số / Ngưỡng hỗ trợ trong hệ |
| :---: | :--- | :--- | :--- |
| **1. Định vị ROI 3 tầng & Cổng chất lượng** | Tầng 1: `Haar Cascade`. Tầng 2: Mặt nạ da `YCrCb + HSV` + Mở/Đóng + Kiểm chứng hai hốc mắt qua `SAT`. Tầng 3: Fallback Diagnostic không cấp điểm. | `roi_source`, `roi_rect`, `roi_contrast`, `reference_blocks`, `cue_unavailable` | Cổng bắt buộc: $\text{side} \ge 64\text{ px}$; $p_{95}-p_5 \ge 8{,}0$; $\ge 4$ khối nền độc lập ngoài ROI. |
| **2. Nhiễu dư, Vành biên & Otsu CCL** | Phần dư trung vị (`r = I - medianBlur`); ngưỡng tự động `ipkit.threshold.otsu_threshold` + `connected_components`. | `sigma_in_median`, `sigma_out_median`, `smooth_cue`, `seam_cue`, `roi_flag_fraction` | `smooth_cue` (`0,34`), cụm Otsu mịn (`0,18`), nhảy vọt biên `seam_ring` (`0,12`). |
| **3. Vi cấu trúc LBP 8 lân cận** | Mã hóa LBP $3\times 3$ trên ROI và nền; đo mức suy giảm lỗ chân lông (`flat_in` so với `flat_out`) & khoảng cách 16-bin $\chi^2$. | `lbp_cue`, `lbp_chi2`, `lbp_flat_in`, `lbp_flat_out` | `lbp_cue` (`0,16`); thuộc **Họ Texture** (`smooth ≥ 0,45` & `region ≥ 0,20`, hoặc `lbp ≥ 0,18`). |
| **4. Phổ tần số 2D FFT chuẩn hóa** | Cửa sổ Hann 2D trên ROI; tỉ số đỉnh dải cao tần, *spectral rolloff*, năng lượng top $1\%$ bin chia $(1-\ln q)$. | `freq_cue`, `fft_hf_peak_ratio`, `spectral_rolloff`, `fft_hf_conc8` | `freq_cue` (`0,12`); thuộc **Họ Phổ** (`freq_support ≥ 0,55`). |
| **5. Biên ghép Canny + Hough** | `ipkit.segmentation.canny_edges(20, 60)` + `morph_algos.boundary_extraction` + `hough_lines` lọc đoạn thẳng $\pm 12^\circ$. | `seam_hough_cue`, `seam_hough_lines` | `seam_hough_cue` (`0,05`); thuộc **Họ Biên ghép** (`seam ≥ 0,65` hoặc `hough ≥ 0,70`). |
| **6. Đối xứng HOG & 7 Bất biến Hu** | So sánh nửa mặt trái với bản lật ngang nửa phải trên $64\times 64$ qua `hog_descriptor` (8×8, 9 bin) & log 7 mô-men Hu. | `symmetry_cue`, `hog_asym` | `symmetry_cue` (`0,03`); tổng hợp kết hợp với yêu cầu đồng thuận $\ge 2/3$ họ trước khi bật `cue_flag=True`. |

Ngoài cấu hình heuristic mặc định, mô-đun `deepfake_model.py` và `learned_deepfake.py` hỗ trợ tùy chọn bộ phân loại **hồi quy Logistic $L_2$** học trên vector **13 đặc trưng DIP cố định** (`imageguard-dip-features-v1`): `smooth_cue`, `seam_cue`, `lbp_cue`, `lbp_chi2`, `lbp_flat_in`, `lbp_flat_out`, `freq_cue`, `fft_hf_peak_ratio`, `spectral_rolloff`, `seam_hough_cue`, `symmetry_cue`, `hog_asym`, `roi_flag_fraction`. Tệp mô hình JSON (`max 8 MB`) kiểm tra chặt `config_sha256`, `model_sha256`, từ chối mẫu có `split != "dev"`, đánh dấu `model_in_training_data=True` nếu gặp lại ảnh đã từng fit, và giữ nguyên giới hạn không xuất mặt nạ (`mask=None`) cũng như hợp đồng `AUX` tối đa `INCONCLUSIVE`.

![Hình 3.8: Minh họa chạy trực tiếp đường ống phân tích phụ trợ trên ảnh tổng hợp: Hàng 1 — Splicing trên JPEG q=90 (NoiseLocal, ELA, SplicingCues); Hàng 2 — Mẫu Deepfake tổng hợp qua FreqView, bản đồ nhiệt 6 trụ cột DeepfakeCues và DeepfakeEnsemble.](figures/v2/fig_06_deepfake_splicing_demo.png)

Trên **Hình 3.8** (chạy trực tiếp bằng pipeline thật trên mẫu tổng hợp `seed=20261113`), ở Hàng 1 (`demo_splicing_q90.jpg` kích thước $256^2$, ghép ô vuông giữa $128^2$ có $\sigma=1{,}2$ trên nền $\sigma=15{,}0$), **`NoiseLocal`** định vị chuẩn xác vùng ghép ở mức `score=0.25` (`INCONCLUSIVE`), `ELA` phản ứng `1.0`, trong khi **`SplicingCues`** đạt độ chồng lấn chỉ `0.0041` (`61 px / 14.935 px ELA-hot`) nên giữ `NO_INDICATION`. Ở Hàng 2 (`demo_deepfake.png` $320^2$ có lưới FFT chu kỳ 3 px), **`DeepfakeCues`** bắt đúng ROI qua Haar Cascade `[98, 60, 155, 155]`, `freq_cue` chạm ngưỡng `1.0` (`fft_hf_peak_ratio=14.554`, `spectral_rolloff=0.864`) cho điểm thô `0.3618 > 0.35`, nhưng do chỉ có 1/3 họ (`frequency`) đạt chuẩn đồng thuận nên nhánh DIP thận trọng giữ `NO_INDICATION`, còn **`DeepfakeEnsemble`** kết hợp thêm `GenConViT-ED` (`0.9981`) và `CoC Xception` (`0.9356`) xuất `0.8359` (`SUSPICIOUS_INDICATION`).

### 3.4.3. Nhánh học sâu ONNX tùy chọn và bộ hợp nhất `DeepfakeEnsemble`

Ba detector gồm nhánh cổ điển (`deepfake_cues` hoặc `learned_dip`), `deepfake_ml` (`GenConViT-ED`), và `deepfake_screen` (`CoC Xception`) được tổng hợp tại `deepfake_ensemble.py` bằng **trung bình có trọng số** (`weights: cues=1.0, learned_dip=2.0, ml=2.0, screen=1.5`), yêu cầu ít nhất `min_members = 2` thành viên khả dụng và sử dụng dải vùng xám `[0.3, 0.7]`. Nếu ảnh ở bố cục `dual_side_by_side`, cả hai mô hình ONNX chủ động trả `NOT_APPLICABLE` để tránh suy luận sai miền. Khi chạy trong `AnalysisService`, kết quả từ các thành viên (`deepfake_cues`/`learned_dip`, `deepfake_ml`, `deepfake_screen`) chỉ chạy suy luận **một lần duy nhất mỗi phiên phân tích** và tái sử dụng lại giữa detector đơn lẻ với Ensemble (`reused_inference=true`). Bản `v0.1` ban đầu dùng cơ chế `promoted_from_member` không điều kiện; từ bản `v0.2`, hệ thống áp dụng **Domain-Gated Promotion** (`promotion_ml_thresh = 0.90`, `screen_clear_veto = 0.50`) và sàng lọc đa khuôn mặt (`max_faces = 4`, chỉ tô mask các mặt ở cùng bậc verdict nghi vấn).

## 3.5. Thư viện toán tử thuần NumPy `imageguard.ipkit` phục vụ giảng dạy và ứng dụng

Không giống nhiều phần mềm chỉ bọc lời gọi thư viện có sẵn, toàn bộ **17 mô-đun trong `imageguard.ipkit`** (**Hình 3.9**, `6.218 LOC`) được lập trình từ đầu bằng toán tử mảng `NumPy` (được test tự động cấm nhập `cv2`/`scipy`), áp dụng cơ chế nạp lười (`lazy import` via `__getattr__`) trong `ipkit/__init__.py` để giữ tốc độ khởi động mượt mà. Chi tiết danh sách hàm cốt lõi và điểm ứng dụng được liệt kê ở **Bảng 3.4**.

![Hình 3.9: Bản đồ 17 module thuần NumPy của thư viện imageguard.ipkit ánh xạ qua Chương 2 đến Chương 7 giáo trình Xử lý ảnh và ba nhóm ứng dụng trực tiếp trong ImageGuard.](figures/v2/fig_05_ipkit_mapping.png)

**Bảng 3.4: Bảng tra cứu đầy đủ 17 mô-đun và hàm cốt lõi trong `imageguard.ipkit`.**

| Chương | Mô-đun (`src/imageguard/ipkit/`) | Các hàm và lớp tự cài đặt bằng thuần NumPy | Chi tiết kỹ thuật nổi bật |
| :---: | :--- | :--- | :--- |
| **C2** | `intensity.py`, `histogram.py` | `negative`, `log_transform`, `gamma_transform`, `contrast_stretch`, `piecewise_linear`, `threshold_binary`, `bit_plane_slice`; `histogram`, `normalized_histogram`, `cdf`, `equalize`, `match_histogram`, `local_equalize` | Biến đổi LUT 256 mức, ánh xạ CDF 2 chiều (Histogram Matching) cho đồng bộ sáng hai cảm biến trong `cam_calibrate`. |
| **C2** | `spatial.py`, `color.py`, `geometry/`, `noise.py` | `box_kernel`, `gaussian_kernel`, `mean_filter`, `gaussian_filter`, `median_filter`, `min_filter`, `max_filter`, `midpoint_filter`, `laplacian_sharpen`, `unsharp_mask`, `highboost`; `rgb_to_gray`, `rgb_to_ycbcr`, `rgb_to_hsv`; `translate`, `scale`, `rotate`, `affine`; `salt_pepper`, `speckle`, `poisson` | Tích chập lề `replicate`, HSV chuẩn hóa `[0,360) × [0,1]²`, phép hình học ánh xạ ngược nội suy bilinear/nearest (giới hạn `4096 px` / `4M px`). |
| **C3** | `frequency.py` | `dft2_centered`, `magnitude_spectrum`, `distance_grid`, `ideal_lowpass`, `butterworth_lowpass`, `gaussian_lowpass`, `ideal_highpass`, `butterworth_highpass`, `gaussian_highpass`, `laplacian_frequency`, `apply_frequency_filter`, `sharpen_frequency` | Chuyển đổi qua `np.fft.fft2/ifft2`, xử lý bộ lọc Butterworth bậc $n$ trong `freq_sharpen`. |
| **C4** | `morphology.py`, `morph_algos.py` | `structuring_element` (`rect`/`cross`/`ellipse`), `erode`, `dilate`, `open_`, `close_`, `gradient`, `tophat`; `hit_or_miss`, `boundary_extraction`, `region_filling`, `fill_holes`, `connected_components` (4/8), `convex_hull`, `thinning`, `thickening`, `skeleton` | Hiện thực hóa hình thái học xám bằng trượt phần tử footprint và bộ xương Lantuejoul nhị phân dùng trực tiếp ở `deepfake_cues`. |
| **C5** | `edges.py`, `threshold.py`, `segmentation.py` | `convolve2d`, `sobel`, `prewitt`, `laplacian`, `gradient_magnitude`; `otsu_threshold`, `adaptive_mean_threshold`; `detect_points`, `detect_lines`, `canny_edges`, `hough_lines`, `iterative_global_threshold`, `region_growing`, `kmeans_segmentation`, `simple_watershed` | `adaptive_mean_threshold` tối ưu $O(HW)$ bằng cumulative-sum padding; `canny_edges` + `hough_lines` chạy trong Trụ cột 5. |
| **C6** | `features_basic.py`, `features_harris.py`, `features_hog.py`, `features_projection.py` | `raw_moment`, `central_moment`, `normalized_central_moment`, `hu_moments`, `integral_image`, `rect_sum`, `haar_feature`, `lbp_image`, `lbph`, `chi_square_distance`; `harris_corners`; `hog_descriptor`; `pca_fit`, `pca_transform`, `lda_fit`, `lda_transform` | Cung cấp đầy đủ bộ trích xuất đặc trưng mặt (SAT mắt, LBPH $\chi^2$, HOG, 7 Hu) cho Trụ cột 1, 3, 6 & `SessionRef`. |
| **C7** | `classifiers.py` | `minimum_distance_classifier`, `KNNClassifier`, `LinearSVM`, `OneVsRestSVM`, `MLPClassifier`, `conv2d_valid`, `relu`, `max_pool2d`, `flatten`, `softmax`, `accuracy_score`, `confusion_matrix` | Mô phỏng hoàn chỉnh các lớp học máy & khối mạng CNN cơ sở không cần PyTorch/scikit-learn. |

## 3.6. Hệ thống thu nhận đa camera, mốc cùng phiên và phân hệ Tăng cường quan sát

- **Thu nhận đa nguồn (`ingest/camera.py`, `http_pull.py`):** Hỗ trợ Webcam cục bộ (`index 0`), Camera USB ngoài (`1..5` via DirectShow `CAP_DSHOW`), chế độ **Dual-Camera** đọc tuần tự hai thiết bị ghép cạnh nhau thành tệp PNG không nén có gắn chunk `ImageGuard.CaptureLayout` (`dual_side_by_side`, `capture_split_x`), và kéo ảnh **IP/IoT HTTP Snapshot**. Phân hệ `http_pull.py` triển khai bảo mật nhiều lớp chống SSRF: chỉ chấp nhận danh sách nguồn cho phép (*allowlist*), từ chối tuyệt đối các endpoint metadata đám mây (`metadata.google.internal`, `metadata.google.com`, `169.254.169.254`, `100.100.100.200`, `fd00:ec2::254`), `0.0.0.0`/`::` (*unspecified*) và *multicast*; mặc định chặn *loopback* và *link-local* (cần bật `allow_loopback`/`allow_link_local`); cho phép dải mạng riêng LAN (`RFC1918`/`ULA`/`CGNAT`) đối với camera allowlist trừ khi tắt bằng `allow_private: false` (kiểu boolean chặt, fail-closed), tắt hoàn toàn tự động chuyển hướng HTTP (`_NoRedirectHandler`), khống chế giới hạn thời gian toàn lượt (*monotonic budget*, mặc định $60\text{ s}$, UI $8\text{ s}$), chặn vượt kích thước `MAX_FILE_BYTES`, và giới hạn tần suất theo SHA-256 origin nguồn.
- **Chụp chuỗi Burst & Đối chiếu Mốc cùng phiên (`camera_burst.py`, `session_reference.py`, `face_roi_cross_compare.py`):**
  - Chế độ *Burst* chụp liên tiếp 4–6 khung thô kèm manifest `*.burst.json` ghi SHA-256 từng khung để `temporal_face_roi.py` báo cáo độ ổn định sáng/nét qua các khung (`temporal_status`); giữ đúng kỷ luật không thay đổi verdict để tránh báo nhầm khi người thật ngồi yên.
  - Chế độ **Mốc cùng phiên (hiệu lực tối đa 8 giờ)** chuẩn hóa khung ROI tham chiếu và khung nghi vấn về kích thước $96\times 96$, kiểm tra clipping/tương phản, tìm dịch chuyển nguyên nhỏ $\pm 6\text{ px}$ cực đại hóa tương quan chuẩn hóa NCC trước khi đo chênh lệch residual/LBPH/FFT trên lõi $84\times 84$. Nếu bất thường lớn so với mốc sạch cùng phiên, xuất `reference_cue_flag=True` nâng `NO_INDICATION` thành `INCONCLUSIVE`.
- **Giám sát thư mục & Nhật ký giam giữ (`ingest/folder.py`, `custody.py`):** Quét nối tiếp ảnh tĩnh đã ghi xong (loại `.tmp`, `.partial`, `.filepart`, chặn symlink/junction, kiểm tra size+mtime ổn định qua 2 lượt đọc, điều tiết qua `max_pending`), chỉ chấp nhận `data_dir` tương đối thuộc thư mục làm việc hiện hành và ghi append-only từng sự kiện vào `data/ingest/custody.jsonl` với nhãn minh bạch `camera_label.trust = "operator_supplied"` và `file_mtime.trust = "filesystem_unverified"`.
- **Mô-đun tổng hợp giả mạo trực tiếp phục vụ kiểm chứng khép kín (`evaluation/face_swap_demo.py`, `evaluation/live_tamper_demo.py` & Mục 5–6 trong `SampleGeneratorDialog`):** Để khắc phục khoảng trống giữa các bộ phát hiện và thao tác trình diễn trực tiếp trên ảnh chụp từ phần cứng thật, nhóm bổ sung hai mô-đun hoàn toàn không phụ thuộc Qt:
  - *Ghép khuôn mặt Deepfake (`face_swap_demo.py`):* (1) trích xuất 5 điểm mốc *landmark* (hai mắt, đỉnh mũi, hai khóe miệng) ở cả ảnh đích (khung hình Webcam/USB) và ảnh nguồn qua `YuNet` (`detect_primary_face_details`); (2) ước lượng phép biến đổi đồng dạng 2D (`cv2.estimateAffinePartial2D`) và uốn hình học ảnh nguồn khớp tọa độ đích; (3) tạo mặt nạ elip nội khu khuôn mặt (cách viền ảnh tối thiểu 1 pixel) và cân bằng thống kê màu trung bình/độ lệch chuẩn trong không gian **CIELab** (`cv2.COLOR_BGR2LAB`); (4) tùy chọn làm mịn da song phương (`cv2.bilateralFilter`); và (5) hòa trộn mượt theo trường gradient bằng **Poisson Seamless Cloning** (`cv2.seamlessClone`, chế độ `NORMAL_CLONE`) hoặc hòa trộn biên Gaussian (`feather`).
  - *Sao chép vùng trực tiếp trên ảnh thật (`live_tamper_demo.py`):* Tính trường năng lượng gradient `cv2.Sobel` trên lưới ô nhằm chọn tự động vùng nguồn giàu chi tiết nhất, rồi nhân bản sang một vị trí đích cách tối thiểu $1{,}6\times$ cạnh ô có mức sáng tương đồng (kèm chi tiết hình học dự phòng nếu bề mặt chụp quá trơn), phục vụ kiểm chứng tức thời `copy_move_keypoint` và `copy_move_block` trên ảnh Camera USB. Cả hai mô-đun chỉ tạo tệp PNG đầu vào, tách biệt khỏi logic suy luận của các bộ dò.
- **Phân hệ Tăng cường & Siêu phân giải chỉ xem (`enhancement/derive.py`, `nafnet.py`, `evaluation/enhance_ops.py`):** Tách biệt hoàn toàn khỏi phân tích pháp y. Cung cấp 7 toán tử: `unsharp`, `clahe`, `nlm`, `super_res` (Bicubic + IBP $\times 2\text{–}4$), `cam_calibrate` (tự động nhận diện bố cục dual-camera nếu tỉ lệ `w >= 2.1*h` để cân bằng histogram một bên cảm biến sang cảm biến chuẩn hơn), `freq_sharpen` (Butterworth thông cao + khử hạt median) và `NAFNet` AI (sử dụng canvas cạnh $\in [512, 1024]$ với `BORDER_REPLICATE` cho cạnh $<512$ để tránh lỗi lớp *zero-sized Pad* của đồ thị ONNX ở $256\text{ px}$). Kết quả xuất ra tệp `<tên>.view.png` kèm sidecar JSON chứa `parent_sha256` (**Hình 3.10**, **Hình 3.11**).

![Hình 3.10: Đối chiếu các toán tử tăng cường xem thử cổ điển trên ảnh tổng hợp làm mờ Gaussian sigma=2,8 (seed 20261115): Ảnh làm mờ, Unsharp Mask và CLAHE.](figures/v2/fig_19_enhance_classic_compare.png)

![Hình 3.11: Đối chiếu trực tiếp 3 phép tăng cường chuyên sâu trên ảnh tổng hợp 256×256 bị làm mờ Gaussian sigma=1,8 và giảm sáng 0,72x: Ảnh suy giảm đầu vào (PSNR 15,48 dB; LapVar 8,4), cam_calibrate (PSNR 18,60 dB; LapVar 153,7), freq_sharpen (PSNR 15,75 dB; LapVar 81,1) và super_res IBP scale=2 iter=3 (PSNR 15,55 dB; LapVar 19,2).](figures/v2/fig_07_enhance_camera_compare.png)

## 3.7. Lưu trữ bền vững (SQLite WAL), hợp đồng JSON và thiết kế giao diện Qt

Cơ sở dữ liệu SQLite (`data/imageguard.db`) kích hoạt chế độ nhật ký trước `WAL` và kiểm tra khóa ngoại (`PRAGMA foreign_keys = ON`), quản lý qua **7 lớp mô hình SQLAlchemy 2.x** (`SCHEMA_VERSION = 1`, **Bảng 3.5**). Khi thực thi ghi đĩa, ảnh đầu vào được chống trùng theo `image_assets.sha256` (`unique=True`), các file hình ảnh trực quan (`{method}_mask.png`, `{method}_heat.png`, `{method}_pairs.png`, `report.json`, `report.md`) được lưu vào `data/artifacts/<analysis_id>/` với bảo vệ *path traversal*; nếu xảy ra lỗi giữa chừng, `AnalysisService` dọn sạch giao dịch lẫn thư mục dở, còn CLI thực thi `reclaim_orphan_artifacts()` để thu hồi thư mục mồ côi từ phiên tắt đột ngột trước đó.

**Bảng 3.5: Đặc tả lược đồ 7 bảng cơ sở dữ liệu SQLite WAL (`src/imageguard/storage/models.py`).**

| Tên bảng (`__tablename__`) | Khóa chính & Chỉ mục | Các trường cột cốt lõi & Kiểu dữ liệu | Quan hệ & Ràng buộc toàn vẹn |
| :--- | :--- | :--- | :--- |
| **`meta`** | `key` (`String`, PK) | `value` (`Text`) | Lưu khóa `schema_version = "1"` kiểm soát tương thích lược đồ. |
| **`image_assets`** | `id` (`Int`, PK); `sha256` (`String(64)`, UNIQUE Index) | `file_name` (chỉ *basename*), `width`, `height`, `format`, `created_at` (UTC) | `1 — N` với `analyses`; tái sử dụng một bản ghi ảnh cho nhiều lần phân tích khác nhau. |
| **`analyses`** | `id` (`String(36)` UUID4, PK) | `image_id` (FK → `image_assets.id`), `created_at`, `tool_version`, `overall_verdict`, `config_hash` (`String(16)`), `duration_ms`, `limitations_json` | Quan hệ cha tới `method_results` và `artifacts` (`cascade="all, delete-orphan"`). |
| **`method_results`** | `id` (`Int`, PK) | `analysis_id` (FK → `analyses.id`), `method`, `verdict`, `score` (`float \| null`), `score_definition` (`Text`), `evidence_json`, `limitations_json`, `duration_ms` | Lưu toàn bộ kết quả định lượng và giới hạn từng detector. |
| **`artifacts`** | `id` (`Int`, PK) | `analysis_id` (FK → `analyses.id`), `kind` (`mask \| heatmap \| ela \| pairs \| report`), `method`, `rel_path` (đường dẫn tương đối) | Cấm lưu đường dẫn tuyệt đối; hỗ trợ mở lại & xóa đồng bộ từ `HistoryScreen`. |
| **`experiments`** | `id` (`Int`, PK); `experiment_id` (`String(64)`, Index) | `dataset`, `split`, `created_at`, `provenance_json` | Lưu lịch sử các phiên đánh giá tập chuẩn từ `EvaluationService`. |
| **`experiment_results`** | `id` (`Int`, PK) | `experiment_id` (FK → `experiments.id`), `method`, `metrics_json` | Cascade xóa theo `experiments` (`all, delete-orphan`). |

Khi gọi `python -m imageguard analyze`, stdout xuất chính xác **một đối tượng JSON** tuân thủ hợp đồng `ForensicReport` (mã thoát `0`) hoặc `ErrorResult` (mã thoát `1`), được bảo vệ chống trôi cấu trúc bởi `tests/test_report_schema_doc.py` (minh họa chuẩn dưới đây); còn người dùng giao diện đồ họa có thể xuất biên bản Markdown qua `ReportService.export_markdown()` với lớp bảo vệ ngăn ghi đè tệp trong `data_root()` hoặc `artifacts_root`.

```json
{
  "report_id": "00000000-0000-4000-8000-000000000000",
  "image_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "image_name": "example.jpg",
  "image_width": 128,
  "image_height": 128,
  "thresholds_hash": "086d677875f41da0",
  "overall_verdict": "inconclusive",
  "env": { "python": "3.14.2", "opencv": "4.14.0", "numpy": "2.5.4" },
  "limitations": [],
  "disclaimer": "Công cụ chỉ phát hiện dấu hiệu nghi vấn từ phân tích tự động — không khẳng định ảnh bị can thiệp...",
  "methods": [
    { "method": "ela", "verdict": "no_indication", "score": 0.0, "score_definition": "...", "has_mask": false }
  ]
}
```

---

# PHẦN 4. THỰC NGHIỆM, ĐÁNH GIÁ, PHÂN TÍCH KẾT QUẢ

## 4.1. Môi trường phần cứng, dữ liệu thực nghiệm và bộ tham số đóng băng

- **Cấu hình phần cứng và phần mềm đo đạc:** Hệ điều hành **Windows 11 AMD64**, CPU **Intel64 Family 6 Model 141 Stepping 1 (GenuineIntel)** với **16 luồng xử lý OpenCV** (`cv2.getNumThreads() = 16`). Phiên bản thư viện tại kiểm chứng cuối: **Python `3.14.2`**, **OpenCV `4.14.0`** (SIFT khả dụng, Haar Cascade khả dụng; đợt benchmark wall-clock trước đó ghi nhận OpenCV `5.0.0`), **NumPy `2.5.4`**, **Pillow `13.0.0`**, **PySide6 `6.12.0`**.
- **Hệ thống tập dữ liệu thực nghiệm phân tách 2 cấp độ:**
  1. **Thực nghiệm chính thức (*Formal / Held-out*):**
     - **Cohort CASIA-CMFD đã sàng lọc [15]:** Từ **144 cặp** gốc/chỉnh ban đầu, cách ly **7 cặp** lỗi sai geometry hoặc trùng alias RGB giữa các ID gốc khác nhau $\rightarrow$ **137 cặp hoàn chỉnh**. Lấy **103 cặp** (rank 1–103 theo digest `imageguard-casia-formal-103-v1`, seed `42`) chạy đánh giá `casia-formal-b-261108-v1` (206 ảnh mỗi role) so khớp oracle `casia-busternet-blue-complement-v1`; bảo lưu hoàn toàn **34 cặp** rank 104–137 (*held-aside*).
     - **Bộ *Caught on Camera / ScreenDeepfakeBench* [17]:** Đối chiếu CRC/SHA-256 toàn bộ **1.836 tệp** với nguồn gốc: tách **1.040 ảnh `dev`** (520 thật + 520 giả từ 80 video nguồn sau khi lọc bỏ 80 ảnh trùng byte cùng video) và **716 ảnh `test`** (360 thật + 356 giả từ **20 video nguồn độc lập hoàn toàn với `dev`**, 0 ảnh lỗi đọc).
  2. **Thực nghiệm khám phá nội bộ (*Exploratory Studies*):** `synthforge` (nhiễu, nén JPEG, xoay, phóng đại), `modelforge` (`lama_fp32.onnx` tạo ảnh xóa/vá AI `n=12` và holdout `n=6`), đối chứng toán học FFT (`50 seed × 6 ROI`), và nghiên cứu tăng cường cổ điển (`N=24` cặp $256^2$, seed `20261106`).
- **Bộ tham số cấu hình đóng băng (`configs/thresholds.yaml`):** Liệt kê đầy đủ tại **Bảng 4.1** (`thresholds_hash` hiện hành `v0.2` là `086d677875f41da0`; đợt đo nền `v0.1` trước ngày 30/11/2026 chạy trên `28ba982b7ffcbb4a` và các benchmark copy-move đầu chạy trên `df80dcb9a6d32070`).

**Bảng 4.1: Tham số cấu hình mặc định trong `configs/thresholds.yaml` (bản hiện hành `v0.2` & chú thích thay đổi từ `v0.1`).**

| Phân nhóm | Khóa tham số | Giá trị mặc định | Đơn vị | Nguồn gốc tham chiếu / Giới hạn |
| :--- | :--- | :---: | :---: | :--- |
| `limits` | `max_file_bytes`, `max_pixels`, `min_side` | `104857600`, `80000000`, `64` | bytes, px | Bảo vệ giải mã an toàn (100 MB, 80 MP, cạnh $\ge 64\text{ px}$) |
| `limits` | `work_max_side`, `aux_max_side` | `2048`, `4096` | px | Giới hạn bản làm việc Copy-Move ($\le 2048$) & Aux ($\le 4096$) |
| `keypoint` | `backend`, `nfeatures`, `ratio_rho` | `sift`, `8000` *(v0.1: `0`)*, `0.8` | —, tỷ lệ | Lowe (2004) [3]; `8000` kiểm soát bùng nổ $O(N^2)$ ở 2048 px |
| `keypoint` | `min_match_dist`, `min_cluster`, `k_min`, `ransac_residual` | `20`, `3`, `50`, `3.0` | px, điểm, px | Cổng texture $\ge 50$; sai số cho phép affine RANSAC $< 3.0\text{ px}$ |
| `keypoint` | `t_susp`, `t_clean` | `10`, `4` | cặp | $\ge 10$: `SUSPICIOUS`; $< 4$: `NO_INDICATION`; $[4, 10)$: `INCONCLUSIVE` |
| `block` | `block_size`, `n_coeffs`, `flat_std_eps` | `16`, `24`, `5.0` | px, hệ số, xám | Fridrich & Popescu [5, 6]; loại khối phẳng $\sigma < 5.0$ |
| `block` | `max_side`, `sim_thresh`, `min_shift_votes`, `min_block_dist`, `min_area_frac` | `768`, `0.95`, `8`, `32`, `0.01` | px, phiếu, frac | Khống chế chi phí riêng ở `768 px`; $\ge 1\%$ diện tích $\rightarrow$ `SUSPICIOUS` |
| `ela` | `qualities`, `amplify`, `indication_p99` | `[75,85,90,95]`, `15`, `0.2` | q, hệ số, frac | Krawetz [7] sweep 4 mức JPEG; tối đa `INCONCLUSIVE` |
| `noise` | `median_k`, `block`, `outlier_mad`, `min_outlier_frac` | `5`, `16`, `3.0`, `0.005` | px, MAD, frac | Phát hiện nhiễu toàn cục $\pm 3{,}0 \cdot \mathrm{MAD}$ |
| `noise` | `local_k`, `local_z`, `local_min_frac`, `low_sigma_ratio`, `region_sigma_ratio`, `min_region_blocks` | `5`, `4.0`, `0.002`, `0.6`, `0.45`, `6` | block, z, frac | Thử nghiệm từ `ModelForge` LaMa (ngưỡng tạm thời, chưa hiệu chuẩn ảnh thật) |
| `freq`, `splicing` | `blockiness_t`, `overlap_frac` | `0.08`, `0.15` | frac | Bất liên tục lưới $8\times 8$ JPEG và giao `Noise ∩ ELA` $\ge 15\%$ |
| `deepfake` | `score_thresh`, `min_face_side`, `min_reference_blocks`, `min_roi_contrast` | `0.35`, `64`, `4`, `8.0` | chỉ số, px, xám | Cổng chất lượng ROI mặt và nền đối chiếu [Chưa hiệu chuẩn] |
| `deepfake` | `smooth_support`, `region_support`, `lbp_support`, `freq_support`, `seam_support`, `hough_support` | `0.45`, `0.20`, `0.18`, `0.55`, `0.65`, `0.70` | chỉ số, frac | Ngưỡng đồng thuận $\ge 2/3$ họ đặc trưng trước khi bật `cue_flag` |
| `deepfake_ml`, `deepfake_screen_coc` | `fake_thresh`, `real_thresh`, `detect_max_side`, `max_faces` | `0.7`, `0.3`, `1280`, `4` | chỉ số, px, mặt | Dải vùng xám `[0.3, 0.7]`; `YuNet` 1280 px, tối đa 4 mặt |
| `deepfake_ensemble` | `fake_thresh`, `real_thresh`, `min_members`, `promotion_ml_thresh`, `screen_clear_veto`, trọng số (`cues`, `learned_dip`, `ml`, `screen`) | `0.7`, `0.3`, `2`, `0.90`, `0.50`, `(1.0, 2.0, 2.0, 1.5)` | detector, chỉ số | Domain-gated promotion `v0.2` chống báo nhầm quay màn hình |

## 4.2. Phương pháp luận đánh giá và kiểm định phần mềm tự động

Hệ thống áp dụng bộ chỉ số **R1–R5** tách biệt trạng thái abstention `INCONCLUSIVE` khỏi nhóm quyết định rõ ràng (`R1`), đo đồng thời cả **Macro IoU**, **Micro IoU** và **Boundary F1@8 (`bF1@8`)** giữ nguyên `IoU=0` khi thiếu mặt nạ (`R2`), tách sai lệch trên ảnh gốc đối chứng và điều kiện biến dạng (`R3`, `R4`), đồng thời kiểm soát tương quan cụm video nguồn bằng *GroupKFold* và *cluster bootstrap* (`R5`) [18, 19]. Kết quả chạy kiểm định tự động toàn dự án sau lần hoàn thiện cuối cùng của mã nguồn & phòng trình diễn Camera USB được tổng hợp tại **Bảng 4.2**.

**Bảng 4.2: Tổng hợp kết quả kiểm thử tự động phần mềm (`verify_env.py`, `ruff`, `pytest`) sau hoàn thiện cuối cùng.**

| Hạng mục kiểm định | Lệnh thực thi kiểm chứng | Kết quả quan sát trực tiếp | Phạm vi bao phủ |
| :--- | :--- | :--- | :--- |
| **Kiểm tra môi trường** | `.venv\Scripts\python.exe scripts\verify_env.py --check` | `Exit code: 0` (Windows 11, Python 3.14.2, OpenCV 4.14.0 SIFT=yes, Haar Cascade=available, SQLAlchemy 2.1.6, PySide6 6.12.0) | Khả năng nạp toàn bộ thư viện lõi, bộ trích SIFT và XML định vị khuôn mặt |
| **Kiểm tra chất lượng mã tĩnh** | `ruff check src tests scripts` | `Exit code: 0` — **`All checks passed!`** | Quy chuẩn mã hóa, lỗi tiềm ẩn, bảo mật và độ sạch toàn bộ mã nguồn |
| **Kiểm thử đơn vị & tích hợp** | `QT_QPA_PLATFORM=offscreen .venv\Scripts\python.exe -m pytest -q -rs` | `Exit code: 0` — **`2.290 passed, 9 skipped, 1 warning`** | Bao phủ `ipkit`, `safe_open`, Copy-Move, Aux, Deepfake 6 trụ cột, ONNX/YuNet, Dual-Cam/Burst, Face-Swap/Live Demo, SQLite WAL, `VerdictPanel`/Fusion và PySide6 UI (*9 skip do đặc quyền tạo symlink trên Windows; cảnh báo duy nhất là `DecompressionBombWarning` chủ đích*) |

## 4.3. Kết quả thực nghiệm phát hiện dấu hiệu giả mạo, Deepfake và tăng cường

### 4.3.1. Thực nghiệm chính thức trên cohort CASIA-CMFD (103 cặp)

Sự kiện `casia-formal-b-261108-v1` thực thi tuần tự baseline (block `.01`, hết `212,522 s`) và candidate (block `.007`, hết `273,662 s`; tổng `498,587 s`, không có ảnh lỗi hay hết giờ). Đồng thời, `scripts/fusion_offline_summary.py` mô phỏng quy tắc `fusion.combine()` trên các hàng đã lưu (**Bảng 4.3** và **Hình 4.1a**).

**Bảng 4.3: Kết quả thực nghiệm chính thức trên cohort CASIA-CMFD 103 cặp (baseline `.01`, candidate `.007` và mô phỏng fusion offline).**

| Chỉ số đo (trên 103 ảnh/lớp) | Keypoint (SIFT) | Block Baseline (`0.01`) | Block Candidate (`0.007`) | Fused 2-method (Offline) |
| :--- | :---: | :---: | :---: | :---: |
| **Ảnh chỉnh → `SUSPICIOUS` / 103** | **94** *(91,26%; CI95: 0,842–0,953)* | **37** *(35,92%; CI95: 0,273–0,455)* | **38** *(36,89%)* | **95** *(92,23%; CI95: 0,854–0,960)* |
| **Ảnh chỉnh → `INCONCLUSIVE`** | 9 | 3 | 2 | 8 *(CI95: 0,040–0,146)* |
| **Ảnh chỉnh → `NO_INDICATION`** | 0 | 63 | 63 | 0 |
| **Ảnh gốc → `SUSPICIOUS` / 103** | **22** *(21,36%; CI95: 0,145–0,302)* | **0** *(0%; CI95: 0,000–0,036)* | **0** *(0%)* | **22** *(21,36%; CI95: 0,145–0,302)* |
| **Ảnh gốc → `INCONCLUSIVE`** | **59** *(57,28%)* | 0 | 0 | 59 |
| **Ảnh gốc → `NO_INDICATION`** | 22 | 103 | 103 | 22 |
| **Macro IoU (103 ảnh chỉnh)** | **0,4607** | **0,2891** | **0,2891** | — *(chỉ đếm verdict)* |
| **Micro IoU (103 ảnh chỉnh)** | **0,4379** | **0,3018** | **0,3018** | — |

- **Bổ trợ hành vi giữa hai thuật toán:** Keypoint đạt tỷ lệ gắn cờ `94/103` trên ảnh chỉnh (`Macro IoU = 0,4607`), nhưng đồng thời trả `59/103` `INCONCLUSIVE` và `22/103` `SUSPICIOUS` trên ảnh gốc (*không suy diễn thành FPR toàn cầu do chưa chứng minh độc lập cảnh chụp giữa các cặp CASIA*). Ngược lại, Block-DCT cực kỳ bảo thủ (`0/103` gắn cờ ảnh gốc), nhưng chỉ bắt được `37/103` ảnh chỉnh (`IoU = 0,2891`) và bỏ sót 63 ca có xoay, đổi tỉ lệ hoặc pha trộn mạnh.
- **Cổng khoa học `criterion-B` FAIL (Không chỉnh ngưỡng theo cảm tính):** Tiêu chí đăng ký trước yêu cầu Block candidate `.007` phải tăng thêm ít nhất **+5** TP ở mức ảnh so với `.01` mà không vi phạm giới hạn FP/IoU. Thực tế `.007` chỉ tăng đúng **+1 TP** (`37 → 38` ở `Au_ind_00041`) với Macro IoU giữ nguyên `0,2891`. Hệ thống giữ nguyên baseline `.01` theo đúng nguyên tắc khoa học.
- **Đối chứng tái lập `v0.2` trên CASIA-103 & toàn bộ `CoMoFoD-200` (400 ảnh, vẫn bảo lưu 34 cặp *held-aside*):** Chạy lại `Keypoint` và `Block-DCT` trên cùng môi trường Python `3.14.2` / OpenCV `4.14.0` cho thấy `copy_move_block` giữ **0 khác biệt (`diffs = 0`)** trên cả hai tập (`CASIA-103`: `38/103` recall, `0/103` FP, `Macro IoU = 0,2949`; `CoMoFoD-200`: `34/200` recall, `1/200` FP). Trong khi đó, bộ lọc SVD affine + chống hub-collapse của `copy_move_keypoint` (`v0.2`) giảm ảnh gốc bị kẹt `INCONCLUSIVE` trên `CASIA-103` từ **`60 → 34`** và `FP` `22 → 21` (`TP = 93/103`, `Macro IoU = 0,4623`), còn trên toàn bộ **`CoMoFoD-200`** giữ nguyên **`168/200` (`84,0%` recall)** đồng thời cắt mạnh `FP` từ **`88/200 (44,0%) → 74/200 (37,0%)`**, cắt ảnh gốc `INCONCLUSIVE` **`98 → 63`** và nâng `Micro IoU` từ **`0,4484 → 0,4531`**.

![Hình 4.1: Biểu đồ tổng hợp kết quả thực nghiệm chính thức: (a) So sánh phân bố 3 trạng thái verdict và IoU trên cohort CASIA-CMFD 103 cặp; (b) Đối chứng tỷ lệ bật cờ và AUC trên 716 ảnh test Caught on Camera.](figures/v2/fig_08_casia_and_deepfake_charts.png)

### 4.3.2. Thực nghiệm khám phá Copy-Move tổng hợp & vá ảnh AI (`synthforge` & `modelforge`)

Trên tập khám phá `synthforge` medium ($256^2$, seed `99`, `n=3` mỗi phép biến dạng), `copy_move_keypoint` đạt tỷ lệ phát hiện ổn định ở mức `0,667` trên cả 5 biến thể (`none`, `jpeg q90`, `jpeg q70`, `rotate 5°`, `scale 0.9`); trên bản `dev` hạt giống `42` (`n=6`), Keypoint bắt chính xác trường hợp tịnh tiến+xoay `rect/none/rot-20.858` (`F1 = 1,0`, `Macro IoU = 0,258`), nhưng suy giảm khi đồng thời thêm nhiễu mạnh và xoay.

Trên tập ảnh xóa/vá tạo sinh bằng mạng LaMa (`modelforge_lama12` $384^2$ `n=12` và tập đối chứng phụ `audit-holdout` `n=6`, **Bảng 4.4**), kết quả chứng minh ranh giới vật lý rõ ràng: chỉ khi bản sao gốc vẫn còn tồn tại (`splice_keep`), Keypoint mới đạt `det = 1,0` (`IoU = 0,265–0,319`, `bF1@8 = 0,515–0,598`). Khi vật thể gốc bị xóa hẳn (`erase`, `move` hoặc ghép ngoài `splice_foreign`), cả hai thuật toán Copy-Move đều không có cặp đôi để bắt; lúc này **`noise_local` (bộ lọc 2 tầng)** phát hiện sự sụt giảm độ lệch chuẩn nhiễu bên trong vùng vá (`2,62–3,30` so với `10,49–11,15` bên ngoài, kiểm định Mann–Whitney U $p < 10^{-10}$), định vị đạt **`IoU = 0,665` (`bF1@8 = 0,888`)** cho `erase` và **`IoU = 0,376` (`bF1@8 = 0,655`)** cho `move`. Tuy nhiên `noise_local` vẫn phát một mặt nạ nhỏ (`0,586%`) trên `1/6` ảnh gốc sạch, xác nhận vai trò AUX (`tối đa INCONCLUSIVE`).

**Bảng 4.4: Kết quả thực nghiệm khám phá trên bộ ảnh sinh tổng hợp `modelforge` LaMa (`n=12` và holdout `n=6`).**

| Loại chỉnh sửa AI (`kind`) | `copy_move_keypoint` | `copy_move_block` | `noise_local` (holdout `n=6`) | Độ lệch $\sigma_{\text{in}}$ so với $\sigma_{\text{out}}$ (holdout) |
| :--- | :---: | :---: | :---: | :--- |
| **`splice_keep`** *(giữ gốc & ghép)* | **det 1,0** (`IoU 0,319`, `bF1 0,595–0,598`) | `0,0` | `0,0` (`INCONCLUSIVE 1/1`) | $\sigma_{\text{in}}=12{,}51$ so với $\sigma_{\text{out}}=11{,}29$ (`p=0,324`) |
| **`move`** *(dời & xóa gốc bằng LaMa)* | `1/3` trên `lama12`; `2/2` trên holdout (`IoU 0,042`) | `0,0` | **`IoU 0,376` (`bF1 0,655`)** | $\sigma_{\text{in}}=2{,}62\text{–}2{,}64$ so với $\sigma_{\text{out}}=10{,}46\text{–}10{,}49$ ($p < 10^{-10}$) |
| **`erase`** *(xóa vật thể bằng LaMa)* | `0,0` (`INCONCLUSIVE`) | `0,0` | **`IoU 0,665` (`bF1 0,888`)** | $\sigma_{\text{in}}=2{,}86\text{–}3{,}30$ so với $\sigma_{\text{out}}=10{,}90\text{–}11{,}15$ ($p < 10^{-25}$) |
| **`splice_foreign`** *(ghép ngoại lai)* | `0,0` | `0,0` | `0,0` (`NO_INDICATION`) | $\sigma_{\text{in}}=11{,}81$ so với $\sigma_{\text{out}}=10{,}76$ (`p=0,956`) |

### 4.3.3. Thực nghiệm Deepfake: Chuẩn hóa FFT, Đối chứng 716 ảnh Caught on Camera & Nghiên cứu chọn lọc Dev

1. **Đối chứng số học bản sửa 2D FFT (50 seed/kích thước ROI, ngày 27/11/2026):** Kiểm tra nhiễu Gaussian $\sigma=10$ và lưới cosine chu kỳ 3 px biên độ 22 (**Bảng 4.5**). Công thức chuẩn hóa mới theo top $1\%$ bin và $(1 - \ln q)$ triệt tiêu báo giả ở ROI $32^2$ từ **`0,283` xuống `0,000051`**, đồng thời đẩy độ nhạy lưới ở ROI $256^2$ từ **`0,103` lên `1,000`**.

**Bảng 4.5: Đối chứng số học cho bản sửa chuẩn hóa năng lượng 2D FFT (50 seed mỗi kích thước ROI).**

| Kích thước ROI | Điểm nhiễu TB *(Trước sửa)* | Điểm nhiễu TB *(Sau sửa)* | Điểm lưới trung vị *(Trước sửa)* | Điểm lưới trung vị *(Sau sửa)* |
| :---: | :---: | :---: | :---: | :---: |
| **32×32** | `0,283165` | **`0,000051`** | `0,595025` | **`0,882209`** |
| **48×48** | `0,104710` | **`0,000000`** | `0,674677` | **`1,000000`** |
| **64×64** | `0,037918` | **`0,000000`** | `0,836556` | **`1,000000`** |
| **96×96** | `0,000000` | **`0,000000`** | `0,552357` | **`1,000000`** |
| **128×128** | `0,000000` | **`0,000000`** | `0,275316` | **`1,000000`** |
| **256×256** | `0,000000` | **`0,000000`** | `0,103114` | **`1,000000`** |

2. **Đối chứng đầy đủ trên 716 ảnh test *Caught on Camera* (ngày 28/11/2026):** Thực hiện với `--workers 8` (39 phút, RAM đỉnh `1,2–1,4 GiB`, kiểm chứng tái tính lại 100% qua `replay-summaries.py` exit `0`, SHA-256 `ebe3d044...322524b9`, **Bảng 4.6** & **Hình 4.1b**). Kết quả cho thấy:
   - **`CoC Xception`** đạt **`AUC = 0,9847`** với tỷ lệ bắt giả **`86,5%`** (`308/356`) và báo nhầm ảnh thật chỉ **`3,3%`** (`12/360`) nhờ phù hợp miền quay lại màn hình;
   - **Kết quả âm tính ở DIP Logistic (`AUC = 0,329`):** Huấn luyện tuyến tính 13 đặc trưng trên `dev` gây báo nhầm tới **`62,8%`** ảnh thật trên `test`, chứng minh không được dùng thay thế heuristic;
   - **Cơ chế đánh đổi bất lợi của `deepfake_ensemble` hiện tại:** Đạt **`89,9%`** phát hiện giả nhưng kéo theo **`35,3%` (`127/360`) báo nhầm trên ảnh thật** (độ bền cụm theo 20 video nguồn thông qua 10.000 lần *cluster bootstrap*: sai khác tỷ lệ báo nhầm là `+31,9 đ%` `CI95 [19,4; 46,5]`). Phép **ablation phản thực tế** xác nhận **`122/127` (96%)** cảnh báo dương tính giả và **`152/320` (47,5%)** cảnh báo đúng đi qua cơ chế `promoted_from_member`, chủ yếu do `GenConViT-ED` lệch miền quay lại màn hình.

**Bảng 4.6: Kết quả đối chứng đầy đủ trên tập test Caught on Camera (716 ảnh cấp khung, 20 video nguồn tách biệt).**

| Bộ phát hiện / Biến thể đối chứng | Mẫu đo | ROC-AUC *(ghép cặp / eligible)* | Ảnh giả bị gắn cờ (`n=356`) | Ảnh thật báo nhầm (`n=360`) | Nhận xét khoa học |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`deepfake_cues` (DIP Heuristic)** | 709 / 716 | `0,458` | `19 / 356` (**5,3%**) | `30 / 360` (**8,3%**) | Đặc trưng DIP cổ điển đơn lẻ kích hoạt thấp trên ảnh quay màn hình. |
| **DIP Logistic** *(13 đặc trưng, $L_2=1$, dev)* | 709 / 716 | `0,329` | `130 / 356` (**36,5%**) | `226 / 360` (**62,8%**) | **Âm tính:** Overfit / lệch miền, báo nhầm 62,8% ảnh thật $\rightarrow$ **Không thay heuristic**. |
| **`deepfake_ml` (GenConViT-ED ONNX)** | 712 / 716 | `0,6412` | `182 / 356` (**51,1%**) *(89 xám)* | `119 / 360` (**33,1%**) *(116 xám)* | Nhiễu quang học màn hình làm sai lệch mạnh đầu ra mạng tổng quát. |
| **`deepfake_screen` (CoC Xception ONNX)** | 712 / 716 | **`0,9847`** | **`308 / 356` (86,5%)** *(22 xám)* | **`12 / 360` (3,3%)** *(12 xám)* | Đạt AUC 0,9847 và báo nhầm chỉ **3,3%** trên đúng miền *screen-recapture*. |
| **`deepfake_ensemble` (`v0.1` nền)** | 712 / 716 | `0,9032` | `320 / 356` (**89,9%**) *(18 xám)* | `127 / 360` (**35,3%**) *(45 xám)* | Bắt thêm 12 ảnh giả (+3,4 đ%) nhưng phát sinh **+115 báo nhầm** (+32,0 đ%). |
| **`deepfake_ensemble` (`v0.2` Domain-Gated)** | 712 / 716 *(529 quyết định)* | — | `311 / 356` (**87,36%**) *(decided TPR 95,11%)* | **`14 / 360` (`3,89%`)** *(decided FPR 6,93%)* | Replay `runtime-baseline.json`: giảm **-113 ca báo nhầm** nhờ `promotion_ml_thresh=0,90` & `screen_clear_veto=0,50`. |
| *Ablation (test): Bỏ `promotion`* | 716 | — | `168 / 356` (47,2%) *(170 xám)* | `5 / 360` (1,4%) | Xác nhận 122/127 (96%) báo nhầm và 152/320 cảnh báo đúng qua `promoted_from_member`. |
| *Ablation (test): Bỏ GenConViT* | 716 | — | `307 / 356` (86,2%) | `12 / 360` (3,3%) | Loại bỏ `115/127` báo nhầm; nguyên nhân chính xuất phát từ `GenConViT-ED`. |

3. **Nghiên cứu chọn lọc thiết kế Fusion trên tập `dev` (1.040 ảnh, 80 nhóm nguồn):** Nhằm không bao giờ dùng `test` để chọn tham số, nhóm đánh giá 5 ứng viên nền `C1..C5` (khi tính hiệu theo mẫu số đủ 40 nhóm nguồn/lớp trong `fusion-dev-results-v2.json` — sửa lỗi chia loãng 2× trên toàn 80 nhóm ở file sơ bộ cũ `C3: +4,6 / +10,9 đ%`) và bổ sung **`C6_domain_gated` (`v0.2`)** bằng 5-fold *GroupKFold* và 2.000 lần *cluster bootstrap* với trần $FPR \le 5\%$ (**Bảng 4.7**). **`C6_domain_gated`** (`promotion_ml_thresh = 0,90`, `screen_clear_veto = 0,50`) đạt **decided TPR `82,93%`** (`CI95 diff vs C1 [+3,87; +12,24] đ%`), **decided FPR `4,97%` $\le 5\%$**, fake flag yield `65,38%` và giữ nguyên real false-flag yield `3,27%` nên được tích hợp chính thức vào `configs/thresholds.yaml` bản `v0.2`.

**Bảng 4.7: Nghiên cứu chọn lọc 6 ứng viên Fusion trên tập phát triển dev Caught on Camera (1.040 ảnh, 5-fold GroupKFold, 2.000 cluster bootstrap).**

| Ứng viên thiết kế | Ảnh giả bật cờ (`TPR dev`) | Ảnh thật báo nhầm | `Decided FPR` | Đạt trần $FPR \le 5\%$? | So sánh chênh lệch so với C1 (`CI95 cluster`, mẫu số 40 nhóm/lớp) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **C1: `CoC-only`** *(Baseline)* | **64,8%** | **3,3%** | **3,41%** *(decided TPR 74,89%)* | **Đạt** | Chuẩn đối chiếu nền |
| **C2: Trung bình bỏ promotion** | 31,4% | 1,1% | 1,81% | Đạt | Mất hơn nửa khả năng phát hiện giả |
| **C3: Ensemble nền `v0.1`** | 74,0% | 25,2% | 28,73% | **Loại** | Fake yield `+9,27 đ%`, Real false-flag **`+21,94 đ%`** |
| **C4: Stacked Logistic** | 67,7% | 4,8% | 5,05% | **Loại nhẹ** | Vượt nhẹ trần `5%` ngoài fold |
| **C5: Gated Promotion (0,8)** | 64,8% | 3,3% | 3,41% | Đạt | Trùng C1 do điểm hiệu chuẩn hiếm khi chạm 0,8 |
| **`C6: Domain-Gated` (`v0.2` đã chọn)** | **65,38%** *(decided TPR **82,93%**)* | **3,27%** | **4,97%** | **Đạt** | **Thắng ngưỡng:** decided TPR **`+8,04 đ% CI95 [3,87; 12,24]`**, real yield diff `0,0` |

### 4.3.4. Thực nghiệm nghiên cứu Tăng cường cổ điển (`N=24`): Chỉ số nhìn đẹp không đồng nghĩa dễ phát hiện giả mạo

Chạy trên 24 cặp ảnh tổng hợp ($256^2$, tier `easy`, seed `20261106`), 6 phép suy giảm $\times$ 5 toán tử khôi phục (`unsharp`, `clahe`, `nlm`, `richardson_lucy`, `wiener` cả PSF đúng và PSF sai), tổng `1.025,6 s`, với 2.000 lần *percentile bootstrap* (**Bảng 4.8**). Kết quả bác bỏ ngộ nhận rằng ảnh nét/PSNR cao giúp phát hiện giả mạo tốt hơn:
- `Richardson–Lucy (oracle PSF)` trên mờ `gaussian` tăng mạnh PSNR (`+1,7582 dB`) và SSIM (`+0,0946`), nhưng làm Block-DCT mất dần đồng nhất hệ số nên **kéo tụt `Block IoU` xuống `-0,1086`** (`16/24 → 11/24` suspicious).
- `CLAHE` phá vỡ tương quan biên độ khối khiến Block-DCT sụp đổ về **`0/24`** ở mọi loại làm mờ.
- Dùng `Wiener (wrong PSF)` làm ảnh méo đi khiến PSNR giảm **`-3,2681 dB`**, nhưng vô tình làm tăng `keypoint IoU` (`+0,1173`) kèm theo **`3` cảnh báo giả trên ảnh gốc**. Kết quả này củng cố triệt để thiết kế tách rời *Tab Tăng cường* khỏi đường ống pháp y.

**Bảng 4.8: Trích xuất điển hình từ nghiên cứu tăng cường cổ điển (`N=24`, seed `20261106`): Chênh lệch ghép cặp và khoảng tin cậy 95%.**

| Nhánh suy giảm / Khôi phục | $\Delta\mathrm{PSNR}$ *(dB, CI95)* | $\Delta\mathrm{SSIM}$ *(CI95)* | $\Delta\text{Keypoint IoU}$ *(CI95)* | $\Delta\text{Block IoU}$ *(CI95)* | Kết luận phương pháp luận |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`gaussian / unsharp`** | **`+0,6068`** `[0,58; 0,63]` | **`+0,0369`** `[0,037; 0,037]` | `+0,0297` `[0,007; 0,054]` | `-0,0085` `[-0,019; 0,002]` *(0)* | PSNR/SSIM tăng nhưng Block IoU giao 0 |
| **`gaussian / clahe`** | **`-4,0900`** `[-4,38; -3,79]` | `-0,0344` `[-0,037; -0,032]` | `+0,0065` `[-0,028; 0,040]` *(0)* | **`-0,2705`** `[-0,346; -0,188]` | CLAHE xóa sạch phát hiện Block-DCT (`0/24`) |
| **`gaussian / richardson_lucy (oracle)`** | **`+1,7582`** `[1,68; 1,83]` | **`+0,0946`** `[0,094; 0,095]` | `+0,0978` `[0,069; 0,130]` | **`-0,1086`** `[-0,170; -0,053]` | Ảnh sắc nét hơn nhưng giảm mạnh Block IoU |
| **`gaussian / wiener (wrong)`** | **`-3,2681`** `[-3,50; -3,04]` | **`-0,0864`** `[-0,089; -0,084]` | **`+0,1173`** `[0,079; 0,159]` | **`-0,2356`** `[-0,309; -0,161]` | Ảnh méo tăng keypoint IoU nhưng sinh cảnh báo giả |
| **`awgn / nlm`** | **`+0,4999`** `[0,43; 0,57]` | **`+0,0282`** `[0,023; 0,034]` | `+0,0060` `[-0,025; 0,035]` *(0)* | `0,0000` *(0)* | Khử nhiễu nâng PSNR/SSIM nhưng không tăng detection |

### 4.3.5. Thực nghiệm trên ảnh chụp đa camera thực tế (Webcam, USB, Dual-Camera, Burst) và loạt ảnh thật đa miền

Nhằm kiểm chứng toàn diện hệ thống ngoài phạm vi ảnh tổng hợp, nhóm tiến hành thực nghiệm định lượng trên **bốn nguồn dữ liệu vật lý thật**: (1) toàn bộ **14 tệp ảnh thô PNG (`data/captures/`)** thu trực tiếp từ **Webcam tích hợp máy tính (`Integrated Webcam`, `dev0`)**, **Camera USB gắn ngoài (`USB Camera`, `dev1`)**, **Dual-Camera** và **2 phiên Burst (10 khung)**; (2) **137 khung ảnh quay lại từ màn hình** bằng camera thật thuộc *Caught on Camera* (`16` mẫu pilot 4 điều kiện + **`121` khung quay góc `h0-v15` và nghiêng gắt `h0-v45`** của camera `vivo-v21` trước màn hình `seewo`) [17]; (3) **12 chuỗi video kỹ thuật số** từ *GenConViT / FaceForensics++ / DFDC* [16]; và (4) cohort **20 cặp ảnh chụp tự nhiên `CoMoFoD` (`001..020_O/F` = `40` ảnh PNG kèm 20 mặt nạ chuẩn `_B`)**.

1. **Đối chứng cảm biến Webcam (`dev0`), Camera USB (`dev1`), Dual-Camera và 10 khung Burst (**Bảng 4.9**, **Hình 4.2**):**
   - Webcam tích hợp (`dev0`) cho phân bố sáng cân bằng (`Luma = 89,8–113,2`, tỷ lệ bão hòa sáng `clip ≤ 2,40%`, `LapVar = 173,4–229,1`), giúp `Haar Cascade` khóa đúng khung mặt và giữ cả 3 bộ dò Deepfake ổn định ở mức âm tính (`DeepfakeCues = 0,1227–0,1323`; `GenConViT-ED = 0,0089–0,0795`; `CoC Xception = 0,0076–0,0112`). Trên toàn bộ **10 khung Burst thuộc 2 phiên** (`S1_1351` và `S2_1405`), `CoC Xception` duy trì giá trị rất thấp (`0,0002–0,0020`), `DeepfakeCues` dao động hẹp (`0,1333–0,1894`, `10/10` dùng `haar_cascade`), riêng `GenConViT-ED` xuất hiện `1/10` khung (`f01` phiên `S1`) chạm nhẹ biên vùng xám (`0,3077`); chỉ số tĩnh `temporal_static_score = 0,4712` và `0,6030` phản ánh chuyển động ánh sáng tự nhiên giữa các khung liên tiếp.
   - Ngược lại, **Camera USB ngoài (`dev1`)** bị phơi sáng gắt (`Luma = 161,4`, **bão hòa sáng vùng trán `clip = 6,74% ≥ 240`**) kết hợp góc nghiêng khiến `Haar Cascade` chuyển về `central_fallback` (`DeepfakeCues = INCONCLUSIVE`, `score = null`); đồng thời nhiễu phơi sáng đẩy `GenConViT-ED` lên vùng xám `0,6525` (`INCONCLUSIVE`), trong khi `CoC Xception` nhờ 5 mốc *landmark* `YuNet` vẫn giữ `0,1034` (`NO_INDICATION`).
   - **Kiểm chứng cô lập `Dual-Camera` qua PNG chunk `ImageGuard.CaptureLayout` (`split_x = 640`):** Ảnh ghép `1280×480` từ `dev0 + dev1` cho độ lệch chuẩn nhiễu phần dư hai cảm biến chênh lệch gần **4 lần** ($\sigma_L = 5{,}158$ so với $\sigma_R = 1{,}275$). Cơ chế tách miền giúp `deepfake_cues` chọn độc lập `dual_left` (`0,1053 — NO_INDICATION`) mà không tạo cảnh báo giả chéo, còn `GenConViT-ED` / `CoC Xception` khóa về `NOT_APPLICABLE`. Phép hiệu chuẩn **`cam_calibrate`** kéo sáng nửa USB từ `164,5` xuống `86,1` (tiệm cận nửa Webcam `83,7`) và hạ tỷ lệ bão hòa sáng từ `7,71%` xuống `5,21%`.

**Bảng 4.9: Kết quả thực nghiệm trên 14 ảnh chụp trực tiếp từ Webcam máy tính (`dev0`), Camera USB (`dev1`), Dual-Camera và 2 phiên Burst.**

| Thiết bị / Phiên thu nhận | Luma / Bão hòa / `LapVar` | `DeepfakeCues` (`ROI source`) | `GenConViT-ED` `deepfake_ml` | `CoC` `deepfake_screen` | Nhận xét chuyên sâu & Cơ chế bảo vệ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Webcam (`dev0`, 13/11)** | `89,8` / `0,05%` / `173,4` | `0,1227` (`haar_cascade`) | `0,0795` (`NO_INDICATION`) | `0,0076` (`NO_INDICATION`) | Chiếu sáng cân đối; `Ensemble = 0,0651` âm tính ổn định. |
| **Webcam (`dev0`, 24/11)** | `113,2` / `2,40%` / `229,1` | `0,1323` (`haar_cascade`) | `0,0089` (`NO_INDICATION`) | `0,0112` (`NO_INDICATION`) | Độ nét cao nhất; `Ensemble = 0,0371`. |
| **USB ngoài (`dev1`, 13/11)** | `161,4` / **`6,74%`** / `169,1` | **`null`** / `central_fallback` | **`0,6525` (`INCONCLUSIVE`)** | `0,1034` (`NO_INDICATION`) | Bão hòa sáng vùng trán làm lệch `GenConViT`; 5-landmark `YuNet` giữ `CoC` ổn định. |
| **Dual-Cam `CaptureLayout`** | `1280×480` · `split_x=640` | `0,1053` (`dual_left`) | `NOT_APPLICABLE` | `NOT_APPLICABLE` | Cô lập $\sigma_L=5{,}158$ so với $\sigma_R=1{,}275$ (`4×`); khóa an toàn ONNX đa cảm biến. |
| **Hiệu chuẩn `cam_calibrate`** | USB `164,5→86,1` · `7,7→5,2%` | *(Chỉ quan sát)* | *(Cô lập)* | *(Cô lập)* | Cân bằng phơi sáng USB về khớp Webcam `83,7`, nâng `LapVar 168,4→747,2`. |
| **Burst `S1_1351` (`5 khung`)** | `110,8–114,8` / `≤0,19%` / `204–235` | `0,1333–0,1894` (`5/5` Haar) | `0,0090–0,3077` *(1 biên xám)* | `0,0003–0,0020` | `static_score = 0,4712`; `Ensemble = 0,0419–0,1745`. |
| **Burst `S2_1405` (`5 khung`)** | `99,0–99,7` / `0,00%` / `175–181` | `0,1465–0,1778` (`5/5` Haar) | `0,0236–0,1263` | `0,0002–0,0015` | `static_score = 0,6030`; `Ensemble = 0,0435–0,0943`. |

![Hình 4.2: Thực nghiệm thu nhận và phân tích trên ảnh chụp thực tế từ Webcam máy tính, Camera USB và Dual-Camera.](figures/v2/fig_14_real_cameras_analysis.png)

2. **Đối chứng định lượng trên 137 khung quay màn hình, 12 video số và 40 ảnh thật `CoMoFoD` (**Bảng 4.10**, **Hình 4.3**):**
   - Trên **16 ca `CoC` pilot** và **121 khung quay màn hình `vivo-v21 / seewo`**: tại góc `h0-v15`, `CoC Xception` giữ sạch `39/40` ảnh thật (median `0,0007`) và bắt `23/40` giả `SUSPICIOUS` + `8` xám (median `0,9110`); ngay cả khi nghiêng gắt `h0-v45`, `CoC Xception` vẫn bắt tới **`27/39` giả (`+5` xám, median `0,9729`)** và sạch `2/2` thật (`0,0001–0,0019`), vượt trội `GenConViT-ED` (`1/40` ở `h0-v15` và `11/39` ở `h0-v45`, đồng thời đẩy `2/40` + `9/40` xám ảnh thật khiến `Ensemble` báo nhầm `3/40`).
   - Trên **12 chuỗi video kỹ thuật số thuần (`FF++/DFDC`)**: `GenConViT-ED` bắt **`6/6` giả (`0,9153–0,9999`)** và sạch `0/6` thật (`0,0349–0,4982`), trong khi `CoC Xception` trả `0,0000–0,0025` trên mẫu ghép số thuần (`azlfodrdst`, `sample_2`, `sample_3`), chứng minh hai miền *Screen-Recapture* và *Digital Deepfake* hoàn toàn tách biệt (**Phần 5.3**).
   - Trên **cohort 20 cặp ảnh thật ngoài tự nhiên `CoMoFoD` (`001..020_O/F`, tổng `40` ảnh PNG)**: `copy_move_block` cho độ chính xác định vị vượt trội trên ảnh lossless tự nhiên với **Macro `IoU = 0,7074` (`median = 0,8243`)**, bắt `13/20` `SUSPICIOUS` (`+6` `INCONCLUSIVE`, `score = 0,0000–0,1524`) và giữ sạch **`17/20` ảnh gốc `_O`** (`1/20` báo nhầm, `2` xám). Trái lại, `copy_move_keypoint` không bỏ sót ca giả nào (`15/20` `SUSPICIOUS` + `5` xám, `Macro IoU = 0,3491`, `score = 4..333`), nhưng báo nhầm tới **`10/20` `SUSPICIOUS` (`+9` xám)** trên ảnh thật `_O` do mật độ tán lá/hình học lặp tự nhiên, khẳng định giá trị bắt buộc của việc đối chứng song song hai nhánh Copy-Move.

**Bảng 4.10: Đối chứng trên 137 khung quay màn hình (`CoC`), 12 video số và 40 ảnh tự nhiên `CoMoFoD`.**

| Nhóm dữ liệu thực tế (`n`) | `DeepfakeCues` / *Keypoint* | `GenConViT-ED` / *Block-DCT* | `CoC Xception` (`deepfake_screen`) | Kết luận định lượng thực địa |
| :--- | :---: | :---: | :---: | :--- |
| **CoC Pilot Thật / Giả** (`8 / 8`) | `1/8` xám thật · `0/8` giả | Thật: `5/8` xám · Giả: `0,0587–0,9686` | **Thật `0/8` (`≤0,026`) · Giả `7/8` (`0,907–1,000`)** | `CoC Xception` ổn định trên 4 điều kiện quay; `GenConViT` bỏ sót ca tối và nhiễu moiré. |
| **CoC Góc `h0-v15` Thật** (`n=40`) | `1/40` xám · `39/40` sạch (med `0,1641`) | **`2/40` giả + `9/40` xám** (med `0,1978`) | **`39/40` sạch · `1/40` báo nhầm** (med **`0,0007`**) | `GenConViT` phát sinh `3/40` cảnh báo dương tính giả trên `Ensemble`. |
| **CoC Góc `h0-v15` Giả** (`n=40`) | `1/40` xám · med `0,1602` | `1/40` cờ + `21/40` xám (med `0,3147`) | **`23/40` cờ + `8/40` xám** (med **`0,9110`**) | `CoC Xception` đạt độ nhạy cao hơn ở góc quay thấp. |
| **CoC Góc gắt `h0-v45` Giả / Thật** (`39 / 2`) | Giả: `1/39` xám · Thật: `2/2` sạch | Giả: `11/39` (`+22` xám) · Thật: `2/2` xám | **Giả `27/39` (`+5` xám, med `0,9729`) · Thật `2/2` sạch** | `CoC Xception` giữ ổn định ngay ở góc nghiêng dọc `45°`. |
| **FF++ / DFDC Giả số / Thật** (`6 / 6`) | Giả: `0,086–0,262` · Thật: `0,150–0,223` | **Giả `6/6` (`0,915–1,000`) · Thật `0/6`** | Giả: `0,0000` ở ghép số thuần · Thật `0/6` | `GenConViT-ED` vượt trội khi không qua màn hình quay lại. |
| **CoMoFoD Tự nhiên `_F` / `_O`** (`20 / 20`) | **`_F`: `15/20` (`+5` xám), `IoU 0,3491` · `_O`: `10/20` báo nhầm** | **`_F`: `13/20` (`+6` xám), `IoU 0,7074` (`med 0,824`) · `_O`: `17/20` sạch** | `ELA = NOT_APPLICABLE` (PNG) | Trên ảnh lossless tự nhiên, `Block` đạt IoU gấp đôi và ít báo nhầm hơn `Keypoint`. |

![Hình 4.3: Thực nghiệm sàng lọc trên 10 ảnh Deepfake thực tế và đối chứng thật đa miền (Camera quay màn hình và Kỹ thuật số).](figures/v2/fig_15_real_deepfake_showcase.png)

### 4.3.6. Thực nghiệm khép kín gắn khuôn mặt Deepfake (Face-Swap) lên ảnh Webcam/USB thực tế và kiểm chứng khả năng phát hiện

Để chứng minh trực tiếp năng lực phát hiện của các mô hình Deepfake theo đúng yêu cầu đề tài nghiên cứu (*chuyển một ảnh chân dung thật sạch thu trực tiếp từ phần cứng sang ảnh đã bị hoán đổi khuôn mặt rồi kiểm chứng lại trên cùng hệ thống*), nhóm xây dựng quy trình tổng hợp **Face-Swap khép kín** trong mô-đun `evaluation/face_swap_demo.py` và hộp thoại *Tạo kịch bản ảnh mẫu (Mục 5)*. Dữ liệu đầu vào gồm **3 ảnh thật chụp từ camera phần cứng** (`Webcam_dev0_Nov13`, `Webcam_dev0_Nov24`, `USB_dev1_Nov13`) kết hợp với **3 nguồn khuôn mặt đối chứng** (`CoC_case03_fake`, `CoC_case01_real`, `FFpp_0017_fake`) cùng hai cấu hình hậu xử lý (`poisson` nguyên bản và `poisson + bilateral skin smoothing`). Kết quả định lượng trước và sau khi gắn mặt được trình bày tại **Bảng 4.11** và **Hình 4.4**.

**Bảng 4.11: Kết quả thực nghiệm khép kín gắn khuôn mặt Deepfake (Face-Swap) lên 3 ảnh chân dung chụp từ Webcam và Camera USB.**

| Ảnh nền camera & Kịch bản gắn mặt | Chế độ hòa trộn | `DeepfakeCues` *(6 trụ cột)* | `GenConViT-ED` (`deepfake_ml`) | `CoC Xception` (`deepfake_screen`) | `deepfake_ensemble` *(Kết luận)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Webcam_dev0_Nov13` — Ảnh gốc sạch** | — | `0,1227` *(Âm tính)* | `0,0795` *(Âm tính)* | `0,0076` *(Âm tính)* | **`0,0651`** *(Âm tính)* |
| `+ CoC_case03_fake` *(mặt nạ `8,22%`)* | `poisson` | `0,3886` | **`0,9999`** | **`0,9969`** | **`0,8631`** *(Nghi vấn)* |
| `+ CoC_case03_fake` | `poisson + smooth` | `0,5022` *(Vùng xám)* | **`1,0000`** | **`0,9942`** | **`0,8874`** *(Nghi vấn)* |
| `+ CoC_case01_real` *(nguồn thật)* | `poisson + smooth` | `0,4215` | **`1,0000`** | `0,0553` *(Âm tính)* | **`0,5565`** *(Nghi vấn)* |
| `+ FFpp_0017_fake` | `poisson + smooth` | `0,5062` *(Vùng xám)* | **`1,0000`** | **`0,9975`** | **`0,8894`** *(Nghi vấn)* |
| **`Webcam_dev0_Nov24` — Ảnh gốc sạch** | — | `0,1323` *(Âm tính)* | `0,0089` *(Âm tính)* | `0,0112` *(Âm tính)* | **`0,0371`** *(Âm tính)* |
| `+ CoC_case03_fake` *(mặt nạ `9,14%`)* | `poisson` | `0,3619` | **`1,0000`** | **`0,9968`** | **`0,8571`** *(Nghi vấn)* |
| `+ CoC_case03_fake` | `poisson + smooth` | `0,3805` | **`1,0000`** | **`0,9979`** | **`0,8616`** *(Nghi vấn)* |
| `+ CoC_case01_real` *(nguồn thật)* | `poisson + smooth` | `0,3735` | **`1,0000`** | `0,3235` *(Vùng xám)* | **`0,6353`** *(Nghi vấn)* |
| `+ FFpp_0017_fake` | `poisson + smooth` | `0,4265` | **`1,0000`** | **`0,9969`** | **`0,8715`** *(Nghi vấn)* |
| **`USB_dev1_Nov13` — Ảnh gốc phơi sáng gắt** | — | `null` *(fallback)* | `0,6525` *(Vùng xám)* | `0,1034` *(Âm tính)* | **`0,4172`** *(Vùng xám)* |
| `+ CoC_case03_fake` *(mặt nạ `3,90%`)* | `poisson` | `null` *(fallback)* | `0,6447` *(Vùng xám)* | `0,1854` *(Âm tính)* | `0,4478` *(Vùng xám)* |
| `+ CoC_case03_fake` | `poisson + smooth` | `null` *(fallback)* | **`0,8003`** | `0,2229` *(Âm tính)* | **`0,5528`** *(Nghi vấn)* |
| `+ FFpp_0017_fake` | `poisson` | `null` *(fallback)* | **`0,9706`** | `0,4307` *(Vùng xám)* | **`0,7393`** *(Nghi vấn)* |
| `+ FFpp_0017_fake` | `poisson + smooth` | `null` *(fallback)* | **`0,9201`** | `0,2003` *(Âm tính)* | **`0,6116`** *(Nghi vấn)* |

Từ **Bảng 4.11**, có thể rút ra ba nhận xét khoa học quan trọng đối với kiểm thử khép kín:
1. **Nhạy bén tuyệt đối trên ảnh Webcam chuẩn sáng (`dev0_Nov13`, `dev0_Nov24`):** Trước khi gắn mặt, cả hai ảnh đều đạt trạng thái sạch toàn diện (`deepfake_ensemble = 0,0371–0,0651`). Ngay sau khi hoán đổi khuôn mặt giả (`CoC_case03_fake` hoặc `FFpp_0017_fake`), cả `GenConViT-ED` (`0,9999–1,0000`) lẫn `CoC Xception` (`0,9942–0,9979`) đều kích hoạt vượt ngưỡng, đẩy điểm hợp nhất `deepfake_ensemble` tăng từ **13 đến 23 lần** lên **`0,8571–0,8894` (`SUSPICIOUS_INDICATION`)**.
2. **Phân tách rõ vai trò phát hiện ghép lai (`GenConViT-ED`) và dấu vết nguồn quay màn hình (`CoC Xception`):** Khi sử dụng khuôn mặt nguồn *thật* (`CoC_case01_real`) gắn lên nền Webcam qua hòa trộn Poisson và làm mịn da, `GenConViT-ED` vẫn nhận diện được bất thường biên ghép tổng hợp (`1,0000`, `Ensemble = 0,5565–0,6353`), trong khi `CoC Xception` giữ ở mức âm tính hoặc xám (`0,0553–0,3235`) do khuôn mặt nguồn không chứa moiré/tái chụp màn hình. Trái lại, nhánh DIP `deepfake_cues` tăng từ `0,1227–0,1323` lên `0,3619–0,5062` (đạt vùng xám `INCONCLUSIVE` khi có làm mịn da vì bộ lọc song phương làm suy giảm vi kết cấu bề mặt).
3. **Biên giới hạn thực tế trên Camera USB phơi sáng gắt (`USB_dev1_Nov13`):** Do đầu nghiêng và trán bão hòa sáng (`clip = 6,74%`), diện tích vùng mặt nạ hoán đổi chỉ chiếm **`3,90%`** toàn khung (so với `8,22%–9,14%` trên Webcam), đồng thời `Haar Cascade` rơi về `central_fallback` (`deepfake_cues = null`). Nhờ có hậu xử lý làm mịn da hoặc thay bằng nguồn `FFpp_0017_fake`, `GenConViT-ED` mới tăng từ `0,6447` (`INCONCLUSIVE`) lên `0,8003–0,9706`, kéo `deepfake_ensemble` chuyển sang **`SUSPICIOUS_INDICATION` (`0,5528–0,7393`)**. Điều này minh họa trực quan ảnh hưởng của góc chụp và phơi sáng tới độ tin cậy của mô hình sinh trắc học mặt.

![Hình 4.4: Thực nghiệm khép kín gắn khuôn mặt Deepfake (Face-Swap) lên ảnh chụp Webcam máy tính và Camera USB: hàng trên hiển thị ảnh gốc và kết quả sau hòa trộn Poisson kèm làm mịn da; hàng dưới đối chứng sự nhảy vọt điểm số của các bộ dò.](figures/v2/fig_20_faceswap_before_after.png)

## 4.4. Phân tích hiệu năng wall-clock và nút thắt tính toán

Đo thời gian thực thi bằng `scripts/bench_methods.py` trên 4 kích thước ảnh vuông $256^2 \rightarrow 2048^2$ px (seed `424242`, lặp 3 lần lấy trung vị `median_s`, không persist đĩa) (**Bảng 4.12** và **Hình 4.5**).

**Bảng 4.12: Thời gian chạy wall-clock `median_s` (giây) của các phương pháp theo 4 mức kích thước ảnh (256 → 2048 px).**

| Phương pháp / Pipeline | `256 × 256` | `512 × 512` | `1024 × 1024` | `2048 × 2048` | Hệ số tăng `1024 → 2048` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`copy_move_keypoint`** *(SIFT BF)* | `0,0283` | `0,1460` | `1,6158` | **`47,6035`** | **$\times 29{,}46$** |
| **`copy_move_block`** *(cap `768 px`)* | `0,5125` | `2,1161` | `5,9247` | **`6,8929`** | $\times 1{,}16$ *(ổn định nhờ cap)* |
| **`ela`** *(sweep 4 mức JPEG)* | `0,0211` | `0,0868` | `0,3561` | `1,4772` | $\times 4{,}15$ |
| **`frequency_analysis`** *(FFT2 + blockiness)* | `0,0057` | `0,0265` | `0,1060` | `0,4725` | $\times 4{,}46$ |
| **`splicing_cues`** | `0,0020` | `0,0097` | `0,0354` | `0,1464` | $\times 4{,}13$ |
| **`noise_inconsistency`** | `0,0023` | `0,0102` | `0,0462` | `0,1405` | $\times 3{,}04$ |
| **`noise_local`** *(two-tier MAD)* | `0,0024` | `0,0079` | `0,0290` | `0,1044` | $\times 3{,}60$ |
| **`AnalysisService`** *(`kp+bl+ela+EXIF`)* | `0,5254` | `2,1751` | `6,2455` | **`51,2210`** | Chi phối bởi `keypoint` |

![Hình 4.5: Biểu đồ hiệu năng wall-clock theo thang logarit trục Y từ 256 px đến 2048 px trên 6 nhóm phương pháp và AnalysisService, chỉ rõ hiện tượng tăng vọt phi tuyến của BFMatcher SIFT ở 2048 px.](figures/v2/fig_09_runtime_chart.png)

Hồ sơ **`cProfile`** ở bản nền `v0.1` tại `2048 px` (**Bảng 4.12**) chỉ rõ: khi `nfeatures = 0`, số lượng điểm SIFT tăng tuyến tính theo diện tích ($\times 4$), kéo chi phí so khớp **`cv2.BFMatcher.knnMatch`** tăng nhảy vọt $\times 29{,}46$ lên **`47,60 s`**, trở thành nút thắt chi phối đường ống. Ở bản cập nhật **`v0.2` (30/11/2026)**, bằng cách giới hạn `keypoint.nfeatures = 8000`, phân mảnh `BFMatcher` theo chunk (hỗ trợ `cancel`), và chiếu trực tiếp 24 hệ số zigzag cho `Block-DCT`, kết quả đo lại qua `bench_methods.py` (`Python 3.14.2`, `OpenCV 4.14.0`, seed `424242`) hạ thời gian tại `2048 × 2048` như sau: **`copy_move_keypoint` còn `0,9078 s`** (nhanh gấp **`52,4×`**), **`copy_move_block` còn `2,7010 s`**, và **`AnalysisService` (không persist) còn `3,3411 s`** (nhanh gấp **`15,3×`** so với `51,22 s`).

> **Ghi chú cập nhật `v0.2` cho Bảng 4.11 & 4.12:** Số liệu cột `deepfake_ensemble` trong Bảng 4.11 ghi nhận đợt chạy `v0.1` trước khi kích hoạt `screen_clear_veto = 0,50`. Với quy tắc `C6_domain_gated` ở `v0.2`, các ca quay màn hình thực thụ (`+ CoC_case03_fake`, `+ FFpp_0017_fake` trên `Webcam`) có `CoC > 0,99` vẫn giữ `SUSPICIOUS_INDICATION`, còn các ca gắn mặt không chứa moiré màn hình (`CoC <= 0,50`) sẽ bị `deepfake_ensemble` hạ thận trọng về `INCONCLUSIVE` trong khi `deepfake_ml` (`GenConViT-ED`) vẫn đánh dấu `SUSPICIOUS_INDICATION` độc lập ở `overall_verdict`. Tương tự, `DeepfakeCues` bổ sung tầng `yunet_fallback` giúp phục hồi khung mặt trên `USB_dev1_Nov13`.

## 4.5. Giới thiệu giao diện phần mềm và hướng dẫn thực thi chi tiết

### 4.5.1. Giới thiệu giao diện trực quan 5 màn hình và 3 hộp thoại trình diễn

1. **Tab *Phân tích* (`AnalyzeScreen` — Hình 4.6):** Vùng bên trái hiển thị ảnh kèm danh sách chọn lớp phủ mặt nạ/nhiệt (*Overlay*); vùng bên phải cung cấp nút *Mở ảnh…*, *Chụp từ Camera…*, *Tạo kịch bản ảnh mẫu…*, **Trình diễn trực tiếp (Camera & Deepfake)…**, quản lý *Mốc cùng phiên*, **11 checkbox phương pháp** (kèm 3 preset *Mặc định (3)*, *Chế độ Camera / AI*, *Tất cả* và nút nạp mô hình DIP `.json`), tiến trình hủy/chạy, **biểu ngữ kết luận** (`VerdictBanner`), các thẻ điểm chi tiết và nút xuất báo cáo Markdown hay chuyển sang Tab Tăng cường. Trong minh họa chạy trên ảnh thực tế **`028_F.png` (tập CoMoFoD)**, nhánh `Keypoint SIFT` xác minh **`81` cặp affine** (`454 ms`) và `Block-DCT` cho điểm **`0,1089`** (`3.449 ms`), kích hoạt đồng thuận biểu ngữ *Có dấu hiệu nghi vấn*.

![Hình 4.6: Giao diện Desktop PySide6 — Tab Phân tích sau khi phân tích hoàn tất ảnh thật Copy-Move CoMoFoD (028_F.png): hiển thị lớp phủ mặt nạ vùng sao chép, biểu ngữ Có dấu hiệu nghi vấn và các thẻ điểm 81 cặp SIFT / Block-DCT 0,1089.](figures/v2/fig_10_gui_analyze_current.png)

2. **Hộp thoại *Phòng trình diễn trực tiếp Camera USB & Đối chứng Deepfake* (`LiveDemoStudioDialog` — Hình 4.8) và *Tạo kịch bản ảnh mẫu Face-Swap / Live Copy-Move* (Hình 4.7):** Để trình bày trực quan trước hội đồng với thiết bị Camera USB gắn ngoài và Webcam tích hợp, `LiveDemoStudioDialog` kết hợp hai chế độ trên cùng một màn hình chia đôi: khung bên trái hiển thị luồng camera thời gian thực qua `CAP_DSHOW` kèm tên thiết bị thân thiện (`[0] Integrated Webcam`, `[1] USB Camera` qua `QMediaDevices`), bộ lọc `probe_camera_details()`, lớp phủ khung mặt và 5 mốc `YuNet`, chỉ số `FPS / Luma / Độ nét Laplacian` và cảnh báo tự động khi phơi sáng bão hòa hoặc quá tối (`detect_exposure_warning()`); khung bên phải thực hiện đối chứng khép kín một chạm giữa ảnh gốc vừa chụp và ảnh đã gắn mặt Deepfake (*Poisson + Làm mịn da*) bằng cả 4 bộ dò, hiển thị song song mặt nạ vùng nghi vấn, độ nhảy điểm `Ensemble` (`0,0371 → 0,8616`, Δ = `+0,8245` trên `Webcam_dev0_Nov24`) và xuất ảnh đối chứng `.png`, đồng thời tích hợp thêm nút **Kiểm chứng Quay màn hình qua USB (CoC + FFT)**, **Chụp & Tạo Copy-Move trên ảnh thật** và **Chụp đối chứng 2 Camera (Webcam + USB)**. Khi thao tác trên từng ảnh tĩnh đang mở, hộp thoại *Tạo kịch bản ảnh mẫu* cung cấp đủ 6 kịch bản gồm **Mục 5 (Face-Swap)** và **Mục 6 (Live Copy-Move)** để chuyển thẳng sang `AnalyzeScreen` (**Hình 4.7**).

![Hình 4.7: Quy trình trình diễn khép kín trên giao diện PySide6: Hộp thoại Tạo kịch bản ảnh mẫu (Mục 5 — Gắn khuôn mặt Deepfake lên ảnh Webcam_dev0_Nov24) và kết quả AnalyzeScreen phát hiện đồng loạt ở Deepfake ML, Deepfake qua màn hình cùng lớp phủ vùng mặt.](figures/v2/fig_21_gui_faceswap_demo.png)

![Hình 4.8: Phòng trình diễn trực tiếp Camera USB & Đối chứng Deepfake (LiveDemoStudioDialog): khung trái hiển thị xem trước kèm 5 mốc YuNet và thông số quang học; khung phải đối chiếu song song ảnh gốc (Ensemble 0,0371) và ảnh gắn Deepfake (Ensemble 0,8616, lớp phủ vùng mặt nghi vấn 9,14%).](figures/v2/fig_22_gui_live_demo_studio.png)

3. **Hộp thoại *Chụp ảnh Camera* đa nguồn (Hình 4.9):** Hộp thoại Camera quét cổng thiết bị thực tế kèm tên hệ thống (`probe_camera_indices` & `QMediaDevices`), bổ sung nút *Bật xem trực tiếp* có HUD khung mặt/cảnh báo sáng, cho phép chọn *Webcam*, *USB ngoài*, *Dual-Camera* (chụp tuần tự tránh nghẽn băng thông USB), *IP/IoT HTTP*, bật *Burst 5 khung*, hiển thị trực tiếp chẩn đoán quang học `ipkit` trên khung hình Webcam thật (`Luma = 89,8/255`, `Otsu = 104`, `LapVar = 173`, bão hòa sáng `0%`) và xem trước 6 trụ cột (`0,123/1`, `roi_source = haar_cascade`) trước khi *Chấp nhận khung*.

![Hình 4.9: Giao diện hai hộp thoại chức năng: (a) Chụp ảnh Camera đa nguồn đang hiển thị khung hình Webcam thực tế (dev0) kèm chẩn đoán ipkit; (b) Tạo kịch bản ảnh mẫu tổng hợp phục vụ trình diễn.](figures/v2/fig_11_gui_camera_and_sample_dialogs.png)

4. **Tab *Tăng cường (Chỉ xem)* (`EnhanceScreen` — Hình 4.10):** Hiển thị biểu ngữ tách biệt phi pháp y, cho phép chọn 7 toán tử (*Unsharp*, *CLAHE*, *NLM*, *Siêu phân giải cổ điển Bicubic + IBP*, *Hiệu chuẩn Camera*, *Làm nét Miền tần số*, *NAFNet AI*), theo dõi `PSNR`, `SSIM`, `Laplacian Variance` (trên mẫu ảnh thật `028_O.png` làm mờ: `PSNR = 42,96 dB`, `SSIM = 0,9927`, độ nét tăng `42,1 → 72,1`), kéo **thanh trượt hòa trộn 0–100%** và xuất tệp `*.view.png` kèm sidecar JSON.

![Hình 4.10: Giao diện Tab Tăng cường (Chỉ xem) sau khi thực thi Siêu phân giải IBP (scale=2, iter=3) trên ảnh chụp thực tế (028_O.png): hiển thị biểu ngữ phi pháp y, thanh trượt 65% và chỉ số PSNR/SSIM/Laplacian.](figures/v2/fig_12_gui_enhance_current.png)

5. **Tab *Lịch sử*, *Thống kê* và *Cài đặt* (Hình 4.11):** *Lịch sử* đọc danh sách từ SQLite WAL hỗ trợ *Mở lại*, *Xuất báo cáo*, *Xóa đồng bộ artifact*; *Thống kê* tổng hợp số phiên, thời gian trung bình và phân bố verdict; *Cài đặt* hiển thị cây toàn bộ ngưỡng trong `configs/thresholds.yaml` dạng chỉ đọc kèm phiên bản thư viện và `Thresholds hash` (`28ba982b7ffcbb4a`).

![Hình 4.11: Tổng hợp ba màn hình quản trị của ImageGuard Forensics: (a) Tab Lịch sử 3 phiên trong SQLite WAL; (b) Tab Thống kê phiên; (c) Tab Cài đặt hiển thị cây tham số configs/thresholds.yaml ở chế độ chỉ đọc.](figures/v2/fig_13_gui_history_stats_settings.png)

### 4.5.2. Hướng dẫn thực thi nhanh và kịch bản trình diễn trực tiếp (Live Demo)

**Bước 1 — Cài đặt môi trường & kiểm chứng sẵn sàng phần cứng trước khi trình diễn (Windows PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,lama]"
.\.venv\Scripts\python.exe scripts\verify_env.py --check
.\.venv\Scripts\python.exe scripts\demo_preflight.py --smoke-live --camera 0
```

**Bước 2 — Khởi chạy Giao diện Đồ họa Desktop (GUI) một chạm kèm tiền kiểm:**

```powershell
.\Chay_Demo_Bao_Ve.bat
.\.venv\Scripts\python.exe -m imageguard gui
.\.venv\Scripts\python.exe -m imageguard gui path\to\sample.jpg
```

*(Phím tắt trình diễn nhanh: `Ctrl+Shift+D` mở Phòng trình diễn trực tiếp, `Ctrl+Shift+C` mở Chụp Camera, `F5` chạy phân tích; bên trong Phòng trình diễn trực tiếp dùng `F8` bật/dừng Camera, `F5` Face-Swap, `F6` Quay màn hình USB, `F7` Live Copy-Move.)*

**Bước 3 — Kịch bản trình diễn khép kín đối chứng Camera thật và ảnh gắn Deepfake:**
- **Cách 1 — Trình diễn nhanh một chạm trong *Phòng trình diễn trực tiếp (`LiveDemoStudioDialog`)*:**
  1. Từ Tab *Phân tích*, nhấn **Trình diễn trực tiếp (Camera & Deepfake)…**, chọn thiết bị Camera USB (`[1] USB Camera`) hoặc Webcam (`[0] Integrated Webcam`) và nhấn *Bật Camera trực tiếp* để kiểm tra khung mặt `YuNet` và cảnh báo ánh sáng theo thời gian thực. Có thể bật tùy chọn *Gắn Deepfake trực tiếp lên khung Camera* để trình chiếu ghép mặt tức thời.
  2. Chọn khuôn mặt nguồn (mặc định `CoC Deepfake mẫu (case-03)`) cùng chế độ hòa trộn *Poisson + Làm mịn da*, rồi nhấn **Chụp & Đối chứng Khép kín: Ảnh gốc so với Gắn Deepfake**.
  3. Quan sát hai thẻ kết quả song song hiển thị ngay điểm của từng bộ dò (`DeepfakeCues`, `GenConViT-ED`, `CoC Xception`, `Ensemble hợp nhất`), độ biến thiên $\Delta$ Ensemble và lớp phủ mặt nạ đỏ trên ảnh ghép; sau đó có thể nhấn *Lưu ảnh ghép đối chứng (.png)* hoặc *Mở ảnh Deepfake vào Phân tích*. Ngoài ra, có thể hướng Camera USB cầm tay vào màn hình điện thoại bấm **Kiểm chứng Quay màn hình qua USB (CoC + FFT)** hoặc hướng xuống bề mặt bất kỳ bấm **Chụp & Tạo Copy-Move trên ảnh thật** để kiểm chứng tức thời `SIFT Keypoint` và `Block-DCT`.
- **Cách 2 — Thao tác từng bước trên màn hình chính (`AnalyzeScreen`):** Chụp ảnh từ nút *Chụp từ Camera…*, chạy preset *Chế độ Camera / AI* để xác nhận ảnh gốc sạch, mở *Tạo kịch bản ảnh mẫu…* → **Mục 5** (*Gắn khuôn mặt Deepfake lên ảnh thật*) để tạo phiên bản Face-Swap trên chính ảnh vừa chụp, rồi nhấn *Chạy phân tích* để kiểm chứng cờ nghi vấn và lớp phủ định vị.

**Bước 4 — Phân tích tự động qua Dòng lệnh (CLI) xuất JSON chuẩn hợp đồng:**

```powershell
.\.venv\Scripts\python.exe -m imageguard analyze sample.jpg --no-persist
.\.venv\Scripts\python.exe -m imageguard analyze face.png `
  --methods deepfake,deepfake_ml,deepfake_screen,deepfake_ensemble
```

**Bước 5 — Giám sát thư mục (Ingest) và Đánh giá định lượng (`eval` / `evaluate_deepfake_ensemble`):**

```powershell
.\.venv\Scripts\python.exe -m imageguard ingest once .\inbox --config docs\examples\ingest.example.yaml
.\.venv\Scripts\python.exe -m imageguard ingest watch .\inbox --config data\ingest\config.yaml
.\.venv\Scripts\python.exe -m imageguard eval --dataset synth --root data\synth --split dev --methods keypoint,block
.\.venv\Scripts\python.exe scripts\evaluate_deepfake_ensemble.py --manifest data\deepfake\manifest.json --root data\deepfake --workers 8
```

---

# PHẦN 5. KẾT LUẬN

## 5.1. Đánh giá kết quả đạt được

Đồ án **ImageGuard Forensics** đã hoàn thành toàn diện các mục tiêu thiết kế, kết nối chặt chẽ giữa lý thuyết Xử lý ảnh số kinh điển với thực hành kỹ thuật phần mềm chuẩn mực:
1. **Kiến trúc vững chắc & kiểm chứng phần mềm triệt để:** `30.265 LOC` (`137` tệp) sạch lỗi tĩnh (`ruff` 0 lỗi), vượt qua **`2.290/2.290` ca kiểm thử thực thi tự động** (`pytest`, `9 skipped` do quyền symlink Windows), cách ly hoàn toàn nhánh *Enhance* / `ipkit` khỏi kết luận pháp y, bảo vệ tệp vào qua `safe_open()`, kiểm chứng E2E cả CLI/GUI/SQLite WAL/Camera 0+1/`NAFNet` lẫn đóng gói PyInstaller `ImageGuard.exe`.
2. **Làm chủ thuật toán Xử lý ảnh số từ gốc:** Triển khai đầy đủ hai nhánh Copy-Move bổ trợ nhau (đạt `94/103` edited recall & `IoU = 0,4607` với Keypoint; `0/103` gắn cờ ảnh gốc với Block-DCT trên cohort CASIA-CMFD 103 cặp [15]), hoàn thiện bộ **17 mô-đun thuần NumPy `ipkit`** bám sát toàn bộ Chương 2–7 [1, 2], đường ống 6 trụ cột phát hiện bất thường mặt và thu nhận đa camera an toàn.
3. **Thực nghiệm trung thực, minh bạch cơ chế:** Báo cáo thẳng thắn cổng `criterion-B FAIL` trên Block `.007` (`+1 < +5`), kết quả âm tính DIP Logistic (`AUC = 0,329`), nghịch lý tăng cường cổ điển (`N=24`: tăng PSNR không tăng khả năng phát hiện), thực nghiệm đối chứng nhân quả cơ chế `promoted_from_member` trên 716 ảnh *Caught on Camera* (`CoC Xception` `AUC = 0,9847`, báo nhầm `3,3%` so với Ensemble `35,3%` [17]) và quy trình thực nghiệm khép kín gắn khuôn mặt Face-Swap trực tiếp lên ảnh Webcam/USB thật (nâng điểm phát hiện từ `0,0371–0,0651` lên `0,8571–0,8894`).

## 5.2. Hạn chế hiện tại và các trường hợp thất bại điển hình

Các giới hạn phương pháp luận đã được tài liệu hóa và khóa cứng bằng kiểm thử tự động tại **Bảng 5.1**, đi kèm ba hạn chế hệ thống còn tồn đọng:
- **Không xác thực nguồn gốc camera hay kết luận thật/giả tuyệt đối:** `NO_INDICATION` không đồng nghĩa ảnh gốc nguyên bản; nhật ký `custody.jsonl` ghi nhãn do người vận hành và đồng hồ hệ thống cung cấp (`operator_supplied`, `filesystem_unverified`).
- **Biên giới hạn giữa tốc độ, vùng mặt & phân tách miền:** Ở bản `v0.1`, `keypoint` từng mất `47,60 s` tại `2048 px` và `deepfake_ensemble` gây `35,3%` báo nhầm quay màn hình. Sang bản `v0.2` (30/11/2026), hai nút thắt này đã được xử lý căn bản (`keypoint` còn `0,91 s` nhờ `nfeatures = 8000` + chunked `BFMatcher`; `C6_domain_gated` giảm báo nhầm `CoC test` xuống `3,89%`; ONNX hỗ trợ tối đa `max_faces = 4`), song vẫn tồn tại hai giới hạn: (a) vì `CoC` chỉ học quay màn hình, `screen_clear_veto = 0,50` cũng chặn promote ở `deepfake_ensemble` trên deepfake số thuần (người dùng cần xem song song `deepfake_ml` trong preset *Camera / AI*); (b) `deepfake_cues` / ONNX vẫn nhạy với trang điểm, phơi sáng gắt hay họa tiết lặp thật; chế độ Dual-Camera vẫn đọc tuần tự hai thiết bị (chưa đồng bộ phần cứng) và driver USB có thể đệm frame trong Burst.

**Bảng 5.1: Tổng hợp các trường hợp giới hạn và phản ứng hệ thống đã khóa bằng kiểm thử tự động.**

| Tình huống đầu vào điển hình | Trạng thái trả về | Lý do kỹ thuật cốt lõi | Kiểm thử khóa hành vi (`tests/`) |
| :--- | :--- | :--- | :--- |
| Chạy `ELA` trên `PNG` / `BMP` | `NOT_APPLICABLE` | ELA đòi hỏi lịch sử lượng tử hóa JPEG [7] | `test_ela.py::test_png_not_applicable` |
| `Copy-Move Keypoint` ảnh trơn | `INCONCLUSIVE` *(ít texture)* | Tổng điểm đặc trưng $N_{\text{kp}} < 50$ | `test_keypoint.py::test_low_texture_inconclusive` |
| `Copy-Move Keypoint` vân lặp đều | Hạ về `INCONCLUSIVE` | Diện tích mặt nạ vượt 50% diện tích ảnh | `test_keypoint.py` |
| `Copy-Move Block-DCT` xoay/scale lớn | Thường `NO_INDICATION` | Hệ số DCT-II thay đổi theo phép quay/co giãn [5] | `docs/algorithms/03-block.md` |
| `Splicing cues` trên ảnh non-JPEG | `INCONCLUSIVE` *(không mask)* | Thiếu bản đồ nhiệt từ ELA (`cue_unavailable`) | `test_failure_cases.py::test_splicing_nonjpeg_inconclusive_no_cue_mask` |
| `DeepfakeCues` thiếu mặt / mặt $< 64\text{ px}$ | `INCONCLUSIVE`, `score = null` | Kích hoạt cổng chất lượng tránh gán điểm sai | `test_deepfake_cues.py` |
| Tệp hỏng hoặc bom ảnh $> 80\text{ MP}$ | `ErrorResult` (`TOO_MANY_PIXELS`) | Bị chặn ngay bước header probe trong `safe_open()` | `test_camera_burst_capture.py`, `test_io.py` |

## 5.3. Định hướng phát triển trong tương lai

1. **Mở rộng đánh giá đa bộ dữ liệu cho nhánh Keypoint & Domain-Gated Ensemble:** Đã kiểm chứng `nfeatures = 8000` + bộ lọc SVD/hub-collapse trên 103 cặp formal CASIA-CMFD và toàn bộ 200 cặp `CoMoFoD-base`; bước tiếp theo là hoàn thiện đánh giá độc lập trên 34 cặp CASIA *held-aside* (chỉ khi mở khóa nghiệm thu cuối) và thu thập tập đối chứng hỗn hợp cả *Digital Deepfake* lẫn *Screen-Recapture* ngoài 20 nhóm nguồn *Caught on Camera* để hiệu chuẩn xác suất (*Platt Scaling*) tách riêng từng miền trước khi chỉnh trọng số YAML.
2. **Định vị vùng tô vá tạo sinh (*AI Inpainting Localization*):** Kết hợp tín hiệu `noise_local` với mô hình phân đoạn học sâu ONNX gọn nhẹ nhằm phủ kín trường hợp xóa/ghép đối tượng ngoại lai (`erase`, `splice_foreign`).
3. **Phân tích luồng video liên tục:** Mở rộng bộ sàng lọc đa khuôn mặt (`max_faces = 4`) sang tổng hợp theo chuỗi khung hình video nén (I-frame / P-frame) thay vì chỉ kiểm tra từng khung ảnh tĩnh.

---

# TÀI LIỆU THAM KHẢO

*(Ghi chú: Từng tài liệu bên dưới chỉ rõ cụ thể vị trí đã được trích dẫn và áp dụng trong báo cáo.)*

**[1]** Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson Education. — *[Tham khảo tại: Phần 1.2, Phần 2.2, Phần 2.3.1, Phần 2.3.2, Phần 2.3.3, Phần 3.5, Phần 5.1].*

**[2]** Hoàng Văn Dũng (PGS.TS.). *Bài giảng môn Xử lý ảnh (Chương 2 – Chương 7)*. Khoa Công nghệ Thông tin, Trường ĐH Công nghệ Kỹ thuật TP. Hồ Chí Minh. — *[Tham khảo tại: Phần 1.1, Phần 1.2, Phần 2.2, Phần 3.5, Phần 5.1].*

**[3]** Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. *International Journal of Computer Vision*, 60(2), 91–110. — *[Tham khảo tại: Phần 1.2, Phần 2.3.1, Phần 3.3.1, Bảng 4.1].*

**[4]** Fischler, M. A., & Bolles, R. C. (1981). Random Sample Consensus (RANSAC): A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. *Communications of the ACM*, 24(6), 381–395. — *[Tham khảo tại: Phần 1.2, Phần 2.3.1, Phần 3.3.1].*

**[5]** Fridrich, J., Soukal, D., & Lukáš, J. (2003). Detection of Copy-Move Forgery in Digital Images. *Proceedings of Digital Forensic Research Workshop (DFRWS)*. — *[Tham khảo tại: Phần 1.2, Phần 2.3.1, Phần 3.3.2, Bảng 4.1, Bảng 5.1].*

**[6]** Popescu, A. C., & Farid, H. (2004). *Exposing Digital Forgeries by Detecting Duplicated Image Regions*. Technical Report TR2004-515, Department of Computer Science, Dartmouth College. — *[Tham khảo tại: Phần 1.2, Phần 2.3.1, Phần 3.3.2, Bảng 4.1].*

**[7]** Krawetz, N. (2007). *A Picture's Worth... Digital Image Analysis and Forensics*. Hacker Factor Solutions (Error Level Analysis). — *[Tham khảo tại: Phần 1.2, Phần 2.3.2, Phần 3.4.1, Bảng 4.1, Bảng 5.1].*

**[8]** Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 24(7), 971–987. — *[Tham khảo tại: Phần 1.2, Phần 2.3.2, Phần 3.4.2].*

**[9]** Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 886–893. — *[Tham khảo tại: Phần 1.2, Phần 2.3.2, Phần 3.4.2, Phần 3.5].*

**[10]** Hu, M.-K. (1962). Visual Pattern Recognition by Moment Invariants. *IRE Transactions on Information Theory*, 8(2), 179–187. — *[Tham khảo tại: Phần 1.2, Phần 2.3.2, Phần 3.4.2, Phần 3.5].*

**[11]** Irani, M., & Peleg, S. (1991). Improving Resolution by Image Registration. *CVGIP: Graphical Models and Image Processing*, 53(3), 231–239. — *[Tham khảo tại: Phần 1.2, Phần 2.3.3, Phần 3.6].*

**[12]** Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612. — *[Tham khảo tại: Phần 2.3.3, Phần 4.3.4, Phần 4.5.1].*

**[13]** Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. — *[Tham khảo tại: Phần 1.2, Phần 2.2, Phần 3.4.2, Phần 3.5].*

**[14]** Canny, J. (1986). A Computational Approach to Edge Detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679–698. — *[Tham khảo tại: Phần 1.2, Phần 2.2, Phần 2.3.2, Phần 3.4.2, Phần 3.5].*

**[15]** Dong, J., Wang, W., & Tan, T. (2013). CASIA Image Tampering Detection Evaluation Database. *IEEE China Summit and International Conference on Signal and Information Processing (ChinaSIP)*, 422–426. — *[Tham khảo tại: Phần 1.2, Phần 4.1, Phần 4.3.1, Phần 5.1].*

**[16]** Wodajo, D., Atnafu, S., & Akhtar, Z. (2025). Deepfake Video Detection Using Generative Convolutional Vision Transformer. *Applied Sciences*, 15(12), 6622. (Trọng số ONNX: `huggingface.co/pranjal-pravesh/GenConViT-onnx`). — *[Tham khảo tại: Phần 2.1, Phần 2.3.3, Phần 3.4.3, Phần 4.3.3, Phần 4.3.5, Phần 4.3.6].*

**[17]** SENSE-Lab-Security (*ScreenDeepfakeBench*). *Caught on Camera: Screen-Recaptured Deepfake Detection*. Zenodo Record `23150212` (`ScreenDeepfakeBench_models.zip`). `<https://zenodo.org/records/23150212>`. — *[Tham khảo tại: Phần 1.2, Phần 2.1, Phần 2.3.3, Phần 3.4.3, Phần 4.1, Phần 4.3.3, Phần 4.3.5, Phần 4.3.6, Phần 5.1, Phần 5.3].*

**[18]** Yan, Z., Zhang, Y., Yuan, X., Lyu, S., & Wu, B. (2023). DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection. *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks*. — *[Tham khảo tại: Phần 2.3.3, Phần 4.2].*

**[19]** Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., & Nießner, M. (2019). FaceForensics++: Learning to Detect Manipulated Facial Images. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 1–11. — *[Tham khảo tại: Phần 4.2, Phần 4.3.6].*

**[20]** OpenCV Zoo. *YuNet Face Detection (`face_detection_yunet_2023mar.onnx`) & NAFNet Image Deblurring (`deblurring_nafnet_2025may.onnx`)* — MIT License. `<https://github.com/opencv/opencv_zoo>`. — *[Tham khảo tại: Phần 1.2, Phần 2.1, Phần 3.4.3, Phần 3.6, Phần 4.3.6].*
