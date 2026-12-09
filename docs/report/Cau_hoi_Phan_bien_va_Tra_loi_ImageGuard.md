# Bộ Câu hỏi Phản biện & Trả lời Chuẩn Xác — Đồ án ImageGuard Forensics

Tổng hợp **20 câu hỏi chuyên sâu** thường gặp trong buổi bảo vệ tiểu luận môn **Xử lý ảnh (PGS.TS. Hoàng Văn Dũng)** kèm câu trả lời ngắn gọn, bám sát công thức toán học và số liệu thực nghiệm đã đo đạc trong báo cáo.

---

### Câu 1. Vì sao khi gắn khuôn mặt bằng *Poisson Seamless Cloning* ($\nabla^2 f = \nabla \cdot \mathbf{v}$) biên ghép đã rất mượt mà mô hình `GenConViT-ED` và các tín hiệu DIP (`LBP`, `Noise`) vẫn phát hiện ra?
**Trả lời:**
- Phương trình Poisson giải bài toán $\min_f \iint_{\Omega} |\nabla f - \mathbf{v}|^2$ với điều kiện biên Dirichlet $f|_{\partial\Omega} = g|_{\partial\Omega}$, tức ép đạo hàm gradient bên trong khớp với mặt nguồn $\mathbf{v}$ còn cường độ viền khớp nền $g$.
- Tuy nhiên: (1) Mạng `GenConViT-ED` học biểu diễn vi kết cấu nén và phân bố tần số cao nội vùng khuôn mặt `224×224`, nên bản chất mặt nguồn Deepfake (`CoC_case03_fake`, `FFpp_0017_fake`) hoặc quá trình nội suy *warp affine* + khớp màu `CIELab` làm thay đổi phổ cao tần bên trong ROI, khiến `GenConViT-ED` tăng từ `0,0089–0,0795` lên `0,9999–1,0000` trên ảnh Webcam thật; (2) Khi bật làm mịn da song phương (`smooth_skin=True`), phương sai cao tần và lỗ chân lông suy giảm rõ rệt, kéo `deepfake_cues` tăng từ `0,1227–0,1323` lên `0,3805–0,5062`.

---

### Câu 2. Tại sao cùng một tác vụ *Deepfake*, hệ thống phải tách làm 3 mô hình/nhánh (`deepfake_cues`, `deepfake_ml / GenConViT-ED`, `deepfake_screen / CoC Xception`) thay vì gộp thành một điểm duy nhất?
**Trả lời:**
- Thực nghiệm đối chứng trên **716 ảnh test Caught on Camera** và **12 video số FF++/DFDC** chứng minh hai miền vật lý hoàn toàn khác nhau:
  - Trên video số thuần (`FF++/DFDC`), `GenConViT-ED` bắt **`6/6` giả (`0,915–1,000`)** và `0/6` thật, trong khi `CoC Xception` trả `0,0000–0,0025` vì ảnh số không có moiré màn hình.
  - Ngược lại, khi quay lại qua màn hình bằng camera thật (*Caught on Camera*), `CoC Xception` đạt **`AUC = 0,9847` (`86,5%` giả, chỉ `3,3%` báo nhầm)**, còn `GenConViT-ED` bị nhiễu quang học màn hình làm lệch nặng (`33,1%` báo nhầm ảnh thật).
- Hiện tại, bản `v0.2` đã khắc phục báo nhầm quay màn hình bằng cơ chế **Domain-Gated Promotion** (`promotion_ml_thresh = 0,90`, `screen_clear_veto = 0,50`) dựa trên nghiên cứu 1.040 ảnh *dev* (`5-fold GroupKFold`, đạt `decided TPR = 82,93%`, `decided FPR = 4,97% <= 5%`), giúp giảm tỷ lệ báo nhầm trên 716 ảnh *CoC test* từ **`35,3%` (`127/360`) xuống còn `3,89%` (`14/360`)** trong khi giữ `flag_yield` ảnh giả ở **`87,36%`** (cao hơn cả `CoC-only` `86,5%`).
- **Đánh đổi minh bạch giữa miền số thuần và quay màn hình:** Vì `CoC Xception` chỉ học dấu vết quay màn hình và thường trả gần `0,00–0,14` trên ảnh số thuần (`FF++/DFDC`, *Poisson Face-Swap* trực tiếp không có moiré), `screen_clear_veto = 0,50` cố ý chặn `deepfake_ensemble` tự động nâng verdict (`INCONCLUSIVE`, ghi rõ `promotion_blocked_reason = "screen_clear_veto"` trong `limitations[]`) để bảo toàn ngưỡng `FPR <= 5%` trên ảnh thật. Do đó khi chạy preset *Chế độ Camera / AI*, người dùng vẫn thấy **`deepfake_ml` (`GenConViT-ED`)** cảnh báo `SUSPICIOUS_INDICATION` độc lập trong `fusion.combine()` (tổng thể `overall_verdict = SUSPICIOUS_INDICATION`).

---

### Câu 3. Vì sao khử mờ `Richardson–Lucy (oracle PSF)` tăng mạnh `PSNR (+1,7582 dB)` và `SSIM (+0,0946)`, nhưng lại làm giảm độ chính xác định vị giả mạo `Block-DCT IoU (-0,1086)`?
**Trả lời:**
- Trong thực nghiệm *Nghiên cứu Tăng cường cổ điển* (`N=24`, seed `20261106`), phép giải chập lặp `Richardson–Lucy` khuếch đại dải tần số cao và thay đổi phân bố hệ số DCT-II trên các khối $16 \times 16$, phá vỡ độ giống hệt (*exact/near-exact match*) vốn là điều kiện tiên quyết của `Copy-Move Block-DCT`.
- Tương tự, `CLAHE` cân bằng histogram cục bộ làm sụp đổ hoàn toàn `Block-DCT` về **`0/24`**, còn `Wiener (wrong PSF)` tuy đẩy nhẹ `Keypoint IoU` nhưng sinh ra **`3` cảnh báo giả trên ảnh gốc**. Đây là bằng chứng thực nghiệm khẳng định nguyên tắc **tách ly tuyệt đối Tab Tăng cường (Chỉ xem) khỏi đường ống Pháp y**.

---

### Câu 4. Chuẩn hóa năng lượng đỉnh phổ `2D FFT` mới khắc phục sai lệch theo kích thước ROI ($32^2 \rightarrow 256^2$) bằng cách nào?
**Trả lời:**
- Trước đây, phép đếm cố định **top-8 bin** cao nhất (`hf_conc8`) khiến nhiễu Gaussian trắng thuần trên ROI nhỏ ($32 \times 32$) bị chuẩn hóa phình to (`0,283165` điểm báo giả), trong khi ROI lớn ($256 \times 256$) bị làm loãng đỉnh lưới tuần hoàn (`0,103114`).
- Bản sửa kết hợp 2 cải tiến: (1) dùng **cửa sổ Hann 2 chiều** $W(x,y) = w_H(x)w_H(y)$ triệt tiêu rò rỉ phổ chữ thập biên; (2) tính tỉ lệ năng lượng phổ $|\text{FFT}|^2$ trên **top 1% bin** bất biến diện tích ($k = \max(1, \lceil 0{,}01 \cdot |\mathcal{M}_{>r_{\min}}| \rceil)$) chuẩn hóa theo tham chiếu nhiễu trắng $1 - \ln q$. Kết quả kiểm chứng 50 seed/kích thước hạ điểm nhiễu giả tại $32^2$ từ `0,2832` xuống **`0,000051`** và đẩy độ nhạy lưới tại $256^2$ từ `0,1031` lên **`1,000000`**.

---

### Câu 5. Hai nhánh `Copy-Move Keypoint (SIFT + RANSAC)` và `Copy-Move Block-DCT` khác nhau ra sao về toán học và ứng dụng thực tế?
**Trả lời:**
- **`Keypoint (SIFT/ORB)`:** Dựa trên bất biến không gian tỷ lệ (DoG) và vector 128 chiều hướng gradient, kèm **RANSAC 2 pha** lọc phép biến đổi *affine* $\mathbf{A}\mathbf{x}+\mathbf{t}$ (có kiểm tra điều kiện kỳ dị SVD và hub-collapse từ 3 inlier ở bản `v0.2`). Do đó bắt được vùng copy có **xoay, đổi tỷ lệ** (`94/103` trên CASIA-CMFD ở `v0.1`, `Macro IoU = 0,4607`), nhưng dễ báo nhầm ở vùng tán lá/kiến trúc lặp tự nhiên; bản `v0.2` dùng **chunked OpenCV `BFMatcher` (an toàn cancel, không mất độ chính xác dấu chấm động ở norm lớn) + giới hạn top `8.000` điểm SIFT** rút thời gian tại `2048 px` từ `47,60 s` xuống còn **`0,91 s`**, đồng thời bộ lọc SVD + hub-collapse giảm báo nhầm `CoMoFoD-200` từ **`88/200` xuống `74/200`** (giữ nguyên `168/200 = 84,0%` recall, nâng `Micro IoU` lên `0,4531`) và giảm ảnh gốc `INCONCLUSIVE` trên CASIA-103 từ **`60 → 34`**.
- **`Block-DCT`:** Chia cửa sổ trượt $16 \times 16$ chồng lấn, tính DCT-II 2 chiều lượng tử hóa, trích $24$ hệ số tần số thấp nhất theo đường quét zigzag (`n_coeffs = 24`) rồi sắp xếp từ điển (`lexicographical sort`) + *Shift Voting*. Tuy nhạy với xoay/co giãn lớn (`37/103` trên CASIA), nhưng trên ảnh tự nhiên không nén mất dữ liệu như PNG (`CoMoFoD 20 cặp`), Block-DCT đạt **`Macro IoU = 0,7074` (`median 0,8243`)** và giữ sạch **`17/20`** ảnh gốc, chạy **`2,70 s`** tại `2048 px` nhờ khóa `max_side = 768 px` và phép chiếu trực tiếp không gian con 24 chiều.

---

### Câu 6. Tại sao ứng viên ngưỡng `Block .007` tăng được recall trên CASIA nhưng nhóm vẫn giữ baseline `.01`? (`criterion-B FAIL`)
**Trả lời:**
- Theo kỷ luật khoa học, nhóm đăng ký trước cổng định lượng `criterion-B`: ứng viên `.007` chỉ được chấp nhận nếu tăng thêm ít nhất **+5 True Positives** ở mức ảnh trên `CASIA-CMFD 103 cặp` mà không vi phạm giới hạn FP/IoU.
- Khi kiểm chứng thực tế, `.007` chỉ tăng đúng **`+1 TP`** (`37 → 38` ở `Au_ind_00041`) với `Macro IoU` giữ nguyên `0,2891`. Nhóm thẳng thắn ghi nhận `criterion-B FAIL` và bảo toàn `.01` thay vì tinh chỉnh cảm tính làm *overfit* tập test.

---

### Câu 7. Khi ảnh bị AI xóa hẳn vật thể nguồn (`LaMa inpainting`: `erase`, `move`), `Copy-Move` không bắt được thì hệ thống xử lý thế nào?
**Trả lời:**
- Về bản chất vật lý, khi vật thể nguồn bị xóa/vá bằng AI sinh tổng hợp (`LaMa`), không tồn tại cặp vùng giống nhau để SIFT hay Block-DCT bắt (`0,0`).
- Lúc này tín hiệu phụ **`noise_local` (bộ lọc 2 tầng MAD)** phát hiện độ lệch chuẩn nhiễu phần dư trung vị $r = I - \mathrm{median}_5(I)$ sụt giảm đột ngột bên trong vùng vá (`2,62–3,30` so với `10,49–11,15` ngoài nền, kiểm định Mann–Whitney U $p < 10^{-10}$), định vị đạt **`IoU = 0,665` (`bF1@8 = 0,888`)** cho `erase` và **`IoU = 0,376` (`bF1@8 = 0,655`)** cho `move`. Tuy nhiên do vẫn có thể kích hoạt nhẹ trên ảnh trơn (`1/6` ảnh gốc holdout với `0,586%` mask), nó được xếp nhóm `AUX_METHODS` (tối đa `INCONCLUSIVE`).

---

### Câu 8. Khi gắn cả Webcam (`dev0`) lẫn Camera USB (`dev1`), hệ thống xử lý vấn đề sai lệch cảm biến và băng thông USB ra sao?
**Trả lời:**
- **Cô lập miền ghép (`Dual-Camera`):** Ảnh ghép `1280×480` gắn metadata PNG `ImageGuard.CaptureLayout` (`split_x = 640`). Qua đo thực địa, hai cảm biến lệch nhiễu gần 4 lần ($\sigma_L = 5{,}158$ so với $\sigma_R = 1{,}275$). Nếu đưa cả ảnh ghép vào mạng ONNX hoặc tìm kiếm trên toàn khung sẽ tạo báo nhầm chéo; do đó `deepfake_ml` / `deepfake_screen` / `deepfake_ensemble` tự khóa về `NOT_APPLICABLE`, còn `deepfake_cues` tách phân tích độc lập trên từng nửa ảnh (`roi_source = dual_left`).
- **Tránh nghẽn băng thông & treo driver Windows:** Hệ thống dùng backend `CAP_DSHOW` (tránh `CAP_MSMF` treo vô hạn trên Windows), tự động dừng/nhả khung hình xem trước đang chạy trước khi chụp `Dual-Camera` hoặc chuyển sang cổng USB, và luôn chụp tuần tự hai thiết bị (`dev0` xong mới tới `dev1`).

---

### Câu 9. Tại sao bộ phân loại học máy cổ điển `DIP Logistic (13 đặc trưng)` không được bật mặc định thay cho công thức heuristic 6 trụ cột?
**Trả lời:**
- Khi huấn luyện `Logistic Regression` chuẩn $L_2=1$ trên 13 đặc trưng DIP của tập phát triển `dev` và đánh giá trên **716 ảnh test Caught on Camera**, `DIP Logistic` đạt **`AUC = 0,329`** và **báo nhầm tới `62,8%` (`226/360`) ảnh thật** do quá khớp miền ảnh huấn luyện. Nhóm giữ kết quả âm tính này làm bằng chứng minh bạch và giữ mô hình `.json` ở chế độ tùy chọn nạp thủ công.

---

### Câu 10. Hợp đồng 5 trạng thái (`Verdict`) trong `fusion.combine()` hoạt động như thế nào và có bao giờ trả kết luận "Thật 100%" không?
**Trả lời:**
- Tuyệt đối không. Hợp đồng đầu ra quy định cứng 5 trạng thái: `NOT_APPLICABLE`, `ERROR`, `NO_INDICATION`, `INCONCLUSIVE`, `SUSPICIOUS_INDICATION`.
- Chỉ nhóm **Detector chính thức** (`copy_move_keypoint`, `copy_move_block`, `deepfake_physics`, `deepfake_ml`, `deepfake_screen_coc`, `deepfake_effort`, `deepfake_ensemble`, `splicing_trufor`) mới được quyền trả `SUSPICIOUS_INDICATION`. Các bộ dò khám phá `AUX_METHODS` (`ela` — gồm cả JPEG Ghost, `exif_audit` — gồm kiểm toán thumbnail/DQT/marker C2PA không chữ ký, `noise_inconsistency`, `noise_local`, `frequency_analysis`, `splicing_cues`, `deepfake_cues`) tối đa chỉ trả `INCONCLUSIVE`. Khi bật tùy chọn xác nhận chéo (`--fusion-policy corroborated` / checkbox GUI), cảnh báo đơn độc từ `copy_move_keypoint` cũng được hạ về `INCONCLUSIVE`. Kết quả `NO_INDICATION` chỉ có nghĩa *chưa thấy dấu hiệu bất thường theo bộ dò đã chọn*, không chứng minh ảnh nguyên bản.

---

### Câu 11. Thuật toán cốt lõi trong `imageguard.ipkit` đóng vai trò gì khi OpenCV đã có sẵn nhiều hàm?
**Trả lời:**
- `imageguard.ipkit` gồm **17 mô-đun thuần NumPy** (tuyệt đối không phụ thuộc `cv2` ở logic cốt lõi), ánh xạ trực tiếp từ **Chương 2 đến Chương 7** giáo trình Xử lý ảnh (Intensity/Histogram, Spatial filters, DFT/Butterworth, Hình thái học, Sobel/Canny/Hough/Otsu, Hu Moments/SAT/LBP/Harris/HOG/PCA/LDA, và các bộ phân lớp SVM/MLP/CNN).
- Bên cạnh giá trị kiểm chứng học thuật, `ipkit` được gọi **trực tiếp trong ứng dụng thực tế** tại 3 chỗ: chẩn đoán quang học thời gian thực trong `CameraCaptureDialog` & `LiveDemoStudioDialog` (`Otsu`, `Histogram clip`, `Laplacian`, `LBPH + χ²`), bộ lọc `cam_calibrate` & `freq_sharpen`, và 6 trụ cột `deepfake_cues`.

---

### Câu 12. Nút thắt hiệu năng lớn nhất hiện nay của hệ thống nằm ở đâu và hướng tối ưu?
**Trả lời:**
- Qua đo *wall-clock* và hồ sơ `cProfile` từ `256²` đến `2048²`: trước tối ưu, `copy_move_keypoint` (`BFMatcher.knnMatch`, `nfeatures = 0`) vọt lên `47,60 s` tại `2048 px`. Ở bản `v0.2`, nhóm giới hạn top **`8.000` điểm SIFT** + **chunked OpenCV `BFMatcher` (hỗ trợ `cancel`, không sai số cancellation như SGEMM float32)** hạ thời gian `2048 px` xuống còn **`0,91 s` (`52,4×` nhanh hơn)** và tối ưu `Block-DCT` chỉ chiếu 24 hệ số zigzag xuống **`2,70 s`**, đưa toàn pipeline mặc định `AnalysisService` từ `51,22 s` xuống **`3,34 s` (`15,3×` nhanh hơn)**.

---

### Câu 13. Vì sao trên benchmark chuẩn dùng InSwapper-128 (`identity`), còn đối chứng ảnh/video người dùng cuối trong báo cáo (`ADR-054`) lại chọn `HyperSwap-256 + portrait_p15`?
**Trả lời:**
- Cùng 6 cặp (3 mặt nguồn CoC × webcam `dev0` và USB `dev1`), `InSwapper-128` boost=2 có `cos_src` cao hơn ở **6/6** ca (`0,607–0,760` so với `HyperSwap` `0,487–0,721`, Δ `+0,039` đến `+0,212`). Do đó khi cần tối đa hóa độ khớp danh tính thô trên benchmark cross-swap, nhóm dùng preset `identity` (`InSwapper-128`).
- Ngược lại, ở bộ đối chứng người dùng cuối (`ADR-054`, minh họa ở Hình 4.1, 4.4 và 4.6 của báo cáo), nhóm dùng **`HyperSwap-256` (`reconstruction`) kết hợp chân dung nam tự nhiên `portrait_p15`** (`cos_src = 0,728–0,740`, `SSIM = 0,991–0,993`) vì cho độ tự nhiên bề mặt da/màu và độ chân thật mắt nhìn cao nhất, đồng thời vẫn bị cả `deepfake_physics` (`0,963–1,000`) và `deepfake_effort` (`0,921–0,995`) bắt trúng **100%** (webcam/USB `6/6` và `4/4`, video MKV `10/10`, MP4 `9/10`).

### Câu 14. Người đeo kính thì gọng có bị xóa không?
**Trả lời:**
- Neural: BiSeNet-19 lấy lớp kính (`eye_g`) rồi loại hai elip mắt (`_extract_glasses_rim_512`) để giữ vành gọng của người đích và không đè đồng tử mặt nguồn (`glasses_rim_preserved=True`).
- Classical fallback `glasses_mode="full"`: hỏng pixel vùng gọng giảm từ **`85,8% / 90,2%`** (tắt) và **`57,8% / 59,9%`** (chế độ `dark`) xuống **`16,4% / 18,6%`**.

### Câu 15. `deepfake_physics` promote `DeepfakeEnsemble` như thế nào, và JPEG thì sao?
**Trả lời:**
- Physics là bên xác nhận, không trực tiếp gộp vào trung bình có trọng số của **4 thành viên ensemble** (`deepfake_cues`/`learned_dip`, `GenConViT-ED`, `CoC Xception` và `Effort CLIP ViT-L/14` mới bổ sung ở ADR-051/052; khi thiếu model Effort trên CI thì ensemble tự hạ sạch về 3 thành viên khả dụng). Swap lossless webcam: GenConViT `0,88` / physics `0,97` từ `inconclusive` thành `suspicious`. USB lossless: Gen `0,38` / physics `0,975` từ `no_indication` thành `suspicious`.
- JPEG q92 và q80 trên dev0 (Gen `0,75` / `0,82`) được promote khi physics sạch cộng Gen ≥ `0,70`. 20 khung thật × q92/q80: **`0/40` cờ**.
- Không nới thêm: swap nén **q≤70** và swap USB đã nén (Gen chỉ `0,15–0,19`) vẫn miss. `deepfake_physics` đọc pixel gốc; JPEG/MP4 **4:2:0** mạnh san vết Bayer CFA nên trần verdict bị hạ. Đó là giới hạn dữ liệu, không phải ngưỡng bị nới cho đẹp số.

### Câu 16. Hai camera thì bắt tráo mặt bằng gì?
**Trả lời:**
- `deepfake_multicam`: cosine ArcFace `w600k_r50` cộng 68 điểm 2DFAN-4 (EAR/MAR/yaw). Cặp thật `dev0`↔`dev1` đo `cos_id = 0,860` (`no_indication`). Tráo một luồng: `cos_id = 0,087` (và `−0,0047` với identity boost=2), kèm CFA/SRM từng luồng để chỉ đúng cảm biến nghi vấn.
- Hai USB đọc tuần tự qua `CAP_DSHOW`, không đồng bộ phần cứng mức micro giây.

### Câu 17. Chạy trên người khác, ngoài tác giả, thì sao?
**Trả lời:**
- Mini-benchmark `docs/report/mini_benchmark.json` chấm `deepfake_physics` trên **16 ảnh** `data/deepfake-coc-pilot/case-01.png` … `case-16.png` (người khác; không dùng webcam tác giả). Metadata `cases.json` gắn bốn điều kiện thật: `normal`, `dark`, `angle` (cấu hình `h30-v30`, góc ngang 30° và dọc 30° trong `configurations.csv`) và `moire`. Tập này không có nhãn kính, nên bảng không ghi kính. Mỗi ảnh được nén lại ở JPEG q95 và q70 (48 lượt, 0 ảnh mất mặt).
- PNG: điểm trung bình **`0,0110`**, min `0`, max `0,1000`, **`0/16` nghi vấn**.
- JPEG q95: trung bình **`0,1149`**, min `0`, max `0,7600`, **`0/16` nghi vấn** (có ca `inconclusive`).
- JPEG q70: trung bình **`0,1168`**, min `0`, max `0,2510`, **`0/16` nghi vấn** (điểm nền tăng và có ca `inconclusive`, không phát sinh cờ nghi vấn sai trên ngưỡng chuẩn sau hiệu chuẩn `322baa7`).
- Đọc cho hội đồng: trên người khác, ảnh chưa nén gần như bằng 0; nén JPEG 4:2:0 làm tăng điểm nền do suy giảm vi cấu trúc CFA, vẫn giữ `0/16` báo nhầm nghi vấn. Mục 4.6 của báo cáo tóm tắt phép thử này.

---

### Câu 18. Vì sao không đặt mục tiêu `cos_src = 0,96` cho Face-Swap trên CPU, và kết quả thực nghiệm trên 16 danh tính độc lập cho thấy giới hạn gì?
**Trả lời:**
- **Thang đo ArcFace `w600k_r50`:** Trên thang cosine thực đo, hai người khác nhau đạt **`−0,02 … +0,02`**, cùng một người qua hai khung camera khác nhau đạt **`0,923`**, còn tự ghép chính mình vào chính mình (*self-swap* HyperSwap) cũng chỉ đạt **`0,976`**. Cấu hình cross-swap tốt nhất hiện có (`InSwapper-128` preset `identity`, 8 ca) đạt **TB `0,750` (tối đa `0,816`)** — đã chuyển giao danh tính rất rõ ràng so với mốc `0,00`. Đạt `0,96` cross-swap vượt quá khả năng tái tạo của generator 128–256 px chạy CPU; các kỹ thuật hậu xử lý như cân bằng embedding (FaceFusion) hay giữ sáng Naruniec đều làm giảm hoặc không tăng `cos_src`.
- **Mượt khung hình & GPU CUDA:** `FaceTrackerCompositor` tách nhịp bám 5 mốc affine (`~2 ms`) khỏi luồng suy luận neural, nâng tốc độ xem trực tiếp trên CPU từ **`~2 fps` lên `16,2–18,4 fps`**, đồng thời script thử nghiệm `scripts/live_gpu_swap.py` chạy `HyperSwap-256` + `BiSeNet-19` giữ gọng kính + khớp màu `CIELab` + hòa trộn Laplacian 3 tầng trên GPU RTX 3060.
- **Giới hạn miền cảm biến trên 16 danh tính độc lập & nhánh nghiên cứu GPU `SBI + NPR`:** Khả năng tách sạch **`8/8`** của `deepfake_physics` chỉ đúng trên ảnh chụp trực tiếp từ cảm biến camera còn vết **Bayer CFA**. Khi ảnh đã qua nén hoặc tái mã hóa từ web, dấu CFA bị xóa mất (`ensemble 0/9`, bộ phân loại logistic 15 đặc trưng đạt `AUC = 0,465`, model `swap_cnn.pt` cũ sụp ở `AUC = 0,5819`). Khi nâng cấp script nghiên cứu GPU `scripts/train_cnn_gpu.py` theo hướng **`SBI` (CVPR 2022) + `NPR` (CVPR 2024) + `EfficientNet-B0` 6 kênh** với chia tách 3 tập độc lập hoàn toàn theo danh tính (`10 train / 3 val / 3 test`, chọn ngưỡng trên `val = 0,7411`), **`AUC` trên ảnh số danh tính chưa từng thấy (`HyperSwap-256`, 72 ảnh) tăng lên `0,8500`** (`gốc = 0,8667`, `JPEG q92 = 0,8667`, `nhòe = 0,8222`, `xoay 4° = 0,8889`) và tổng quát sang generator chưa từng học (`InSwapper-128`, 24 ảnh) đạt **`AUC = 0,7037`**.

---

### Câu 19. Mô hình CNN GPU (`SBI + NPR`) đã cải thiện thế nào và vì sao chưa gộp trực tiếp vào hệ thống chính?
**Trả lời:**
- **Cải thiện vượt bậc trên miền ảnh số nén mất mát:** Bản cũ (`swap_cnn.pt`) bị mất cân bằng lớp 5:1, sai kênh BGR/RGB khi augment JPEG và rò rỉ chọn epoch trên test nên sụp ở `AUC = 0,5819` (logit phẳng `1,93` vs `1,94`). Bản nâng cấp kết hợp giả lập ranh giới tự hòa trộn **`SBI` (Shiohara & Yamasaki, CVPR 2022)** và dấu vết nội suy điểm ảnh lân cận **`NPR` (Tan et al., CVPR 2024)** vào `EfficientNet-B0` 6 kênh (`[RGB, NPR]`), huấn luyện cân bằng 50/50 theo từng batch trên RTX 3060 với 10 danh tính `train`, 3 danh tính `val` (tách biệt hẳn, `best epoch = 9`, `val AUC = 0,7667`) và 3 danh tính `test` (`HyperSwap-256` 72 ảnh & `InSwapper-128` 24 ảnh). Kết quả tăng từ `0,465–0,582` lên **`AUC = 0,8500`** (bền qua `JPEG q92`, `nhòe`, `xoay 4°`) và **`0,7037`** trên generator chưa từng học `InSwapper-128`.
- **Lý do giữ ở nhánh nghiên cứu GPU (`scripts/train_cnn_gpu.py`), chưa gộp vào `fusion.combine()` production:** Khi thử cross-domain sang ảnh webcam mờ `dev0/dev1` (`AUC = 0,5324`, `FP = 6/6`) và ảnh chụp màn hình CoC có moiré (`AUC = 0,5625`, `FP = 7/8`), model bị lệch phân bố (*domain shift*) vì tập huấn luyện hiện mới có 10 danh tính chân dung studio Unsplash. Do hệ thống production đã có `deepfake_physics` (bắt `8/8` cảm biến trực tiếp, `0/16` FP CoC) và `CoC Xception` (quay màn hình `AUC = 0,9847`), giữ tách biệt nhánh nghiên cứu là quyết định an toàn, không đánh đổi tỷ lệ báo nhầm khi bảo vệ.

---

### Câu 20. Đợt nâng cấp SOTA cuối (`ADR-048 → ADR-054`) đã giải quyết lỗ hổng video nén 4:2:0, đa khuôn mặt, cắt ghép tổng quát (`splicing`) và độ tin cậy hệ thống như thế nào?
**Trả lời:**
- **Lấp lỗ hổng video 4:2:0 & nén mạng xã hội (`deepfake_effort` — Effort ICML 2025 Spotlight):** Tích hợp ONNX FP16 `models/deepfake_effort_clip_l14.onnx` (CLIP ViT-L/14 SVD trực giao hạng 1, chống răng cưa `INTER_AREA`, quét độc lập tối đa **4 khuôn mặt** và chỉ tô mặt nạ giải phẫu **BiSeNet-19 + heatmap INFERNO** đúng khuôn mặt nghi vấn). Đo thực tế: **Video AUC = `1,0000`** trên 12 clip 4:2:0 webcam, **`JPEG Q60 AUC = 0,9864` (`17/21`)**, và **0/39 FPR (0,00%)** xuyên suốt 4 benchmark; phối hợp phủ quyết chéo cùng `deepfake_physics` trên `VideoDeepfakeScanner` đạt **5/5 video giả, 0/5 video thật báo nhầm**, cùng trích mẫu video `k-of-N` (`ADR-016`) tránh suy diễn từ 1 khung cực trị.
- **Định vị cắt ghép phi khuôn mặt mức pixel (`splicing_trufor` — TruFor CVPR 2023):** Xuất bản ONNX FP16 `models/splicing_trufor.onnx` (CMX SegFormer-B2 + Noiseprint++, bổ sung chế độ quét `tiled 1:1` giữ nguyên cấu trúc nhiễu cảm biến trên ảnh lớn), đạt **Image AUC = `1,0000`**, **20/20 TPR**, **0/24 FPR** (`fake_thresh = 0,65`) và **Mean Pixel F1 = `0,9910`** (`0,995` trên mẫu đối chứng Hình 4.5 và 4.7 của báo cáo) trên cắt ghép liên ảnh nén JPEG Q85; đồng thời ghi nhận trung thực giới hạn trên Copy-Move cùng cảm biến (dùng `keypoint`/`block`) và xóa AI LaMa cùng ảnh (dùng `noise_local`).
- **Tăng tốc đa Execution Provider & Đồng bộ khẩu hình MAR:** `ort_runtime.py` + `neural_swap.py` hỗ trợ **TensorRT FP16 (kèm engine cache)**, **CUDA (`HEURISTIC`)**, **DirectML** (GPU AMD/Intel Windows), **CoreML** và **CPU**, kèm `AsyncRealtimeSwapper` và tự động dọn VRAM khi đổi engine (`VRAM eviction`); `FaceDancer HQ` đạt `17,15–19,77 FPS`, `HyperSwap 1c` đạt `16,68–16,85 FPS` 720p trên RTX 3060; `expression_sync.py` giảm **`MAR MAE` `-48,7%` (CPU+GPU)** và **`-67,7%` (LivePortrait donor neutralization)**.
- **Hoàn thiện Pháp y, Hợp đồng & Kiểm chứng (`ADR-052 → ADR-054`):** Bổ sung **`Corroborated Fusion`** + hợp nhất mặt nạ `fuse_masks()`, mở rộng `exif_audit` (kiểm toán thumbnail, bảng lượng tử DQT, marker C2PA không chữ ký) và **JPEG Ghost** trong `ela`, xuất báo cáo **Markdown và JSON (`ReportService.export_json()`)** từ GUI/CLI, chuẩn hóa bộ kiểm toán **54 ADR** (`2.774 passed, 17 skipped`, 0 lỗi Ruff) cùng bộ đối chứng khép kín chân thực nhất bằng **`HyperSwap-256 + portrait_p15`**.
- **Hiệu chuẩn xác suất & Cổng thống kê Gates C/E:** `benchmark_calibration.py` và `scripts/eval_forensics_benchmark.py` tính đầy đủ **ECE, Brier Score, Temperature Scaling, Wilson 95% CI, Cluster Bootstrap 95% CI, Pixel F1/IoU** cùng bộ nạp chuẩn `FaceForensics++` / `DFDC` / `WildDeepfake` (giữ ranh giới tôn trọng bản quyền dữ liệu ngoài).
