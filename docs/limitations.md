# Giới hạn đã biết

Tài liệu này tóm tắt **giới hạn đã ghi trong repo** — không thêm con số mới. Đồ án chỉ báo *dấu hiệu nghi vấn*, không khẳng định ảnh giả hay nguyên bản ([`README.md`](../README.md)).

## Kết quả đo trên cohort CASIA đã sàng lọc (103 cặp)

Nguồn số: bảng trong [`README.md`](../README.md), tóm tắt bằng chứng redact [`casia-formal-evidence-summary.md`](casia-formal-evidence-summary.md), và khung đánh giá ([`evaluation-methodology.md`](evaluation-methodology.md), [`experiments.md`](experiments.md)). Oracle mask tác giả; **không** chứng minh cho ảnh camera tùy ý.

### Cách chọn cohort và giả định oracle (examiner-facing)

Theo bản ghi sự kiện formal (chi tiết + SHA-256 trong [`casia-formal-evidence-summary.md`](casia-formal-evidence-summary.md)):

- Intake cố định **144** cặp; **7** cặp quarantine (geometry hoặc alias RGB chính xác); **137** survivors.
- Formal chọn **103** cặp (rank 1–103); **34** cặp rank 104–137 **held-aside** — không chạy detector trong sự kiện.
- Oracle: chiếu mask tác giả **blue-complement** (đỏ/xanh lá = foreground, xanh dương = pristine), giữ geometry/orientation.
- **Giả định đã chấp nhận, chưa được chứng minh độc lập:** annotate tác giả đúng vùng; các scene đủ tách biệt — screening crop/RGB/dHash **không** chứng minh độc lập viewpoint hoặc relatedness sau biến đổi.

| Phương pháp | Trên ảnh đã chỉnh (103) | Trên ảnh gốc (103) |
| --- | --- | --- |
| **Keypoint** | 94 coi suspicious; 9 INCONCLUSIVE trên ảnh chỉnh | 22 FP suspicious; **59 INCONCLUSIVE** |
| **Block** | 37 coi suspicious; 3 INCONCLUSIVE | **0** FP suspicious; **0** INCONCLUSIVE |

Ý nghĩa:

- Keypoint trên ảnh gốc: nhiều kết quả **INCONCLUSIVE** (59/103) — abstain là hành vi có chủ đích khi texture kém ([`docs/algorithms/02-keypoint.md`](algorithms/02-keypoint.md)).
- Block trên ảnh gốc: **0/103** FP suspicious trên mẫu này — README nhấn mạnh *không* suy ra FPR luôn bằng 0 mọi nguồn ảnh.
- Block trên ảnh chỉnh: không phải mọi ảnh đều suspicious (66 không suspicious trong cohort).

Macro IoU (mask cue, 103 ảnh chỉnh): keypoint ~0,461; block ~0,289 — baseline trong tài liệu so sánh ([`docs/algorithms/comparison.md`](algorithms/comparison.md)).

**Verdict fusion** trong app/UI **chưa** được đánh giá trong sự kiện đo hai method đơn lẻ trên; kết quả tổng hợp GUI có thể khác pipeline đo từng method ([`README.md`](../README.md)).

Qualification trên CoMoFoD dev **không** được coi là bằng chứng chuyển sang cohort CASIA trên ([`README.md`](../README.md)).

## Giới hạn thuật toán (theo tài liệu thiết kế)

| Chủ đề | Tóm tắt | Tài liệu |
| --- | --- | --- |
| ELA chỉ JPEG | PNG/không JPEG → cue không áp dụng hoặc không đứng một mình | [`docs/algorithms/comparison.md`](algorithms/comparison.md), [`docs/algorithms/03-block.md`](algorithms/03-block.md) |
| Block DCT vs rotate/scale | Biến đổi hình học lớn → hệ số DCT đổi; copy-move rotate/scale có thể **NO_INDICATION** | [`docs/algorithms/03-block.md`](algorithms/03-block.md) |
| Keypoint vs JPEG/nhiễu | Descriptor suy giảm sau nén nặng; vùng phẳng → INCONCLUSIVE | [`docs/algorithms/02-keypoint.md`](algorithms/02-keypoint.md) |
| Splicing cues | Suy giảm trên non-JPEG; exploratory | [`docs/algorithms/comparison.md`](algorithms/comparison.md), [`docs/splicing-study.md`](splicing-study.md) |

## Enhance / AI chỉ xem

Tab Enhance và operator **NAFNet** tạo ảnh xem — **không** gọi `AnalysisService`, **không** đưa pixel enhanced vào fusion verdict ([`docs/user-guide.md`](user-guide.md), [`docs/ui-design.md`](ui-design.md), [`docs/enhancement-study.md`](enhancement-study.md)).

Study cổ điển đã ghi trên cohort thiết kế; arm **NAFNet (E3)** trên nhánh *easy* 256×256, **N=24**: trạng thái **NOT_RUN** (một ảnh 256 thử đơn lẻ không thay thế study đầy đủ) — [`docs/enhancement-study.md`](enhancement-study.md).

## Dataset và đánh giá

- Metric R1–R5 và `INCONCLUSIVE` tách khỏi ma trận nhị phân — xem [`docs/evaluation-methodology.md`](evaluation-methodology.md).
- Artifact đánh giá chi tiết nằm ngoài repo công khai; khi trích số trong báo cáo đồ án, lấy từ [`casia-formal-evidence-summary.md`](casia-formal-evidence-summary.md) hoặc artifact đã lưu cục bộ, không suy diễn ([`README.md`](../README.md)).

## Camera và deepfake khám phá

`deepfake_cues` dùng xử lí ảnh cổ điển, chưa có trọng số mạng phân loại hay
benchmark Deepfake thật/giả trong repo. Da mịn tự nhiên, trang điểm, khử
nhiễu camera, ánh sáng lệch, nền nhiều texture và nén ảnh có thể tạo dấu
hiệu tương tự chỉnh sửa. Đối xứng HOG/Hu không loại trừ được ảnh hưởng của
tư thế; bộ tìm mặt Haar/màu da có thể bỏ sót hoặc định vị nhầm, đặc biệt với
góc nghiêng, che khuất và điều kiện chiếu sáng khác. Màu da không phải bộ
xác nhận khuôn mặt. Phương pháp chỉ đo một ROI được chọn.

Fallback phiên bản v3 kiểm tra hai mắt nên giảm lỗi trên vật thể gradient/vân
đã tái hiện, nhưng có thể bỏ sót mắt bị che và mặt nghiêng. OpenCV phải có
Haar cascade hoạt động; dependency hiện giới hạn `<5`, và evidence hiện rõ
nếu custom build chỉ còn fallback. Không suy số đo trên đối chứng tổng hợp
thành độ chính xác tìm mặt trên mọi màu da/độ tuổi/điều kiện ảnh.

Nhánh logistic DIP tùy chọn cần nhóm tự huấn luyện từ ảnh có nhãn. Nó giữ
quality gate, chỉ hỗ trợ ảnh đơn và không chứa trọng số có sẵn trong repo.
Tham số/threshold có thể overfit dev; grouped OOF không thay thế test độc lập.
Tách theo source_group không tự chứng minh tách danh tính hoặc generator;
nhãn và quan hệ nguồn phải do nhóm xác minh. Sigmoid 0–1 chưa hiệu chuẩn
xác suất; classifier không định vị pixel, heatmap chỉ là diagnostic của DIP.

Bản sửa 2026-11-27 không cấp điểm nếu thiếu mặt, mặt quá nhỏ/ít tương phản
hoặc thiếu nền độc lập. `NO_INDICATION` chỉ có nghĩa không bật cờ trên ROI
đủ điều kiện. `INCONCLUSIVE` có thể do có dấu hiệu hoặc do thiếu dữ liệu;
cần đọc riêng `cue_flag`, `cue_unavailable` và `unavailable_reason`.

FFT đã bỏ cách dùng tỷ lệ top-8 bin cố định để ra cờ, vì tỷ lệ đó thay đổi
mạnh theo diện tích ROI. Phép đo mới dùng năng lượng top 1% bin và tham
chiếu nhiễu trắng; các đối chứng nhiễu/lưới tổng hợp kiểm tra lỗi số học,
không chứng minh độ chính xác nhận diện. Vải, nan chớp, màn hình và texture
thật tuần hoàn vẫn có thể làm tăng điểm. Các ngưỡng phổ và kết hợp tín hiệu
đều chưa hiệu chuẩn trên bộ ảnh Deepfake có nhãn.

Hai camera cần khai báo bố cục và ranh giới cụ thể; ảnh rộng không tự bị
chia đôi. Metadata PNG có thể bị mất khi xuất lại hoặc bị người dùng sửa,
không xác thực nguồn. Khung chụp từ hai thiết bị hiện được đọc tuần tự,
không bảo đảm đồng bộ phần cứng. Mỗi miền được xử lí độc lập, nhưng chỉ
ROI được chọn có kết quả; đây không phải bộ so khớp danh tính đa camera.

Burst 4–6 khung đo độ tĩnh của ROI, **không cộng điểm hoặc đổi verdict**:
người thật có thể đứng yên, còn video phát lại vẫn có thể chuyển động.
Driver có thể buffer frame; khoảng cách đọc danh nghĩa 0.75 giây không
phải timestamp phần cứng. Mốc tham chiếu có thể tạo cờ chênh lệch độc lập,
nhưng không cộng vào điểm không gian; thay đổi góc mặt/ánh sáng/tiêu cự cũng
có thể làm tăng chênh lệch. Không dùng ảnh dual làm mốc tham chiếu mặt.

Reference nay từ chối clipping, tương phản thay đổi quá lớn và cấu trúc không
tương ứng; chỉ căn dịch nguyên nhỏ, không giải quyết mọi thay đổi tư thế,
biểu cảm hoặc tiêu cự. NCC chỉ kiểm tra tương ứng cấu trúc, không xác thực
cùng người. Các ngưỡng clipping/NCC/căn dịch vẫn là ngưỡng thăm dò.

Hash và thời hạn mốc 8 giờ giảm nguy cơ dùng nhầm dữ liệu; không chứng minh
mốc live/cùng người và không chống người sửa đồng bộ ảnh cùng manifest.
Ảnh tăng cường chỉ dùng quan sát, không thay thế ảnh gốc khi phân tích.

Khi đánh giá, phải báo tỷ lệ mẫu đủ điều kiện riêng cho thật/giả cùng tỷ lệ
bật cờ và lý do từ chối đo. Xem [giao thức Deepfake](deepfake-evaluation.md).

## Deepfake ML (`deepfake_ml`, GenConViT-ED)

Method ML đầu tiên, khác hẳn `deepfake_cues`: classifier train trên
DFDC/FF++/Celeb-DF/DeepfakeTIMIT nên CÓ THỂ trả `SUSPICIOUS_INDICATION` khi
`fake_frac ≥ fake_thresh` (mặc định 0.7). Giới hạn:

- Chỉ áp dụng khi phát hiện được khuôn mặt đủ lớn (YuNet); ảnh không có mặt
  → `NOT_APPLICABLE`. Nhiều mặt: chỉ chấm mặt lớn nhất.
- `fake_frac` là tỉ lệ sigmoid của classifier, không phải xác suất đã hiệu
  chuẩn. Các ngưỡng trong [`configs/thresholds.yaml`](../configs/thresholds.yaml)
  chỉ dùng thử nghiệm. Video demo từ nguồn phát triển model không có nhãn
  chuẩn đã xác minh và điểm số có chồng lấn giữa các nhóm theo tên file;
  lượt chạy này không đo độ chính xác hay xác nhận ngưỡng.
- Vùng mặt hiển thị chỉ là vùng được chấm, không phải bản đồ pixel bị sửa.
- Face detection dùng YuNet thay dlib của pipeline gốc — sai lệch tiền xử
  lý đã biết; mặt nghiêng/che khuất có thể bị bỏ sót → `NOT_APPLICABLE`
  thay vì cảnh báo.
- Generator/codec/nén mạng xã hội ngoài phân phối train (2023-2024) có thể
  trượt — deepfake mới hơn có thể không bị gắn cờ, ảnh thật nén nặng có thể
  bị điểm cao. `NO_INDICATION` không chứng minh ảnh thật.
- Weights gốc CC BY-NC 4.0 — chỉ dùng phi thương mại (docs/third-party-models.md).
- `SUSPICIOUS_INDICATION` từ method này promote overall verdict qua fusion —
  vẫn là dấu hiệu cần đối chiếu chuyên gia, không phải bằng chứng giả mạo.

- **Độ ổn định của bộ nhận diện (đo 03/12, `scripts/verify_recognition_robustness.py`):**
  bộ test 8 deepfake **digital** mới (4 ảnh chân dung người thật Unsplash → mặt
  tác giả, 2 camera, lossless PNG) + 2 ảnh gốc, mỗi ảnh qua các biến đổi:

  | Biến đổi | physics (fake / real-FP) | GenConViT (fake / real-FP) |
  | --- | --- | --- |
  | Gốc lossless | **8/8** / 0/2 | 0/8 / 0/2 |
  | Tối ×0,7 / Sáng ×1,3 | 8/8 / 0/2 | 0/8 / 1/2 (sáng) |
  | Xoay 4° | 2/8 / 0/2 | 3/8 / 0/2 |
  | Nhòe Gaussian σ=1,5 | 0/8 / 0/2 | **7/8** / 1/2 |
  | JPEG q92 | 0/8 / 0/2 | 0/8 / 0/2 |

  **Nhận xét:** ensemble bắt **8/8** deepfake lossless, **0 báo nhầm** — nhưng
  chỉ nhờ **một mình physics** (0,90–0,99); GenConViT và CoC đều **0/8** trên
  deepfake digital mới (TTA đa crop cũng không cứu: `max` 2/8, mean thật 0,43 ≈
  giả 0,49). Physics **không ổn định dưới biến đổi hình học/nén** vì nó đo vết
  Bayer CFA trên lưới pixel gốc; GenConViT ngược lại, **bật mạnh khi ảnh bị
  nhòe** (0,76) — hai lane **bù nhau**. Đã thử AND mềm (11/32) và OR có kiểm
  soát (nhòe 0/8 → 7/8 nhưng luôn 1 ảnh thật báo nhầm, do ảnh thật bị nhòe làm
  GenConViT lên 0,85 — không tách được bằng nội dung). **Kết luận trung thực:**
  với ảnh lossless từ cảm biến hệ thống rất chắc; với ảnh đã xoay/nén/nhòe qua
  mạng xã hội thì **bỏ sót** — đây là giới hạn của hai model hiện có, cần
  fine-tune trên deepfake cùng generator mới để cải thiện thêm.
- **Đã thử train bộ phân loại mới trên dữ liệu tự sinh (04/12) — không đạt, ghi
  để không lặp.** Sinh 248 mẫu từ 20 khung gốc (2 camera + burst) × 3 nguồn
  ghép × 4 biến đổi (gốc/xoay/nhòe/JPEG q92), chia train/test **theo khung
  gốc**: (a) 12 đặc trưng thủ công bền biến đổi + logistic regression → AUC
  test **0,721**, nhưng ở ngưỡng FPR=0 báo nhầm **21/40 ảnh thật** → không dùng
  được; (b) học lại đầu ra GenConViT → AUC test **0,297** (dưới ngẫu nhiên):
  tín hiệu của model không khái quát sang khung khác. Lần chạy đầu cho AUC
  1,000 là **rò rỉ dữ liệu** (chia theo tên khung trùng giữa 2 camera) — đã
  sửa; số trên là sau khi sửa. **Kết luận:** với 20 khung của một người, không
  train được detector tốt hơn; cần dữ liệu nhiều người + nhiều generator, hoặc
  fine-tune trên GPU. Script: `scripts/train_swap_classifier.py`.
- **Đã thử với 16 danh tính (04/12) — vẫn không đạt, và lộ ra giới hạn lớn hơn.**
  Tải 16 chân dung người thật (Unsplash, xác nhận 16 người khác nhau: cos tối đa
  giữa 2 người 0,152), ghép chéo 3 nguồn mỗi người, sinh **256 ảnh** (208 train
  / 48 test), chia test theo **người** (4 người chưa từng xuất hiện ở train):
  - **Các detector hiện có trên ảnh người thật tải về (không qua camera):
    gần như thất bại** — ensemble **0/9** gốc, **0/9** xoay, **0/9** nhòe,
    **1/9** JPEG; physics 0/9 (trừ 1/9 JPEG); GenConViT 2–4/9 nhưng báo nhầm
    1/3 ảnh thật.
  - Classifier học trên 15 đặc trưng (điểm physics + GenConViT + 12 thủ công):
    **AUC test 0,465**, bắt **0/9** ở mọi biến đổi.
  **Phát hiện quan trọng:** kết quả "physics bắt 8/8" trước đây **chỉ đúng cho
  ảnh chụp trực tiếp từ camera cảm biến** (còn vết Bayer CFA). Ảnh đã qua bất kỳ
  bước nén/quay màn hình nào đều mất vết này. Đây là giới hạn **loại đặc trưng**,
  không phải thiếu dữ liệu: cần đặc trưng học sâu train trên deepfake digital
  (GPU), không thể khắc phục bằng học nông trên đặc trưng thủ công.
  Scripts: `build_multidentity_dataset.py`, `eval_multidentity.py`,
  `train_multidentity.py`.
- **Detector SBI+NPR trên GPU (04/12) — có tín hiệu thật nhưng chưa dùng được.**
  Eff‌icientNet-B0 hai kênh (RGB + phần dư nén NPR, CVPR 2024) + mẫu tự tổng hợp
  SBI (CVPR 2022), chia 10 người train / 3 val / 3 test, người test chưa từng
  thấy. Thêm augment cắt/scale ngẫu nhiên (buộc model nhìn dấu hiệu cục bộ thay
  vì nhận dạng danh tính) cho kết quả sau warm-up:

  | Chỉ số (3 người test) | Trước augment | Sau augment |
  | --- | --- | --- |
  | AUC validation | 0,767 | **0,874** |
  | AUC test — HyperSwap | 0,850 | **0,879** |
  | AUC test — InSwapper | 0,704 | 0,704 |
  | AUC camera thật dev0/dev1 | 0,532 | **0,924** |
  | AUC CoC (ảnh qua màn hình) | 0,563 | 0,531 |

  Ở ngưỡng không-báo-nhầm-trên-validation (0,865): bắt **50/60** ảnh giả,
  báo nhầm **4/12** ảnh thật (trước augment: 34/60 và 8/12). Ở ngưỡng Youden
  (0,642): bắt 60/60 nhưng báo nhầm 8/12 ảnh thật.

  **Vấn đề còn lại — phụ thuộc danh tính:** ảnh thật của hai người test bị chấm
  cao (0,84; 0,89) trong khi người thứ ba chỉ 0,43. Với 12 ảnh thật test, một
  người chiếm 1/3 nên con số rất nhiễu; chưa kết luận được model khái quát.
  Trên ảnh **quay lại màn hình** (CoC) AUC ≈ 0,53 — không phân biệt được.
  **Kết luận:** đây là detector đầu tiên có tín hiệu trên ảnh số đã nén/xoay
  (mọi detector cũ đều 0/9), nhưng chưa đủ để thay verdict trong app. Cần thêm
  người thật (ảnh thật) để giảm phụ thuộc danh tính.

## Deepfake screen-recapture (`deepfake_screen`, CoC Xception)

`deepfake_screen` dùng CoC Xception cho miền video deepfake phát trên màn hình
rồi bị camera quay lại. Method căn chỉnh mặt theo 5 landmark YuNet trước khi
chấm ONNX. Giới hạn:

- Đây là detector theo miền screen-recapture, không phải detector deepfake tổng
  quát cho mọi ảnh tải lên hoặc mọi generator.
- Số liệu benchmark paper thuộc về tác giả CoC; ImageGuard chưa hiệu chuẩn độc
  lập trên tập held-out đủ lớn. Ngưỡng hiện tại là thận trọng/thử nghiệm.
- Chỉ chấm mặt lớn nhất; không có mặt hoặc không align được landmark →
  `NOT_APPLICABLE`. Vùng hiển thị là bbox được chấm, không phải bản đồ pixel bị sửa.
- `NO_INDICATION` không chứng minh ảnh thật; `SUSPICIOUS_INDICATION` chỉ là dấu
  hiệu cần đối chiếu chuyên gia.
- Trọng số/code nguồn chịu điều khoản CC BY-NC 4.0 và điều khoản dữ liệu nguồn;
  chỉ dùng phi thương mại.

## AI-generated image cues (`aigen_cues`)

- Ngưỡng mặc định vẫn **chưa hiệu chuẩn** trên bộ lớn. `scripts/calibrate_aigen_cues.py`
  đo AUC/Youden/operating point trên hai thư mục ảnh thật/sinh do người dùng
  cung cấp và xuất JSON, nhưng **không tự sửa** `configs/thresholds.yaml`.
- Cue chỉ trả `INCONCLUSIVE`/`NO_INDICATION`; operating point không phải xác
  suất và không chuyển giao nguyên sang miền nén/chụp lại màn hình.

## Bảo mật đầu vào (không phải độ chính xác forensics)

Giới hạn tài nguyên `safe_open` (100 MB, 80 MP) và SSRF khi bật ingest HTTP — [`docs/security-error-handling.md`](security-error-handling.md), [`docs/ingest.md`](ingest.md). DNS rebinding vẫn là rủi ro còn lại khi dùng HTTP snapshot.

`scripts/validate_camera_burst.py` cung cấp positive control bằng các file frozen identical để kiểm tra logic end-to-end; đây vẫn không thay thế cohort replay thật qua màn hình/thiết bị phát lại.

## Face-Swap demo (2026-12-02)

- Engine neural full-face (`hyperswap_1a_256` + ArcFace + BiSeNet/XSeg +
  Laplacian Pyramid) là **công cụ tạo kịch bản kiểm chứng**, không phải bộ
  phát hiện; `cos_src`/SSIM đo trên cặp ảnh tự tạo, không phải benchmark
  danh tính hay chất lượng deepfake ngoài đời.
- Engine classical (fallback) sau sửa không còn dán background nguồn. GUI F5
  bật `preserve_glasses=True` — dùng BiSeNet class 6 + dark pixels để giữ
  khung kính của ảnh đích, nên gọng kính không còn bị cắt đôi; lens vẫn trong
  suốt. Nếu thiếu BiSeNet hoặc chạy vòng video (tắt overlay để giữ tốc độ)
  thì temple vẫn có thể lộ — dùng neural cho demo có kính. Mask neural có thể
  giữ gọng kính/tóc của đích — đây là chủ ý (occlusion), không phải lỗi.
  **Đo 03/12 (`preserve_glasses`)** trên 2 camera có kính: mặc định `False`
  làm hỏng **85,8% / 90,2%** pixel vùng gọng (BiSeNet class 6); chế độ cũ
  `"dark"` chỉ giữ pixel *tối* nên vẫn hỏng **57,8% / 59,9%** (gọng sáng + tròng
  bị thay). **Đã sửa (`glasses_mode="full"`, module `face_occlusion_full`):**
  giữ TOÀN BỘ class 6 trừ hai ellipse mắt → hỏng giảm còn **16,4% / 18,6%**
  (~3,3×), xác nhận qua đúng hàm shipped `synthesize_face_swap_prepared`;
  regression `tests/test_face_occlusion_full.py` khóa ngưỡng < 25% (fail trên
  chế độ cũ). Chế độ `"dark"` vẫn là mặc định để không đổi hành vi hiện có.
- BiSeNet/XSeg/GFPGAN/HyperSwap có điều khoản nghiên cứu phi thương mại;
  thiếu model thì pipeline tự hạ về fallback, không được coi là đã đo chất
  lượng neural.
- `deepfake_physics` đo trên pixel gốc; trên video nén `4:2:0` (`MP4`), bộ quét bổ sung
  Haar DWT + DCT 8×8 cùng dao động vi cấu trúc/nhịp màu liên khung (`temporal 4:2:0`).
  Tuy nhiên trên **ảnh đơn tĩnh nén `4:2:0` mạnh** không có thông tin thời gian,
  vi nhiễu CFA bị san phẳng nên `NO_INDICATION` vẫn không chứng minh ảnh sạch.
- **Ensemble từng bỏ lỡ swap lossless (sửa 03/12):** GenConViT nói FAKE `0,88` nhưng
  bị gate CoC chặn (`CoC ~0` trên ảnh số là đúng, không phải "sạch") → ensemble ra
  `INCONCLUSIVE` dù `deepfake_physics` bắt cùng ảnh ở `0,97`. Giờ `deepfake_ensemble`
  đọc `deepfake_physics` làm **bên xác nhận** (không vào trung bình có trọng số,
  không đổi `members_available`/`weights_used`): physics `SUSPICIOUS` → promote
  (`promoted_from_member = "deepfake_physics"`). Đo 03/12 trên swap neural
  lossless: dev0 `INCONCLUSIVE → SUSPICIOUS`, dev1 `NO_INDICATION → SUSPICIOUS`;
  40/40 ảnh thật nén không đổi verdict. Với ảnh **đơn nén JPEG**, nhánh
  `physics_corroborated_ml_thresh` (mặc định `1.01` = TẮT để giữ FPR C6 ≤5%) cho
  phép "physics im + GenConViT ≥ ngưỡng" promote; bật `0.70` bắt swap q80/q92
  (`dev0` GenConViT `0,75–0,82`) mà **0/40** ảnh thật nén bị gắn cờ. Vẫn còn miss
  (không nới thêm vì ảnh thật đã có case GenConViT `0,52`): swap nén `q ≤ 70` và
  swap trên camera USB nén `q ≤ 92` (GenConViT chỉ `0,15–0,19`). Chi tiết:
  [`deepfake-facefit-validation-2026-12-02.md`](deepfake-facefit-validation-2026-12-02.md).
- **Lượt xem thứ hai — crop ALIGNED của GenConViT (03/12):** khi physics im,
  corroborator chạy thêm GenConViT trên crop căn chỉnh 5 landmark (ArcFace
  template) thay vì tight bbox. Đo trên 20 khung thật × 2 mức nén: crop tight
  cho worst fake_frac **0,85** (một ảnh thật nén q60), crop aligned chỉ
  **0,40** → aligned an toàn hơn và bắt được swap nén q60 mà tight bỏ
  (`dev0`: tight `0,19` → aligned `0,71`). Vùng phủ swap (bật `0,70`):
  **2/10 → 5/10** (q100/q92/q80/q60 dev0 + q100 dev1), **0/40** ảnh thật đổi.
  `q70` vẫn miss (tight `0,44` / aligned `0,48` < `0,70`; biên với ảnh thật
  worst `0,40` chỉ còn `0,08` — không nới). Crop mặc định của `deepfake_ml`
  vẫn là tight (không đổi hành vi C6); aligned chỉ dùng trong corroborator.
- **Quyết định mặc định — TẮT, có số liệu (03/12):** đo nhánh `0.70` trên 16 ảnh
  pilot CoC có nhãn (ảnh quay lại màn hình): báo nhầm ảnh thật tăng **0/8 →
  4/8 (50%)** chỉ để bắt thêm 1 ảnh giả (7/8 → 8/8). Nhánh này chỉ an toàn trên
  ảnh số trực tiếp (0/40 khung camera thật), **không** trên miền quay màn hình
  — nên giữ `1.01` mặc định; bật có chủ đích khi chắc chắn đầu vào là ảnh số.
- **Giới hạn vật lý: swap neural trên camera USB sau khi nén JPEG (03/12).**
  Đã đo **toàn bộ** thành phần thô của `deepfake_physics` trên cùng một khung
  USB (`dev1`) ở thật và swap, qua các mức nén:

  | Thành phần | Thật (q60–q80) | Swap nén (q60–q80) | Swap lossless |
  | --- | --- | --- | --- |
  | `cfa_kv_gap` | 0,009–0,122 | 0,037–0,154 | **0,558** |
  | `cd_srm_ratio` | 1,12–1,15 | 0,97–1,08 | 1,96 |
  | `dwt_hh_deficit` | −0,29…−0,02 | −0,36…+0,04 | −0,30 |
  | `dct8_zero_deficit` | 0,0005–0,002 | 0,004–0,006 | 0,037 |

  Tín hiệu **tồn tại đầy đủ trước nén** (`cfa_kv_gap 0,558` ↔ thật `0,09`) và
  bị JPEG 4:2:0 **xoá sạch** (0,558 → 0,154 → 0,037), các thành phần còn lại
  giao nhau với ảnh thật. GenConViT cũng chỉ đạt `0,15–0,19` ở mọi crop
  (tight/aligned/context). Kết luận: đây là **giới hạn dữ liệu** — JPEG loại bỏ
  chính dải tần số mang vết ghép; không có hậu xử lý nào khôi phục được. Ba cue
  nội dung ("mặt ≠ cổ", "da quá mượt", "đường biên ghép") đều đo âm tính vì
  engine tự xoá bằng shading/lab matching và Laplacian blending. **Khuyến nghị vận hành:** ghi/video USB ở nguồn lossless (PNG, FFV1 `.mkv` — mặc định của `record_device_video`) hoặc JPEG ≥ q92 trên camera laptop; không dùng ảnh USB đã nén mạnh làm bằng chứng nghiệm thu.

## Detector Deepfake tổng quát `deepfake_effort` (ICML 2025 — ADR-048, ADR-049, ADR-051)

- Khắc phục lỗ hổng nén 4:2:0 và nén lại JPEG mạng xã hội mà `deepfake_physics` không thể đọc dấu vết Bayer CFA: trên 12 clip webcam 4:2:0 đạt **Video AUC = `1,0000`**, trên `Cam_4Gen` nén `JPEG Q60` đạt **`17/21` (`AUC = 0,9864`)**, giữ **0/39 FPR** ở ngưỡng `fake_thresh = 0,78`; bản ADR-051 hỗ trợ quét độc lập tối đa `max_faces = 4` khuôn mặt và chỉ tô mặt nạ BiSeNet-19 lên khuôn mặt vượt ngưỡng.
- **Giới hạn đã biết:**
  1. `fake_prob` là điểm chỉ báo chưa hiệu chuẩn xác suất tuyệt đối; trên miền chụp lại màn hình (`CoC_Pilot`), Effort chỉ đạt `AUC = 0,6562` (0/8 FPR) nên vẫn cần phối hợp `deepfake_screen` (`CoC Xception`, `AUC = 0,9844`).
  2. Ảnh nhóm có >4 khuôn mặt hoặc mặt quá nhỏ (`<32 px`) ngoài top-4 diện tích lớn nhất sẽ không được chấm điểm.
  3. Cỡ mẫu kiểm chuẩn nội bộ (`39` mẫu thật, `12` video webcam 4:2:0, `8` video `SDFVD`) chưa đạt ngưỡng thống kê Gates C/E (`>= 299` cụm video từ các bộ có bản quyền `FaceForensics++` / `DFDC` / `WildDeepfake`); khung `scripts/eval_forensics_benchmark.py` đã sẵn sàng cho người dùng có quyền truy cập hợp pháp tự chạy thẩm định.

## Định vị cắt ghép ảnh tổng quát `splicing_trufor` (CVPR 2023 — ADR-050)

- Nâng cấp nhánh phát hiện cắt ghép liên ảnh (splicing) phi khuôn mặt lên detector chính thức có bản đồ xác suất mức pixel (`CMX SegFormer-B2 + Noiseprint++`): đạt **Image AUC = `1,0000`**, **20/20 TPR**, **0/24 FPR** (ảnh thật `max = 0,5996 < 0,65`) và **Mean Pixel F1 = `0,9910`** trên bài kiểm thử cắt ghép liên ảnh nén JPEG Q85.
- **Giới hạn đã đo trung thực:**
  1. **Copy-Move cùng ảnh:** vì mảnh ghép đến từ cùng cảm biến/cùng ảnh nên cùng dấu vân tay Noiseprint++ (`CoMoFoD 20 cặp`: `AUC = 0,575`, `0/20 FPR` ở `0,65`); cần dùng song song `copy_move_keypoint` / `copy_move_block`.
  2. **AI-Inpainting (`LaMa`) cùng ảnh:** trên 15 ảnh CoMoFoD xóa vật thể bằng LaMa, TruFor trả `0/15` ở `0,65` (`mean = 0,1314`); cần kết hợp `noise_local` (`IoU = 0,665`).
  3. **Ảnh chụp màn hình / ảnh ghép đa khung (`plate`):** ranh giới ghép giữa nhiều khung ảnh sẽ kích hoạt TruFor là bất thường (đúng bản chất cắt ghép), nên chỉ áp dụng cho ảnh đơn (`capture_layout == "single"`).
  4. **Giấy phép:** mô hình dùng cho mục đích nghiên cứu/phi thương mại theo `GRIP-UNINA Non-Profit License`.
