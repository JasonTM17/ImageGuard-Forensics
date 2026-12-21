# Model bên thứ ba (tùy chọn, pin SHA-256)

ImageGuard không bundle weights vào nhánh Git (`models/` đã gitignore để tránh phình lịch sử Git vượt giới hạn `100 MB/file` và giữ ranh giới licence `MIT` vs trọng số `CC BY-NC 4.0`). Toàn bộ **5 file `.onnx`** được lưu trữ làm asset tại GitHub Release **`models-v0.2`** ([`JasonTM17/ImageGuard-Forensics/releases/tag/models-v0.2`](https://github.com/JasonTM17/ImageGuard-Forensics/releases/tag/models-v0.2)). Mỗi model đều kiểm tra kích thước byte và SHA-256 trước khi chạy; method tương ứng tự trả `NOT_APPLICABLE` khi thiếu file — không bao giờ tải lúc runtime hay gọi network khi phân tích.

## Tải nhanh toàn bộ 5 model từ GitHub Release (`models-v0.2`)

```powershell
# Tải & kiểm tra SHA-256 toàn bộ 5 file vào thư mục models/ (bỏ qua nếu file đã khớp)
.\.venv\Scripts\python.exe scripts\download_models.py

# Hoặc bỏ qua lama_fp32.onnx (~208 MB, chỉ dùng sinh ảnh thử nghiệm ModelForge)
.\.venv\Scripts\python.exe scripts\download_models.py --skip-lama

# Chỉ kiểm tra SHA-256 các file hiện có (không kết nối mạng)
.\.venv\Scripts\python.exe scripts\download_models.py --verify-only
```

## 1. GenConViT-ED — deepfake face detection (`deepfake_ml`)

| Mục | Giá trị |
| --- | --- |
| File | `models/genconvit_ed_inference.onnx` |
| Kích thước | 122 433 215 bytes (~117 MB) |
| SHA-256 | `59605cda6b03322d1c2d892b4ba058d0a004b6c79b886fdbc2f420c897f7b9ae` |
| Nguồn ONNX | `huggingface.co/pranjal-pravesh/GenConViT-onnx` (revision `b1078f3c`) |
| Model gốc | `erprogs/GenConViT` — Wodajo et al., *Applied Sciences* 2025, train trên DFDC / FaceForensics++ / Celeb-DF v2 / DeepfakeTIMIT |
| Runtime | `onnxruntime` (đã có nếu cài extra `lama`) |

Tải (PowerShell/bash đều được):

```bash
curl -L -o models/genconvit_ed_inference.onnx \
  "https://huggingface.co/pranjal-pravesh/GenConViT-onnx/resolve/b1078f3c9c92dab1df2cdf019e149f43770d9160/genconvit_ed_inference.onnx"
```

Kiểm tra hash sau tải — method từ chối chạy (verdict `ERROR`) nếu size/hash
không khớp pin.

### Licence — đọc trước khi dùng

- Code GenConViT gốc: **MIT** (repo `erprogs/GenConViT`).
- **Weights gốc** trên HuggingFace (`Deressa/GenConViT`): model card ghi
  **CC BY-NC 4.0 — chỉ dùng phi thương mại**. Bản ONNX convert ghi MIT nhưng
  bản convert không thể thay đổi licence của weights gốc; ImageGuard vì vậy
  áp dụng đọc hiểu bảo thủ: **chức năng này chỉ dành cho mục đích phi
  thương mại** (nghiên cứu, học thuật, capstone, điều tra nội bộ không
  thương mại), kèm ghi công tác giả khi xuất báo cáo có dùng kết quả.
- Ghi công: Wodajo, D. et al. "Deepfake Video Detection Using Generative
  Convolutional Vision Transformer", *Applied Sciences* 15(12):6622, 2025.

## 2. CoC Xception — screen-recapture deepfake (`deepfake_screen`)

| Mục | Giá trị |
| --- | --- |
| File | `models/coc_xception_screen_deepfake.onnx` |
| Kích thước | 83 165 816 bytes (~79 MB) |
| SHA-256 | `800dff109c5bbb165b9b0404e1e1207bc521ec75fc51926247cbae2abe271b1e` |
| Nguồn checkpoint | Zenodo record `23150212`, file `ScreenDeepfakeBench_models.zip`, member `checkpoints/coc.pth` |
| Checkpoint SHA-256 | `47889d19bcb55b4c3ba59c658f046e7dac4f8a018ef1148e47ea40937a20815e` |
| Kiến trúc/dữ liệu | Xception train bởi tác giả Caught on Camera cho deepfake phát qua màn hình bị camera quay lại |
| Runtime | `onnxruntime` CPU; không dùng PyTorch khi phân tích |

Checkpoint `.pth` không chạy trực tiếp trong ImageGuard. Để tái tạo ONNX,
clone `SENSE-Lab-Security/ScreenDeepfakeBench`, tải `ScreenDeepfakeBench_models.zip`
từ `https://zenodo.org/records/23150212`, rồi trong môi trường Python 3.10 có torch 2.2.x chạy:

```bash
python scripts/export_coc_xception_onnx.py \
  --repo-root path/to/ScreenDeepfakeBench \
  --checkpoint path/to/checkpoints/coc.pth \
  --output models/coc_xception_screen_deepfake.onnx
```

Pipeline runtime dùng YuNet chỉ để định vị mặt/landmark, sau đó similarity-align
5 điểm theo preprocessing DeepfakeBench/CoC trước khi chấm điểm. Bài báo tác
giả công bố frame ACC 89,46% và frame AUC 0,9654 trên benchmark của họ; đây là
số liệu của tác giả, không phải hiệu chuẩn độc lập của ImageGuard.

Licence/trọng số: repo ScreenDeepfakeBench kế thừa DeepfakeBench **CC BY-NC 4.0**
và các điều khoản nguồn dữ liệu liên quan. Chỉ dùng cho mục đích phi thương mại,
nghiên cứu hoặc học thuật; ghi công Caught on Camera/ScreenDeepfakeBench khi
báo cáo kết quả.

## 3. YuNet — face detection (phục vụ `deepfake_ml` và `deepfake_screen`)

| Mục | Giá trị |
| --- | --- |
| File | `models/face_detection_yunet_2023mar.onnx` |
| Kích thước | 232 589 bytes (~232 KB) |
| SHA-256 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| Nguồn | `github.com/opencv/opencv_zoo` — `models/face_detection_yunet` (MIT) |

```bash
curl -L -o models/face_detection_yunet_2023mar.onnx \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
```

YuNet chỉ *định vị* khuôn mặt để crop đưa vào classifier — không nhận diện
danh tính, không lưu embedding.

Khi có nhiều mặt, YuNet chỉ chuyển vùng mặt đủ kích thước có diện tích nhìn
thấy lớn nhất cho classifier. Báo cáo không bao phủ các mặt còn lại.

## 4. NAFNet — deblurring (Tab Tăng cường / chỉ xem)

| Mục | Giá trị |
| --- | --- |
| File | `models/deblurring_nafnet_2025may.onnx` |
| Kích thước | 91 736 251 bytes (~87,5 MB) |
| SHA-256 | `07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587` |
| Nguồn / Licence | OpenCV Zoo (`MIT`) — pin trong `src/imageguard/enhancement/nafnet.py`, xem `docs/enhancement-study.md` |

## 5. LaMa — inpainting cho tạo mẫu thử nghiệm (`evaluation/modelforge.py`)

| Mục | Giá trị |
| --- | --- |
| File | `models/lama_fp32.onnx` |
| Kích thước | 208 044 816 bytes (~198,4 MB) |
| SHA-256 | `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6` |
| Vai trò | Chỉ dùng sinh ảnh xóa/vá tổng hợp (`evaluation/modelforge.py`), không tham gia kết luận forensics; xem `docs/modelforge.md` |

## 6. Bộ mô hình Neural Face-Swap, Khôi phục 512px & Phân đoạn Ngữ nghĩa (`scripts/download_neural_swap.py`)

Tải bằng `.\.venv\Scripts\python.exe scripts\download_neural_swap.py` (tất cả đều kiểm tra kích thước & SHA-256 trước khi nạp):

| Mô hình | File | Kích thước | SHA-256 (16 hex đầu) | Vai trò |
| --- | --- | --- | --- | --- |
| HyperSwap 1C 256 *(ưu tiên)* | `models/hyperswap_1c_256.onnx` | 402 742 682 B | `5528c2d76fe9986c` | Bộ sinh hoán đổi mặt 256px chính (`facefusion/models-3.3.0`, FP16 nội tại) |
| HyperSwap 1A 256 *(fallback)* | `models/hyperswap_1a_256.onnx` | 402 742 682 B | `c0e98a8a03a238f4` | Bộ sinh hoán đổi mặt 256px dự phòng (hỗ trợ strided `boost=2` → 512px) |
| FaceDancer HQ 256 | `models/facedancer_c_hq.onnx` | 90 021 564 B | *(local export)* | Generator giữ biểu cảm 256px (`felixrosberg/FaceDancer`, export TF→ONNX) |
| FaceDancer ArcFace R50 | `models/facedancer_arcface_r50.onnx` | 161 070 434 B | *(local export)* | Backbone ArcFace R50 đồng bộ với `facedancer_c_hq.onnx` |
| InSwapper 128 | `models/inswapper_128.onnx` | 554 253 681 B | `e4a3f08c753cb72d` | Generator ưu tiên danh tính 128px (hỗ trợ strided `boost=2/4`) |
| ArcFace w600k_r50 | `models/w600k_r50.onnx` | 174 383 860 B | `4c06341c33c2ca1f` | Embedding danh tính 512-D cho cả hoán đổi mặt và `deepfake_multicam` |
| GFPGAN 1.4 | `models/gfpgan_1.4.onnx` | 340 299 087 B | `accc4757b26bdb89` | Khôi phục độ nét 512px (hòa trộn ROI chặt, giữ gọng kính & vi nhiễu sau enhance) |
| BiSeNet ResNet-34 | `models/bisenet_resnet_34.onnx` | 93 632 546 B | `4a0b8c958a3c9389` | Phân đoạn 19 lớp khuôn mặt (mask ghép, `deepfake_physics` & khoanh vùng `deepfake_effort`) |
| XSeg-1 | `models/xseg_1.onnx` | 70 324 286 B | `c4d1498b8a03b5fe` | Tách vật che khuất (gọng kính, tóc mái, tay) khỏi vùng ghép |
| 2DFAN-4 | `models/2dfan4.onnx` | 97 904 803 B | `678c6fa539d52335` | Tinh chỉnh 68 mốc mặt (hàm/mắt/môi/lông mày), đo EAR/MAR & `expression_sync` |
| LivePortrait (9 tệp gốc) | `models/liveportrait/*` | ~1,06 GB tổng | *(KlingTeam)* | Bộ gốc cho công cụ LivePortrait. Riêng `expression_sync` cần thêm bộ giải mã 4D-ONNX. |

### MediaPipe cho FaceDancer live

Chế độ **Nhanh** của preset FaceDancer có thể dùng
[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python).
App kiểm tra SHA-256 của [Face Landmarker float16 v1](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
trong `models/face_landmarker.task`. SHA-256 là
`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.
Model và gói MediaPipe là thành phần tùy chọn của môi trường chạy từ source.
Lượt thử Windows Python 3.14 dùng MediaPipe 1.3.0 với OpenCV sẵn có của dự án.
Gói MediaPipe khai báo `opencv-contrib-python`. Hai wheel OpenCV dùng chung
module `cv2`, nên môi trường thử chỉ dùng wheel `opencv-python` đã cài.

FaceDancer giữ điều kiện CC BY-NC-SA 4.0. Hai ONNX xuất lại từ trọng số H5
theo ADR-042 dùng trong lượt thử này có SHA-256 lần lượt là
`7a9d2f35695d662e7968c776b0cdf93f16a84a9b834fba9df817165d656500af` (HQ)
và `d215af4e8be03ef994156e544ad58e2451ff9b25e9b16a94184af1f1b0bfc246` (ArcFace).
Kiểm tra `download_neural_swap.py --check` vẫn đối chiếu các hash lịch sử.

## 7. Effort CLIP ViT-L/14 SVD (`deepfake_effort` — ICML 2025 Spotlight) & SBI EfficientNet-B0 (`deepfake_sbi`)

### 7.1 Effort CLIP ViT-L/14 SVD (`deepfake_effort`)

| Mục | Giá trị |
| --- | --- |
| File | `models/deepfake_effort_clip_l14.onnx` |
| Kích thước | 606 827 883 bytes (~578,7 MB, tệp đơn ONNX FP16, I/O `float32`) |
| SHA-256 | `1fadad09e1a63878f5b9ee26a17d084180650c5cf9077531bf2412449d799a44` |
| Nguồn checkpoint | `huggingface.co/boom2511/effort` (`effort_clip_L14_trainOn_FaceForensic.pth`) |
| Bài báo gốc | Yan et al., *"Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection"*, **ICML 2025 Spotlight** |
| Runtime | `onnxruntime` (đa EP qua `ort_runtime.py`: `TensorrtExecutionProvider` FP16 / `CUDAExecutionProvider` ~20 ms/ảnh / `DmlExecutionProvider` DirectML / `CoreMLExecutionProvider` / `CPUExecutionProvider` ~516 ms/ảnh) |
| Tiền xử lý & Hiệu chuẩn | Quét độc lập tối đa `max_faces=4` khuôn mặt (đồng bộ `deepfake_physics`), crop vuông `1,15×` tâm bbox YuNet, resize `224×224` (`INTER_AREA` khi thu nhỏ, `INTER_CUBIC` khi phóng to), chuẩn hóa CLIP mean/std; `fake_thresh=0,78`, `real_thresh=0,55` (**0/39 FPR** trên 4 bộ kiểm chuẩn thực tế, **Video AUC = 1,0000** trên video 4:2:0 webcam, **AUC = 0,9864** trên JPEG Q60 — xem ADR-048, ADR-049 & ADR-051) |
| Khoanh vùng | Phân đoạn đường viền mặt giải phẫu bằng BiSeNet-19 (fallback bầu dục mặt) + bản đồ nhiệt không gian `heatmap` INFERNO — chỉ tô chọn lọc đúng các khuôn mặt vượt `fake_thresh` |
| Licence | Chỉ dùng cho nghiên cứu / học thuật phi thương mại (trọng số huấn luyện trên FaceForensics++ & backbone CLIP) |

### 7.2 SBI EfficientNet-B0 (`deepfake_sbi`)

| Mục | Giá trị |
| --- | --- |
| File | `models/deepfake_sbi_efficientnet_b0.onnx` |
| Kích thước | 16 034 277 bytes (~15,3 MB) |
| SHA-256 | `699a4124d479d7e28258b2f986c7af9a0c4b782fbc90449bf7255dea39c41a40` |
| Nguồn / Phương pháp | Tự huấn luyện theo Shiohara & Yamasaki (*Self-Blended Images*, CVPR 2022 Oral) bằng `scripts/train_sbi_detector.py` trên CelebA-HQ (`val AUC 0,9898`, chế độ tùy chọn) |
| Licence | Chỉ dùng nghiên cứu phi thương mại (dữ liệu CelebA-HQ) |

### 7.3 TruFor Splicing Localization (`splicing_trufor`) — CVPR 2023

| Mục | Giá trị |
| --- | --- |
| File | `models/splicing_trufor.onnx` |
| Kích thước | 138 940 233 bytes (~132,5 MB, ONNX FP16 đơn tệp với I/O & `confpool` FP32) |
| SHA-256 | `47b7eeb809a0d450a6debd2319f2d107160951ec3837ad9a8a7164615b31e9c1` |
| Nguồn gốc | GRIP-UNINA (`grip-unina/TruFor`), checkpoint gốc `trufor.pth.tar` (`sha256=ac1d90e3...`), kiến trúc CMX SegFormer-B2 + Noiseprint++ (DnCNN 17 lớp) + `confpool` |
| Bài báo gốc | Guillaro et al., *"TruFor: Leveraging All-Round Forgery Traces for Image Manipulation Detection and Localization"*, **CVPR 2023** |
| Runtime | `onnxruntime` đa EP qua `ort_runtime.py` (`~85 ms` CUDA, `~1,1–1,7 s` CPU), bucket cố định `512×512` / `384×512` / `512×384` |
| Hiệu chuẩn & Đo đạc | `fake_thresh=0,65`, `real_thresh=0,35`, `mask_thresh=0,50`: **0/24 (0,00% FPR)** trên ảnh thật đa nguồn (`max=0,5996`), **Image AUC = 1,0000** (20/20 TPR) và **Mean Pixel F1 = 0,9910** trên cắt ghép liên ảnh kèm nén JPEG Q85 (ADR-050) |
| Giới hạn | Mạnh nhất trên cắt ghép liên ảnh (splicing); Copy-Move cùng cảm biến dùng `copy_move_keypoint`/`block`, xóa AI LaMa cùng ảnh dùng `noise_local` |
| Licence | Phi thương mại / học thuật (`GRIP-UNINA Non-Profit License`) |


## Bộ bám 3D tùy chọn cho phép đo tư thế

Ba tệp lấy từ [gói buffalo_m của InsightFace](https://github.com/deepinsight/insightface/releases/expanded_assets/model-zoo).
Trọng số dùng cho [nghiên cứu phi thương mại](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md).
Tải riêng khi cần. Studio không tự tải hay chuyển bộ bám khi thấy các tệp này.

```powershell
python scripts/download_neural_swap.py --tracker-3d
python scripts/download_neural_swap.py --tracker-3d --check
```

`TRACKER_ARCHIVE` và `TRACKER_MEMBERS` trong [script tải](../scripts/download_neural_swap.py)
lưu kích thước và SHA-256 của tệp ZIP và từng model. Bộ cài chỉ lấy ba tệp sau.

| Tên trong thư mục buffalo_m | Tên trong models | Đầu ra sử dụng |
| --- | --- | --- |
| det_2.5g.onnx | scrfd_2.5g_bnkps.onnx | Hộp mặt và điểm tin cậy |
| 1k3d68.onnx | 1k3d68.onnx | 68 mốc cuối có độ sâu tương đối |
| 2d106det.onnx | 2d106det.onnx | 106 mốc ảnh để kiểm tra chéo |

Thử nghiệm bằng `Unified3DTracker(use_insightface=True)`. Khi thiếu model,
bộ bám có thể dùng MediaPipe nếu cho phép dự phòng. Để đo riêng CUDA trên
ba cặp video và dữ liệu cảm biến BU đã có, chạy lệnh sau trong PowerShell.

```powershell
$env:IMAGEGUARD_SWAP_PROVIDER = 'cuda'
python -m tools.verify_live_pose --assets data/live_benchmark/final-yaw-boundary --tracker-models models
```

Lệnh kiểm chứng yêu cầu CUDA cho cả ba phiên, không dùng MediaPipe thay thế.
Để đo CUDA Graph, thêm `--landmark-graphs` vào lệnh trên. Hai mô hình mốc
dùng lại bộ đệm GPU cho đúng một ảnh RGB 192 × 192 mỗi lần chạy. SCRFD
vẫn dùng CUDA thông thường vì kích thước đầu ra có thể thay đổi. Kết quả
`landmark_graph_runs` đếm số lượt thành công riêng cho từng mô hình.

Để đo cả ba mô hình bằng CUDA Graph, dùng riêng `--tracker-graphs`.
SCRFD nhận đầu vào 384 × 224 cố định trên bản sao trong bộ nhớ.
ORT phải suy ra đúng kích thước chín đầu ra trước khi cấp bộ đệm.
Tệp trọng số gốc được giữ nguyên. Kết quả `tracker_graph_runs` liệt
kê số lượt chạy của từng mô hình. Hai tùy chọn đo loại trừ nhau,
đều yêu cầu `--tracker-models` và giữ nguyên bộ bám mặc định của Studio.

Kết quả 68 và 106 điểm chưa đủ để thay thế các đường viền 468/478 điểm
trong bộ dựng mặt. Đo tư thế thành công chưa xác nhận ghép mặt trực tiếp.

## BiSeNet ResNet-18 cho thử nghiệm mặt nạ V2

Lệnh tải riêng và kiểm tra ngoại tuyến dùng cùng mã SHA-256 với ứng dụng.

```powershell
python scripts/download_neural_swap.py --bisenet18
python scripts/download_neural_swap.py --bisenet18 --check
```

Tệp [resnet18_v2.onnx của yakhyo](https://github.com/yakhyo/face-parsing#download-weights-click-to-download)
được lưu tại `models/bisenet_resnet_18.onnx` (53.374.205 byte,
SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`).
Nếu đã có tệp cùng tên nhưng khác nội dung, lệnh dừng để tránh ghi đè.
Chỉ dùng `--force` khi chủ động thay tệp. Không tự tải trong Studio
hoặc trong nhóm tải mặc định. Chỉ dùng cho nghiên cứu phi thương mại,
theo giới hạn của [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ#license-and-citation).
Giấy phép mã nguồn không cấp quyền phân phối trọng số.

Ảnh đầu vào dùng [chuẩn RGB của tác giả](https://github.com/yakhyo/face-parsing/blob/main/onnx_inference.py)
và kích thước 512 × 512. Chương trình kiểm tra đúng các byte trước khi nạp,
bỏ hai đầu ra phụ trong bộ nhớ và chỉ lấy bản đồ 19 nhãn về máy.
Khi chạy thử HyperSwap với mặt nạ mô hình và XSeg, đặt đồng thời
`IMAGEGUARD_LIVE_3D_PIPELINE=v2`, `IMAGEGUARD_SWAP_PROVIDER=cuda`
và `IMAGEGUARD_LIVE_R18=1` trong tiến trình thử nghiệm.
R18 dùng FP16, XSeg dùng FP32. Phiên `live_xseg` xác minh tệp XSeg theo
cùng thông tin với trình tải. Trong bộ nhớ, mỗi tầng trong sáu tầng phóng ảnh
dùng `Conv` để tính bốn nhóm điểm ảnh rồi dùng `DepthToSpace` để xếp lại
theo hàng và cột. Cách này giữ nguyên vị trí các điểm ảnh biên và giảm
dao động giữa các lần chạy CUDA trên cùng ảnh. Phiên `xseg` thông thường
vẫn dùng tệp gốc. Trong luồng xử lý trực tiếp, CUDA Graph có thể dùng
cho HyperSwap, R18 và XSeg. Mặt nạ nhãn R18 có bộ đệm cố định 512 × 512
kiểu uint8. Khi có kính, chỉ xử lý vành quanh vùng đã xác định, gồm
12 điểm ảnh mỗi phía để giữ đúng biên. Nếu không ghi hoặc phát lại được đồ thị,
phiên mới chạy CUDA thông thường với cùng mô hình. Lỗi phân đoạn
chưa khắc phục được sẽ chặn kết quả thử nghiệm của khung đó.
Trường `r18_xseg_ms` đo riêng thời gian xử lý mặt nạ.

**Chưa đạt tốc độ để bật mặc định.** Bỏ biến `IMAGEGUARD_LIVE_R18` và
khởi động tiến trình mới để quay lại nhánh thông thường.
Phần phân tích pháp y vẫn dùng ResNet-34.

## Phase 4 (plan 261220) — model 3D-aware chưa pin

Các adapter đã có trong `evaluation/neural_swap.py` và `evaluation/swap_goals.py` cho các
file dưới đây, nhưng **chưa** có URL tải và SHA-256 đã xác minh trong phiên này nên
`scripts/download_neural_swap.py` chưa thêm pin và app không tự tải:

| File dự kiến | Vai trò | Ghi chú |
| --- | --- | --- |
| `hififace_unofficial_256.onnx` | Generator 3D shape-aware | Cần pin SHA-256/URL chính thức trước khi phân phối |
| `ghost_3_256.onnx` / `ghost_2_256.onnx` | Generator giữ chớp mắt/ánh nhìn | Chọn `ghost_3` nếu có, không tự đổi khi thiếu chỉ định |
| `reswapper_256.onnx` | Generator 256px dùng chung `w600k_r50` + emap | Cần kiểm tra license và pin |
| `gpen_bfr_256.onnx` | Enhancer 256px nhanh thay GFPGAN | Đã nối ưu tiên trong crop restore live (fallback GFPGAN), chưa nạp thật |
| `3ddfa_v2_mb1_120x120.onnx` | Hồi quy 3DMM qua 3DDFA-V2 | Chưa có trong gói buffalo_m |
| `warping_spade_4d_fp16.onnx` | LivePortrait 4D-ONNX | Xuất từ PyTorch. Khi chạy, `expression_sync` chỉ dùng ONNX Runtime. |

Để chỉnh khẩu hình ảnh nguồn, `expression_sync` dùng bộ giải mã 4D
cùng `appearance_feature_extractor.onnx`, `motion_extractor.onnx`,
`landmark.onnx` và `stitching_lip.onnx` trong thư mục LivePortrait.
Nếu thiếu tệp hoặc không nạp được mô hình, bước này giữ nguyên ảnh
nguồn. Các tệp `.pth` riêng lẻ không kích hoạt bước chỉnh khẩu hình.

Mọi trọng số phải được pin kích thước + SHA-256 + giấy phép trong
`scripts/download_neural_swap.py` trước khi đưa vào bản phát hành; không đưa weights vào Git.
