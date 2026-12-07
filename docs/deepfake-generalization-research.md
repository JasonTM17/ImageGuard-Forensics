# Nghiên cứu tổng quát hoá detector Deepfake — căn cứ paper/source cho lần nâng cấp 2026-12-04

Tài liệu này ghi lại **các bài báo và mã nguồn nổi tiếng** đã khảo sát để thiết kế
lại thuật toán phát hiện deepfake của đồ án, nguyên nhân gốc của các lỗi còn lại
sau các session trước, và cách mỗi nguồn được áp dụng. Mọi số liệu của đồ án
đều là thực đo trên máy của nhóm và được ghi ở
[`docs/deepfake-sbi-evaluation.md`](deepfake-sbi-evaluation.md); số của paper
thì ghi rõ là số của tác giả.

## 1. Sổ lỗi còn lại sau các session trước

Nguồn: [`docs/limitations.md`](limitations.md),
[`docs/deepfake-evaluation.md`](deepfake-evaluation.md),
[`docs/deepfake-facefit-validation-2026-12-02.md`](deepfake-facefit-validation-2026-12-02.md),
[`plans/reports/deepfake-diagnosis-20261128.md`](../plans/reports/deepfake-diagnosis-20261128.md).

| Mã | Lỗi đã quan sát (số đo trong repo) | Nguyên nhân gốc |
| --- | --- | --- |
| E1 | Detector SBI+NPR trước (`scripts/train_cnn_gpu.py`) chấm ảnh thật của người test rất khác nhau: 0,84 và 0,89 với hai người, 0,43 với người thứ ba; ở ngưỡng 0-FPR trên val vẫn báo nhầm 4/12 ảnh thật | Chỉ **10 danh tính** (≈ 40 crop) trong train nên model học "ai" thay vì "dấu ghép"; mặt nạ SBI là ellipse cố định, không theo landmark; hoà trộn yếu hơn công thức gốc |
| E2 | GenConViT-ED và CoC Xception 0/8 trên deepfake digital mới (HyperSwap, InSwapper) | Drift domain: train trên generator 2019–2020 (DFDC, FF++, Celeb-DF); CoC chỉ học ảnh quay lại màn hình |
| E3 | `deepfake_physics` mất tín hiệu khi JPEG q ≤ 70 (`cfa_kv_gap` 0,558 → 0,037) | Vết Bayer CFA bị nén 4:2:0 xoá — giới hạn dữ liệu, không sửa bằng hậu xử lý được |
| E4 | Mọi detector cũ 0/9 trên ảnh đã nén/xoay/nhòe của 16 danh tính | Không có detector nào được train với tăng cường nén giống miền triển khai |
| E5 | Tập test chỉ 12 ảnh thật (3 người) nên không kết luận được về khả năng tổng quát | Thiếu bộ đánh giá tách danh tính đủ lớn |

## 2. Các bài báo và source đã khảo sát

### 2.1 Self-Blended Images (SBI) — Shiohara & Yamasaki, CVPR 2022 (Oral)

- Paper: *Detecting Deepfakes with Self-Blended Images*,
  <https://arxiv.org/abs/2204.08376>.
- Source chính thức: <https://github.com/mapooon/SelfBlendedImages> (đã đọc
  `utils/sbi.py`, `utils/blend.py`, `utils/funcs.py`, `model.py`,
  `utils/sam.py`, `utils/scheduler.py`, `configs/sbi/base.json`).
- Ý tưởng: chỉ dùng **ảnh thật**. Ảnh giả giả lập = chính khuôn mặt đó, sau
  khi dịch/tỉ lệ nhẹ, đổi màu và sắc nét, dán lại lên ảnh gốc bằng mặt nạ bao
  lồi theo landmark với biên mờ ngẫu nhiên. Model học dấu hiệu hoà trộn nên
  không bám vào một generator cụ thể.
- Số của tác giả (EfficientNet-B4, train trên FF++): video AUC 93,82 % trên
  Celeb-DF-v2, 97,87 % trên DFD, 73,01 % trên DFDC khi train trên FF++ raw.
  Đây là số của tác giả, **không phải** số của đồ án.
- Áp dụng: `scripts/train_sbi_detector.py` dịch đúng công thức — mặt nạ bốn
  kiểu hull của Face X-ray, biến đổi màu nguồn (RGB shift, HSV, brightness,
  downscale/sharpen), affine + elastic trên mặt nạ, `dynamic_blend`, crop theo
  khung mặt với lề ngẫu nhiên, và JPEG/đổi màu áp cho **cả** ảnh thật lẫn ảnh
  giả. Khác biệt có chủ đích được ghi ở đầu file script.

### 2.2 Face X-ray — Li và cộng sự, CVPR 2020

- Paper: *Face X-ray for More General Face Forgery Detection*,
  <https://openaccess.thecvf.com/content_CVPR_2020/html/Li_Face_X-Ray_for_More_General_Face_Forgery_Detection_CVPR_2020_paper.html>.
- Source mặt nạ: bản không chính thức của Face X-ray
  (<https://github.com/AlgoHunt/Face-Xray>, bản `nftport/face-x-ray`) cung cấp
  `random_get_hull` với bốn kiểu mặt nạ `dfl_full`, `components`, `extended`,
  `facehull` (kiểu mặt nạ của DeepFaceLab). SBI chính thức gọi hàm này.
- Áp dụng: bốn kiểu mặt nạ được port nguyên văn vào
  `scripts/train_sbi_detector.py` (`_mask_dfl_full`, `_mask_components`,
  `_mask_extended`, `_mask_facehull`).

### 2.3 Neighboring Pixel Relationships (NPR) — Tan và cộng sự, CVPR 2024

- Paper: *Rethinking the Up-Sampling Operations in CNN-Based Generative
  Network for Generalizable Deepfake Detection*,
  <https://arxiv.org/abs/2312.10461>.
- Ý tưởng: phép lên mẫu trong generator để lại quan hệ pixel kề bất thường;
  phần dư `x − up(down(x))` là một kênh đặc trưng bền với nén.
- Áp dụng: detector trước của đồ án đã dùng kênh NPR (6 kênh). Script train mới
  giữ tuỳ chọn `--channels 6` để đo riêng phần đóng góp của kênh này trên cùng
  dữ liệu lớn; mặc định là 3 kênh RGB đúng SBI gốc.

### 2.4 Sharpness-Aware Minimization (SAM) — Foret và cộng sự, ICML 2021

- Paper: *Sharpness-Aware Minimization for Efficiently Improving
  Generalization*, <https://arxiv.org/abs/2010.01412>.
- Áp dụng: SBI chính thức train bằng SGD + SAM (`rho = 0,05`, lr 0,001,
  momentum 0,9). Script mới port nguyên class `SAM` và lịch học
  `LinearDecayLR` (giảm tuyến tính ở 25 % cuối).

### 2.5 Các hướng tổng quát hoá khác (đã khảo sát, chưa áp dụng)

| Paper | Ý tưởng chính | Vì sao chưa áp dụng trong lần này |
| --- | --- | --- |
| LSDA — Yan và cộng sự, *Transcending Forgery Specificity with Latent Space Augmentation for Generalizable Deepfake Detection*, CVPR 2024, <https://arxiv.org/abs/2311.11278> | Tăng cường trong không gian ẩn (ma hoá không hoàn chỉnh) thay cho ảnh tự hoà trộn | Cần cài đặt đầy đủ pipeline tác giả; là bước kế tiếp khi đã có nền SBI chạy đúng |
| UCF — Yan và cộng sự, *UCF: Uncovering Common Features for Generalizable Deepfake Detection*, ICCV 2023 | Học đặc trưng chung của nhiều loại giả lập kèm mô-đun attention đa tỉ lệ | Nhiều nhánh giả lập hơn SBI; để sau khi đo SBI |
| UniFD — Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models*, CVPR 2023, <https://arxiv.org/abs/2302.10174> | Dùng đặc trưng CLIP + linear probe, tổng quát sang generator chưa thấy | Hướng tốt cho ảnh diffusion (lane `aigen_cues`), khác bài toán face-swap của đồ án |
| F3-Net — Qian và cộng sự, ECCV 2020 | Phân tích phổ tần số (FAD, LFS) | Đã có phần tử phổ trong `aigen_cues`; không thay thế đặc trưng học sâu |
| SRM — Luo và cộng sự, CVPR 2021 | Bộ lọc phần dư SRM + nhánh RGB | Cùng họ ý tưởng với kênh NPR; đo bằng `--channels 6` |
| RECCE — Cao và cộng sự, CVPR 2022 | Tái tạo + phân loại đối chiếu, huấn luyện end-to-end | Tốn GPU hơn mức GPU 6 GB của nhóm cho cùng lượng dữ liệu |
| DIRE — Wang và cộng sự, CVPR 2024 | Sai số tái tạo bằng khuếch tán để phát ảnh diffusion | Không thuộc miền face-swap; ghi lại cho lane ảnh sinh AI |

### 2.6 Bộ dữ liệu và giao thức đánh giá

| Nguồn | Vai trò |
| --- | --- |
| FaceForensics++ — Rössler và cộng sự, ICCV 2019 | Chuẩn chia train/val/test theo video; mặt nén c23/c40 — ảnh hướng dẫn cho việc báo riêng từng mức nén |
| DeepfakeBench — Yan và cộng sự, NeurIPS 2023 (Datasets & Benchmarks) | Giao thức unify tiền xử lí, metric video-level và frame-level |
| DF40 — Yan và cộng sự, NeurIPS 2024, <https://arxiv.org/abs/2406.13495>, <https://github.com/YZY-stack/DF40> | 40 kỹ thuật giả lập; đánh giá tổng quát qua nhiều generator chưa thấy — mô hình cho benchmark đa generator của đồ án (in-swap, hyper-swap, Poisson, LivePortrait) |
| CelebA-HQ (`bitmind/celeb-a-hq` trên Hugging Face) | Kho ảnh thật để tạo SBI; chỉ dùng nghiên cứu phi thương mại |

> Ghi chú bằng chứng: các link paper/source trên đã được mở và đọc trong phiên
> này (SBI: toàn bộ file pipeline; Face X-ray: `random_get_hull`; NPR, DF40,
> LSDA, UniFD: trang paper/arXiv). Các số của tác giả chỉ dẫn lại để định vị,
> không dùng làm bằng chứng cho đồ án.

## 2.7 Hướng khai thác trực tiếp cho lần nâng cấp

1. **Dữ liệu thật lớn, nhiều danh tính** khắc phục E1: kho ảnh thật
   CelebA-HQ (4 shard, ~20 000 ảnh) qua `scripts/prepare_sbi_realpool.py` —
   crop ngữ cảnh theo đúng quy tắc SBI, 68 mốc 2DFAN-4, embedding ArcFace để
   cụm danh tính, chia train/val/test **không trùng danh tính**.
2. **Công thức SBI chính thức** khắc phục E4: JPEG 40–100 và biến đổi màu áp
   cho cả hai lớp nên model không dựa vào dấu hiệu nén.
3. **Benchmark đa generator tách danh tính** khắc phục E5: ảnh đích thuộc
   danh tính test, donor thuộc danh tính train; báo AUC, TPR tại ngưỡng chọn
   trên val và khoảng tin cậy bootstrap theo cụm danh tính.
