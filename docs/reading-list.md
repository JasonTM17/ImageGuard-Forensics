# Reading List — tài liệu nền cho đồ án

Chỉ liệt kê nguồn locate được (paper kinh điển, docs chính thức). Đọc theo
thứ tự — mỗi mục ghi "đọc để hiểu gì".

## Copy-move detection

1. **Fridrich, Soukal, Lukáš (2003)** — *Detection of Copy-Move Forgery in
   Digital Images* (DCT block matching + lexicographic sort gốc). Nền cho
   `forensics/block/`.
2. **Christlein et al. (2012)** — *An Evaluation of Popular Copy-Move
   Forgery Detection Approaches* — survey + benchmark, giải thích vì sao
   keypoint vs block trade-off khác nhau.
3. **Lowe (2004)** — *Distinctive Image Features from Scale-Invariant
   Keypoints* — SIFT gốc: scale space, 128-dim descriptor, ratio test.
   Đọc §6 (matching) để hiểu `ratio_rho` trong config.

## Compression artifacts

4. **Krawetz (2007)** — *A Picture's Worth…* (ELA, HFactor blog) — ý tưởng
   re-save difference; đọc kèm phần limitation (ELA yếu trên re-save).
5. **Popescu & Farid (2004)** — *Exposing Digital Forgeries by Detecting
   Traces of Resampling* — nền cho resampling/EM (đã cut scope, đọc để
   trình bày hướng mở rộng).

## Noise forensics

6. **Lukáš, Fridrich, Goljan (2006)** — *Detecting Digital Image Forgeries
   Using Sensor Pattern Noise* — PRNU; hiện tại app chỉ làm σ-residual
   đơn giản, paper này là hướng nâng cấp đúng.

## Đánh giá & dataset

7. **Tralic et al. (2013)** — *CoMoFoD — New Database for Copy-Move
   Forgery Detection* — dataset dùng trong `evaluation/`.
8. **Christlein et al. evaluation protocol** (cùng #2) — image-level vs
   pixel-level F1, lý do split-by-base-image.

## Tooling

9. OpenCV docs — `cv2.SIFT`, `findHomography` (RANSAC), `integral`.
10. PySide6 docs — `QThreadPool`/`QRunnable`, `QImage` ownership (lý do
    `.copy()` bắt buộc).

## Face-Swap tổng hợp, Hòa trộn & Phát hiện Deepfake

11. **Burt & Adelson (1983)** — *A Multiresolution Spline With Application
    to Image Mosaics* (*ACM TOG* 2(4)) — nền cho `laplacian_pyramid_blend`
    trong `evaluation/face_swap_demo.py` và `evaluation/neural_swap.py`.
12. **Reinhard et al. (2001)** — *Color Transfer between Images* (*IEEE CG&A*)
    — nền cho `_match_lab_color` (mean/std CIELab).
13. **Yu et al. (2018)** — *BiSeNet: Bilateral Segmentation Network for
    Real-Time Semantic Segmentation* (*ECCV 2018*) — phân đoạn 19 lớp khuôn
    mặt (`bisenet_resnet_34.onnx`) giữ trọn da/mắt/mũi/miệng, loại tóc/cổ/áo.
14. **Li et al. (2020)** — *Advancing High Fidelity Identity Swapping for
    Forgery Detection (FaceShifter / HEAR-Net)* (*CVPR 2020*) & **Chen et al.
    (2020)** *SimSwap* (*ACM MM 2020*) & **Wang et al. (2021)** *HifiFace*
    (*IJCAI 2021*) — cơ sở kiến trúc identity injection và xử lý che khuất
    (`xseg_1.onnx`, `hyperswap_1a_256.onnx`).
15. **Li et al. (2020)** — *Face X-ray for More General Face Forgery Detection*
    (*CVPR 2020*) & **Shiohara & Yamasaki (2022)** — *Detecting Deepfakes with
    Self-Blended Images (SBI)* (*CVPR 2022*) — giải thích vì sao detector
    thế hệ cũ giảm hiệu năng khi không còn lộ biên ghép.
16. **Wodajo et al. (2025)** — *Deepfake Video Detection Using Generative
    Convolutional Vision Transformer (GenConViT)* (*Applied Sciences* 15(12))
    & **Park & Owens (2025)** — *Community Forensics: Using Thousands of
    Generators to Train Fake Image Detectors* (*CVPR 2025*) — cơ sở lý thuyết
    về giới hạn tổng quát hóa chéo bộ sinh (cross-generator domain drift).
17. **Bulat & Tzimiropoulos (2017)** — *How Far Are We From Solving the 2D & 3D
    Face Alignment Problem?* (*ICCV 2017*) — nền cho `2dfan4.onnx` (68 mốc
    khuôn mặt khóa đường viền hàm và mắt kính).
18. **Casiez, Roussel & Vogel (2012)** — *1€ Filter: A Simple Speed-Based
    Low-Pass Filter for Noisy Input in Interactive Systems* (*ACM CHI 2012*)
    — nền cho `OneEuroLandmarkFilter` khử rung temporal trong video/live.
19. **Wang et al. (2021)** — *Towards Real-World Blind Face Restoration With
    Generative Facial Prior (GFPGAN)* (*CVPR 2021*) — khôi phục chi tiết 512px
    sau swap (`gfpgan_1.4.onnx`).
20. **Deng et al. (2019)** — *ArcFace: Additive Angular Margin Loss for Deep
    Face Recognition* (*CVPR 2019*) — cơ sở `w600k_r50.onnx` cho đối chiếu
    danh tính đa camera (`deepfake_multicam`).
21. **Popescu & Farid (2005)** — *Exposing Digital Forgeries in Color Filter
    Array Interpolated Images* (*IEEE TSP*) · **Fridrich & Kodovský (2012)** —
    *Rich Models for Steganalysis of Digital Images (SRM)* (*IEEE TIFS*) ·
    **Li et al. (2018)** *Identification of Deep Network Generated Images* ·
    **Durall et al. (2020)** *Watch Your Up-Convolution* (*CVPR 2020*) — bốn trụ
    cột lý thuyết cho detector `deepfake_physics` trên lưới pixel gốc chưa warp.
