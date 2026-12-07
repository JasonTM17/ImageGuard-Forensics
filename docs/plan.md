# Kế hoạch 2026-12-05 — Swap ổn định/tự nhiên + Detector SBI có hiệu chuẩn

> Trạng thái: **chờ duyệt** (chưa sửa code ngoài việc cài `onnxruntime` để chạy test).
> Chủ trì: Lead (phiên Qoder). Worker: OpenCode CLI (opencode-go) + Mistral Vibe CLI.
> Mọi số liệu trong tài liệu này là số **đã đo trong repo** hoặc **trạng thái môi trường
> đã kiểm tra**, không phải kết quả model worker (worker chưa chạy).

## 0. Hiện trạng đã kiểm chứng

### 0.1 Git
- Nhánh `main`, HEAD `e2d0911`. Có **13 file modified + 10 file untracked** thuộc việc SBI
  đang dở (xem `git status`). **Không revert, không stage, không ghi đè** phần này.
- Kế hoạch SBI trước đó: `plans/20261204-1400-sbi-generalizable-detector/plan.md`
  (in-progress), nghiên cứu: `docs/deepfake-generalization-research.md`.

### 0.2 Môi trường local (CPU)
- Python 3.14.2; numpy 2.4.0; opencv 4.13.0; scikit-learn 1.8.0.
- **Không có torch** → train/finetune chỉ chạy trên Colab/Kaggle GPU.
- `onnxruntime` 1.32.0 vừa cài (extra `lama` đã khai báo trong `pyproject.toml`).
- Baseline test sau khi cài ORT: **28 passed, 1 skipped** (skip = test model SBI thật vì
  chưa có weights). Trước khi cài ORT: 5 fail, tất cả do thiếu ORT.

### 0.3 Swap hiện có (`src/imageguard/evaluation/`)
- `neural_swap.py` (1.568 dòng): InSwapper-128 / HyperSwap-256 qua ONNX; căn chỉnh 5 điểm
  ArcFace bằng `cv2.estimateAffinePartial2D` (RANSAC); 68 mốc 2DFAN-4; TPS phi cứng;
  mask ngữ nghĩa BiSeNet/XSeg; trừ mắt/kính; chuyển màu LAB mean/std; Laplacian pyramid
  blend; micrograin; `OneEuroLandmarkFilter`; pixel-boost tiling; `measure_identity`
  (ArcFace cosine) trong `swap_goals.py`; `swap_realtime` riêng.
- `realtime_swap.py`: cache mask mỗi N frame, One-Euro cho 5 mốc, detect trên frame thu nhỏ.
- `scripts/liveportrait_swap.py` (913 dòng, đang modified): reenactment LivePortrait +
  `mask_template.png`, Laplacian blend, shading/micrograin.
- **Khoảng trống so với chuẩn mới:** Umeyama tường minh + kiểm tra reprojection < 3 px;
  lọc frame theo yaw/occlusion; tracker đa mặt (ByteTrack/IOU); EMA cho alpha mask & color
  stats; đo jitter biên mặt (mục tiêu giảm ≥ 30%); đo seam gradient; cổng cos_src > 0,5;
  frame-skip + optical flow cho demo CPU; LivePortrait thiếu temporal smoothing.

### 0.4 Detector hiện có
- `src/imageguard/forensics/ml/deepfake_sbi.py`: method `deepfake_sbi` ONNX, pin SHA-256,
  trả `NOT_APPLICABLE` khi thiếu model; `MODEL_SHA256` còn **placeholder** (weights chưa train).
- `scripts/train_sbi_detector.py`: SBI chính thức (hull Face X-ray, dynamic blend, SAM,
  EfficientNet-B0 @256, xuất ONNX) trên **CelebA-HQ** — khác chuẩn mới (FF++ video, 224 px,
  32 frame/video).
- `scripts/eval_sbi_detector.py`: AUC, FPR/TPR tại ngưỡng, TPR@FPR=5 % oracle, bootstrap CI
  theo cụm danh tính. **Thiếu AP, EER, TPR@FPR=1 %, ECE, temperature scaling, tách video.**
- Dữ liệu: `data/sbi_real` = 19.408 crop thật (20.000 ảnh, 592 không mốc);
  `data/sbi_bench` = 1.017 ảnh giả + manifest; smoke eval 8 target (AUC 0,5938 — chưa kết luận).
- `GenConViT` (`deepfake_genconvit.py`) + `deepfake_ensemble.py` đã có; chưa đóng vai
  "ý kiến thứ hai" tường minh trong báo cáo SBI.

### 0.5 CLI worker (đã kiểm tra thật)
| CLI | Phiên bản | Trạng thái | Model khả dụng |
| --- | --- | --- | --- |
| OpenCode (worker) | v2.4.5 | provider `opencode-go` đã cấu hình (API key stored) | `opencode-go/glm-5.3`, `glm-5.3-flash`, `glm-5.4`, `deepseek-v4.1-flash` |
| OpenCode (advisor) | v2.4.5 | provider `mistral` đã cấu hình | `mistral/zai-glm-5-4` (GLM-5.4) — **chỉ tư vấn, không ghi file** |
| Mistral Vibe | v3.2.0 (`~/.local/bin/vibe`) | đã đăng nhập (whoami cache có tài khoản Mistral) | `mistral-large-4-0`, `mistral-medium-latest`, `zai-glm-5-3`, `zai-glm-5-3-flash`, `deepseek-v4-1-flash-1017` |

Smoke test đã chạy thật (log trong `docs/worker-logs/`): OpenCode DeepSeek, OpenCode GLM-5.3,
OpenCode advisor `mistral/zai-glm-5-4`, Vibe `Mistral Large 4`, Vibe `zai-glm-5-3` — tất cả
trả đúng mã smoke, exit 0.

- **`GLM-5.3-Max` KHÔNG tồn tại** trong opencode-go (chỉ có `glm-5.3`, `glm-5.3-flash`,
  `glm-5.4`). Đề xuất thay bằng `opencode-go/glm-5.3` (đúng phiên bản 5.3); nếu muốn mạnh
  hơn thì `glm-5.4`.
- **Không gọi Mistral qua OpenCode cho worker.** Ngoại lệ duy nhất: advisor `mistral/zai-glm-5-4`
  (GLM-5.4) chỉ để thảo luận sâu với Lead, không sửa code, không ghi file repo; biên bản ở
  `docs/advisory/`.
- Mistral Large 4 và các model mạnh khác của Mistral chỉ chạy qua Vibe CLI.

## 1. Mục tiêu & tín hiệu thành công

1. **Swap**: mặt dán khớp và ổn định hơn — căn chỉnh đúng template inswapper 128, có kiểm
   tra reprojection, tracker giữ danh tính, blend không lộ seam, jitter biên mặt giảm
   **≥ 30 %** so với baseline trên chuỗi test tổng hợp, cos_src > 0,5 được báo kèm.
2. **Detector**: SBI-EfficientNet-B0 là detector chính; eval báo **AUC, AP, TPR@FPR=1 %,
   EER, ECE** với temperature scaling, chia train/val/test **theo video và danh tính**,
   test chéo Celeb-DF/DFDC ghi rõ domain shift; GenConViT là **ý kiến thứ hai**.
3. **Tái lập được**: mọi con số kèm lệnh chạy + file log; notebook Colab/Kaggle cho phần GPU;
   local CPU chạy được test + harness trên tập nhỏ/tổng hợp.
4. **Không claim quá mức**: không báo "accuracy 99 %", không trích CoC-Xception
   89,46 %/0,9654 như số chuẩn; nêu rõ GenConViT paper chỉ 11,56 % FAKE acc trên Celeb-DF.

## 2. Thiết kế kỹ thuật

### 2.1 Pipeline swap
1. **Detect + lọc frame**: giữ YuNet mặc định; thêm interface cho SCRFD-10GF/RetinaFace
   (nếu có ONNX trong `models/`, dùng; không có thì fallback YuNet, ghi rõ). Tính yaw từ
   5 điểm (solvePnP) và tỉ lệ che từ mask BiSeNet; **bỏ frame yaw > 60° hoặc che > 40 %**.
2. **Alignment**: Umeyama similarity (SVD) trên 5 điểm theo template inswapper 128; kiểm tra
   **reprojection error < 3 px**; vượt ngưỡng → fallback có kiểm soát (dùng ma trận frame
   trước đã lọc, hoặc hạ chất lượng và gắn cờ `alignment_fallback=true`).
3. **Tracking**: IoU tracker nhẹ (không thêm dependency) giữ face-id giữa các frame; đổi id
   chỉ khi IoU < ngưỡng và khoảng cách tâm > ngưỡng; tránh nhảy mặt khi nhiều người.
4. **Blend**: mask template 128 + erode/dilate + blur; chuyển màu LAB (mean/std) **trước**
   blend; chọn `seamlessClone(MIXED_CLONE)` hoặc Laplacian pyramid; đo **gradient
   discontinuity** tại biên mask (mục tiêu dưới ngưỡng cấu hình, có test tổng hợp).
5. **Temporal**: One-Euro cho landmark + bbox; EMA cho alpha mask và color stats; đo jitter
   bằng std của boundary points theo frame trên chuỗi tổng hợp — **mục tiêu giảm ≥ 30 %**.
6. **Danh tính**: `measure_identity` (ArcFace cosine) chạy sau swap; báo `cos_src`; nếu
   ≤ 0,5 ghi rõ "danh tính nguồn yếu" trong meta, không che giấu.
7. **CPU realtime**: ONNX Runtime với intra-op threads; frame-skip + optical flow (Farneback)
   cho demo; **enhancer GFPGAN/CodeFormer chỉ offline**, mặc định tắt (hiện `enhance=False`).

### 2.2 Detector deepfake
1. **Dữ liệu**: FF++ thật (video) → self-blending SBI, crop mặt **224×224**, **32 frame/video**;
   aggregate **video-level = mean + max logit**. CelebA-HQ pool hiện có giữ làm tập phụ.
2. **Train**: EfficientNet-B0, SAM, SBI synthesis; temperature scaling trên val; xuất ONNX.
   Chạy trên Colab/Kaggle GPU qua notebook; local chỉ chạy smoke trên tensor giả.
3. **Eval**: AUC, AP, TPR@FPR=1 %, EER, ECE; bootstrap theo cụm **video/danh tính**; chia
   split không lộ frame giữa train/test; test chéo Celeb-DF/DFDC và ghi domain shift.
4. **Ý kiến thứ hai**: GenConViT chấm độc lập; fusion chỉ báo "second opinion", không thay
   kết luận SBI; ghi rõ giới hạn domain.
5. **Notebook**: `notebooks/sbi_ffpp_colab.ipynb` — cấu hình Kaggle CLI/FF++ TUM do người
   dùng tự làm; **không nhúng token**; có cell kiểm tra dữ liệu, train, eval, xuất ONNX + log.

## 3. Phân rã công việc & quyền sở hữu file

| Worker | Model thật | Nhánh/worktree | File được ghi | Việc |
| --- | --- | --- | --- | --- |
| Lead | Qoder session | `main` (không commit) | tích hợp, test, docs cuối | điều phối, kiểm chứng, merge |
| W1 GLM | `opencode-go/glm-5.3` (thay GLM-5.3-Max) | `fix/swap-align-blend` | `neural_swap.py`, `realtime_swap.py`, `swap_goals.py`, `video_deepfake_demo.py`, test swap mới | thiết kế + patch alignment/blend/temporal, báo cáo |
| W2 DeepSeek | `opencode-go/deepseek-v4.1-flash` | `feat/sbi-detector-eval` | `scripts/eval_sbi_detector.py`, module metric mới, `scripts/train_sbi_detector.py`, notebook, test metric | code eval harness, tests hình học, ONNX inference |
| W3 Vibe | `mistral-large-4-0` | `docs/eval-protocol` | `docs/eval-protocol.md`, `docs/worker-logs/*` (review) | review protocol/calibration/thống kê, soát claim số |
| W4 Vibe | `zai-glm-5-3` (thinking max) | `docs/eval-protocol` (read-only) | chỉ log review | review chéo patch W1/W2, phản biện realtime |
| Advisor | `mistral/zai-glm-5-4` (OpenCode, read-only) | không nhánh | **không ghi file** | tư vấn ca swap lệch: yaw lớn, che mặt, template mismatch, seam, jitter, cos thấp; mỗi hướng kèm giả thuyết/ưu-nhược/cách test/tiêu chí |

- Không worker nào ghi vào file của worker khác. Lead là người duy nhất chạy test tổng và
  quyết định merge.
- Log lệnh + output thật: `docs/worker-logs/<worker>-<timestamp>.md`; thư mục này được
  **loại khỏi git** (`.git/info/exclude`) để tránh lộ đường dẫn máy.

## 4. Tiêu chí nghiệm thu (đo được)

### Swap
- **S1** Lọc frame: test tổng hợp yaw 70° và occlusion 50 % bị loại; yaw 20° được giữ.
- **S2** Umeyama: khôi phục similarity tổng hợp sai số < 1e-6; reprojection < 3 px; nhánh
  fallback có test.
- **S3** Tracker: giữ id qua 10 frame jitter nhỏ; đổi id khi nhảy > ngưỡng; test.
- **S4** Blend: seam gradient trên ảnh tổng hợp dưới ngưỡng; mask morphology có test.
- **S5** Temporal: chuỗi 30 frame jitter tổng hợp, std boundary **giảm ≥ 30 %** so với không lọc.
- **S6** Danh tính: `measure_identity` trả cos_src; báo rõ nếu ≤ 0,5.
- **S7** Realtime CPU: smoke 3 frame với frame-skip + optical flow, không raise; stats có fps.

### Detector
- **D1** Metric module: AUC/AP/TPR@1 %/EER/ECE khớp sklearn trên 200 điểm tổng hợp (sai số
  ≤ 1e-6 cho AUC/AP, ECE theo bin cố định).
- **D2** Temperature scaling: fit trên val tổng hợp, ECE giảm; tham số hữu hạn.
- **D3** Video aggregation mean+max: test với logit giả.
- **D4** Split theo video/danh tính: test phát hiện rò rỉ frame giữa train/test.
- **D5** Notebook: chạy smoke trên tập nhỏ/tensor giả ở CPU; hướng dẫn GPU rõ ràng.
- **D6** GenConViT second opinion: test registry/fusion, nhãn "second opinion".
- **D7** Docs: mọi số kèm lệnh + log; không có claim 99 % / CoC 89,46 %.

## 5. Quy trình chạy worker (chưa chạy — sẽ log thật)

```bash
# OpenCode (headless, worktree riêng, model thật)
opencode run -m opencode-go/glm-5.3#max \
  --worktree fix/swap-align-blend --auto --format json \
  --title "swap-align-design" "$(cat docs/worker-logs/prompt-w1.md)" \
  > docs/worker-logs/w1-glm-$(date +%Y%m%d-%H%M).json 2>&1

opencode run -m opencode-go/deepseek-v4.1-flash#max \
  --worktree feat/sbi-detector-eval --auto --format json \
  --title "sbi-eval-harness" "$(cat docs/worker-logs/prompt-w2.md)" \
  > docs/worker-logs/w2-deepseek-$(date +%Y%m%d-%H%M).json 2>&1

# Mistral Vibe (headless; model alias lấy từ ~/.vibe/config.toml)
vibe -p "$(cat docs/worker-logs/prompt-w3.md)" \
  --model "Mistral Large 4" --output json \
  --workdir <worktree-docs> --max-turns 40 \
  > docs/worker-logs/w3-vibe-$(date +%Y%m%d-%H%M).json 2>&1
```

- Trước mỗi lần chạy: xác nhận `opencode models` / catalog Vibe còn đúng model ID.
- Nếu worker lỗi auth/model: ghi rõ lỗi, dừng worker đó, tiếp tục phần còn lại.

Advisor (chỉ khi có ca swap lệch; read-only, không ghi file):

```bash
opencode run -m mistral/zai-glm-5-4 --format default \
  "Bạn là advisor kỹ thuật, chỉ tư vấn, không sửa file. Bằng chứng: <frame/log/số đo>. \
   Đề xuất ≥2 hướng, mỗi hướng: giả thuyết, ưu/nhược, cách test, tiêu chí nghiệm thu." \
  > docs/worker-logs/advisor-$(date +%Y%m%d-%H%M).txt 2>&1
```

Biên bản (câu hỏi, tóm tắt trả lời, kết luận, model ID + lệnh) ghi vào `docs/advisory/`; Lead tự
chạy test/đo lại trước khi chốt. Không đưa claim chưa kiểm chứng vào docs chính.

## 6. Kiểm chứng (Lead tự chạy)

```bash
python -m pytest tests/test_deepfake_sbi.py tests/test_sbi_crop.py \
  tests/test_neural_swap.py tests/test_realtime_swap.py \
  tests/test_face_swap_demo.py -q > .tmp_gates/after.txt 2>&1
echo "EXIT=$?"
```

- Giữ nguyên exit code, không pipe qua `tail`.
- Test mới phải **fail trước, pass sau** cho hành vi thêm mới.
- Không nhận báo cáo worker nếu Lead chưa chạy lại test liên quan.

## 7. Rủi ro & giới hạn
- Không có GPU/torch local → không train thật; notebook là deliverable, kết quả train do
  người dùng chạy trên Colab/Kaggle và dán log.
- FF++ cần form TUM; DFDC cần Kaggle CLI + token người dùng tự cấu hình (không vào repo).
- `GLM-5.3-Max` không tồn tại → dùng `glm-5.3` (hoặc `glm-5.4` nếu duyệt).
- Weights SBI chưa có → test model thật skip; không được báo AUC SBI mới khi chưa train.
- Số liệu CoC nội bộ 89,46 %/0,9654 **không dùng làm chuẩn**; GenConViT chỉ là ý kiến thứ hai.

## 8. Thứ tự thực hiện
1. Duyệt kế hoạch này.
2. Tạo worktree/nhánh + `docs/worker-logs/` (git-excluded).
3. Chạy W1 (GLM swap) và W2 (DeepSeek eval harness) song song.
4. Chạy W3/W4 (Vibe review chéo) trên kết quả W1/W2.
5. Lead tích hợp, chạy test, sửa lỗi, cập nhật docs + notebook.
6. Báo cáo PASS/FAIL/BLOCKED kèm lệnh + log; **không commit/push** trừ khi được yêu cầu.

## 9. Giả định cần duyệt
- Dùng `opencode-go/glm-5.3` thay cho `GLM-5.3-Max` (không tồn tại).
- Advisor dùng `mistral/zai-glm-5-4` (GLM-5.4) qua OpenCode, chỉ tư vấn và không ghi file.
- Vibe worker chính: `mistral-large-4-0`; worker phụ: `zai-glm-5-3`.
- Cho phép cài `onnxruntime` (đã cài) và dùng thư viện chuẩn hiện có (numpy/cv2/sklearn).
