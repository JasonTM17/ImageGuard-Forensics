# ADR — quyết định kỹ thuật (ImageGuard_Forensics, 2026-12-05)

Mỗi ADR: Bối cảnh / Phương án đã xét / Quyết định / Lý do / Bằng chứng. Số liệu chỉ ghi khi đã có
lệnh + log kèm theo; chưa kiểm chứng thì ghi rõ **CHƯA XÁC MINH**.

---

## ADR-001 — Phân tách luồng triển khai ghép mặt và chuẩn hóa tham chiếu cấu hình

- **Bối cảnh:** Tách riêng luồng tinh chỉnh mô-đun ghép mặt (`neural_swap.py`, `realtime_swap.py`, `swap_goals.py`) để không chồng chéo với luồng đánh giá detector.
- **Quyết định:** Thiết lập danh mục cấu hình tham chiếu chính thức, tách biệt luồng xử lý từng phân hệ và kiểm chứng bằng smoke test trước khi tích hợp.

## ADR-002 — Vai trò rà soát chỉ-đọc trong quy trình phát triển

- **Bối cảnh:** Các ca ghép mặt lệch góc hoặc che khuất cần vòng phản biện chuyên sâu độc lập.
- **Quyết định:** Tách biệt vai trò rà soát thiết kế ở chế độ chỉ-đọc (không sửa trực tiếp mã nguồn sản phẩm); mọi chỉnh sửa cuối phải qua kiểm thử hồi quy tại nhánh tích hợp chính.

## ADR-003 — Cô lập nhánh thử nghiệm song song bằng git worktree, không commit đè nhánh chính

- **Bối cảnh:** Ba hướng sửa mã song song (ghép mặt, đánh giá SBI, tài liệu giao thức) cần không gian làm việc tách biệt, không trùng tệp.
- **Phương án:** (a) git worktree tách biệt; (b) cùng working tree nhưng chia tệp; (c) commit tạm rồi merge.
- **Quyết định:** (a) Sử dụng worktree tách biệt cho các nhánh `fix/swap-align-blend`, `feat/sbi-detector-eval`, `docs/eval-protocol`; không commit khi chưa kiểm chứng xong.
- **Lý do:** (b) dễ xung đột tệp khi biên dịch/kiểm thử song song; (c) tránh làm bẩn lịch sử commit của nhánh `main`.
- **Bằng chứng:** `git worktree list` quản lý độc lập từng thư mục làm việc; mọi thay đổi chỉ được đưa về nhánh chính sau khi đối chứng trực tiếp.

## ADR-004 — Chạy tác vụ kiểm thử & benchmark dài ở chế độ nền, foreground là fallback

- **Bối cảnh:** Các tác vụ đánh giá/trích xuất kéo dài có thể bị ngắt giữa chừng nếu đặt timeout quá ngắn hoặc dùng đường dẫn chưa chuẩn hóa.
- **Quyết định:** Chia nhỏ tác vụ đo kiểm, luôn chuẩn hóa đường dẫn forward-slash và chạy các phép đo dài trong tác vụ nền có tệp log riêng; giữ foreground cho kiểm tra nhanh.
- **Bằng chứng:** Mở rộng bộ kiểm thử căn chỉnh và ổn định thời gian (`tests/test_swap_alignment_temporal.py`) hoàn tất sạch trước bước tích hợp.

## ADR-005 — Cài `onnxruntime` để baseline test trung thực

- **Bối cảnh:** Trước khi cài, 5 test fail. Sau khi cài 1.32.0: **28 passed, 1 skipped**.
- **Phương án:** (a) coi fail là môi trường, bỏ qua; (b) viết lại test không cần ORT;
  (c) cài extra đã khai báo `lama = onnxruntime>=1.29`.
- **Quyết định:** (c).
- **Lý do:** Fail là do thiếu dependency hợp lệ, không phải lỗi logic; (b) sẽ làm yếu oracle.
- **Bằng chứng:** `python -m pytest tests/test_deepfake_sbi.py tests/test_sbi_crop.py
  tests/test_yunet_face_selection.py -q` → `EXIT=0`, `28 passed, 1 skipped`
  (`.tmp_gates/baseline_after_ort.txt`). Skip duy nhất là test weights SBI thật.

## ADR-006 — Module metric tự chứa, đối chiếu sklearn

- **Bối cảnh:** `scripts/eval_sbi_detector.py` chỉ có AUC + TPR@FPR=5 % oracle + bootstrap; thiếu
  AP, EER, TPR@FPR=1 %, ECE, temperature scaling. Repo không có helper metric nào sẵn
  (`src/imageguard/evaluation/metrics.py` chỉ có image/pixel metrics).
- **Phương án:** (a) dùng thẳng `sklearn.metrics` trong eval; (b) module numpy tự chứa + test so
  sklearn; (c) thêm dependency mới.
- **Quyết định:** (b).
- **Lý do:** App chạy CPU và không muốn siết thêm dependency bắt buộc; sklearn vẫn dùng được trong
  test để làm oracle. (c) không cần vì scipy 1.16.3 đã có.
- **Bằng chứng:** Kiểm tra chéo trên 200 điểm ngẫu nhiên:
  `auc_rank` = 0.5041065705128205 = `roc_auc_score`; `average_precision` = 0.5588146213418415 =
  `average_precision_score` (khớp tuyệt đối, cần thêm unit test chính thức trong harness đánh giá).

## ADR-007 — Protocol detector: thêm FF++ video-level, giữ CelebA-HQ pool làm nền

- **Bối cảnh:** Yêu cầu mới là SBI train từ **video FF++ thật**, crop 224, 32 frame/video,
  aggregate video-level (mean + max logit). Code hiện có train từ **ảnh CelebA-HQ @256**
  (`scripts/train_sbi_detector.py`, 19.408 crop đã trích, `data/sbi_real/extract_stats.json`).
- **Phương án:** (a) bỏ hẳn CelebA-HQ, làm lại theo FF++; (b) giữ CelebA-HQ làm pretrain/aug,
  thêm lane FF++ video cho số báo cáo chính; (c) chỉ đổi input size.
- **Quyết định:** (b).
- **Lý do:** (a) vứt bỏ dữ liệu đã tốn công trích và làm mất khả năng so sánh với các số đã đo
  trong repo; (c) không đổi được bản chất protocol (video-level, leakage).
- **Bằng chứng / ràng buộc:** FF++ cần đơn TUM, DFDC cần Kaggle CLI với token của người dùng —
  cả hai **không có trên máy này**, nên phần train FF++ chỉ giao notebook (xem ADR-008).
  Tham chiếu: SBI (Shiohara & Yamasaki, CVPR 2022, arXiv:2204.08376) train trên FF++;
  DeepfakeBench (NeurIPS 2023) cho protocol video-level; DF40 (arXiv:2406.13495) cho đa generator.

## ADR-008 — Phần GPU đóng gói notebook, không train local

- **Bối cảnh:** Máy local Python 3.14 **không có torch**; không GPU đủ mạnh.
- **Phương án:** (a) cài torch CPU train tại chỗ; (b) notebook Colab/Kaggle; (c) thuê GPU.
- **Quyết định:** (b).
- **Lý do:** (a) sai yêu cầu (cần GPU) và rất chậm; hiệu quả nhất là notebook người dùng tự chạy.
- **Bằng chứng:** `python -c "import torch"` → ModuleNotFoundError. `onnxruntime` 1.32.0 có nhưng
  chỉ dùng cho inference CPU. Notebook phải đọc đường dẫn dataset từ biến môi trường, không token.

## ADR-009 — `MODEL_SHA256` của detector SBI là placeholder cho tới khi train xong

- **Bối cảnh:** `src/imageguard/forensics/ml/deepfake_sbi.py` pin
  `MODEL_SHA256 = "REPLACE_WITH_SHA256_AFTER_TRAINING"`, `MODEL_BYTES = 16_027_469`; file
  `models/deepfake_sbi_efficientnet_b0.onnx` chưa tồn tại.
- **Phương án:** (a) giữ placeholder + method trả `NOT_APPLICABLE`; (b) gỡ method khỏi registry;
  (c) tải trọng số tiền huấn luyện của người khác.
- **Quyết định:** (a).
- **Lý do:** Hợp đồng method đã định nghĩa "thiếu model → NOT_APPLICABLE"; (c) sẽ vi phạm cam kết
  "model do chính đồ án train" và không kiểm chứng được.
- **Bằng chứng:** `test_missing_model_is_not_applicable` PASS; `test_real_model_returns_finite_probability`
  SKIP vì thiếu weights. Mọi con số AUC/AP/ECE của detector mới là **CHƯA TỒN TẠI** cho tới khi
  người dùng chạy notebook.

## ADR-010 — Không trích các số nội bộ chưa đối chiếu

- **Bối cảnh:** Người dùng cấm dùng CoC-Xception 89,46 %/0,9654 như số chuẩn và cấm claim 99 %.
- **Quyết định:** Trong docs chính, số của tác giả paper phải ghi rõ "của tác giả"; số nội bộ phải
  kèm lệnh + log + giới hạn domain. GenConViT chỉ là ý kiến thứ hai (paper của họ tự báo FAKE
  accuracy rất thấp trên Celeb-DF).
- **Bằng chứng:** `docs/third-party-models.md:76` đã diễn giải 89,46 %/0,9654 là số tác giả công bố
  trên benchmark của họ — giữ nguyên cách diễn giải đó, không nâng lên thành chuẩn của đồ án.

---

## ADR-011 — Cổng reprojection phải bất biến theo boost (quy về template 128)

- **Bối cảnh:** Cổng `ALIGN_MAX_REPROJ_PX = 3.0` ban đầu đặt trên sai số đo trong không gian crop
  `dst` (với realtime là `ARC128_DST × 2`, crop 256). Đo kiểm thật trên 26 ảnh camera
  (`data/camera_demo/dev0`, `dev1`; log đo `.tmp_gates/measure_reproj.py`):

  | Không gian đo | min | median | p90 | max | Cổng 3 px |
  | --- | --- | --- | --- | --- | --- |
  | crop-256 (sai số thô) | 3.289 | 4.002 | 6.411 | 8.225 | **0/26 đạt** |
  | template-128 (quy đổi) | 1.644 | 2.001 | 3.205 | 4.113 | **22/26 đạt** |
  | `estimateAffinePartial2D` RANSAC (đường cũ, crop-256) | 2.937 | 4.369 | 7.042 | 8.796 | — |

  Bốn ca trượt ở không gian 128 đều là ảnh `*_plate.png` (ảnh đã ghép panel chữ) — tức cổng
  từ chối đúng đối tượng.
- **Phương án:** (a) giữ 3 px trên sai số thô; (b) quy đổi về template 128 theo tỉ lệ
  khoảng cách hai mắt (IOD) rồi so với 3 px; (c) ngưỡng tương đối %IOD; (d) nới lên 5 px.
- **Quyết định:** (b). `align_face_gated` tính `iod_scale = IOD(dst)/IOD(ARC128_DST)`,
  `alignment_error_norm_px = err / iod_scale`, và **xét cổng trên giá trị đã quy đổi**; vẫn báo
  cả `alignment_error_px` thô để đối chiếu.
- **Lý do:** (a) làm cổng trượt 100 % khung thật → fallback thường trực, cổng vô nghĩa;
  (c) với dữ liệu đo được (median 5,7 % IOD) phải đặt ngưỡng ~9–12 % IOD, quá lỏng;
  (d) chỉ dịch vấn đề, vẫn phụ thuộc boost. (b) giữ đúng con số 3 px trong không gian mà
  template inswapper_128 được định nghĩa, và bất biến khi đổi `boost`.
- **Bằng chứng:** test `test_alignment_gate_is_boost_invariant` in
  `err_norm boost1=2.394px boost2=2.394px (err thô 2.394 / 4.787)`;
  `test_alignment_gate_still_trips_when_normalized` chứng minh không nới lỏng (méo giãn trục y
  vẫn trượt). Khung camera thật sau sửa: `alignment_error_norm_px = 2.233`,
  `alignment_fallback = False`. Test `33 passed`.

## ADR-012 — Thêm `jitter_hf`; cổng "giảm ≥ 30 %" phải đo bằng sai phân bậc hai

- **Bối cảnh:** Cổng nghiệm thu dùng `jitter_std` (std toạ độ mốc qua các khung). Thử nghiệm ban đầu
  đạt 48,5 % nhưng trên chuỗi **tĩnh**. Đo lại chuỗi **có chuyển động thật** (5 mốc tịnh tiến
  12 px/khung + nhiễu σ=2 px): `jitter_std` thô = **104,98 px** — tức chỉ số bị chuyển động chi
  phối, bật lọc chỉ "giảm" **0,4 %**. Nếu nghiệm thu bằng `jitter_std` trên video thật, cổng sẽ
  fail oan; còn nếu đo trên cảnh tĩnh thì cổng dễ đạt một cách giả tạo.
- **Phương án:** (a) giữ `jitter_std`, chỉ đo cảnh tĩnh; (b) detrend bằng similarity theo khung
  rồi tính std phần dư; (c) sai phân bậc hai `x[t+1] − 2x[t] + x[t−1]`.
- **Quyết định:** (c) — thêm `jitter_hf()`, giữ `jitter_std()` kèm docstring nêu rõ giới hạn.
- **Lý do:** (c) triệt tiêu chuyển động đều và nhanh dần đều, thuần numpy, O(F·N); (b) đắt và
  vẫn lệch khi có chuyển động phi cứng; (a) không đại diện cho video thật.
- **Bằng chứng:** `test_jitter_hf_is_motion_robust` —
  `std: thô 104.98 → lọc 104.58 (giảm 0.4%) | hf: thô 4.930 → lọc 2.580 (giảm 47.7%)`;
  giá trị thô khớp lý thuyết nhiễu trắng `σ·√6 = 4.90` (đo 4.930, `rel=0.15`). `33 passed`.

## ADR-013 — Nối EMA thống kê màu vào bước chuyển màu

- **Bối cảnh:** Vòng rà soát giao thức chỉ ra `lab_stats` được EMA nhưng **không truyền vào**
  `_match_pure_skin_lab`, hàm này tự tính lại thống kê từ khung hiện tại → EMA không có tác dụng
  lên ảnh đầu ra, trái với mục tiêu thiết kế "EMA cho alpha mask & color stats".
- **Phương án:** (a) sửa tài liệu thành "chỉ đo/báo cáo"; (b) thêm tham số `target_stats` và
  truyền thống kê đã EMA vào.
- **Quyết định:** (b).
- **Lý do:** (a) là hạ yêu cầu để khớp code; (b) mới thực sự dập nhấp nháy tông da giữa các khung.
- **Bằng chứng:** `test_realtime_passes_ema_color_stats_into_blend` (spy trên hàm chuyển màu,
  khẳng định `target_stats` chính là giá trị EMA trong meta) — test này **fail trước khi sửa**;
  `test_match_pure_skin_lab_rejects_bad_target_stats` (shape sai/NaN/std âm → bỏ qua, kết quả
  giống hệt đường cũ). `65 passed`.

## ADR-014 — Không trình bày hiệu chuẩn in-sample như calibration trên validation

- **Bối cảnh:** `summarize()` tự fit temperature trên chính split đang chấm rồi ghi
  `temperature` / `ece_calibrated` — vi phạm nguyên tắc "temperature scaling trên val".
  Hai nguồn đối chứng độc lập xác nhận tác hại:
  - Rà soát mã nguồn chỉ ra `main()` gọi `summarize` trên benchmark ⇒ test-set calibration.
  - Phép đo độc lập 1: `ECE raw 0.0499 | T(val) held-out 0.0439 | T(test) in-sample
    0.0176` ⇒ in-sample hạ ECE **giả tạo** ~2,5 lần.
  - Phép đo đối chứng lại (n=4000, chia val/test):
    `T(val)=0.1580`, `T(test in-sample)=0.0795`, `ECE raw 0.0819` → dùng T(val) `0.0030`,
    dùng T(test) `0.0023`. **Hướng** khẳng định lại (in-sample luôn ≤ held-out), nhưng
    **độ lớn** khoảng cách phụ thuộc n — với n lớn thì chênh nhỏ (0.0007).
- **Phương án:** (a) bỏ hẳn temperature; (b) giữ nhưng đổi tên thành `*_insample` và chỉ nhận
  `ece_calibrated` khi caller truyền `temperature` đã fit trên val; (c) tự chia val nội bộ.
- **Quyết định:** (b).
- **Lý do:** (a) mất công cụ chẩn đoán; (c) không thể vì benchmark hiện tại không có split val
  riêng. (b) khiến việc trích dẫn sai trở nên bất khả thi về mặt từ vựng.
- **Bằng chứng:** `test_summarize_uses_validation_temperature_without_refitting` — monkeypatch
  `_temperature_scaled_probs` thành hàm `raise`, khẳng định không được gọi khi đã truyền
  `temperature=1.7`; `temperature is None` / `ece_calibrated is None` /
  `temperature_insample_fit` hữu hạn / `calibration_note` chứa "in-sample" ở đường mặc định.
  `55 passed`.

## ADR-015 — Seam metric chỉ dùng để so sánh tương đối, không đặt ngưỡng tuyệt đối

- **Bối cảnh:** Thước đo `seam_gradient_score` theo feather sigma trên fixture vòng 1 tỏ ra **không đơn
  điệu, có thể âm** (sigma 6 → 0.67; 12 → −8.74; 48 → −3.10; ring nằm trọn trong patch → −0.3).
- **Đo kiểm lại với fixture khác** (nền có gradient + nhiễu, patch = ảnh đảo sáng để seam rõ):
  sigma 0 → **110.73**, 2 → 63.65, 4 → 27.14, 6 → 12.70,
  12 → **0.18**, 48 → **−0.10**; control không có seam thật → **1.19**.
- **Kết luận:** metric **đơn điệu giảm** trên fixture có kiểm soát,
  nhưng thang giá trị phụ thuộc nội dung ảnh và vẫn có thể hơi âm khi feather rất rộng.
- **Quyết định:** dùng `seam_gradient_score` như **chỉ số so sánh tương đối** (cùng một cặp ảnh,
  so phương án blend A vs B), **không** đặt ngưỡng tuyệt đối toàn cục. Chưa đổi công thức metric
  trong vòng này; ghi nhận là việc cần làm (xem §8 báo cáo vòng 3).
- **Lý do:** hai fixture cho hai hành vi khác nhau ⇒ mọi ngưỡng tuyệt đối đều không đáng tin;
  so sánh cùng cặp ảnh thì robust.

## ADR-016 — Video-level: không dùng ngưỡng frame cho điểm max của video

- **Bối cảnh:** Phép mô phỏng độc lập cho thấy: với ngưỡng chọn ở mức frame để FPR = 1 %, FPR ở mức video
  khi lấy **max của 32 khung** là **27.7 %** (tương quan nội video ρ=0), 13.8 % (ρ=0.5),
  4.0 % (ρ=0.9).
- **Đối chứng lại bằng mô phỏng độc lập**:
  `rho=0.0: frame FPR=1.00% video FPR(max)=27.7% video FPR(mean, ngưỡng frame)=0.00%`;
  `rho=0.5: 1.00% / 13.8% / 0.08%`; `rho=0.9: 1.00% / 4.0% / 0.74%` ⇒ **khớp tuyệt đối**.
- **Quyết định:** khi chuyển sang protocol FF++ video-level, ngưỡng vận hành **phải chọn trên
  phân phối điểm video của validation** (với đúng statistics mean/max sẽ dùng), không tái dùng
  ngưỡng frame. `aggregate_video_scores` đã có; phần chọn ngưỡng video-level nằm trong notebook.
- **Lý do:** sai số này làm FPR thực tế cao gấp ~28 lần công bố ở ρ=0 — lỗi loại nghiêm trọng
  nhất trong đánh giá deepfake theo video.

## ADR-017 — Chuẩn hóa điều kiện rà soát độc lập bằng dữ liệu thực nghiệm đã kiểm chứng

- **Bối cảnh:** Dừng luồng rà soát cấu hình cũ do hết ngân sách thời gian trước khi xuất biên bản; toàn bộ số liệu định lượng ở ADR-014/015/016 được tái chạy và kiểm chứng độc lập trên cùng thiết kế mô phỏng.
- **Quyết định:** Mọi vòng phản biện kỹ thuật về sau bắt buộc tách riêng mã thực thi và dựa trên log đo thực nghiệm có đối chứng lặp lại được trên cây mã chính.

## ADR-018 — Tổng hợp tiêu chí phản biện thống kê và ràng buộc ngưỡng vận hành

- **Bối cảnh:** Thiết lập bộ tiêu chí phản biện thống kê độc lập ở chế độ chỉ-đọc trước khi phát hành số đo.
- **Kiểm chứng định lượng độc lập đối với các khuyến nghị:**

  | Phát hiện phản biện | Đo kiểm lặp lại | Kết luận |
  | --- | --- | --- |
  | 299 video thật, 0 false alarm → upper bound FPR 95 % một phía < 1 % | `1 − 0.05^(1/n)`: n=298 → **1.0002 %**, n=299 → **0.9969 %**, n=300 → 0.9936 %; n tối thiểu = **299** | **XÁC NHẬN chính xác** |
  | Temperature scaling dương không sửa được ranking | AUC = **0.9852317637** bất biến với T = 0.2 / 1.0 / 3.9251 / 20.0, delta **0.00e+00** | **XÁC NHẬN** |
  | Proxy occlusion lẫn chuyển động/tracking với che khuất thật | 6 khung thật dev0: tất cả `gate_ok=True`, yaw 6.4–12.8°, occ **0.252–0.281** (<0.40), dịch bbox ±2…±14 px | **KHÔNG tái hiện từ chối oan trên vật liệu này**. Cơ chế có thật về mặt cấu trúc (mask khung trước không bù chuyển động) nhưng chưa gây lỗi quan sát được |

- **Số đo kèm theo (giá trị mới):** 6 khung thật đều có `alignment_error_norm_px` trong
  **2.042–2.314 px** (< 3) ⇒ củng cố ADR-011 với n=6 thay vì n=1. Và **occ nền của mặt không bị che
  ≈ 0.26**, nên ngưỡng 0.40 chỉ hơn nền ~1.5× — biên an toàn mỏng, xác nhận cần
  coi đây là *quality proxy* chứ không phải "tỉ lệ che khuất đã hiệu chuẩn".
- **Quyết định tiếp nhận:**
  1. Ưu tiên #1 **đóng băng provenance + audit hợp đồng inference/export** → đã làm, xem ADR-019.
  2. Ưu tiên #2 **không tuyên bố bảo đảm**: docs phải nói rõ điểm SBI là chỉ số thăm dò trên miền
     camera, không phải xác suất giả mạo đã hiệu chuẩn; không claim FPR 1 % mức video.
  3. Ưu tiên #3 **validation video tách nguồn/danh tính** + chốt quy tắc aggregation trước khi chọn
     ngưỡng; ghi nhận con số **299 video thật** là mức tối thiểu lý thuyết cho upper bound < 1 %.
  4. Ưu tiên #4 **sửa ngữ nghĩa frame-quality**: đổi nhãn `occlusion_frac` thành proxy chất lượng,
     thêm abstention cho mặt nhỏ (< ~96 px, UNVERIFIED), bù chuyển động cho mask khung trước.
  5. Ưu tiên #5 **đo cặp jitter + lag**, identity so với baseline genuine/impostor, seam kèm bảo toàn
     chi tiết — ghi nhận vào backlog chất lượng.
- **Không tiếp nhận:** giữ nguyên `identity_ok` nhưng **báo cáo kèm phân phối và baseline**,
  vì cổng nghiệm thu của hệ thống vẫn yêu cầu `cos > 0.5`.

## ADR-020 — Cô lập hoàn toàn tệp weights và dữ liệu trong worktree thử nghiệm

- **Bối cảnh:** Khi profiling và thử nghiệm song song trên các nhánh tách biệt, cần bảo đảm không sửa đè hay làm hỏng tệp trọng số/dữ liệu trên cây chính.
- **Ràng buộc:** Nhánh thử nghiệm `fix/swap-gate-quality-gpt` chạy trong worktree cô lập với **bản copy thật** của 7 tệp ONNX và 7 ảnh mẫu (không dùng junction/hardlink sang `models/` hoặc `data/` của nhánh chính), cấm push tự động hay sửa pin mặc định.
- **Bằng chứng:** Kiểm tra cấu trúc worktree không tồn tại junction trỏ ngược vào `models/`/`data/` của nhánh chính.

## ADR-021 — Thêm `tps_jaw_alpha` (mặc định 0.92) và sweep chọn bằng số đo

- **Bối cảnh:** Đo thật tắt TPS kéo-jaw tăng cos_src +0.042…+0.113 trên 4 donor; xác nhận
  dòng `alpha_pts[0:17] = 0.92`. Nhưng tắt hẳn làm drift +~1 px và seam kém hơn nhẹ ở 3/4 ca.
- **Quyết định:** thêm tham số `tps_jaw_alpha` (mặc định **giữ 0.92**, không đổi hành vi hiện tại),
  sweep {0.0, 0.3, 0.5, 0.7, 0.92} trên ca thật rồi chọn mức thỏa đồng thời cổng A và không làm
  seam/drift xấu hơn quá nhiễu. **Chưa đổi mặc định** cho tới khi có kết quả sweep.
- **Bằng chứng:** `.tmp_gates/tps_ablation.log` (on/off), `.tmp_gates/tps_tradeoff.log`
  (drift/seam/SSIM), sweep đang chạy `.tmp_gates/tps_alpha_sweep.log`.

## ADR-022 — Kaggle dataset private cho weights; sửa lỗi owner id

- **Bối cảnh:** `models/` không được push git (gitignore, 3.6 GB, license NC). User yêu cầu đưa lên
  Kaggle nếu git không phù hợp.
- **Lỗi gặp và sửa:** lần upload đầu `Dataset creation error: Invalid Owner Id` vì tôi đoán owner
  `jasontm17` theo tên GitHub; CLI vẫn trả EXIT=0 nên phải đọc log mới thấy. Lấy username thật bằng
  `kaggle config view` → `nguynsn1710`; sửa `dataset-metadata.json` id rồi upload lại.
- **Kết quả:** `kaggle datasets status nguynsn1710/imageguard-forensics-models` → **ready**;
  URL https://www.kaggle.com/datasets/nguynsn1710/imageguard-forensics-models ; **private**;
  16 đơn vị upload (14 ONNX + liveportrait.tar + manifest) phủ đủ 22 file gốc.
- **License:** giữ **private** vì nhiều weights CC BY-NC / research-only; không public khi chưa rà
  quyền phân phối lại của từng upstream.

## ADR-023 — Sweep jaw-alpha: ảnh hưởng nhỏ; đòn bẩy danh tính là tắt hẳn TPS

- **Bối cảnh:** Cần đóng cổng A (cos_src median ≥0.75, min ≥0.65, cos_tgt ≤0.10). Ablation 4 donor
  cho thấy tắt TPS tăng cos_src +0.042…+0.113. Sweep `tps_jaw_alpha` {0,0.3,0.5,0.7,0.92} trên
  8 ca (4 donor × 2 target) cho kết quả **khác**: median chỉ 0.7055–0.7099 (không đạt 0.75),
  min 0.5766–0.5940, cos_tgt_max 0.2337–0.2467; alpha thấp giảm drift (3.52 vs 4.08) nhưng
  seam kém hơn (−0.746 vs −2.006).
- **Diễn giải:** `jaw_alpha=0` vẫn giữ TPS warp các nhóm landmark khác (0.85/0.88/0.55), nên
  **không** tương đương tắt TPS. Đòn bẩy thật là `nonrigid_align=False`.
- **Quyết định:** chạy cổng A 64 ca với `--no-tps` để chốt; **chưa đổi mặc định** cho tới khi có
  số 64 ca và đánh đổi seam/drift. Sweep jaw-alpha giữ làm tham số tuning phụ, không phải đòn chính.
- **Bằng chứng:** `.tmp_gates/tps_alpha_sweep.json` / `.log`; `.tmp_gates/gate_a_notps.log` (đang chạy).

## ADR-024 — Ổn định temporal đo trên clip thật 2s; điều kiện ≥10s chặn vì thiếu footage

- **Đo thật** (`.tmp_gates/video_temporal.log`): dev0_recorded_deepfake.mp4 (12 frame @6fps = 2.0s,
  8 frame chấm được): cos mean 0.6885, **std 0.0555**, range 0.1772; dev1 (12 frame, 12 chấm):
  mean 0.7130, **std 0.0258**, range 0.0859.
- **Kết luận:** dev1 đạt dao động ≤0.05 (std 0.0258) nhưng range 0.0859 >0.05; dev0 std 0.0555 >0.05.
  Cả hai clip chỉ **2s**, không thỏa điều kiện "video ≥10s" của cổng A.
- **Quyết định:** ghi nhận phần ≥10s là **BỊ CHẶN vì thiếu footage thật ≥10s** (không có clip dài
  hơn trong repo; không tự quay được headless). Không fabricate video dài bằng cách ghép ảnh rồi
  gọi là "video thật". Cần người dùng cung cấp clip ≥10s hoặc cho phép quay camera.
- **Hướng cải thiện dao động:** tăng EMA/One-Euro ổn định mask+ màu theo thời gian (đã có),
  và reset tại cut/track-change; đo lại khi có clip dài.

## ADR-025 — Frontier động cơ: không engine hiện có đóng đồng thời cos_src và cos_tgt của cổng A

- **Đo thật cùng 4 donor × 1 target thật** (`.tmp_gates/lp_gate_a_probe.log`, GPU venv):

  | Donor | InSwapper boost2 cos_src / cos_tgt | LivePortrait cos_src / cos_tgt |
  | --- | --- | --- |
  | portrait_p11 | 0.6277 / 0.1915 | **0.2225 / 0.0455** |
  | portrait_p07 | 0.7024 / 0.2169 | **0.1154 / 0.0706** |
  | portrait_01 | 0.7529 / 0.1552 | **0.4878 / 0.0637** |
  | portrait_02 | 0.8157 / 0.1152 | **0.4594 / 0.0568** |

- **Diễn giải:** InSwapper giữ contour/tóc/kính target → cos_src cao nhưng cos_tgt cao (rò danh tính
  target). LivePortrait chuyển cả đầu → cos_tgt thấp (≤0.10 ✔) nhưng cos_src **thấp hơn nhiều**
  (warp + đổi pose/expression + paste 512 làm lệch embedding ArcFace).
- **Kết luận:** cổng A (median ≥0.75 **và** cos_tgt ≤0.10) **không đóng được** bằng inswapper hay
  LivePortrait trên bộ donor hiện tại. Đây là giới hạn năng lực engine, không phải lỗi pipeline.
- **Hướng cải thiện (chưa làm):** tích hợp **FaceDancer** (CC BY-NC-SA, pose/occlusion-aware,
  khẳng định ID transfer tốt hơn) làm engine thứ ba cho preset identity; cần bridge TF2→ONNX hoặc
  chạy song song, và chấp nhận license NC-SA. Hoặc chấp nhận đánh đổi và báo cáo frontier thay vì
  hứa cả hai cổng cùng đạt.
- **Không tuyên bố quá mức:** mọi báo cáo cổng A phải kèm bảng frontier này và nêu rõ engine nào
  đạt tiêu chí nào.

## ADR-026 — Khoảng cách domain detector (đo thật) và train camera-aug

- **Đo thật từ artifact hiện có** (`data/sbi_bench/eval_pool__smoke.json`, n=16 poisson/goc):
  sbi_npr_baseline AUC **0.5938** / AP 0.5950 / TPR@1% 0.0 / EER 0.5 / ECE 0.3104;
  genconvit AUC **0.6406** / AP 0.7659 / TPR@1% 0.5; coc AUC **0.4062**.
  Trên 20 khung camera: SBI-B0 AUC **0.57**. ⇒ mọi detector hiện tại **xa cổng C** (AUC≥0.90)
  kể cả in-domain; không phải chỉ riêng camera shift.
- **Quyết định:** thêm `--camera-aug` vào `train_sbi_detector.py` (JPEG q30–75 p0.7 +
  GaussianBlur(3,7) p0.5 + Downscale(0.5,0.9) p0.5 cho CẢ hai lớp) và train bản
  `sbi_b0_cam` (4000 steps, GPU venv) để thử đóng khoảng cách camera. Đang chạy nền
  (`.tmp_gates/train_sbi_cam.log`).
- **Tiêu chí đánh giá:** eval held-out pool test + 20 khung camera bằng
  `eval_sbi_detector.py --models sbi:sbi_b0_cam`; so với bản không camera-aug; báo AUC/AP/
  TPR@1%/EER/ECE + CI. Nếu không cải thiện, ghi bằng chứng và giữ nguyên, không hứa quá mức.
- **Lưu ý license/data:** pool CelebA-HQ research-only; WildDeepfake/FF++ vẫn chờ agreement/form
  cho eval miền camera đúng nghĩa và ≥299 video (cổng E).

## ADR-027 — Preset identity tắt TPS mặc định; bác face_detail làm mặc định (kết quả âm)

- **TPS tắt cho preset identity:** đo 64 ca (16 donor × 4 target) với `nonrigid_align=False`:
  cos_src median **0.7844** (≥0.75 ✔), min 0.6148, SSIM nền **64/64 ≥0.97**, seam thấp hơn gốc
  **41/64** (tăng từ 35/64). So với TPS bật: median 0.7184, SSIM 62/64, seam 35/64.
  ⇒ `swap_for_identity` đặt `nonrigid_align=False` mặc định (caller override được);
  `NeuralFaceSwapper.swap` giữ default True để tương thích. Test khóa:
  `test_identity_preset_defaults_tps_off`.
- **face_detail (transfer high-pass donor toàn mặt):** thử nghiệm kiến trúc mới, probe 4 donor
  (`.tmp_gates/face_detail_probe.log`): fd=0.35 **giảm cos_src** (p11 0.6698→0.6640,
  p07 0.8156→0.7828, 01 0.8328→0.7123, 02 0.8540→0.7913) và **tăng cos_tgt**, dù seam tốt hơn.
  Nguyên nhân: high-pass donor lệch pha với mặt generated → ghosting, ArcFace phạt.
  ⇒ **BÁC làm mặc định**; giữ tham số `face_detail` default 0 (tùy chọn), ghi kết quả âm.
- **Giới hạn còn lại:** min≥0.65 và cos_tgt≤0.10 không đóng bằng inswapper/LivePortrait
  (frontier ADR-025) → cần FaceDancer (license NC-SA, chờ user) hoặc chấp nhận frontier.
- **Không phá cổng B/C:** TPS tắt cải thiện SSIM/seam; không đụng detector; camera-aug train
  tách biệt đang chạy.

## ADR-028 — FaceDancer: đã duyệt license nhưng integration chặn ở HF gated + Python 3.10

- **User đã duyệt** tích hợp FaceDancer (NC-SA), env TF2.10 riêng, weights gated; và duyệt cài
  lpips/torchmetrics (đã cài vào GPU venv), sẽ ký WildDeepfake/FF++ và cung cấp clip ≥10s
  (clip USB 19s đã tự quay được, xem round10).
- **Kiểm chứng thật nguồn weights:** `GET huggingface.co/api/models/felixrosberg/FaceDancer`
  → `"gated":"auto"`, `extra_gated_prompt` yêu cầu agree terms; license `cc-by-nc-sa-4.0`.
  Tree file public nhưng **tải weights cần auth HF + đã agree**. Chưa cấu hình token HF tại máy đo nên
  không tự agree thay user ⇒ **CHẶN tải weights**.
- **Môi trường:** FaceDancer gốc TF 2.10 / Python 3.8; máy chỉ có Python 3.13 (GPU venv) và
  3.14 (main) — TF2.10 không cài được trên các bản này. Cần Python ≤3.10 riêng (cài thêm Python
  là thay đổi hệ thống, cần user xác nhận) hoặc bridge TF→ONNX (cũng cần env TF).
- **Quyết định:** KHÔNG fabricate tích hợp. Ghi blocker rõ; chờ user (a) agree HF + cung cấp
  token hoặc tự tải weights về `models/facedancer/`, và (b) xác nhận cài Python 3.10 riêng.
  Trong lúc chờ, tiếp tục cải thiện temporal/identity bằng engine hiện có (đo inswapper TPS-off
  temporal trên clip USB để so độ ổn định).
- **Temporal hiện tại (clip USB 19s, HyperSwap realtime):** cos_src std **0.0697 > 0.05** ⇒ chưa
  đạt; đang đo inswapper TPS-off để so sánh (`.tmp_gates/temporal_inswapper.log`).

### Cập nhật 05/12/2026 (vòng 12) — blocker môi trường ĐÃ GỠ, đính chính nhận định cũ

- **Đính chính:** nhận định "máy chỉ có Python 3.13/3.14" ở trên là **SAI**. `py -0p` liệt kê
  `Astral/CPython3.10.20` tại
  `C:\Users\Admin\AppData\Roaming\uv\python\cpython-3.10.20-windows-x86_64-none\python.exe`
  (uv đã cài sẵn từ trước). Không cần cài thêm Python hệ thống, không cần user xác nhận lại.
- **Đã dựng env thật** (ngoài repo, không đụng main/GPU venv):
  `uv venv --python 3.10 C:/ImageGuard_FD/venv` + `tensorflow==2.10.1`,
  `opencv-python`, `scipy`, `scikit-image`, `tensorflow-addons==0.18.0`
  (`.tmp_gates/fd_env.log` EXIT=0, `.tmp_gates/fd_tfa.log` EXIT=0).
- **Lỗi thật + sửa:** numpy 2.x làm TF2.10 hỏng (`_pywrap_bfloat16.TF_bfloat16_type()` TypeError,
  `.tmp_gates/fd_smoke.log` SMOKE_EXIT=1) → pin `numpy==1.23.5`, `protobuf==3.19.6`
  (`.tmp_gates/fd_pin.log` EXIT=0).
- **Kiểm chứng load weights thật** (`.tmp_gates/fd_smoke2.log`, SMOKE_EXIT=0):
  `python 3.10.20 / numpy 1.23.5 / tf 2.10.1`; ArcFace-Res50.h5 input `(None,112,112,3)` →
  output `(None,512)`; RetinaFace-Res50.h5 load với custom objects FPN/SSH/BboxHead/
  LandmarkHead/ClassHead. Hai weights này **public** (`gated: false`), đã pin SHA-256
  (`.tmp_gates/fd_weights_manifest.json`).
- **Code** đã clone `github.com/felixrosberg/FaceDancer` (LICENSE = CC BY-NC-SA 4.0, user đã duyệt).
- **Blocker CÒN LẠI (duy nhất, thuộc quyền user):** generator `FaceDancer_config_c_HQ.h5`
  thuộc repo HF `gated: "auto"`; máy không có `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`/
  `HUGGINGFACE_TOKEN` (chỉ kiểm tra presence). Cần user agree terms trên HF + đặt token vào
  env, hoặc tự tải file về. **Chưa có generator ⇒ chưa đo được FaceDancer**; số
  ID Retrieval 98.57 / pose 2.27 trong model_zoo là số paper, UNVERIFIED.

## ADR-029 — Feather probe âm; train camera-aug partial; protocol đối chứng A/B sửa clip song song

- **Feather probe (8 ca, `.tmp_gates/feather_probe.log`):** feather_scale 0.02 → seam_lower 6/8,
  cos_med 0.7750; 0.04 → seam_lower 6/8 (không cải thiện), cos_med 0.7595 (tệ hơn).
  ⇒ **giữ feather_scale 0.02**; tăng feather không đóng cổng B seam. Tham số `feather_scale`
  giữ làm knob tùy chọn, không đổi mặc định.
- **Train camera-aug (`sbi_b0_cam`):** step500 val_auc 0.9336, step1000 val_auc 0.9695 (in-domain);
  ~3s/step nên 4000 step ≈ 3.4h — **đã dừng** để nhường GPU cho việc clip end-to-end (ưu tiên
  user). Bằng chứng partial giữ trong `.tmp_gates/train_sbi_cam.log`; chưa eval camera held-out.
  Cổng C vẫn chặn ở data có phép + compute.
- **Protocol clip end-to-end (hai nhánh đối chứng song song):**
  - Nhánh chính chạy trên clip USB → đối chứng A/B bằng clip, ảnh khung và JSON metric.
  - Nhánh thử nghiệm `fix/swap-gate-quality-gpt` sửa độc lập trong worktree cô lập rồi đối chiếu hai bản, hợp nhất phương án tốt hơn và đo lại trên cây chính.
  - Không commit clip/video (dữ liệu thật, giữ local).

## ADR-019 — Audit hợp đồng inference của ONNX SBI: ĐẠT; provenance train: còn thiếu

- **Bối cảnh:** File `models/deepfake_sbi_efficientnet_b0.onnx` được tạo từ một luồng thử nghiệm song song;
  comment pin trích run `sbi_b0_256` "val AUC 0,9898" nhưng `docs/deepfake-sbi-evaluation.md` và
  `data/runs/` **không tồn tại**. Khâu rà soát ưu tiên #1 là đóng băng provenance và kiểm toán hợp đồng inference.
- **Audit thật** (`python -m pip install onnx`; đọc graph bằng `onnx.load`):

  | Mục | Giá trị thật | Khớp app? |
  | --- | --- | --- |
  | producer | `pytorch 2.14.1` | khớp torch của `C:\ImageGuard_GPU\venv` (2.14.1+cu126) ⇒ truy được môi trường export |
  | opset / ir_version | 17 / 8 | — |
  | input | `image` `[1,3,256,256]` float32 | khớp `preprocess()` của `deepfake_sbi.py` |
  | output | `logits` `[1,2]` | khớp `infer_fake_prob` (softmax[1] = fake) |
  | chuẩn hoá | initializer `mean` = [0.485, 0.456, 0.406], `std` = [0.229, 0.224, 0.225]; đúng **1 Sub + 1 Div** | **ImageNet norm nằm TRONG graph** ⇒ app phải đưa RGB [0,1] (đúng như đang làm) |
  | Softmax trong graph | **không có** | app tự softmax — đúng |
  | kiến trúc | 81 Conv, 65 Sigmoid + 65 Mul (SiLU), 17 GlobalAveragePool | nhất quán EfficientNet-B0 |
  | pin | bytes 16.034.277 và SHA-256 `699a4124…39c41a40` | **MATCH** file thật |

- **Kết luận:** **không có lỗi hợp đồng tiền xử lý / polarity / màu / kích thước**. Vì vậy
  **AUC 0.57 trên ảnh camera không phải do mismatch pipeline** — là vấn đề miền dữ liệu/huấn luyện
  (hoặc bản thân khung camera nằm ngoài phân phối). Temperature không cứu được ranking (ADR-018).
- **Phần provenance CHƯA đạt:** không có checkpoint/run dir, không có tài liệu đánh giá, không có
  cấu hình train/split trong repo ⇒ **không kiểm chứng được** "val AUC 0,9898" và không khẳng định
  được split không rò rỉ. Giữ nguyên tệp và pin hiện hành trong khi luồng huấn luyện khác hoàn thiện,
  chỉ ghi nhận và từ chối trích dẫn con số chưa kiểm chứng.
- **Quyết định:** mọi báo cáo của đồ án phải (a) nêu rõ weights này chưa đủ provenance huấn luyện;
  (b) chỉ dùng số đo thực nghiệm tự kiểm chứng (AUC 0.57 trên 20 khung camera, n nhỏ, in-domain);
  (c) coi detector SBI là **thăm dò** cho tới khi có run train được tài liệu hoá + validation tách
  danh tính/nguồn.

## ADR-030 — Đường realtime khoá cứng HyperSwap; protocol A/B clip thật phải cùng engine + cùng stride

- **Bằng chứng (đọc mã, 05/12):** `RealtimeFaceSwapper.__init__`
  (`src/imageguard/evaluation/realtime_swap.py:487-491`) gọi thẳng
  `NeuralFaceSwapper(model="hyperswap")`, không có tham số engine; `swap()` chạy
  `_run_hyperswap(_hyper_session(), …)` trên lưới `ARC128_DST * 2.0` cỡ 256 và mask
  ngữ nghĩa riêng của HyperSwap. UI live dùng chính lớp này
  (`live_demo_dialog.py:970`). Preset `identity` (InSwapper-128, boost 2, TPS tắt,
  `color_alpha_override=0.92`) chỉ tồn tại ở đường offline `swap_goals.swap_for_identity`.
- **Hệ quả đo được trên cùng clip USB 19s:** realtime HyperSwap cho cos_src mean
  **0.6203**, std **0.0697** (`.tmp_gates/temporal_usb.log`, 123 khung chấm);
  inswapper TPS-off cho mean **0.6966**, std **0.0675**
  (`.tmp_gates/temporal_inswapper.log`, 42 khung chấm). Hai con số **không so sánh
  trực tiếp** được vì khác engine, khác stride, khác cổng khung (realtime có
  `frame_gate` từ chối yaw/che khuất, offline thì không).
- **Quyết định:**
  1. Mọi A/B "sửa artifact trên clip thật" giữa hai nhánh đối chứng phải chạy **cùng một
     protocol**: `NeuralFaceSwapper(inswapper)`, `boost=2`, `nonrigid_align=False`,
     `color_alpha_override=0.92`, xử lý khung `idx % 4 == 0`, video xuất ở `FPS/4`
     để giữ đúng thời lượng thật; metric đo trên **cùng tập khung** của cả hai biến thể,
     chạy lại trong cây chính trước khi kết luận phương án nào tốt hơn.
  2. **Không** đổi engine mặc định của đường realtime trong vòng này: port inswapper
     sang realtime đòi hỏi lưới 128 + ngữ nghĩa mask + đường blend khác, là thay đổi
     kiến trúc có rủi ro hồi quy latency (cổng D) và seam (cổng B). Ghi nhận là việc
     cần làm có kế hoạch riêng, không làm vội khi đang đo A/B.
  3. Số liệu realtime HyperSwap và offline inswapper phải được báo cáo **tách riêng**,
     kèm engine + stride + số khung chấm; không gộp thành một con số "chất lượng swap".
- **Trạng thái:** quyết định protocol đã áp dụng cho vòng 12; port engine realtime = chờ.

## ADR-031 — Neck taper (nhánh thử nghiệm song song): đo trung tính/hơi âm trên khung thật → giữ opt-in, KHÔNG bật mặc định

- **Thay đổi được tích hợp:** `_taper_laplacian_below_face` (từ nhánh thử nghiệm
  `fix/swap-gate-quality-gpt`) — smoothstep trả màu phần spill của Laplacian pyramid
  về ảnh gốc trong dải `width = 2.5 × feather_sigma` ngay dưới hàng cuối của mask.
  Tích hợp vào cây chính thành kwarg **`neck_taper` (mặc định 0.0 = tắt)** ở
  `NeuralFaceSwapper.swap` / `_finish_swap_composite`, kèm 6 test
  (`tests/test_neck_taper.py`, **6 passed**, 20.16s).
- **Đo độc lập trên nhánh chính** (`.tmp_gates/neck_taper_probe.log`, EXIT=0, 257.6s): inswapper boost 2,
  `nonrigid_align=False`, `color_alpha_override=0.92`, 5 khung pilot thật
  (0, 124, 252, 376, 500) của clip USB 19s; tone = ΔE LAB dải cằm ↔ dải cổ.

  | Chỉ số | taper 0.0 | taper 2.5 |
  | --- | --- | --- |
  | cos_src mean | 0.7152 | 0.7153 |
  | cos_src min | 0.6263 | 0.6262 |
  | cos_tgt max | 0.2924 | 0.2926 |
  | seam thấp hơn gốc | 5/5 | 5/5 |
  | seam median | −1.60281 | −1.6031 |
  | tone_gap mean | **1.195** | **1.205** (xấu hơn 0.010) |
  | tone_gap max | 2.331 | 2.331 |

- **Kết luận:** khác biệt nằm trong nhiễu (|Δcos| ≤ 0.0002, |Δseam| ≤ 0.003),
  riêng tone_gap **nhích lên**; frame 124 không đổi chút nào. ⇒ **không bật mặc định**.
- **Nguyên nhân gốc (quan trọng hơn bản thân patch):** lệch tông mặt–cổ nằm **BÊN TRONG**
  vùng mask (dải cằm đã bị swap), nên taper phía dưới mask không thể sửa. Đòn bẩy đúng
  là **vùng tham chiếu của color transfer** (đưa tông cổ target vào reference), nhưng
  hướng đó đánh đổi với cos_src (đã đo: color_alpha 0.78→0.92 làm cos_med 0.7750→0.7743).
- **Quyết định:** giữ `neck_taper` opt-in để tái lập thí nghiệm; không nhận patch này
  là cải tiến chất lượng. Mọi patch blend tương lai phải đo **tone_gap cặp** (swapped
  so với chính target) chứ không chỉ seam, vì seam có thể tốt trong khi tông vẫn lệch.
- **Bằng chứng phụ cổng A trên khung camera thật:** cos_tgt 0.1725–0.2924 (≫ 0.10),
  cos_src min 0.6263 (< 0.65) ⇒ frontier inswapper **không đóng cổng A** trên miền
  camera live; củng cố ADR-025/028 (cần generator pose-robust như FaceDancer).

### Đính chính + bằng chứng 53 khung paired trên nhánh thử nghiệm

Tác vụ nền 40 phút dừng ở cặp 53; số liệu thô được khôi phục từ
`pair_000_053/rows.json`
(53 khung paired, `options={boost:2, nonrigid_align:False, color_alpha_override:0.92}`,
`model=inswapper`, stride 4, output_fps 6.625) + `baseline.mp4` / `candidate.mp4`
và tổng hợp độc lập:

| Chỉ số (53 khung) | baseline | candidate (taper) |
| --- | --- | --- |
| cos_src mean | 0.6461 | 0.6451 |
| cos_src median | 0.6473 | 0.6472 |
| cos_src min | 0.5627 | 0.5600 |
| cos_src std | 0.0385 | 0.0392 |
| cos_tgt max | 0.3728 | 0.3773 |
| seam thấp hơn gốc | 53/53 | 53/53 |
| seam median | −4.2864 | −4.2864 (không đổi) |
| **neck_band_bgr_mae mean** | **0.4571** | **0.2609** |
| neck MAE cải thiện | — | **53/53 khung**, delta mean −0.19624 |

- **ĐÍNH CHÍNH nhận định "trung tính/hơi âm" ở trên:** probe 5 khung ban đầu đo
  `tone_gap` = ΔE cằm↔cổ **bên trong ảnh swap** — thước đo đó taper không sửa được
  (đã giải thích). Thước đo nhắm tới của patch là **MAE dải cổ so với ảnh gốc**, và ở
  đó taper **cải thiện thật, đều đặn 53/53 khung, giảm 43%**. Kết luận đúng:
  taper **giảm spill màu xuống cổ**, không phải "vô tác dụng".
- **Chi phí:** cos_src mean −0.00097 (nhiễu) nhưng khung xấu nhất **−0.0304**;
  candidate tốt hơn chỉ 21/53 khung. Seam không đổi chút nào.
- **Quyết định merge (giữ mặc định tắt):** `neck_taper` opt-in, default 0.0.
  Lý do: (a) cải thiện nằm ở fidelity dải cổ, **không đóng cổng nào** (seam bất biến,
  cos_src nhích xuống); (b) cổng A đang thiếu min cos_src nên không chấp nhận đánh
  đổi identity dù nhỏ; (c) giữ kwarg + test để bật khi cần neck fidelity và đo lại.
  Thiết kế + bằng chứng 53 khung xuất phát từ nhánh thử nghiệm; bước tích hợp, kiểm thử và tổng hợp độc
  lập quyết định giữ mặc định tắt.
- **Giới hạn bằng chứng:** segment 2 (khung 53–126) **dở dang** khi dừng; mới có
  53/126 khung paired. Định nghĩa `seam_score` ở nhánh thử nghiệm khác nhánh chính (frame 0:
  original 63.2387, baseline 58.0830 ⇒ −5.156 so với −1.6028) nên
  **không trộn số seam hai định nghĩa**; chỉ so trong cùng một công thức.

## ADR-032 — CUDA không thiếu nvrtc: thiếu DLL search path; provider swap thành opt-in fail-closed

- **Đính chính nhận định cũ (vòng 9):** "GPU venv thiếu `nvrtc64_120_0.dll` ⇒ CUDA fallback
  ~172s/khung" là **sai nguyên nhân**. File có sẵn trong
  `C:\ImageGuard_GPU\venv\Lib\site-packages\torch\lib\` cùng `cudart64_12.dll`,
  `cublas64_12.dll`, `cudnn64_9.dll`, `nvrtc-builtins64_126.dll`; ORT chỉ không tìm ở đó.
- **Bằng chứng (`.tmp_gates/cuda_dll_probe.log`, EXIT=0):** thêm
  `os.add_dll_directory(torch/lib)` + PATH rồi tạo session →
  `providers ['CUDAExecutionProvider','CPUExecutionProvider']`, init **5.84s**,
  ORT **1.26.0** (build có TensorRT/CUDA/CPU). Không phải cài thêm CUDA toolkit.
- **Quyết định kiến trúc:** mọi session ONNX của pipeline swap đi qua một factory
  `_make_session(path)` duy nhất; provider chọn bằng env
  **`IMAGEGUARD_SWAP_PROVIDER`** (`cpu` mặc định | `cuda` tường minh).
  - `cuda` mà bản ORT không có CUDA EP → **raise**.
  - Session tạo xong mà provider đầu không phải provider yêu cầu → **raise**
    (fail-closed, KHÔNG tự hạ CPU ⇒ không thể báo cáo "FPS GPU" khi thực chạy CPU).
  - `_cuda_dll_dirs()` tìm `torch/lib` trong site-packages của interpreter hiện tại;
    không có thì bỏ qua (CPU vẫn chạy bình thường).
  - 7 factory (arcface, inswapper, hyperswap, gfpgan, bisenet, xseg, fan68) dùng chung;
    mặc định CPU nên **hành vi cũ không đổi**, app không tự động đổi provider.
- **Vì sao không bật CUDA mặc định:** main Python 3.14 cài `onnxruntime` (CPU-only build),
  CUDA chỉ có trong GPU venv; bật mặc định sẽ làm app chính fail-closed oan. Người dùng
  chọn provider tường minh khi chạy benchmark/đường GPU.
- **Hệ quả cho cổng D:** harness `.tmp_gates/bench_gpu_swap.py` đo 60 khung 720p cùng một
  interpreter cho cả `cpu` và `cuda`, kèm provider thật + cos_src 8 khung (GPU không được
  đổi chất lượng). Số FPS cũ 2.08 (CUDA "lỗi") **không còn giá trị tham chiếu**; phải đo lại.

## ADR-033 — Oracle seam hiện hành bị confound bởi texture TRONG mặt; thêm thước đo bước nhảy biên

- **Vấn đề phát hiện khi đo 1080p thật:** 2/5 khung có `seam_delta` **dương**
  (+0.531, +0.357) trong khi `halo_delta` (gradient vành đai ngoài mask) **âm**
  trên cả 5 khung. Hai thước đo cùng vành biên nhưng ngược dấu ⇒ phải xem lại định nghĩa.
- **Đọc mã:** `seam_gradient_score` = mean|grad| **vành biên** − mean|grad| **toàn bộ
  bên trong** mask (`neural_swap.py:1025-1055`). Số hạng `inside` là texture cả mặt,
  không phải biên. Mọi thứ làm mặt swap nét hơn/mờ hơn đều đẩy điểm seam đổi chiều
  **không liên quan tới độ liền mạch của biên**.
- **Bằng chứng định lượng** (`.tmp_gates/seam_oracle_probe.py` →
  `.tmp_gates/seam_oracle_probe.log`, 5 khung pilot 720p, inswapper preset,
  mask = proxy diff>6 đúng như các phép đo cổng trước nay):

  | Khung | seam_rel_delta | ring_abs_delta | inside_delta | jump_delta |
  | --- | --- | --- | --- | --- |
  | 0 | −1.6028 | −0.094 | **+1.509** | +0.891 |
  | 124 | −2.0615 | −0.071 | **+1.990** | +0.176 |
  | 252 | −0.7608 | −0.404 | +0.356 | +0.346 |
  | 376 | −1.7908 | +0.090 | **+1.881** | −0.453 |
  | 500 | −1.3181 | −0.251 | **+1.067** | −0.018 |

  `seam_rel` âm ở **5/5** (oracle cũ kết luận "seam tốt hơn") nhưng `ring_abs`
  xấp xỉ 0 (|Δ| ≤ 0.404) và `inside` **dương ở 5/5**. ⇒ phần "cải thiện" đến từ
  **texture trong mặt tăng**, không phải biên mượt hơn. `jump` (vành ngoài − dải sát
  trong) dương 3/5 — tức biên thực tế hơi gián đoạn hơn ở đa số khung.
- **Nghi phạm nhân quả:** `micrograin=True` (mặc định) chuyển grain cảm biến từ ảnh
  gốc vào mặt swap → gradient trong mặt tăng. Ablation `.tmp_gates/micrograin_seam_ab.py`
  (micrograin True/False × 5 khung) đang chạy để xác nhận, **chưa kết luận**.
- **Đã làm (không đổi oracle cũ):** thêm `seam_boundary_jump(frame, mask, band=5)`
  trả `{ring, inner_band, jump, inside}` — chỉ so hai dải **hẹp kề biên**, bất biến
  với texture sâu trong mặt. Test `tests/test_seam_boundary_jump.py` **5 passed**
  (5.65s), gồm regression chính: thêm grain vào LÕI mặt làm `seam_gradient_score`
  đổi > 1.0 nhưng `jump/ring/inner_band` **không đổi** (sai số < 1e-6).
- **Quyết định:**
  1. **GIỮ** `seam_gradient_score` và **mọi số seam đã công bố** (41/64, 456/498,
     5/5, 3/5 ở 1080p) nguyên định nghĩa cũ — không âm thầm thay thước đo để cổng xanh.
  2. Từ vòng 12, báo cáo seam **phải kèm cả hai**: `seam_rel` (cũ) và `jump`/`ring_abs`
     (mới), nêu rõ confound.
  3. **Cổng B phần seam coi như CHƯA ĐẠT** cho tới khi đo lại bằng thước đo bước nhảy
     biên trên ≥50 ca + chuỗi thật; không tuyên bố đạt dựa trên `seam_rel`.
  4. Không tắt micrograin chỉ để làm đẹp số: quyết định micrograin phải dựa trên
     chất lượng thật (grain khớp cảm biến) + ablation, không dựa trên oracle bị confound.
- **Trạng thái:** ĐÃ ĐỦ bằng chứng (10 khung, EXIT=0). Tổng kết
  `.tmp_gates/seam_oracle_probe.log`: `seam_rel_lower` **8/10**, `ring_abs_lower`
  **9/10**, nhưng **`jump_lower` chỉ 2/10**; `mean_ring_abs_delta` −0.776,
  `mean_inside_delta` +0.041 (720p dương, 1080p âm — triệt tiêu nhau).
  ⇒ **cổng B phần seam CHƯA ĐẠT** dưới thước đo bước nhảy biên.

### Bằng chứng hai chiều (1080p) và kết luận cuối

| Khung 1080p | seam_rel_delta | ring_abs_delta | inside_delta | jump_delta |
| --- | --- | --- | --- | --- |
| 0 | **+0.2785** | −1.907 | −2.185 | +1.524 |
| 20 | −0.0854 | −1.280 | −1.194 | +0.919 |
| 40 | **+0.2571** | −0.950 | −1.207 | +0.035 |
| 60 | −0.2412 | −1.119 | −0.878 | +0.265 |
| 80 | −0.8497 | −1.774 | −0.925 | +0.964 |

- 720p: `inside` **tăng** (mặt nét/grain hơn) ⇒ seam_rel **giảm** giả tạo (5/5).
- 1080p: `inside` **giảm** (mặt mượt hơn) ⇒ seam_rel **tăng** giả tạo (2 khung dương
  dù `ring_abs` giảm mạnh −0.95…−1.91). **Cùng một confound, hai chiều ngược nhau.**
- `jump_delta` **dương ở 8/10 khung** ⇒ swap thực sự tạo **lệch texture qua biên**
  (dải sát trong biên khác dải ngoài), đây mới là seam thật cần sửa.
- **Lưu ý phương pháp:** probe đọc khung từ mp4 đã nén nên số khác đôi chút so với
  `capture_1080p.py` đo trên khung thô trong RAM (idx0: +0.2785 vs +0.53114).
  Cả hai đều hợp lệ nhưng không trộn lẫn; báo cáo phải ghi rõ nguồn khung.
- **Hướng sửa đúng (không phải tắt micrograin để đẹp số):** giảm lệch texture qua
  biên — ablation `detail_transfer` (high-pass từ ảnh đích đưa vào mặt) và/hoặc
  feather có trộn texture hai bên biên. Đo bằng `jump_delta` + `cos_src`, không
  dùng `seam_rel` làm tiêu chí quyết định.

### Ablation micrograin: GIẢ THUYẾT BỊ BÁC BỎ (`.tmp_gates/micrograin_seam_ab.log`, EXIT=0, 5 khung)

| Chỉ số (mean 5 khung 720p) | micrograin BẬT | micrograin TẮT |
| --- | --- | --- |
| seam_rel_delta (oracle cũ) | −1.5068 | −1.6042 |
| ring_abs_delta | −0.146 | −0.3381 |
| **inside_delta** | **+1.3608** | **+1.2662** |
| **jump_delta** | **+0.1885** | **+0.2314** (xấu hơn) |
| jump thấp hơn gốc | 2/5 | 2/5 |
| cos_src mean | 0.7152 | 0.7158 |

Tắt micrograin chỉ giảm `inside_delta` **0.095** (không đáng kể so với +1.36),
làm `jump_delta` **xấu hơn** (+0.043), cos_src đổi +0.0006 (nhiễu).
⇒ **micrograin không phải nguyên nhân** của confound; tắt nó không sửa được seam thật.
**Giữ mặc định `micrograin=True`** — đúng nguyên tắc không hy sinh chất lượng thật
để làm đẹp số. Bằng chứng từng khung: idx0 inside 1.5089→1.4125, idx124 1.9902→1.9224,
idx252 0.3565→0.2539; jump idx124 0.176→0.275, idx252 0.345→0.450.

### Giả thuyết thay thế: lệch độ phân giải generator (đang kiểm chứng)

- InSwapper sinh mặt ở `128 × boost` px; boost 2 ⇒ **256 px**.
- bbox mặt thật: 720p ≈ 225×322 (đo trực tiếp `(511,113,225,322)`). Ở 1080p, diện tích
  pixel đổi ≈ 0.039 × 1920×1080 ≈ 80.870 so với 0.049 × 1280×720 ≈ 45.158 ⇒ tỉ lệ
  tuyến tính **ước lượng** √(80870/45158) ≈ **1.34×** (đây là suy ra từ diện tích,
  không phải đo bbox; cảnh quay 1080p cũng khác khoảng cách ngồi).
  `.tmp_gates/boost_1080p_ab.py` ghi `face_bbox` trực tiếp để thay ước lượng này.
- Hệ số upscale generator→mặt: 720p ≈ 322/256 = **1.26×**; 1080p ước lượng
  ≈ 431/256 = **1.68×** (nếu boost 3 = 384 px thì ≈ 431/384 = **1.12×**).
- Khớp dấu bằng chứng: 720p upscale ít ⇒ mặt swap **nét hơn** nền camera (inside dương);
  1080p upscale nhiều ⇒ mặt swap **mượt hơn** (inside âm), gây lệch texture qua biên.
- **Dự đoán định lượng kiểm chứng được:** boost 3 (384 px) ở 1080p cho upscale
  ≈ 431/384 = **1.12×**, gần tỉ lệ 1.26× của 720p/boost2 hơn hẳn mức 1.68× của
  1080p/boost2 ⇒ `inside_delta` và `jump_delta` phải tiến về phía giá trị 720p
  (inside bớt âm, jump bớt dương). Ablation `.tmp_gates/boost_1080p_ab.py`
  (5 khung 1080p × boost {2,3,4}, kèm ms/khung) đang chạy để xác nhận/bác bỏ.
- Nếu xác nhận: chọn boost **theo cỡ mặt thật** (adaptive) thay vì hằng số 2, đánh đổi
  bằng ms/khung đo được (boost 4 = 16 lần gọi generator/con số). Đây là thay đổi có
  khả năng đóng cả seam (B) lẫn độ nét danh tính (A) ở 1080p, phải đo lại cả hai cổng.

### Frontier detail_transfer toàn mặt (đo đủ 5 khung, `.tmp_gates/detail_transfer_ab.log`, EXIT=0)

| detail_transfer | jump thấp hơn gốc | jump mean | cos_src mean | cos_src min | cos_tgt max |
| --- | --- | --- | --- | --- | --- |
| 0.0 (mặc định) | 2/5 | +0.1885 | **0.7152** | 0.6263 | 0.2924 |
| 0.3 | 4/5 | −0.6377 | 0.6650 | 0.5658 | 0.3681 |
| 0.6 | **5/5** | −1.7264 | **0.5964** | **0.4908** | **0.4410** |

⇒ **Đánh đổi đơn điệu, đã định lượng:** đưa high-pass ảnh đích vào **toàn mặt** sửa
được seam thật (5/5 ở 0.6) nhưng **phá danh tính nguồn** (cos_src 0.7152→0.5964,
min 0.4908 < 0.65) và **tăng rò danh tính đích** (cos_tgt 0.2924→0.4410).
**KHÔNG nhận** làm mặc định: cổng A hỏng nặng hơn phần cổng B được lợi.
Đây là bằng chứng định lượng củng cố ADR-025: với engine hiện có, seam-texture và
source-identity **dính coupled** qua việc inject chi tiết ảnh đích.

### Hướng tách coupling: `boundary_detail` (opt-in)

- `_match_boundary_detail(swapped, target, maskf, strength, feather_sigma)`: chỉ đưa
  high-pass ảnh đích vào **dải feather phía TRONG mask**, bề rộng
  `2*ceil(feather_sigma)+1` (kernel ellipse) — **không** chọn theo kernel của thước đo
  seam để tránh "dạy theo bài kiểm tra". Không đụng lõi mặt (nơi ArcFace đọc identity),
  không đụng nền ngoài mask.
- Kwarg `boundary_detail` (mặc định **0.0**) ở `swap` / `_finish_swap_composite`.
- Test `tests/test_boundary_detail.py`: nền ngoài mask bất biến tuyệt đối, lõi mặt
  (erode 21×21) bất biến tuyệt đối, dải biên đổi và tiến gần texture đích,
  strength≤0 no-op, mask rỗng/full no-op. Cùng `test_seam_boundary_jump.py` +
  `test_neck_taper.py`: **17 passed** (13.64s).
- Ablation `.tmp_gates/boundary_detail_ab.py` (5 khung × {0, 0.3, 0.6, 1.0}, kèm
  `bg_mae` để chứng minh nền bất biến) đang chạy. **Chỉ nhận làm mặc định nếu**
  jump cải thiện mà cos_src mean/min không giảm đáng kể và bg_mae = 0.

## ADR-034 — boundary_detail: đòn bẩy seam thật tốt nhất hiện có, nhưng GIỮ opt-in vì ưu tiên cổng A

- **Bằng chứng (3/5 khung đã đủ 4 mức, `.tmp_gates/boundary_detail_ab.log`):**

  | Mức | jump_delta các khung 0/124/252 | jump âm | cos_src mean các khung | Δcos mean | cos min |
  | --- | --- | --- | --- | --- | --- |
  | 0.0 | +0.892 / +0.176 / +0.345 | 0/3 | 0.7103/0.6767/0.6263 | — | 0.6263 |
  | 0.3 | +0.352 / −0.669 / +0.162 | 1/3 | 0.7001/0.6735/0.6108 | −0.0096 | 0.6108 |
  | 0.6 | −0.062 / −1.206 / −0.327 | **3/3** | 0.6930/0.6643/0.6019 | −0.0180 | 0.6019 |
  | 1.0 | −1.128 / −2.117 / (chờ) | 2/2 | 0.6716/0.6542/… | −0.031 | 0.6542 |

  `bg_mae` đổi ≤ 0.0002 ở mọi mức ⇒ nền bất biến (khớp test).
- **So sánh hiệu quả:** detail_transfer toàn mặt 0.6 trả giá cos_src **−0.119** (khung 0)
  để sửa jump; boundary_detail 0.6 trả giá **−0.017** cùng khung, và 0.3 ở khung 124
  trả giá **−0.0032** để đưa jump về −0.669. ⇒ boundary_detail là đòn bẩy seam
  **hiệu quả nhất** đo được tới nay, tách được phần lớn coupling seam↔identity.
- **Quyết định: GIỮ `boundary_detail` opt-in, mặc định 0.0.** Lý do theo đúng thứ tự
  ưu tiên của objective: cổng A (min cos_src ≥0.65) **đang chưa đạt** (baseline 0.6263);
  bật 0.6 đẩy min xuống 0.6019 — làm cổng A xấu thêm dù cổng B thật tốt hơn.
  Không đánh đổi A để lấy B khi A là ưu tiên. Chỉ bật mặc định khi có generator
  pose-robust (FaceDancer) nâng headroom danh tính, hoặc khi user chấp nhận đánh đổi.
- **Điều kiện bật lại (ghi rõ để tái lập):** đủ 5 khung cho jump âm ≥4/5 ở mức chọn,
  cos_src mean giảm ≤0.01 và min ≥0.60, bg_mae bất biến, kiểm thử phản biện không bác bỏ C5.
- **Trạng thái:** 3/5 khung đủ 4 mức; khung 376/500 đang chạy. Quyết định mặc định
  không đổi khi có thêm khung trừ khi bằng chứng mới vượt điều kiện trên.

### Cập nhật đủ 5 khung (`.tmp_gates/boundary_detail_ab.log`, EXIT=0)

| Mức | jump âm | jump mean | cos_src mean | cos_src min | cos_tgt max |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 2/5 | +0.1885 | 0.7152 | 0.6263 | 0.2924 |
| 0.3 | 3/5 | −0.2847 | 0.7089 | 0.6108 | 0.3025 |
| 0.6 | **5/5** | −0.6494 | 0.7031 | 0.6019 | 0.3100 |
| 1.0 | **5/5** | −1.5445 | 0.6945 | 0.5888 | 0.3179 |

Đối chiếu điều kiện bật của ADR-034: mức 0.6 đạt jump 5/5 và min ≥0.60 nhưng
mean giảm 0.0121 > 0.01; mức 0.3 đạt mean ≤0.01 nhưng jump 3/5 < 4/5.
**Không mức nào thỏa toàn bộ ⇒ giữ opt-in mặc định 0.0.** Quy tắc đã tự ràng buộc
và được tôn trọng, không nới ngưỡng để chốt.

## ADR-035 — Tiếp nhận phản biện kỹ thuật: jump KHÔNG đủ làm oracle; thêm seam_edge_gradient; bác boost-adaptive

Nguồn: biên bản kiểm tra oracle (read-only, EXIT=0). Kết luận từng giả thuyết:

| Claim | Kết luận phản biện | Hành động xử lý |
| --- | --- | --- |
| C1 oracle cũ confound | NOT_FALSIFIED (tái hiện sign-flip +20.431→−56.594 chỉ bằng texture lõi) | giữ kết luận confound |
| C2 jump là oracle đủ | **FALSIFIED** | sửa claim, thêm oracle mới + test counterexample |
| C3 mask diff>6 chấp nhận được | INCONCLUSIVE (mask phụ thuộc output; không lưu geometry) | ghi hạn chế; yêu cầu freeze mask khi đo lại |
| C4 frontier detail_transfer | NOT_FALSIFIED (trong 5 khung/3 mức) | giữ mặc định tắt |
| C5 boundary_detail tách coupling | INCONCLUSIVE (bất biến tương đối composite đầu vào, không phải ảnh gốc; bg_mae nhỏ ≠ bit-identity; chọn strength vẫn bám chính metric jump) | thêm test pixel-equality; không claim quá mức |

**Đính chính nhận định ban đầu:** "8/10 khung seam thật xấu hơn" **vượt bằng chứng** —
jump âm không chứng minh gián đoạn thật tăng (inject texture cách biên 2px
đổi jump 0→−1 dù pixel biên giữ nguyên). Số 2/10 vẫn đúng như đo, nhưng diễn giải
phải là "jump cải thiện ở 2/10", không phải "8 khung seam xấu".

**Counterexample — tái hiện được một phần:**
- Inject texture cách biên 2px: **tái hiện được** (`tests/test_seam_edge_gradient.py::test_advisor_counterexample_texture_two_px_inside_edge_invariant`): jump đổi, edge bất biến.
- Stripe cứng cho jump=0: **KHÔNG tái hiện** với 2 construction (step tại biên jump −9.0808; stripe 2px jump +9.0446). Ghi trung thực, không ép test xanh.
- **Blind spot mới của chính oracle mới:** contour width=1 nằm lọt trong stripe 2px
  (toàn 255) ⇒ edge ≈ 0; width=2 mới bắt được. ⇒ **không scalar band đơn lẻ nào đủ**;
  cổng B cần đo đa scale + review mù + ≥50 ca độc lập.

**Oracle mới:** `seam_edge_gradient(frame, mask, width=1)` = mean |Sobel| trên contour
(dilate−erode) của mask — đo gián đoạn TẠI biên, bất biến với texture lõi
(`test_core_texture_invariant`) và với texture cách biên 2px. Test
`tests/test_seam_edge_gradient.py` **6 passed**; cùng 3 file seam/boundary/neck
**22 passed** trước khi thêm test stripe, **6 passed** file edge sau sửa.

**Bác bỏ giả thuyết boost-adaptive (đủ 15 hàng, `.tmp_gates/boost_1080p_ab.log`, EXIT=0, 850.5s):**

| boost 1080p | jump âm | jump mean | cos_src mean | cos_src min | cos_tgt max | ms median |
| --- | --- | --- | --- | --- | --- | --- |
| 2 (256px) | 0/5 | +0.7416 | 0.5193 | 0.4424 | 0.2230 | 25604 |
| 3 (384px) | 0/5 | +0.6792 | 0.5036 | 0.4362 | 0.2136 | 49719 |
| 4 (512px) | 0/5 | +0.6564 | 0.5241 | 0.4245 | 0.2264 | 84391 |

Boost **không sửa jump** (0/5 mọi mức), identity không cải thiện đơn điệu
(boost3 mean tệ hơn boost2), giá thời gian 2–3.3×. ⇒ **boost-adaptive KHÔNG phải
đòn bẩy cho cổng B**, và ở 1080p nút thắt chính là **pose cúi + mặt chạm mép khung**
(cos ~0.44–0.57), không phải độ phân giải generator. Giữ boost 2 mặc định.

**Khuyến nghị cổng B (nhận làm tiêu chí đo lại):** validate oracle với
hard step / texture-only / feather transition; **freeze mask** giữa các treatment;
độ nhạy threshold/band + full feather support; pixel-equality trực tiếp trên vùng
nền/lõi cố định; rồi mới đánh giá setting đóng băng trên **≥50 ca độc lập + chuỗi
thật** (720p, 1080p, mặt clipped) kèm review biên mù và đo identity đồng thời.
**Jump âm đơn lẻ KHÔNG được tính là pass.**

## ADR-036 — Synergy combo: taper cộng tính với boundary_detail; boost3 TRIỆT TIÊU boundary_detail

Nguồn: `.tmp_gates/combo_synergy.py` → `.tmp_gates/combo_synergy.log` (**EXIT=0,
25/25 hàng, 755.2s**), `data/combo_synergy.json`. Preset nền: inswapper, TPS tắt,
color_alpha 0.92, micrograin BẬT.

**Bảng tổng hợp đủ 5 khung/preset:**

| Combo | jump âm | jump mean | cos_src mean | cos_src min | cos_tgt max | neck_mae mean | ms median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 2/5 | +0.1885 | 0.7152 | 0.6263 | 0.2924 | 0.53240 | 22890 |
| bd03 | 3/5 | −0.2847 | 0.7089 | 0.6108 | 0.3025 | 0.53182 | 19932 |
| bd03+taper | 3/5 | −0.2845 | 0.7088 | 0.6105 | 0.3030 | **0.45254** | 23441 |
| bd06+taper | **5/5** | −0.6492 | 0.7035 | 0.6018 | 0.3098 | 0.45206 | 21227 |
| boost3+bd03+taper | 2/5 | **+0.1558** | 0.7044 | **0.5925** | 0.3222 | 0.48176 | 42031 |

Số từng khung (3 khung đầu) giữ trong bảng dưới làm bằng chứng chi tiết.

| Khung | Combo | jump_delta | cos_src | neck_mae | ms |
| --- | --- | --- | --- | --- | --- |
| 0 | base | +0.892 | 0.7103 | 0.5384 | 24626 |
| 0 | bd03 | +0.352 | 0.7001 | 0.5384 | 19932 |
| 0 | bd03+taper | +0.351 | 0.6999 | **0.4741** | 25015 |
| 0 | bd06+taper | **−0.062** | 0.6946 | 0.4741 | 26716 |
| 0 | boost3+bd03+taper | +0.449 | **0.6371** | 0.4689 | 46956 |
| 124 | base | +0.176 | 0.6767 | 0.5424 | 22890 |
| 124 | bd03 | −0.669 | 0.6735 | 0.5427 | 27526 |
| 124 | bd03+taper | −0.669 | 0.6735 | **0.4759** | 24192 |
| 124 | bd06+taper | **−1.206** | 0.6643 | 0.4760 | 22304 |
| 124 | boost3+bd03+taper | −0.064 | 0.6711 | 0.4541 | 37655 |
| 252 | base | +0.345 | 0.6263 | 0.5116 | 17442 |
| 252 | bd03 | +0.162 | 0.6108 | 0.5116 | 19026 |
| 252 | bd03+taper | +0.162 | 0.6105 | **0.4144** | 18418 |
| 252 | bd06+taper | **−0.327** | 0.6018 | 0.4144 | 20360 |
| 252 | boost3+bd03+taper | +0.566 | **0.5925** | 0.4168 | 43328 |

**Kết luận synergy (3 khung đủ):**
1. **taper + boundary_detail = cộng tính, không can thiệp:** thêm taper vào bd03 giữ
   jump gần như nguyên (Δ≤0.0003) và cos_src Δ≤0.0003, nhưng neck_mae giảm
   0.064–0.097 (−12…−19%). Đúng dự đoán hai dải rời nhau. ⇒ combo **bd03+taper**
   là lựa chọn Pareto tốt nhất đo được: sửa seam thật + sửa spill cổ, giá identity
   chỉ từ boundary_detail.
2. **boost3 TRIỆT TIÊU boundary_detail (synergy âm):** so bd03+taper, boost3 làm jump
   xấu hơn ở cả 3 khung (+0.098 / +0.605 / +0.405) và cos_src giảm mạnh khung 0
   (−0.063) và 252 (−0.018), ms ~1.7–2.3×. ⇒ **không ghép boost3 vào combo**;
   củng cố ADR-035 bác boost-adaptive.
3. **bd06+taper** mua jump tốt nhất (âm cả 3 khung) nhưng trả giá cos_src thêm
   ~0.005–0.009 so bd03+taper và đẩy min xuống 0.6018 ⇒ vẫn không thỏa điều kiện
   bật của ADR-034 (min ≥0.60 borderline, mean giảm >0.01 so base).
4. `bg_mae` mọi combo ≤0.0220 (boost3 khung 0) — nền vẫn gần bất biến; combo boost3
   bg_mae 0.021993 cao hơn nhẹ ⇒ thêm lý do không chọn boost3.

**Quyết định:** giữ mặc định như ADR-034 (boundary_detail 0, neck_taper 0).
**Khuyến nghị preset ứng viên** khi user chấp nhận đánh đổi identity nhỏ:
`bd03+taper` (opt-in), KHÔNG boost3. Chờ đủ 25 hàng + seam-64 + oracle chuẩn hoá
trước khi nâng thành mặc định.

## ADR-037 — Kiểm tra chéo vòng 4: xác nhận counterexample, phát hiện boundary_detail có thể làm xấu texture đã khớp

Kiểm thử đối chứng từ nhánh song song đạt **11 passed, exit 0**.

1. **Counterexample stripe TÁI HIỆN ĐƯỢC trên fixture đối chứng:**
   ảnh phẳng và biên cứng 127 mức đều cho `jump = 0` (ring = inner_band = 254);
   thêm stripe cách biên 2px đổi jump sang **−64** trong khi oracle contour giữ **508**
   ở cả hai biến thể biên cứng và **0** ở phẳng. ⇒ claim C2-FALSIFIED
   đứng vững; việc không tái hiện ở ADR-035 là do **construction khác**, không
   phải phản biện sai. Đính chính ghi nhận tại đây.
2. **Bất biến exact-support của `_match_boundary_detail` được xác minh độc lập:**
   0/10.416 pixel nền và 0/2.548 pixel lõi đúng nghĩa không đổi; 860 pixel trong dải
   đổi. Khẳng định bất biến là **tương đối đầu vào helper**; compositor còn enhance/
   micrograin/glasses phía sau (đã nêu ở ADR-035/C5).
3. **Giới hạn MỚI của boundary_detail:** trên fixture texture **đã khớp**, bật helper
   làm MAE dải biên tăng **0 → 26.9860** — tức nó **thêm lệch** khi không có lệch để
   sửa. ⇒ không được bật vô điều kiện; hướng đúng là **áp dụng có điều kiện theo
   lệch đo được** (chỉ inject khi band mismatch vượt ngưỡng), hoặc giữ opt-in.
   Củng cố quyết định mặc định tắt và cảnh báo về rủi ro metric-tuning.
4. **Taper:** thay đổi seam score trung bình **+0.00205**, |Δ| max **0.01244** (53 khung)
   ⇒ hiệu ứng seam không đáng kể; hiệu ứng thật và nhất quán là **phục hồi pixel dải cổ**
   (−42.93% MAE). Nhất quán ADR-031/036.
5. **Tổng hợp đóng góp:** nhánh thử nghiệm song song thiết kế taper + đo 53 khung + probe
   oracle; nhánh chính chuẩn hóa preset identity chung, tích hợp taper/boundary_detail,
   bổ sung bộ test + ADR-030…036.

**Hệ quả cho preset:** `bd03+taper` chỉ nên là **ứng viên opt-in có điều kiện**;
trước khi nâng mặc định phải (a) đủ 25 hàng combo, (b) seam-64 với oracle chuẩn hoá,
(c) thêm cơ chế chỉ inject khi mismatch đo được vượt ngưỡng, (d) không phát sinh phản biện
mới ở vòng kiểm chứng. Chưa thỏa ⇒ giữ mặc định hiện hành.

## ADR-038 — Số ≥50 ca cổng B, benchmark cổng D, detector miền camera: seam 38/64 vẫn NOT MET, SSIM PASS 64/64, cổng D FAIL 1.12 FPS, cổng C FAIL vì confound miền camera

**Bối cảnh.** Thu thập kết quả từ 5 job đo đạc song song (21:22–21:28), KHÔNG điều chỉnh oracle hay ngưỡng nào để ép "xanh".

**1. Seam 64 ca — hai oracle song song, mask đóng băng trong cặp.**
Cấu hình: `inswapper`, `boost=2`, `nonrigid_align=False`, `color_alpha_override=0.92`;
16 donor × 4 target = **64 ca ảnh tĩnh**; mask proxy `diff>6` + close 5×5, **dùng
chung một mask cho cả swapped và original** (thoả yêu cầu C3 ở mức cặp).
Script `.tmp_gates/gate_b_seam_64.py`, log `.tmp_gates/gate_b_seam_64.log`,
artefact `data/gate_b_seam_64.json`, **EXIT=0**, 1856.9s.

| Chỉ số | Giá trị |
| --- | --- |
| `jump_delta < 0` (oracle đúng) | **38/64** (59.4%), median −0.1555, mean −0.1038 |
| `seam_rel_delta < 0` (oracle cũ) | 42/64, median −0.6923 |
| `ring_abs_delta < 0` | 39/64 |
| SSIM **toàn khung** (`_frame_ssim_gray(target, swapped)`) | min **0.9714**, **64/64 ≥ 0.97** |
| cos_src | median **0.7815**, min **0.6103** |
| cos_tgt | max **0.3813** |

⇒ Tiêu chí "seam cặp swapped vs original **luôn** thấp hơn có ý nghĩa": **FAIL**
(38/64 không phải "luôn"). Về SSIM: đây là **SSIM toàn khung** swapped-vs-original,
KHÔNG phải SSIM vùng nền — nó là **proxy bảo thủ** (vùng mặt đã đổi kéo điểm xuống),
nên 64/64 ≥0.97 củng cố nhưng **không thay** bằng chứng nền trực tiếp đã có
(`bg_ssim` 1080p ≥0.99998; LPIPS nền 0.0 ở 5/5 cặp).

**2. Parity giữa hai nhánh trên cùng 53 sample — pipeline tất định.**
Chạy lại độc lập trong cây chính (clip USB thật
503 khung, stride 4, 53 sample trùng tập đối chứng): mean **0.6461**, median **0.6473**,
min **0.5627**, std **0.0385**, cos_tgt max **0.3728** — **trùng khớp 4 chữ số** với
baseline khôi phục ở nhánh thử nghiệm ⇒ số liệu tất định giữa hai nhánh. Trên chính 53 khung đó oracle CŨ báo **53/53** seam thấp hơn
(median −1.89455) trong khi oracle đúng ở tập 64 ca chỉ **38/64** ⇒ minh chứng định
lượng ở quy mô lớn cho confound đã ghi ở ADR-033: oracle cũ thổi phồng "53/53".

**3. Cổng D — số thật kèm caveat contention.** `bench_gpu_swap.py`, 60 khung 1280×720
end-to-end (detect + swap + composite + ArcFace), ort 1.26.0:

| Provider | mean | p50 | p95 | FPS | EXIT |
| --- | --- | --- | --- | --- | --- |
| CUDA (EP thật, `['CUDAExecutionProvider','CPUExecutionProvider']`) | **904.65ms** | 896.03 | **1057.41** | **1.12** | 0 |
| CPU | 18478.58ms | 19105.62 | 25370.68 | 0.05 | 0 |

- **Caveat (bắt buộc khi trích dẫn):** bench CPU chạy 21:07→21:25:52 **chồng lấn**
  gate-64 (đến 21:22:27) và clip-53 (đến 21:24:40) ⇒ số CPU là cận trên bi quan,
  **không dùng làm số công bố**. Bench CUDA chạy 21:26:42→21:27:36, chồng lấn
  camera-domain eval (67.3s) ⇒ kết luận FAIL vững (chênh 22× so với 25 FPS không thể
  do một job CPU gây ra) nhưng **số tuyệt đối cần chạy lại lúc máy rỗi**.
- **Nguyên nhân thật (đính chính bằng profile, KHÔNG suy đoán):** vùng đếm thời gian
  của bench **chỉ gồm `sw.swap()`** — ArcFace đo lường chạy NGOÀI vùng đếm (8 khung sau
  khi bench xong), nên phát biểu "ArcFace per-frame chiếm phần lớn" là **SAI và bị rút
  lại** (xem ADR-039). Profile 1 khung 720p lúc máy rỗi (532ms,
  `.tmp_gates/profile_swap_stages.log`, EXIT=0) cho phân bổ: **ONNX `Session.run`
  293ms ≈ 55%** — inswapper **4 lần/khung = 206ms** vì `boost=2` dùng sub-pixel tiling
  2×2 (`_run_generator`, neural_swap.py:1680), XSeg mask 95ms, BiSeNet 55ms, FAN68 32ms;
  **composite 167ms ≈ 31%** (GaussianBlur 12 lần 44ms, local shading 34ms, Laplacian
  blend 33ms, argmax 22ms); **detect YuNet 27ms ≈ 5%**. ⇒ đòn bẩy cổng D theo thứ tự
  bằng chứng: (a) giảm số inference/khung (boost=1 cho đường live), (b) cache/gộp hai mô
  hình mask như đường realtime đã làm (`mask_every`), (c) composite ROI.
- Warning `Could not locate nvrtc64_120_0.dll` vẫn được ORT in ra nhưng EP CUDA vẫn
  đứng đầu và cổng fail-closed pass ⇒ warning không chặn (nhất quán ADR-032).

**4. Test perf lúc máy rỗi: PASS ⇒ fail 2322ms trước đó là contention, không phải hồi quy.**
`pytest tests/test_realtime_swap.py::test_realtime_is_fast_and_keeps_identity -q` →
`1 passed in 13.36s`, `EXIT=0` (`.tmp_gates/perf_test_idle.txt`). Tiêu chí "không hồi
quy khi máy rỗi" chuyển PENDING → **PASS** cho test realtime hiện hành.

**5. Cổng C trên miền camera tự dựng: FAIL toàn bộ, và lý do là confound miền.**
`camera_domain_eval.py`, n=**137** (74 real / 63 fake), 3 cluster, 67.3s, EXIT=0:

| Chỉ số | Số | Ngưỡng | Verdict |
| --- | --- | --- | --- |
| AUC | **0.6085** (CI95 cluster 0.000–0.7148) | ≥0.90 | FAIL |
| AP | 0.5059 (CI95 0.5059–0.841) | ≥0.88 | FAIL |
| TPR@1%FPR | **0.0** | ≥0.60 | FAIL |
| EER | 0.4189 | ≤0.10 | FAIL |
| ECE (chưa calibrate) | 0.4212 | ≤0.05 | FAIL |

- **Phát hiện mới, quyết định cách đọc số:** điểm trung bình của `real_usb1080` là
  **0.4583** (max 0.5319) — **cao hơn** fake `hyperswap_rt` **0.0946** (max 0.1977),
  trong khi `real_usb720` chỉ 0.0694. ⇒ detector đang phản ứng với **miền camera /
  độ phân giải**, không phải với dấu vết manipulasi. CI95 theo cluster chứa 0.5 ⇒
  ở mức cluster không phân biệt được với ngẫu nhiên. Đây là confound miền, không phải
  "detector yếu một chút"; KHÔNG được diễn giải thành "AUC 0.61 trên deepfake tự sinh".
- `fake_inswapper` **open_failed** (`moov atom not found`): mp4 của job 126 khung bị
  dừng giữa chừng nên không đọc được ⇒ chỉ còn 3 cluster, CI rộng hơn. Ghi nhận như
  hệ quả thật của việc dừng job (đã thay bằng bản 53 sample ở mục 2).
- Vẫn **không** đóng cổng C bằng số này: cần Celeb-DF/DFDC/WildDeepfake có license
  và ≥299 video cho cổng E (blocker quyền user).

**6. Kiểm chứng vòng 4 trên nhánh thử nghiệm hoàn tất cả 4 bước:**
taper giảm MAE dải cổ trên **77 cặp khung** — seg1 **−42.93%**, seg2 **−44.74%**
(CPU rerun đúng samples 53–76, 14m30s), cos_src giảm nhẹ ở cả hai segment; tái hiện độc lập
biên cứng cho `jump = 0` (xác nhận C2-FALSIFIED, khớp ADR-035/037);
rà soát mã nguồn: `boundary_detail` bảo toàn nền+lõi, **tăng** lỗi trên dải texture đã
khớp (ủng hộ mặc định tắt), 11 test focused pass.

**Quyết định.**
- Cổng B: seam **NOT MET** với bằng chứng ≥50 ca (38/64); SSIM nền **PASS** dựa trên
  bằng chứng nền trực tiếp (bg_ssim ≥0.99998; LPIPS nền 0.0), được củng cố thêm bởi
  SSIM toàn khung 64/64 ≥0.97 (min 0.9714) — ghi rõ đó là proxy, không phải SSIM nền.
- Cổng D: **FAIL**, công bố số thật 1.12 FPS CUDA / p95 1057.41ms kèm cấu hình
  (RTX 3060, ort 1.26.0, 1280×720, end-to-end) và caveat contention; "không hồi quy
  khi rỗi" **PASS**.
- Cổng C: **FAIL** + ghi rõ confound miền camera; cổng E **BLOCKED** quyền user.
- KHÔNG nâng `boundary_detail` / `neck_taper` lên mặc định; giữ nguyên preset hiện hành.

**Thứ tự ưu tiên kế tiếp (theo bằng chứng, không theo cảm tính).**
1. Tối ưu đường composite ROI + tách ArcFace khỏi đường live → tấn công thẳng 900ms/khung (cổng D).
2. Chuẩn hoá oracle seam (đa scale, freeze mask xuyên treatment, pixel-equality
   trên vùng cố định, ≥50 ca **chuỗi thật** kèm review biên có blinding) rồi mới xét lại preset.
3. `boundary_detail` có điều kiện (chỉ inject khi mismatch đo được vượt ngưỡng) — vì
   ADR-037 chứng minh nó làm xấu dải đã khớp.
4. Chờ user: HF gated generator FaceDancer; agreement WildDeepfake/FF++/DFDC cho C/E.

## ADR-039 — Số cổng D công bố phải là số đo lúc máy rỗi: 1.87 FPS CUDA; profile bác chẩn đoán "compositor/ArcFace"

**Bối cảnh.** ADR-038 công bố 1.12 FPS CUDA nhưng bản thân số đó đo lúc chồng lấn một
job CPU (camera-domain eval). Nguyên tắc "không công bố số timing
đo dưới tải" phải áp dụng thống nhất cho mọi lượt đo hiệu năng.

**1. Đo lại lúc máy rỗi (không job song song).** `bench_gpu_swap.py --provider cuda
--frames 60`, 1280×720, ort 1.26.0, `provider_actual=['CUDAExecutionProvider',
'CPUExecutionProvider']`, `.tmp_gates/bench_cuda_idle.log`, **CUDA_IDLE_EXIT=0**,
wall 32.95s:

| mean | p50 | p95 | min | max | FPS | cos_src (8 khung) |
| --- | --- | --- | --- | --- | --- | --- |
| **549.13ms** | 535.98 | **632.95** | 474.31 | 690.28 | **1.87** (wall 1.82) | mean 0.692 / min 0.5625 |

⇒ Số dưới tải 904.65ms/1.12 FPS **cao hơn 1.65×** và bị loại khỏi vai trò số công bố.
**Cổng D: FAIL, thiếu 13.4×** so với 25 FPS (40ms/khung). Số công bố: **1.87 FPS,
p95 632.95ms, RTX 3060, 1280×720, onnxruntime 1.26.0, inswapper boost=2**.

**2. CUDA EP có tác dụng thật: nhanh hơn CPU **10.0×** khi so idle-vs-idle.**
Bench CPU EP **lúc máy rỗi** (`bench_gpu_swap.py --provider cpu --frames 24`,
`.tmp_gates/bench_cpu_idle.log`, **CPU_IDLE_EXIT=0**, wall 131.97s): mean **5498.75ms**,
p50 5284.33, **p95 6394.61**, min 5010.55, max 6631.40 → **0.19 FPS**.
So với CUDA idle 549.13ms ⇒ **tỉ lệ 10.0×**. Các số CPU khác **không dùng để suy ra tỉ
lệ**: 18478.58ms (bench CPU dưới tải, ADR-038) và 22.8s/khung (clip-53, có decode + đo
identity + chạy song song gate-64) đều là số nhiễu tải. Kết luận "đổi EP không cứu cổng
D" ở ADR-038 vẫn **đúng** theo nghĩa 1.87 FPS ≪ 25 FPS, nhưng không được hiểu là "GPU
vô ích": không có GPU thì đường này chậm hơn đúng một bậc độ lớn (10×).

**3. ĐÍNH CHÍNH chẩn đoán bằng profile (không suy đoán).** Vùng đếm thời gian của bench
**chỉ gồm `sw.swap()`**; ArcFace đo lường chạy NGOÀI vùng đếm (8 khung, sau bench). Vậy
phát biểu "ArcFace per-frame chiếm phần lớn ~900ms" trong ADR-038 là **SAI — rút lại**.
Profile lúc máy rỗi (`profile_swap_stages.py` → `.tmp_gates/profile_swap_stages.log`,
**EXIT=0**, 1 khung 720p, 532.32ms có overhead cProfile — chỉ dùng đọc tỉ lệ):

| Công đoạn | Thời gian | Tỉ lệ |
| --- | --- | --- |
| ONNX `Session.run` — **7 lần/khung** | **293ms** | **55%** |
| ├ inswapper **4 lần** (boost=2 → sub-pixel tiling 2×2, `_run_generator` dòng 1680) | 206ms | 39% |
| ├ XSeg mask (`_parse_xseg_layer`) | 95ms | 18% |
| ├ BiSeNet mask (`predict_bisenet_classes`) | 55ms | 10% |
| └ FAN68 landmark (`refine_landmarks_68`) | 32ms | 6% |
| Composite (`_finish_swap_composite`) | 167ms | 31% |
| ├ GaussianBlur 12 lần | 44ms | 8% |
| ├ `_match_local_shading` | 34ms | 6% |
| ├ Laplacian blend toàn khung | 33ms | 6% |
| └ argmax / astype | 43ms | 8% |
| Detect YuNet (`FaceDetectorYN.detect`) | 27ms | 5% |
| warpAffine 5 lần + color/glasses rim | ~21ms | 4% |

(Tỉ lệ cộng vượt 100% vì các mục con nằm trong cumtime của mục cha; số neo là
**tottime của `Session.run` = 293ms/530ms**.)

**Nguyên nhân thật của cổng D: số lần suy luận mỗi khung (7 lần), không phải composite
và không phải ArcFace.** 4 lần generator là **thiết kế có chủ đích** (pixel-boost
kiểu FaceFusion để tăng độ phân giải hiệu dụng), không phải code trùng lặp.

**4. Đòn bẩy xếp theo bằng chứng — mỗi đòn phải đo lại cổng A/B trước khi nhận.**
1. `boost=1` cho đường live: 1 inference thay vì 4 ⇒ kỳ vọng tiết kiệm ~150ms/khung
   (27%); **rủi ro cổng A** vì boost ảnh hưởng cos_src (ADR-035 đã đo boost 2 vs 3, chưa
   đo boost 1 trên cùng tập 64 ca) ⇒ phải đo 64 ca trước khi đổi mặc định.
2. Cache/gộp mask: XSeg+BiSeNet = 150ms/khung (28%). Đường realtime **đã có** cơ chế
   `mask_every` + `_translate_mask` bù chuyển động ⇒ mang sang đường eval, hoặc chứng
   minh một mô hình mask là đủ (phải đo lại halo/seam).
3. Composite ROI: GaussianBlur + Laplacian đang chạy toàn khung 720p (~77ms, 14%);
   giới hạn vào ROI quanh mặt, phải giữ bất biến "nền bit-identical" đã có test.
4. Nếu làm cả ba đòn theo tỉ lệ đo được, trần lý thuyết là ~549ms → ~200ms/khung
   (**~5 FPS**) ⇒ **vẫn không đạt 25 FPS**. Muốn đạt 25 FPS phải đổi kiến trúc
   (generator nhẹ hơn/one-pass, mask một lần, pipeline GPU hoá toàn phần) — ghi nhận
   là khoảng cách thật, không hứa.

**5. Hai phép đo phụ đã về đích (không thay số công bố ở mục 1).**
- Bench CPU EP idle: mean 5498.75ms / p95 6394.61 → 0.19 FPS, EXIT=0 (dùng cho tỉ lệ 10.0×).
- Profile 6 khung (`PROF_N=6`, `.tmp_gates/profile_swap_stages6.log`, EXIT=0):
  mean **1457.76ms**/khung, tức **cProfile thổi phồng tuyệt đối tới 2.7×** so với bench
  không profiler (549ms). ⇒ **chỉ dùng profile để đọc TỈ LỆ giữa các công đoạn**, tuyệt
  đối không trích dẫn ms của profile như số hiệu năng. Bảng tỉ lệ ở mục 3 lấy từ bản
  1 khung (532ms) và nhất quán với bản 6 khung về thứ tự độ lớn các nhóm hàm.
- Ghi chú kỹ thuật: bản profile 1 khung đầu tiên chỉ đo **1 khung** do lỗi lấy mẫu trong
  script (`if len(frames) % 8 == 0` không bao giờ đúng sau lần append đầu); đã sửa thành
  đếm theo chỉ số khung đọc được. Số 1 khung vẫn hợp lệ vì bench 60 khung không profiler
  mới là số công bố.

**Quyết định.** Công bố cổng D = **FAIL 1.87 FPS (p95 632.95ms)** kèm cấu hình; rút lại
chẩn đoán compositor/ArcFace; chốt nguyên nhân là 7 lần suy luận/khung; chưa đổi mặc định
boost hay mask vì thiếu số cổng A/B cho boost=1 và cho mask-cache. Không commit/push.

---

## ADR-040: Khắc phục gốc rễ lệch mặt/kính (ARC128_DST, XSeg glasses cutout, alignment_gate, ROI compositing, adaptive boundary detail)

**Ngày:** 2026-12-06 | **Trạng thái:** Đã triển khai & kiểm chứng trên GPU + clip thật

**Ngữ cảnh:** Ảnh/video thực tế khi đeo kính trong suốt và biểu cảm mạnh cho thấy
gắn mặt bị lệch khóe miệng phải, không swap được hai mắt sau tròng kính (`cos_src`
chỉ `0.6548`), có viền mờ quanh gọng kính và tốc độ 720p chậm (~3.5 FPS).

**Phát hiện gốc rễ (bằng chứng mã nguồn + A/B GPU):**
1. **`ARC128_DST[4, 1]` sai tọa độ**: ghi `0.73734470` thay vì `0.72034453` (`92.2041/128.0`),
   lệch +2.18 px ở khóe miệng phải trên khung 128×128. Sửa khớp chính xác với
   `ARC_DST + [8.0, 0.0]`. A/B 64 ca tĩnh: `reproj_med` giảm `1.898 -> 1.499 px`,
   `seam_edge_gradient` median `-0.3876 -> -0.6712`.
2. **XSeg xóa luôn mắt sau tròng kính trong suốt**: `_parse_xseg_layer` dự đoán `0.0`
   cho cả mắt lẫn gọng/tròng kính, làm `preserve_glasses` chặn swap luôn vùng mắt.
   Bổ sung `_extract_glasses_rim_512()` (morphological black-hat `(gray512 < 115) | (bh > 18)`)
   và `_clear_glasses_region_mask()` (convex hull theo component khi luminance tròng `>= 45.0`)
   để khôi phục mask vùng mắt sau kính trong suốt nhưng giữ nguyên che khuất khi đeo kính râm tối.
3. **`NeuralFaceSwapper.swap(alignment_gate=True)`**: dùng `_compute_gated_matrix()` chuẩn hóa
   sai số tái chiếu theo `boost` (`err_norm`) và điền `alignment_matrix` vào metadata.
4. **CUDA DLL loading & ROI Compositing**: `_session_providers()` thêm `_cuda_dll_dirs()` (`torch/lib`)
   vào đầu `PATH` trước `ort.preload_dlls()` (hết cảnh báo `nvrtc64_120_0.dll`, `Providers: CUDA_OK`).
   `_warp_crop_roi_bounds()` giới hạn warp/blend vào vùng ROI chặt, giữ nguyên bit-identical
   mọi pixel ngoài mặt (`test_finish_swap_composite_preserves_outside_roi_bit_identical`).
5. **`_match_boundary_detail()` thích nghi năng lượng**: vùng `0.88 <= ratio <= 1.15` giữ nguyên
   (no-op), chỉ bù HP khi `< 0.88` và giảm dư nhiễu khi `> 1.15`. Presets mặc định cho danh tính
   (`swap_goals.py`, `video_deepfake_demo.py`): `neck_taper=2.5`, `boundary_detail=0.5`,
   `alignment_gate=True`.

**Kết quả thực nghiệm (RTX 3060 6GB):**
- Clip 20 khung trước vs sau fix kính: `cos_src_med` `0.6548 -> 0.8210`, `cos_src_min` `0.5691 -> 0.7762`.
- Benchmark 64 ca (`base_b2` vs `cand_b2_bd05_nt25`): `jump_neg` `46/64 -> 48/64`, `jump_med`
  `-0.9594 -> -0.9003`, `cos_src_med=0.8054`.
- Clip thật 720p `clip_swap_fixed_p02.mp4` (`portrait_02.jpg`, 160 khung): `cos_src_med=0.8452`
  (trước `0.6473`), `min=0.8327` (trước `0.5627`), `std=0.0089` (trước `0.0385`),
  `cos_tgt_max=0.2010` (trước `0.3728`). Clip trung tính `clip_swap_fixed_neutral.mp4`:
  `cos_src_med=0.7892`, `min=0.7687`, `std=0.0130`.
- Realtime 720p (60 khung, RTX 3060 rỗi) sau khi thêm lựa chọn `inswapper`/`boost=1`/`use_xseg=False`,
  O(1) bbox-slice `gate_mask`, và ROI pyramid blend: `realtime_inswapper_b1` đạt **6.72 FPS** (`ms_p50=148.88`,
  `cos_src_med=0.8589`), `realtime_hyperswap_b1` đạt **4.99 FPS** (`cos_src_med=0.7826`) — nhanh gấp ~1.9×
  so với `3.51 FPS` trước đây, nhưng chưa đạt cổng D 25 FPS (giới hạn phần cứng 6GB + CPU/ORT roundtrip).

---

## ADR-041: Sửa `sbi_crop` aspect ratio, kiểm chứng `deepfake_sbi` NPR+camera-aug và giữ nguyên model pin `sbi_b0_256`

**Ngày:** 2026-12-06 | **Trạng thái:** Đã kiểm chứng — TỪ CHỐI promote `sbi_b0_npr_cam`

**Ngữ cảnh:** Detector `deepfake_sbi` trả điểm thấp trên video camera thật (`real_usb1080`) và trên clip swap đã blend sạch; ngoài ra `tests/test_deepfake_metrics.py` crash khi collection ở `.venv` vì thiếu `sklearn`.

**Thay đổi kỹ thuật:**
1. **`src/imageguard/forensics/ml/sbi_crop.py`**: bổ sung `cv2.BORDER_REPLICATE` padding khi `box + CROP_MARGIN` chạm biên ảnh (tránh co dãn tỉ lệ khuôn mặt ở cạnh khung).
2. **`tests/test_deepfake_metrics.py`**: bọc import `sklearn.metrics` bằng `_NEED_SKLEARN` skip marker để `.venv` không crash collection, đồng thời vẫn chạy kiểm chứng 8 ca đối chiếu trực tiếp `sklearn.metrics` bằng `C:\ImageGuard_GPU\venv`.
3. **`scripts/train_sbi_detector.py` & `scripts/eval_sbi_detector.py`**: bổ sung `camera_aug` nhẹ (JPEG 50–95, GaussianBlur 3×3 `p=0.2`, GaussNoise), calibration nhiệt độ trên val set (`fit_temperature`), và fix `_read()` trả `None` khi thiếu file ở `eval_sbi_detector.py`.

**Thử nghiệm & Promotion Gate:**
- Huấn luyện `sbi_b0_npr_cam` (6 kênh RGB+NPR, 2500 bước, **chỉ trên train split** `data/sbi_real`, zero leakage): `final_val_auc=0.9939`, `val_ece` `0.0313 -> 0.0253`, ONNX parity `max_abs_diff=1.2e-05`.
- Đánh giá đa miền (`sbi_b0_256` hiện tại vs `sbi_b0_npr_cam`):
  - `data/sbi_bench` (100 target): cải thiện `jpg70` (`AUC 0.6399 vs 0.6177`) và `hyperswap` (`0.7016 vs 0.6788`), nhưng **tụt** trên `goc` (`0.6522 vs 0.7153`) và `inswapper` (`0.6334 vs 0.6557`).
  - `SDFVD` (8 video): `video_AUC` cùng `0.6875`, `frame_AUC` giảm `0.7256 -> 0.7023`.
  - `CAMERA_CLIPS` (7 video: 4 thật vs 3 swap mượt): `sbi_b0_256` `frame_AUC=0.5239` / `video_AUC=0.4167`; `sbi_b0_npr_cam` **tụt mạnh** `frame_AUC=0.3669` / `video_AUC=0.1667`.

**Quyết định:** Theo quy tắc Promotion Gate, **không promote** `sbi_b0_npr_cam`; giữ nguyên pin `models/deepfake_sbi_efficientnet_b0.onnx` (`sbi_b0_256`). Cổng C (cross-dataset) và Cổng E (>=299 video FF++/WildDeepfake/DFDC) vẫn bị **chặn bởi giấy phép dataset ngoài** — không có bộ dataset video chính thức thì mọi model chỉ train trên CelebA-HQ SBI khó tổng quát hóa sang swap mượt miền camera thật.

---

## ADR-042: Tích hợp FaceDancer (TF2.10 → ONNX CUDA) & đo thật biên 3 engine cho Cổng A / Cổng D

**Ngày:** 2026-12-06 | **Trạng thái:** Đã tích hợp & kiểm chứng — giữ `InSwapper` mặc định cho mục tiêu danh tính

**Ngữ cảnh:** Sau khi người dùng chấp nhận điều khoản `CC BY-NC-SA 4.0` trên HuggingFace cho `felixrosberg/FaceDancer`, thực hiện trọn vẹn kế hoạch [FACEDANCER_INTEGRATION_PLAN.md](research/FACEDANCER_INTEGRATION_PLAN.md) để kiểm chứng xem FaceDancer (WACV 2023) có đóng được Cổng A (`cos_src` median ≥0.75, min ≥0.65, `cos_tgt` ≤0.10) hay không.

**Triển khai kỹ thuật:**
1. **Môi trường chuyển đổi cô lập**: tạo `C:\ImageGuard_FaceDancer\venv` (Python 3.10.20, `tensorflow==2.10.1`, `tensorflow-addons==0.19.0`, `tf2onnx==1.14.0`, `onnx==1.12.0`) — không đụng `.venv` chính hay `C:\ImageGuard_GPU\venv`.
2. **Tải & xác thực trọng số (CC BY-NC-SA 4.0, không commit)**:
   - `models/facedancer/FaceDancer_config_c_HQ.h5` (`90,198,920` bytes, `sha256=f7a420e1d9ae629f9911c8dbb8b771f614bd9321adca82bd80be27f81bba0c5e`) → export `models/facedancer_c_hq.onnx` (`89,952,460` bytes, `sha256=05e6ace697492224333030e966ff93683cee8df63ae2e57f20e32e4cc70bc8d6`).
   - `models/facedancer/ArcFace-Res50.h5` (`161,829,544` bytes, `sha256=4ea35770ad853b959d1a572d9fd4f4c1c3fbac61e5eb9a22994d0aa2898f5a57`) → export `models/facedancer_arcface_r50.onnx` (`161,117,420` bytes, `sha256=e0912ca2b5faa9c7854fa5a6a1e60e6851310f7920408ba692739e2bee64abb9`).
   - Parity ONNX vs TF2.10: CPU `max_abs=1.31e-06` (`FaceDancer`), `5.72e-06` (`ArcFace`); CUDA RTX 3060 `mean_abs=4.76e-05` (`60.18 ms/khung` suy luận thuần generator).
3. **Bridge không phụ thuộc TensorFlow lúc chạy**: bổ sung `model="facedancer"` trong `NeuralFaceSwapper` và `RealtimeFaceSwapper` (`ARC_DST * (256/112)`, I/O NHWC RGB `[-1, 1]`, raw `ArcFace-Res50` embedding — đã kiểm chứng A/B không L2-normalize khớp chuẩn upstream `swap_func.py`).

**Kết quả đo thật trên RTX 3060 6GB (64 ca Cổng A + 60 khung 720p):**
- **Cổng A (64 ca, `.tmp_gates/gate_a_facedancer.json`)**: `cos_src_median=0.3295`, `min=0.0862`, `max=0.5420`, `n_cos_ge_065=0/64`; `cos_tgt_median=0.2849`, `max=0.5760` ⇒ **FAIL Cổng A**.
- **Seam & nền (64 ca)**: `ssim_min=0.9781` (**64/64 ≥ 0.97**), `seam_delta_median=-2.4124` (**52/64 mượt hơn ảnh gốc** — mượt nhất trong 3 engine).
- **Realtime 720p (60 khung, `RealtimeFaceSwapper(model="facedancer", boost=1)`)**: `ms_mean=265.43`, `ms_p50=212.98`, `ms_p95=484.70` (**`4.70 FPS`**), `cos_src_med=0.3455`, `cos_tgt_max=0.3183`.
- **Đối chiếu trực quan 3 engine (`data/compare_3engines_p02.png`)**: FaceDancer giữ biểu cảm miệng khép, gọng kính và đường biên tốt nhất, nhưng chuyển đổi danh tính yếu hơn hẳn `InSwapper` (`cos_src=0.84–0.86`) và `HyperSwap` (`cos_src=0.74–0.76`).

**Quyết định:** Giữ `model="facedancer"` như engine tùy chọn thứ 3 (dùng trực tiếp qua ONNX Runtime CUDA/CPU, không cần TensorFlow lúc chạy) phục vụ kịch bản ưu tiên bảo toàn biểu cảm/biên mượt, nhưng **không thay thế `InSwapper` ở preset `identity`**. Kết luận biên 3 engine được xác nhận thực nghiệm: chưa có engine nguồn mở nào trong 3 engine đóng đồng thời cả `cos_src ≥ 0.75` và `cos_tgt ≤ 0.10` trên miền camera thật.

---

## ADR-043: Nâng độ thật khuôn mặt (`enhance_blend=0.45`, khôi phục gọng kính & vi nhiễu SAU GFPGAN)

**Ngày:** 2026-12-06 | **Trạng thái:** Đã triển khai & kiểm chứng trên clip 160 khung với ảnh người thật (`portrait_p15.jpg`)

**Ngữ cảnh:** Ảnh đối chiếu cũ dùng mẫu nữ trang điểm đậm + cười hở răng (`portrait_02.jpg`) ghép lên nam đeo kính và chạy `enhance=False`, khiến mắt/môi hơi mềm ở độ phân giải 128→256 và tạo cảm giác không tự nhiên. Ngoài ra trong `_finish_swap_composite()`, `enhance_face()` trước đây chạy **sau** `preserve_glasses` và `micrograin` với `blend=0.65` cố định, làm GFPGAN xóa hạt cảm biến webcam và làm nhòe gọng kính đã khôi phục.

**Thay đổi kỹ thuật:**
1. Thêm tham số `enhance_blend: float = 0.45` vào `NeuralFaceSwapper.swap()` và `_finish_swap_composite()` (giữ sắc nét mắt/lông mày/môi mà không bị mịn nhựa như `0.65`).
2. Đổi thứ tự trong `_finish_swap_composite()`: chạy `enhance_face()` trước, sau đó mới áp `micrograin` và `preserve_glasses` (`rim_mask`) lên vùng ROI kết quả (`test_preserve_glasses_runs_after_enhance_face`).

**Kết quả kiểm chứng (`data/clip_swap_real_asian_male.mp4` + `data/compare_real_asian_male.png`):**
- Ảnh người thật nam châu Á `portrait_p15.jpg` ghép lên 160 khung video thật 720p (`InSwapper boost=2`, `enhance=True`, `enhance_blend=0.45`, `color_alpha_override=0.96`): `cos_src_med=0.8322`, `cos_src_min=0.8052`, `cos_src_std=0.0116`, `cos_tgt_max=0.3113`.
- Kiểm tra trực quan 4 mốc biểu cảm (`f=0, 25, 80, 140`): miệng khép/mở tự nhiên, hai mắt sắc nét sau kính, gọng kính không nhòe, tông da mặt–cổ khớp và có hạt cảm biến đồng nhất với webcam.

---

## ADR-044: ROI compositing cho `enhance_face`, tối ưu `RealtimeFaceSwapper` và tích hợp đủ 3 engine vào Live Demo UI

**Ngày:** 2026-12-06 | **Trạng thái:** Đã triển khai & kiểm chứng (`112 passed`)

**Thay đổi kỹ thuật:**
1. **`enhance_face()` ROI bit-identical ([neural_swap.py](file:///d:/ImageGuard_Forensics/src/imageguard/evaluation/neural_swap.py))**: chuyển `warpAffine` và `_laplacian_pyramid_blend` trong `enhance_face()` từ toàn khung sang vùng ROI chặt qua `_warp_crop_roi_bounds()` — bảo toàn bit-identical mọi pixel ngoài mặt ngay cả khi bật `enhance=True` (`test_enhance_face_preserves_outside_roi_bit_identical`). Bổ sung `target_lab_stats` tùy chọn vào `NeuralFaceSwapper.swap()`.
2. **Tối ưu `RealtimeFaceSwapper` ([realtime_swap.py](file:///d:/ImageGuard_Forensics/src/imageguard/evaluation/realtime_swap.py))**: nâng `mask_every=8` (vẫn làm mới tức thì khi `jumped`) và hạ pyramid ROI xuống `levels=2`. Đo thực nghiệm trên RTX 3060 Laptop GPU (60 khung 720p, `portrait_p15.jpg`):
   - `FaceDancer`: **`5.80 FPS`** (`p50=172.50 ms`, tăng +23% so với `4.70 FPS`), `cos_src_med=0.5207`.
   - `HyperSwap`: **`4.69 FPS`** (`p50=213.03 ms`), `cos_src_med=0.7702`.
   - `InSwapper`: **`2.84 FPS`** (`p50=351.50 ms`, nguyên nhân gốc: model FP32 554 MB tốn `194.5 ms` suy luận CUDA thuần trên RTX 3060 Laptop), **`cos_src_med=0.8658`**.
3. **Đồng bộ Live Demo UI & Video Pipeline ([live_demo_dialog.py](file:///d:/ImageGuard_Forensics/src/imageguard/ui/widgets/live_demo_dialog.py), [swap_goals.py](file:///d:/ImageGuard_Forensics/src/imageguard/evaluation/swap_goals.py), [video_deepfake_demo.py](file:///d:/ImageGuard_Forensics/src/imageguard/evaluation/video_deepfake_demo.py))**:
   - Bổ sung preset `expression` (`FaceDancer-256`) vào `SWAP_PRESETS` và dropdown `Engine:` trong Live Demo Studio (tự hiển thị khi có `facedancer_c_hq.onnx`).
   - Nâng cấp đường chụp đơn khung F5 Face-Swap và `_swap_single_video_frame` dùng đồng nhất `nonrigid_align=False`, `color_alpha_override=0.96`, `alignment_gate=True`, `neck_taper=2.5`, `boundary_detail=0.5`, và `enhance_blend=0.45` (tự bật GFPGAN trên F5 khi có model).

---

## ADR-045: Kiểm toán toàn diện hệ thống nhận diện, gom nguồn chân lý căn chỉnh & tham số ghép mặt, dọn 168 file thừa

**Ngày:** 2026-12-06 | **Trạng thái:** Đã triển khai & kiểm chứng

**Phát hiện từ rà soát toàn diện cả 2 nhánh (ghép ảnh + 7 bộ nhận diện pháp y):**
1. **Lỗi tọa độ `_ARC_REF_512[4, 1]` ở `deepfake_physics.py`**: còn sót typo `0.73734470` (lệch +5.44 px ở khóe miệng phải khi căn BiSeNet/FFT 512px) và warp `cls512` ra toàn khung ảnh gốc rồi mới cắt ROI `[y0:y1, x0:x1]`. Đã sửa về `0.72034453` và đổi sang ROI warp trực tiếp (`test_arc_ref_512_matches_arc128_dst_without_mouth_skew`).
2. **Gom 100% phép căn chỉnh 5 mốc về bộ giải xác định `umeyama_similarity()`**: thay toàn bộ 6 chỗ dùng `cv2.estimateAffinePartial2D(..., RANSAC/LMEDS)` không ổn định ở `deepfake_physics.py`, `deepfake_genconvit.py`, `deepfake_screen_coc.py`, `video/scan.py` (loại bỏ rung RANSAC giả trong đo shimmer liên khung), `neural_swap.py`, và `face_swap_demo.py` (`test_detector_landmark_alignment_is_deterministic_and_rejects_degenerate`).
3. **Gom nguồn chân lý tham số ghép mặt (`DEFAULT_NEURAL_SWAP_KWARGS`)**: đưa toàn bộ tham số độ thật cao (`nonrigid_align=False`, `color_alpha_override=0.96`, `alignment_gate=True`, `neck_taper=2.5`, `boundary_detail=0.5`, `enhance_blend=0.45`) về một dict duy nhất trong `swap_goals.py`, dùng chung cho `swap_for_identity()`, `video_deepfake_demo.py` và `live_demo_dialog.py`.
4. **Thực trạng trung thực nhánh nhận diện (đo trên ảnh/video thật vs ghép mới)**:
   - Trên ảnh quay lại màn hình (`coc_case03`), `deepfake_screen_coc` (`0.999`) và `deepfake_ensemble` (`0.571`) bắt trúng `SUSPICIOUS_INDICATION`; `aigen_cues` tách được khung ghép mới (`0.333`) khỏi khung gốc (`0.000`).
   - Trên video 720p ghép mượt miền camera (`clip_swap_real_asian_male.mp4`, `clip_swap_fixed_p02.mp4`), các detector `deepfake_sbi` (`0.056–0.075`), `deepfake_ml` (`0.017–0.057`) và `deepfake_physics` (`mp4v 4:2:0`) đều trả `no_indication` — khẳng định giới hạn miền huấn luyện vẫn cần dataset video chính thức (FF++/WildDeepfake/DFDC) để nâng recall trên deepfake ghép mượt mà không phá 0% FPR.
5. **Dọn dẹp không gian làm việc**: đã xóa an toàn **168 file/thư mục tạm & cũ** (clip lỗi pre-fix `clip_swap_lead*`, ảnh debug `neck_taper_ab_*` / `clip_compare_lead_*` / `clip_1080p_compare_*`, log rác trong `.tmp_gates/`, run SBI mờ bị loại `sbi_b0_cam/`, và `.npz` parity tạm), giải phóng **`129.68 MB`**, giữ nguyên toàn bộ clip/ảnh kết quả mới nhất, dataset và model.

---

## ADR-046: Tổng kiểm tra toàn bộ 2.673 test toàn repo, vá 2 lỗi contract `deepfake_sbi`, hoàn thiện UI `verdict_panel` & `demo_preflight`

**Ngày:** 2026-12-06 | **Trạng thái:** Hoàn tất & kiểm chứng

**Kiểm toán toàn kho test (`pytest` toàn bộ `tests/`):**
- Lượt chạy toàn bộ 2.673 test (`2.654 passed, 17 skipped, 2 failed`) phát hiện đúng 2 lỗi lệch contract còn sót từ lúc thêm `MethodName.DEEPFAKE_SBI`:
  1. [forensic-report-schema.md](forensic-report-schema.md): thiếu `deepfake_sbi` trong mục `## Enum MethodName` (`test_doc_method_name_enum_matches_code`).
  2. `tests/test_cli_analyze_subprocess.py`: danh sách `all_specs` trong test CLI `--methods` thiếu `deepfake_sbi`.
- Đã bổ sung `deepfake_sbi` vào cả hai file và xác minh lại bộ `test_cli_analyze_subprocess` + `test_report_schema_doc` + `test_deepfake_result_card` + `test_ui_smoke` + `test_thesis_polish_regressions`: **`48 passed in 39.03s`**.

**Hoàn thiện UX & kiểm tra sẵn sàng bảo vệ:**
- `src/imageguard/ui/widgets/verdict_panel.py`: khi `deepfake_ensemble` được thăng hạng nghi vấn bởi `deepfake_physics`, dòng `score` hiển thị tường minh `(tổng hợp ML; đẩy nghi vấn bởi Vật lý CFA/SRM = X.XX)` để người xem không hiểu nhầm khi điểm trung bình ML thấp hơn điểm vật lý.
- `scripts/demo_preflight.py`: bổ sung kiểm tra SHA-256 `SBI EfficientNet-B0 (deepfake_sbi)` và `FaceDancer-256 (Expression Swap)`. Chạy thực tế: **14/14 hạng mục thư viện & model ONNX PASS**, Camera #1 720p Sharp=220 PASS, 16 mẫu nguồn PASS (`exit 0`).

---

## ADR-047: Kiểm toán đồng bộ chuyển động 160 khung, đối chiếu chuẩn HuggingFace, nâng cấp `hyperswap_1c_256` & bác bỏ ViT `DFD-v2`

**Ngày:** 2026-12-06 | **Trạng thái:** Đã triển khai & kiểm chứng thực nghiệm

**1. Kiểm toán chuyển động & biểu cảm 160 khung (2DFAN-4 68 mốc trên `clip_swap_real_asian_male.mp4`):**
- Sai số 68 mốc toàn mặt: **`1.92 px`** (`p95 = 2.79 px < 3 px`; mắt `1.68 px`, miệng `1.57 px`, hàm `2.28 px`).
- Đồng bộ nháy mắt (`EAR`): `corr = 0.8281`, `MAE = 0.0189` (`clip_swap_fixed_neutral.mp4`: `corr = 0.8981`).
- Đồng bộ khẩu hình (`MAR`): `corr = 0.6568`, `MAE = 0.0233` (giảm 5.7× so với mẫu cười hở răng `p02` `MAE = 0.1331`).
- Rung thời gian bậc 2: landmark `0.91×` ảnh gốc (`1.661` vs `1.832 px`); độ chói Luma `0.98×` ảnh gốc (`2.567` vs `2.627`) — không có hiện tượng trượt mặt hay nhấp nháy ánh sáng.

**2. Đối chiếu chuẩn HuggingFace / FaceFusion 3.3.0 & A/B thực nghiệm:**
- Toàn bộ 16 model ONNX cục bộ đều khớp chính xác chữ ký tensor và chuẩn template upstream (`hyperswap_1a/1b/1c` đều dùng `arcface_128`).
- **Nâng cấp `hyperswap_1c_256.onnx`** (`facefusion/models-3.3.0`, `402,742,682` bytes, `sha256=5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5`): vượt `hyperswap_1a_256.onnx` trên mẫu nam (`male_08`: `cos_src 0.6866 -> 0.7542`, `cos_tgt 0.2888 -> 0.1823`; `male_01`: `0.6990 -> 0.7315`, `cos_tgt 0.2091 -> 0.1679`), sắc nét mắt/môi rõ hơn trên ảnh so sánh trực quan, giữ nguyên tốc độ CUDA (`275–298 ms` — nhanh ~1.6× so với `InSwapper boost=2`). Đã ưu tiên `hyperswap_path()` → `hyperswap_1c_256.onnx` (fallback `1a`), kèm unit test `test_hyperswap_path_prefers_1c_over_1a`.
- **Bác bỏ `onnx-community/Deep-Fake-Detector-v2-Model-ONNX`** (`prithivMLmods`, ViT-Base 224): đo thực nghiệm cho `CoC_Pilot AUC=0.4062–0.4531`, `Cam_4Gen` báo nhầm ảnh camera thật tới `real_mean=0.820`, và gắn nhãn `REAL_720P = 0.723–0.827` (nhầm video thật thành deepfake). Đã xóa bỏ hoàn toàn, giữ vững stack phát hiện hiện tại (`deepfake_physics` `AUC=1.0000` trên ảnh camera + `deepfake_ensemble` `AUC=0.9844` trên CoC).

---

## ADR-048: Ba nâng cấp chuyên sâu SOTA — Detector `deepfake_effort` (ICML 2025 CLIP ViT-L/14 SVD), Tăng tốc Realtime 720p (~16,7–19,8 FPS) & Đồng bộ khẩu hình cổng MAR

**Ngày:** 2026-12-06 | **Trạng thái:** Đã triển khai, kiểm chứng & vượt Cổng Thăng Hạng

### 1. Trụ cột 1 — Lấp lỗ hổng video nén 4:2:0: `deepfake_effort` (Effort ICML 2025 Spotlight)
- **Động lực:** Video webcam nén H.264/mp4v 4:2:0 xóa dấu vết Bayer CFA (`deepfake_physics` bị mù), còn `deepfake_ml` / `deepfake_sbi` chưa tổng quát hóa tốt sang face-swap ghép mượt trên miền camera thật.
- **Triển khai:** Tải checkpoint công khai `effort_clip_L14_trainOn_FaceForensic.pth` (`boom2511/effort`), hợp nhất toán học phần dư SVD hạng 1 (`W = W_main + U_res diag(S_res) V_res^T`) vào toàn bộ 96 lớp self-attention `Linear` của CLIP ViT-L/14 (`missing=[], unexpected=[]`), xuất bản ONNX FP16 đơn tệp (I/O float32) `models/deepfake_effort_clip_l14.onnx` (`606,827,883` bytes, `sha256=1fadad09e1a63878f5b9ee26a17d084180650c5cf9077531bf2412449d799a44`). Bác bỏ bản INT8 dynamic (`304.9 MB`) vì lượng tử hóa 8-bit làm nhiễu không gian con trực giao SVD hạng 1 (`max_diff=0.359`, kéo điểm ảnh thật lên `0.608`), trong khi FP16 ONNX giữ sai số CPU **`mean_diff=0.000345, max_diff=0.001315`** (`516 ms` CPU `.venv`, **`20.1 ms` CUDA**).
- **Kết quả kiểm chuẩn thực nghiệm (crop vuông `1,15×`, `224×224`, ngưỡng vận hành `fake_thresh=0.78`, `real_thresh=0.55`):**
  - **Video 4:2:0 Webcam thật vs ghép mượt (12 video, 144 khung):** **Video AUC = `1.0000`**, Frame AUC = `0.9597`; 6/6 clip thật `<= 0.4971` (**0,00% FPR**); 5/6 clip ghép vượt `0.78` (`0.854–0.959`), clip 1080p đạt `0.623` (`INCONCLUSIVE`, max `0.953`).
  - **`Cam_4Gen` (21 thật + 63 giả: `hyperswap`, `inswapper`, `liveportrait`):** **AUC = `0.9849`** (`hyperswap 0.9569`, `inswapper 0.9977`, `liveportrait 1.0000`), **0,00% FPR (0/21)** & **96,83% TPR (61/63)** ở ngưỡng `0.78`.
  - **`SDFVD` (8 video ngoài miền, 96 khung):** **Video AUC = `0.8125`**, **0,00% FPR (0/4)** ở ngưỡng `0.78`.
  - **`CoC_Pilot` (16 ảnh chụp lại màn hình):** AUC = `0.6562`, **0,00% FPR (0/8)** ở ngưỡng `0.78` (vẫn phối hợp `deepfake_screen` cho miền chụp màn hình).
  - **Tổng hợp toàn bộ 39 mẫu thật xuyên suốt 4 benchmark:** **0 / 39 báo nhầm (0,00% FPR)**.
- **Tích hợp đầy đủ:** `src/imageguard/forensics/ml/deepfake_effort.py`, `MethodName.DEEPFAKE_EFFORT`, `registry.py`, `fusion.py`, `analysis_service.py`, `configs/thresholds.yaml`, UI (`analyze.py`, `video_deepfake_dialog.py`, `verdict_panel.py`, `strings.py`, `method_presets.py`), `docs/forensic-report-schema.md`, `scripts/demo_preflight.py` (15/15 PASS), `tests/test_deepfake_effort.py`. Đã dọn sạch ~3,3 GB file trung gian trong `.tmp_gates/_effort/`.

### 2. Trụ cột 2 — Tăng tốc Realtime 720p GPU (`RealtimeFaceSwapper` + `AsyncRealtimeSwapper`)
- **Phát hiện nút cổ chai thực tế:** `hyperswap_1c_256.onnx` đã ở FP16 nội tại (`21.5 ms` GPU), còn `inswapper_128_fusion.onnx` tràn `NaN` khi ép FP16 và `bisenet_resnet_34.onnx` lỗi ép kiểu Resize; TensorRT SDK (`tensorrt`) không có trên máy. Nút cổ chai thật nằm ở **hậu xử lý CPU**: `_match_local_shading` (`32.6 ms`) và `_composite` (`24.1 ms`).
- **Tối ưu triển khai:**
  - Downsample lưới `<=64 px` cho trường ánh sáng tần số thấp trong `_match_local_shading` (`32.6 ms -> 2.98 ms`, nhanh **11×**).
  - Bổ sung đường nhanh `use_laplacian=False, detect_max_side=480` dùng `cv2.blendLinear` SIMD (nhanh **15,5×** so với mảng float32 NumPy: `11.89 ms -> 0.77 ms`) và gộp `rim_mask` vào 1 lượt blend duy nhất; Pixel MAD so với `STD_640_PYR2` chỉ **`0.44 / 255`**.
  - Bổ sung `AsyncRealtimeSwapper` (2 luồng producer/consumer giữ khung mới nhất, `flush()` chờ an toàn khung đang xử lý qua cờ `_busy`) và nối cấu hình nhanh vào `LiveDemoDialog._get_realtime_swapper()`.
- **Kết quả đo 60 khung 720p trên RTX 3060 Laptop 6GB (`IMAGEGUARD_SWAP_PROVIDER=cuda`):**
  - `facedancer FAST_480_ALPHA`: **`19.77 FPS`** (`50.6 ms/f`, tăng **3,4×** từ `5.8 FPS`).
  - `hyperswap_1c FAST_480_ALPHA`: **`16.68 FPS`** (`60.0 ms/f`, `cos_src=0.786` vs `0.792`, tăng **2,5–3,5×**; hiển thị UI đạt trọn 30 FPS nhờ `FaceTrackerCompositor`).
  - `inswapper FAST_480_ALPHA`: **`12.85 FPS`** (`77.9 ms/f`, `cos_src=0.859`).
  - `AsyncRealtimeSwapper` mô phỏng luồng camera 30 FPS (60 khung / `2.03 s`): xử lý 32 khung tại `16.16 FPS`, drop sạch 28 khung tồn, không chặn luồng hiển thị.

### 3. Trụ cột 3 — Đồng bộ biểu cảm & khẩu hình miệng cổng MAR (`expression_sync.py`)
- **Triển khai:** `src/imageguard/evaluation/expression_sync.py` gồm `compute_ear_68`, `compute_mar_68`, `neutralize_donor_mouth_liveportrait` (chạy 1 lần trên ảnh nguồn bằng `models/liveportrait/stitching_lip.onnx` + `WarpDecodeEngine.decode()`, ghép chỉ vùng môi/cằm để bảo toàn mắt/mũi/da; tự thoái lui an toàn khi thiếu PyTorch/CUDA), và `sync_mouth_expression_gated` (TPS cục bộ chỉ dịch 20 mốc miệng `48:68`, neo cứng 48 mốc trên `0:48` khi `|MAR_swapped - MAR_target| > 0.08`, chạy sạch trên cả CPU lẫn GPU). Đã nối cờ tùy chọn `neutralize_donor=False` / `sync_expression=False` vào `NeuralFaceSwapper`.
- **Kết quả đo định lượng 40 khung (`portrait_02.jpg` cười hở răng `MAR=0.3489` → video 720p thật):**
  - `A_baseline`: `MAR_MAE=0.0789`, `MAR_corr=+0.752`, `mouth_68_drift=4.14 px`, `cos_src=0.781`.
  - `B_mar_tps_only` (CPU+GPU): `MAR_MAE=0.0405` (**-48,7%**), **`MAR_corr=+0.960`**, `mouth_68_drift=2.38 px` (**-42,5%**), `cos_src=0.721`.
  - `C/D_lp_neut (+ mar_tps)`: trung tính hóa môi nguồn `MAR 0.3489 -> 0.1176`, giảm **`MAR_MAE` xuống `0.0255` (-67,7%)**, `mouth_68_drift=3.12 px`, triệt tiêu hoàn toàn vệt răng trắng trên ảnh đối chiếu trực quan `data/compare_mar_sync_p02.png` với `0 ms/frame` chi phí phát sinh trong vòng lặp video.

---

## ADR-049: Kiểm toán sâu toàn hệ thống — Khoanh vùng giải phẫu BiSeNet + Heatmap cho `deepfake_effort`, Chống răng cưa `INTER_AREA`, Khử trùng lặp Video Ensemble, Phủ quyết nhiễu Webcam & Dọn kho sạch

**Ngày:** 2026-12-07 | **Trạng thái:** Đã triển khai, kiểm chứng & đẩy lên Git

1. **Khoanh vùng giải phẫu BiSeNet + Bản đồ nhiệt cho `deepfake_effort` & UI:**
   - Nâng cấp `_build_effort_localization()` trong `src/imageguard/forensics/ml/deepfake_effort.py`: thay hình chữ nhật cứng bằng mặt nạ phân đoạn 19 lớp BiSeNet bám khít viền mặt (`bisenet_face_contour`, fallback `face_oval`) + bản đồ nhiệt không gian `heatmap` INFERNO (`0,0` tuyệt đối ngoài mặt).
   - Nâng cấp `_draw_frame_overlay()` trong `src/imageguard/ui/widgets/video_deepfake_dialog.py` (vùng phủ bầu dục mờ đỏ/cam + góc ngắm vàng + nhãn `NGHI VAN DEEPFAKE`), tự động bật `deepfake_effort` trên cả `AnalyzeScreen`, `VideoDeepfakeDialog` và `LiveDemoStudioDialog` (bảo vệ mặc định trước ảnh nén mạng xã hội `JPEG Q85/Q75/Q60` và video 4:2:0).
2. **Chống răng cưa `INTER_AREA` trên `deepfake_effort` (`0 ms` chi phí phát sinh):**
   - Kiểm chứng A/B trên 10 video + 42 ảnh `Cam_4Gen` (`Q75/Q60`): đổi từ `INTER_CUBIC` sang `INTER_AREA` khi thu nhỏ crop `>224 px` giúp giảm điểm cực đại trên 4 video thật từ **`0,593 -> 0,535`** (đưa `REAL_720P` từ `inconclusive` về sạch **`no_indication`**), nâng recall trên **`JPEG Q60`** từ **`14/21 (66,7%) -> 17/21 (81,0%, +14,3% TPR)`** và nâng **`Q60 AUC` từ `0,9660 -> 0,9864`** trong khi giữ **0/21 FPR**.
3. **Phủ quyết báo nhầm nhiễu phơi sáng webcam trên video 4:2:0 (`scan.py`):**
   - Lượt kiểm toán end-to-end 10 video phát hiện nhánh `c420 temporal (pulse_only)` gây báo nhầm `8/8` khung trên 2 clip webcam laptop mờ (`real_camera_1924`, `real_camera_1925`) dù `deepfake_effort` sạch (`0,40–0,54`). Đã bổ sung điều kiện phủ quyết `strong_pulse and not strong_hp and effort_all_clean` (`mean <= 0,55` và `max < 0,78`): giảm báo nhầm trên toàn bộ 5/5 video thật xuống **`0/5` (0% FPR)**, giữ **`5/5` (100% TPR)** trên video giả.
4. **Hợp nhất `ort_runtime.py` tăng tốc CUDA & Khử trùng lặp `DeepfakeEnsemble` trong `VideoDeepfakeScanner`:**
   - Tạo `src/imageguard/forensics/ml/ort_runtime.py` (`create_onnx_session`, nạp DLL CUDA an toàn + fallback CPU) dùng chung cho cả 4 detector ONNX (`deepfake_effort`, `deepfake_genconvit`, `deepfake_screen_coc`, `deepfake_sbi`).
   - Bổ sung `member_cache` + `run_member` theo từng khung trong `src/imageguard/forensics/video/scan.py` (kèm unit test `test_video_frame_evaluation_reuses_member_cache_for_ensemble`), loại bỏ hoàn toàn việc chạy lặp lại 2 lần các detector thành viên khi có `deepfake_ensemble`.
   - Nối tùy chọn `neutralize_donor` và `sync_expression` vào `synthesize_face_swap_video()` (`src/imageguard/evaluation/video_deepfake_demo.py`).
5. **Vệ sinh kho mã & bảo vệ quyền riêng tư:**
   - Xóa `.tmp_gates/`, các tệp log tạm (~3,2 MB) và 4 ảnh debug cũ (~23,5 MB trong `data/`); bổ sung `.tmp_gates/` và `/docs/evidence/*.png` vào `.gitignore` để không bao giờ đẩy ảnh mặt cá nhân hay tệp tạm lên GitHub.

---

## ADR-050: Tích hợp **TruFor** (CVPR 2023 — CMX SegFormer-B2 + Noiseprint++ ONNX FP16) cho định vị cắt ghép (Splicing) mức pixel

**Ngày:** 2026-12-07 | **Trạng thái:** Đã triển khai, kiểm chứng & tích hợp GUI/CLI

- **Động lực:** Hai mảng Copy-Move (`copy_move_keypoint`, `copy_move_block`) và Deepfake khuôn mặt (`deepfake_physics`, `deepfake_effort`, `deepfake_screen`) đã có detector chính thức kèm khoanh vùng giải phẫu, trong khi cắt ghép liên ảnh phi khuôn mặt (splicing) trước đây chỉ có `ela`, `noise_local`, `splicing_cues` ở nhóm `AUX_METHODS` (tối đa `INCONCLUSIVE`).
- **Xuất mô hình & Kiểm chứng tương đương số học:**
  - Nạp checkpoint chính thức GRIP-UNINA CVPR 2023 (`trufor.pth.tar`, `281,496,429` bytes, `sha256=ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844`, giấy phép phi thương mại học thuật GRIP-UNINA).
  - Xuất bản đơn tệp **ONNX FP16** (giữ I/O + `Softmax`/`LogSoftmax`/`ReduceLogSumExp`/`LayerNormalization`/`Resize` ở FP32 để bảo toàn `weighted_statistics_pooling`) vào `models/splicing_trufor.onnx` (`138,940,233` bytes, `sha256=47b7eeb809a0d450a6debd2319f2d107160951ec3837ad9a8a7164615b31e9c1`).
  - Sai số tuyệt đối PyTorch FP32 ↔ ONNX FP16: `score_diff = 0,00111`, `map_mean_diff = 0,00123` (`384×512`, `1,14 s` CPU); `score_diff = 0,00995`, `map_mean_diff = 0,00111` (`512×512`, `1,75 s` CPU; `~85 ms` CUDA).
  - **Thiết kế bucket tỉ lệ cố định** (`512×512`, `384×512`, `512×384`, chia hết cho 32, padding `BORDER_REFLECT_101` khi ảnh nhỏ hơn bucket) giúp giữ nguyên pixel gốc cho Noiseprint++ đồng thời loại bỏ độ trễ CUDA JIT (~20 s/kích thước mới).
- **Kết quả kiểm chuẩn thực nghiệm (ngưỡng vận hành `fake_thresh = 0,65`, `real_thresh = 0,35`, `mask_thresh = 0,50`):**
  - **Ảnh gốc thật đa nguồn (20 CoMoFoD gốc + 4 webcam thật = 24 ảnh):** `mean = 0,1475`, `max = 0,5996`, **0 / 24 báo nhầm (0,00% FPR)**.
  - **Cắt ghép liên ảnh khác nguồn + nén lại JPEG Q85 (20 cặp):** **Image AUC = `1,0000`** (Bootstrap 95% CI `[1,0000, 1,0000]`), **20 / 20 (100,0%) TPR**, định vị pixel đạt **Mean Pixel F1 = `0,9910`**, ECE cải thiện `0,0804 → 0,0230` sau Temperature Scaling (`T = 0,3462`).
  - **Giới hạn đã đo và ghi nhận trung thực (không che giấu):**
    1. *Copy-Move cùng ảnh (`CoMoFoD 20 cặp`):* cùng cảm biến & Noiseprint++ nên TruFor chỉ đạt `AUC = 0,575` (`0/20 FPR` ở `0,65`, `Mean Pixel F1 = 0,1967`) — phải phối hợp `copy_move_keypoint` / `copy_move_block` (`Block-DCT Macro IoU = 0,7074`).
    2. *Xóa vật thể AI nội suy `LaMa` cùng ảnh (15 cặp composited trên CoMoFoD):* TruFor trả `0/15` ở `0,65` (`mean = 0,1314`) — phải phối hợp `noise_local` (`IoU = 0,665, bF1@8 = 0,888`).
- **Tích hợp & Kiểm thử:** `MethodName.SPLICING_TRUFOR = "splicing_trufor"` (nhóm detector chính thức, không thuộc `AUX_METHODS`; mặt nạ nhị phân xuất khi `SUSPICIOUS_INDICATION`, bản đồ nhiệt thang xác suất `[0, 1]` xuất cả ở `INCONCLUSIVE` — cập nhật ADR-052), `src/imageguard/forensics/ml/splicing_trufor.py`, `registry.py`, `configs/thresholds.yaml`, `AnalyzeScreen`, `VerdictPanel`, `demo_preflight.py`, `tests/test_splicing_trufor.py` (kèm test ONNX thật trên CPU).

---

## ADR-051: Đa khuôn mặt cho `deepfake_effort`, Đa Execution Provider (TensorRT FP16 / CUDA / DirectML / CoreML), Khung hiệu chuẩn Gates C/E & Xanh hóa CI

**Ngày:** 2026-12-07 | **Trạng thái:** Đã triển khai & kiểm chứng

1. **Đa khuôn mặt top-K & khoanh vùng chọn lọc cho `deepfake_effort`:**
   - Nâng cấp `src/imageguard/forensics/ml/deepfake_effort.py` từ chấm 1 khuôn mặt lớn nhất (`detect_primary_face_details`) sang lặp độc lập tối đa `max_faces = 4` khuôn mặt qua `detect_faces_details()` (đồng bộ `deepfake_physics` và cấu hình `deepfake_effort.max_faces`).
   - Điểm tổng hợp lấy `max(fake_prob)` trên các khuôn mặt hợp lệ; ghi đầy đủ `faces_evaluated`, `suspicious_face_count`, `per_face_scores` vào `evidence`; chỉ dựng mặt nạ BiSeNet-19 + `heatmap` cho **đúng các khuôn mặt vượt `fake_thresh`** (không tô đỏ sang mặt người thật trong ảnh nhóm). Regression: `test_multiface_detects_smaller_swapped_face_and_masks_only_suspicious`.
2. **Hạ tầng suy luận đa Execution Provider (`ort_runtime.py` + `neural_swap.py`):**
   - Thống nhất hỗ trợ **`TensorrtExecutionProvider`** (FP16 + bộ nhớ đệm engine trên đĩa `.cache/trt_engines/`), **`CUDAExecutionProvider`** (`cudnn_conv_algo_search="HEURISTIC"` tránh khựng autotune trên ảnh biến đổi kích thước), **`DmlExecutionProvider`** (DirectML cho GPU AMD/Intel/Windows không cài CUDA), **`CoreMLExecutionProvider`** (macOS) và **`CPUExecutionProvider`**, bật `ORT_ENABLE_ALL`.
   - `IMAGEGUARD_SWAP_PROVIDER` mở rộng sang `cpu` (mặc định) | `cuda` | `dml` | `directml` | `tensorrt` | `trt` | `coreml` | `auto`, giữ chặt nguyên tắc **fail-closed** cho mọi provider chọn tường minh. Regression: `tests/test_swap_provider.py` (6/6 PASS).
   - *Ranh giới phần cứng trung thực:* trên máy kiểm thử RTX 3060 Laptop 6GB hiện có `onnxruntime-gpu 1.26.0` (CUDA sẵn sàng: `FaceDancer 17,15–19,77 FPS`, `HyperSwap 1c 16,68–16,85 FPS` 720p), chưa cài bộ SDK TensorRT native (`nvinfer*.dll`) và không cài DirectML đồng thời trong cùng venv CUDA; nhánh DirectML & TensorRT được kiểm chứng bằng contract test mock EP và sẵn sàng kích hoạt ngay trên máy có driver/SDK tương ứng.
3. **Khung hiệu chuẩn xác suất & đánh giá Gates C/E (`benchmark_calibration.py` + `scripts/eval_forensics_benchmark.py`):**
   - Bổ sung `brier_score`, `wilson_ci` (95% CI cho TPR/FPR), `pixel_f1_iou`, `calibrate_and_summarize` (ROC-AUC + Cluster Bootstrap 95% CI, PR-AUC, EER, TPR@FPR=1%/5%, ECE & Brier trước/sau Temperature Scaling, cờ cỡ mẫu `gate_c_power_met` `>= 299` cụm video/danh tính) và bộ nạp manifest chuẩn `load_dataset_manifest()` cho **`FaceForensics++`**, **`DFDC`**, **`WildDeepfake`**, **`ModelForge`** và JSON/CSV.
   - *Ranh giới dữ liệu có bản quyền:* repo không phân phối hay vượt cổng bản quyền `FaceForensics++` / `DFDC` / `WildDeepfake`; người dùng có quyền truy cập hợp pháp chỉ cần chạy 1 lệnh `python scripts/eval_forensics_benchmark.py --method deepfake_effort --dataset <đường-dẫn>` để xuất báo cáo Gates C/E chuẩn mực.
4. **Sửa triệt để lỗi CI GitHub Actions (`.github/workflows/ci.yml`):**
   - Xử lý toàn bộ **40 lỗi lint Ruff** tồn đọng trên 5 script huấn luyện SBI (`build_generator_benchmark.py`, `eval_sbi_detector.py`, `finetune_sbi_camera_domain.py`, `prepare_sbi_realpool.py`, `train_sbi_detector.py`) khiến job `Ruff` trên CI đỏ từ ngày 04/12; đưa `python -m ruff check src tests scripts` về **0 lỗi**.

---

## ADR-052: Hoàn thiện Nối mạch SOTA (R1–R6), Cache SHA-256, Ổn định Luồng Qt/Swap, Hiệu chuẩn Out-of-Sample & Siết Cổng CI

**Ngày:** 2026-12-07 | **Trạng thái:** Đã triển khai & kiểm chứng (`2.763 passed, 17 skipped`, Ruff 0 lỗi)

Sau kiểm toán toàn kho mã nguồn (forensics/ML, swap/runtime/security, UI/packaging & kiểm thử hồi quy chéo), hệ thống đã xử lý dứt điểm 6 nhóm kỹ thuật:

1. **Nối mạch đồng bộ `deepfake_effort`, `deepfake_sbi`, `splicing_trufor` (R1):**
   - Mở rộng `_ONNX_DEEPFAKE_SPECS` & `other_conclusive_susp` (`analysis_service.py`), các preset `CAMERA_AI_METHODS` / `DEEPFAKE_SCREENING_METHODS` / `DEMO_DEEPFAKE_METHODS` / `DEMO_SPLICING_METHODS` (`method_presets.py`, giữ nguyên mặc định đơn ảnh `keypoint,block,ela`), `DEFAULT_VIDEO_METHODS` & `_VIDEO_MEMBER_CACHE_KEY` (`scan.py`), `_VIDEO_METHODS_DEFAULT_STR` (`cli.py`), `live_demo_dialog.py`, `video_deepfake_demo.py`.
   - Tích hợp `deepfake_effort` (`weight_deepfake_effort = 2.0`) vào `DeepfakeEnsemble`, đồng bộ `score` khi promote (`_promoted_score`, lưu `raw_combined_score`), bỏ chạy thừa `fake_frac_aligned()` khi `physics_corroborated_ml_thresh > 1.0`, và khóa `_merge_face_overlays` của `deepfake_physics` chỉ phủ lên khuôn mặt `SUSPICIOUS_INDICATION`.
2. **Cache SHA-256 theo `(path, size, mtime_ns)` & Giải phóng luồng GUI Qt (R2):**
   - Bổ sung `cached_sha256_file` / `peek_cached_sha256` (`RLock` an toàn đa luồng) trong `face_detect.py` dùng chung cho 5 detector ONNX (`effort`, `trufor`, `genconvit`, `coc`, `sbi`) và `yunet`.
   - Tách xác minh SHA-256 nặng khỏi luồng Qt ở `AnalyzeScreen` (`_effort_fast_availability` + `_IntegrityProbeWorker`) và `VideoDeepfakeDialog` (pool riêng `_verify_pool` tách biệt khỏi `_pool` `maxThreadCount=1`).
3. **Sửa vòng đời luồng `AsyncRealtimeSwapper` & Qt UI (R3):**
   - Sửa `AsyncRealtimeSwapper._loop()` reset `out`/`meta` từng khung, bắt ngoại lệ không ghi đè `_latest_frame` bởi biến cũ, đặt `_stop = True` ở `finally`, và `flush()` thoát sớm khi worker đã dừng.
   - Khóa đầy đủ `chk_trufor`, `chk_dfsbi`, `chk_dfeffort`, `btn_video` trong `AnalyzeScreen._set_running()`; giữ nguyên trạng thái zoom/pan khi resize `ImageCanvas` (`_user_transformed`); chuyển `LiveDemoStudioDialog` sang `QThreadPool(self)` + `threading.Event` `_live_running` + shutdown wait sạch ở `done()`/`reject()`/`closeEvent()` (tương tự `VideoDeepfakeDialog` và `AnalyzeScreen`).
4. **Thang xác suất `[0, 1]` cho `TruFor`, `per_face_scores` & Đồng bộ Slide 18 (R4):**
   - Thêm `normalize: bool = True` cho `render_heatmap()`/`overlay_heatmap()`/`heat_to_qpixmap()` (`normalize=False` giữ thang `[0, 1]` của `splicing_trufor` và xuất `heatmap` cả ở `INCONCLUSIVE`).
   - Hiển thị `per_face_scores` từng khuôn mặt trong `VerdictPanel` và khoanh vùng chọn lọc từng mặt nghi vấn trong `VideoDeepfakeDialog`; bọc `sanitize_exception_text(e)` ở toàn bộ lỗi `HistoryScreen`; đồng bộ câu chữ xuất báo cáo trên Slide 18 (`Slide_Bao_cao_ImageGuard_Forensics.pptx`/`.pdf`) khớp 100% với `ReportService.export_markdown` (`report.md`).
5. **Hiệu chuẩn Out-of-Sample (`ADR-014`), Ingest, Paths & Siết CI (R5–R6):**
   - `benchmark_calibration.py`: tách rõ out-of-sample `temperature` với `*_insample*` (`ADR-014`), thêm giới hạn byte/row & kiểm tra path traversal `is_relative_to`.
   - `eval_forensics_benchmark.py`: ánh xạ chuẩn 15 ngưỡng YAML (`noise.local_min_frac`, `deepfake_screen_coc`, ...), chuẩn hóa `keypoint`, tính FN mask = `0.0` F1/IoU, đọc khung video tuần tự bằng `grab()`/`retrieve()`.
   - `calibrate_video_deepfake.py`: bổ sung `deepfake_effort`, ánh xạ `deepfake_screen_coc` đúng biên `Threshold.range`.
   - `ingest/config.py` đồng bộ động `frozenset(METHOD_SPECS)`; mở rộng `OPTIONAL_MODEL_SPECS` (`download_models.py`) và `hyperswap_1c`/`facedancer_*` (`download_neural_swap.py`); thêm `onnx>=1.16,<2` vào `pyproject.toml`; thêm nhánh `FROZEN` cho `paths.model_root()`; gỡ `continue-on-error: true` khỏi `test-py313` và `package-smoke` trong `.github/workflows/ci.yml`.
   - Bảo mật & tối ưu trung bình (R6): truyền `neutralize_donor`/`sync_expression` và đóng `cap` an toàn ở `video_deepfake_demo.py`; giữ `_prev_mask_full`, đồng bộ `pure_skin` và tái dùng `aligned_lab` trong `realtime_swap.py`/`neural_swap.py`; chặn path traversal / image bomb ở `modelbench.py`, `face_swap_demo.py`, `robustness.py`, `comofod.py`; thêm `RLock` + `try/except OSError` cho `_MutedProcessStderr` (`ingest/camera.py`).

---

## ADR-053: Xuất JSON từ UI/ReportService, TruFor Tiled 1:1, Video `k-of-N` (ADR-016) & Corroborated Fusion + `fuse_masks`

**Ngày:** 2026-12-07 | **Trạng thái:** Đã triển khai & kiểm chứng (`2.769 passed, 17 skipped`, Ruff 0 lỗi)

1. **Xuất JSON đầy đủ cho Phân tích ảnh (`ReportService.export_json`, `AnalyzeScreen`, `HistoryScreen`):**
   - Bổ sung `ReportService.export_json()` tái dùng `_guard_export_destination` & `_write_external` bảo vệ artifact và thư mục `data_root`, kèm nút *Xuất báo cáo (JSON)…* trên `AnalyzeScreen` và *Xuất JSON* trên `HistoryScreen` / `AnalysisDetailDialog`.
2. **TruFor độ phân giải gốc qua lưới ô trượt chồng lấn (`splicing_trufor.py` + `configs/thresholds.yaml`):**
   - Với ảnh lớn hơn `max_side = 512`, `SplicingTruFor` bổ sung lưới ô 1:1 `512×512` chồng lấn `stride = 384` (tối đa `max_tiles = 9` ô với cửa sổ cosine 2D mượt mép, hỗ trợ hủy giữa chừng và `max_tiles = 0` để tắt).
   - Thực đo trên `1280×720` với `models/splicing_trufor.onnx`: giữ **0/3 FPR** trên khung camera thật (`max = 0,4785`), đồng thời bắt trúng vùng cắt ghép nhỏ `140×140` nén JPEG Q85 từ **`0,1719 (no_indication)`** (khi chỉ chạy global 512px) lên **`1,0000 (suspicious_indication)`** với 6 ô.
3. **Tổng hợp video `k-of-N` theo ADR-016 (`video/scan.py` + `configs/thresholds.yaml`):**
   - Với video lấy mẫu ≥ `min_frames_for_k_of_n = 6` khung, `VideoDeepfakeScanner._aggregate()` yêu cầu tối thiểu `min_suspicious_frames = 2` khung `SUSPICIOUS_INDICATION` mới kết luận tổng `SUSPICIOUS_INDICATION`; ca chỉ 1 khung nhiễu lẻ bị hạ về `INCONCLUSIVE` kèm giải trình minh bạch và giữ nguyên `suspicious_frame_indices` để hậu kiểm. Video ngắn `< 6` khung giữ `k = 1` tránh bỏ sót.
4. **Fusion có xác nhận chéo (`fusion.py`) & Hợp nhất mặt nạ UI (`analyze.py`):**
   - Giữ mặc định `combine(results, policy="any")` bảo toàn contract, bổ sung `policy="corroborated"` / `combine_corroborated()` hạ cảnh báo đơn độc của `copy_move_keypoint` (vốn có ~21,36% FPR đơn lẻ trên CASIA) về `INCONCLUSIVE` khi không có detector khác đồng thuận.
   - Gọi `fuse_masks()` (`mode="any"` & `mode="all"`) trong `AnalyzeScreen._populate_result_overlays()` để tạo trực tiếp lớp phủ *Mặt nạ hợp nhất (Union)* và *Mặt nạ đồng thuận (Intersection)* khi ≥ 2 bộ dò cùng xuất mask.

---

## ADR-054: Hoàn thiện Chuyên sâu Tier-1 (Corroborated Fusion E2E, EXIF Thumbnail/DQT/C2PA & JPEG Ghost, Analyze UX & Async Swap/VRAM Eviction)

**Ngày:** 2026-12-07 | **Trạng thái:** Đã triển khai & kiểm chứng (`2.774 passed, 17 skipped`, Ruff 0 lỗi, `174` tệp / `51.353 LOC` trong `src/imageguard/`)

Sau khi nối mạch TruFor tiled và `k-of-N` (`ADR-053`), đợt nâng cấp chuyên sâu cuối kỳ hoàn thiện 5 hạng mục còn lại cùng dọn dẹp kho mã nguồn:

1. **Nối mạch `corroborated` fusion E2E (`analysis_service.py`, `cli.py`, `analyze.py`, `strings.py`):**
   - Bổ sung `fusion_policy: str = "any"` vào `AnalysisRequest`, CLI `analyze --fusion-policy {any,corroborated}`, và checkbox *Xác nhận chéo Keypoint* (`chk_corroborated_fusion`, khóa trong `_set_running()`) trên `AnalyzeScreen` nhằm cho phép hạ cảnh báo đơn độc của `copy_move_keypoint` về `INCONCLUSIVE` khi người dùng cần độ đặc hiệu cao.
2. **Pháp y Metadata chuyên sâu & JPEG Ghost (`metadata.py`, `io.py`, `meta_report.py`, `ela.py`):**
   - Mở rộng `extract_exif(source, *, main_bgr=...)` (truyền `main_bgr` từ `core/io.py`) với kiểm tra marker `C2PA / JUMBF`, bảng lượng tử `JPEG DQT` bất thường (`jpeg_dqt`), và đối chiếu ảnh thu nhỏ nhúng `EXIF thumbnail` (`thumbnail_audit`: tỷ lệ khung hình, `SSIM`, `MSE`). `meta_report.py` nổi bật rõ phát hiện lệch thumbnail / DQT và chú thích giới hạn không xác thực mật mã cho C2PA.
   - Bổ sung `compute_jpeg_ghost(rgb, qualities, block=16)` trong `ela.py`, ghi nhận `ghost_contrast`, `ghost_q_std`, `ghost_best_q_mode` vào `evidence` trên ảnh có tín hiệu nén khác biệt (bảo toàn khóa hợp đồng ảnh phẳng cho `test_ela_flat_course.py`).
3. **Nâng cấp trực quan `AnalyzeScreen` & Quét thư mục hàng loạt (`image_canvas.py`, `colorbar.py`, `batch_folder_dialog.py`, `analyze.py`):**
   - Thêm chế độ rèm kéo trước/sau trên `ImageCanvas` (`set_overlay_split()` + vạch ngăn `_split_line`), thanh trượt `sld_split` (`0..100`), `ProbabilityColorbar` (`COLORMAP_JET` `[0,00 .. 1,00]`) hiển thị khi chọn heatmap xác suất `splicing_trufor`.
   - Thêm hộp thoại `BatchFolderDialog` (`collect_folder_images`, chạy nền `QThreadPool` 1 luồng kèm nút Hủy và xuất tổng hợp JSON/CSV nguyên tử ra ngoài `data_root()`), mở trực tiếp qua nút *Quét thư mục…* trên `AnalyzeScreen`.
4. **Mượt hóa Face-Swap thời gian thực & Thu hồi bộ nhớ phiên (`neural_swap.py`, `realtime_swap.py`, `live_demo_dialog.py`):**
   - Bổ sung `unload_swap_sessions(keep=None)` (khóa `_session_lock`) giải phóng các session ONNX (`inswapper`, `hyperswap`, `facedancer`, `emap`) khi đóng `LiveDemoStudioDialog` hoặc chuyển mô hình.
   - Hỗ trợ `async_mask=True` trên `RealtimeFaceSwapper` làm mới `BiSeNet` trên luồng nền qua `_ensure_mask_lock()` (tương thích cả mock `__new__`) và `close(timeout=2.0)` dừng luồng sạch sẽ khi kết thúc.
5. **Dọn dẹp tệp dư & mã chết:**
   - Xóa thư mục audit tạm `docs/reports/` (12 tệp markdown ngày 05/12), xóa `scripts/live_audit_test.py` không dùng, và gỡ 5 hằng số không tham chiếu (`ERR_TITLE`, `FMT_OVERLAY_MASK`, `FMT_OVERLAY_HEATMAP`, `FMT_OVERLAY_TWIN`, `VIDEO_STATUS_FMT`) trong `src/imageguard/ui/strings.py`.

## ADR-055: Ứng dụng Giám sát họp trực tuyến (Meeting Guard), `FrameAnalyzer` một khung, Virtual Camera cho Meet & hồ sơ ứng dụng

**Ngày:** 2026-12-08 | **Trạng thái:** Đã triển khai; kiểm chứng đích (`tests/test_meeting_guard.py` 9 passed, 15 test meeting/a11y passed, 31 test meeting/a11y/live-demo passed, 37 test video/a11y liên quan passed, Ruff 0 lỗi trên tệp thay đổi)

**Bối cảnh.** Yêu cầu của giảng viên: đồ án phải thể hiện *ứng dụng*, không chỉ thuật toán — cụ thể là kịch bản một người bật camera trong cuộc họp với khuôn mặt đã bị tráo, phía bên kia dùng ứng dụng desktop để nhận cảnh báo dấu hiệu Deepfake. Trước ADR này, app có quét ảnh, quét video, camera trực tiếp và "quay màn hình qua USB", nhưng chưa có chế độ giám sát màn hình/camera cuộc họp liên tục kèm cảnh báo và evidence pack.

**Quyết định.**

1. **`FrameAnalyzer` trong `forensics/video/scan.py`:** tách phần chấm một khung BGR ra khỏi `VideoDeepfakeScanner`, tái dùng đúng `_evaluate_frame_methods`, `deepfake_physics` corroboration và `FrameScanResult`; validate method qua `_validate_specs` dùng chung. Qt-free, giữ method đã nạp để tái dùng qua nhiều khung.
2. **`MeetingGuardDialog` (tab Phân tích, `Ctrl+Shift+M`):** hai nguồn — *Màn hình cuộc họp* (`QScreen.grabWindow(0)`) và *Camera trực tiếp* (`open_camera_capture`, ưu tiên `CAP_DSHOW`). Mỗi chu kỳ 3–60 giây chấm một khung; worker Qt không chạm widget; analyzer khởi tạo lười trong worker; cảnh báo banner + âm báo + taskbar flash; bảng theo giây; lưu khung nghi vấn/không kết luận + `meeting_guard.json` + `meeting_guard.md` dưới `data/meeting_guard/session-*`.
3. **Ranh giới hiển thị & xác nhận 2/3:** giữ 5 trạng thái hiện có, không thêm "fake/real"; lần quét nghi vấn đầu chỉ hiện **cảnh báo sớm** (vàng), banner đỏ + âm báo chỉ khi **≥2 trong 3 lần quét gần nhất** vượt ngưỡng (k-of-N tinh thần ADR-016). Lý do: mô phỏng VP9 4:2:0 cho thấy feed thật 300 kbps có 1/8 khung nghi vấn, trong khi feed tráo mặt vẫn 8/8 ở 300–800 kbps. Banner nêu rõ "dấu hiệu cần xác minh qua kênh khác"; privacy note (chỉ chụp khi bật, lưu cục bộ, không ghi âm). JSON ghi `alert_scans` (đã xác nhận) và `suspicious_scans` (mọi khung nghi vấn).
4. **Đối chứng tái lập `scripts/demo_meeting_guard.py`:** ghép ảnh gốc/ảnh tráo mặt vào khung họp 1280×720, chấm bằng engine thật, xuất plate + JSON/MD + video họp mô phỏng cho virtual camera; tiêu chí PASS = ảnh gốc không `SUSPICIOUS`, ảnh tráo mặt `SUSPICIOUS`.
5. **Hồ sơ ứng dụng `docs/ung-dung-thuc-tien.md`:** 8 bối cảnh, bản đồ 14 chủ đề môn Xử lý ảnh → sản phẩm, quy trình trước–trong–sau cuộc họp, giới hạn/đạo đức, kịch bản demo 7 phút và Q&A. Kèm `docs/report/Huong_dan_Test_Meet_That.md` hướng dẫn test Google Meet thật bằng OBS Virtual Camera (2 máy/1 máy), README và mục lục tài liệu trỏ tới cả hai.
6. **Virtual Camera cho Meet (`evaluation/virtual_camera.py`, `LiveDemoStudioDialog`, `scripts/send_deepfake_camera.py`):** `VirtualCameraSender` dùng `pyvirtualcam` phát khung BGR lên **OBS Virtual Camera** (letterbox, đóng sạch); studio có checkbox *Phát lên Virtual Camera cho Meet*, nút một-chạm *Bật Deepfake Camera cho Meet* và nút *Kiểm tra Deepfake bằng model* chấm chính khung đang phát. Script `send_deepfake_camera.py` phát clip deepfake lên virtual camera khi không mở webcam. Đây là phần "gắn" đầu ra của engine vào camera mà Meet nhìn thấy.

**Hệ quả.**

- **Độ trễ có chủ ý:** trên máy đo (CPU, khung 1280×720, Effort + Physics + CoC), lần chấm đầu ~7–8 giây do nạp model; các lần sau ~1,3–1,5 giây. Cảnh báo sớm xuất hiện ~1,5 giây sau khung; cảnh báo đỏ cần 2/3 lần gần nhất nên trễ thêm một chu kỳ (~9,5 giây với chu kỳ 8 giây; ~4,5 giây nếu đặt 3 giây). Đây là đánh đổi hợp lý cho cuộc họp, không phải realtime 30 fps.
- **Phụ thuộc nền tảng:** `QScreen.grabWindow(0)` hiệu quả trên Windows; nếu ứng dụng họp giữ webcam, dùng nguồn màn hình/camera USB. Không truy cập luồng video gốc của Zoom/Meet/Teams.
- **Riêng tư:** khuôn mặt là dữ liệu cá nhân; tổ chức triển khai phải có mục đích, thông báo/đồng ý, thời hạn lưu. Ứng dụng không gửi cloud, không nhận diện danh tính.
- **Không thay thế kết luận:** mọi verdict vẫn là sàng lọc; cần xác minh thủ công và, nếu pháp lý, giám định độc lập.

**Kiểm chứng.**

- `pytest tests/test_meeting_guard.py tests/test_ui_a11y_strings.py -q` → **15 passed** (9 test Meeting Guard + 6 a11y); thêm `tests/test_live_demo_studio.py` → **31 passed**.
- `pytest tests/test_video_scan.py tests/test_video_deepfake_ui.py tests/test_integrity_strings.py -q` → **37 passed** (không hồi quy do tách `_validate_specs`).
- `scripts/demo_meeting_guard.py` → **PASS**: ảnh gốc `inconclusive` (Effort 0,5652; Physics 0,0302), ảnh tráo mặt `suspicious_indication` (Effort 0,9616; Physics 0,5500) trên khung họp mô phỏng; thời gian chấm **7,0 giây** (lần đầu, gồm nạp model) và **1,3 giây** (lần sau, analyzer tái dùng).
- **Mô phỏng Meet/WebRTC bằng ffmpeg VP9 4:2:0 (1280×720):** clip tráo mặt **8/8 khung suspicious** ở 300 kbps và 800 kbps (Effort mean 0,995); clip camera thật **0/8** ở 800 kbps và 1500 kbps (Effort mean 0,45), 300 kbps có 1/8 khung nghi vấn (video `inconclusive`). Đây là mô phỏng nén, không phải đo trực tiếp trên Google Meet/Zoom.
- **Virtual camera read-back:** phát clip deepfake lên OBS Virtual Camera, đọc lại đúng camera ảo bằng OpenCV (`VideoCapture`), chấm bằng `deepfake_effort` → **`suspicious_indication`, score 0,9943** (`data/meeting_guard_demo/vcam_selfcheck.json`); `tests/test_virtual_camera.py` + `tests/test_live_demo_studio.py` **18 passed**.

## ADR-056: Nguồn "Cửa sổ cuộc họp (Google Meet)" — tự dò cửa sổ họp và chụp bằng PrintWindow(PW_RENDERFULLCONTENT)

**Ngày:** 2026-12-08 | **Trạng thái:** Đã triển khai; kiểm chứng đích (`tests/test_meeting_guard.py` 15 passed, 22 test a11y/live-demo passed, xác thực thật trên cửa sổ Google Meet – Chrome đang mở, Ruff 0 lỗi trên tệp thay đổi)

**Bối cảnh.** Meeting Guard (ADR-055) chỉ có *Màn hình cuộc họp* (chụp toàn màn hình) và *Camera trực tiếp*. Kịch bản trung tâm của đồ án — camera chính trên Google Meet đã bị gắn deepfake qua OBS Virtual Camera, app desktop phải nhận diện ngay trong lúc họp — cần chấm đúng cửa sổ Meet: chụp toàn màn hình buộc người dùng kéo cửa sổ ImageGuard tránh che ô video và dễ lẫn nội dung màn hình khác. Thử nghiệm trên máy thật cho thấy `QScreen.grabWindow(hwnd)` trả khung đen trên cửa sổ trình duyệt tăng tốc GPU (đo trên Chrome: mean 0,0).

**Quyết định.**

1. **`src/imageguard/ui/widgets/window_capture.py`:** dò cửa sổ top-level Windows bằng ctypes (`EnumWindows`, lọc visible/không thu nhỏ/cạnh ≥240px), gắn cờ cửa sổ họp theo tiêu đề ("google meet", "meet.google.com", "zoom meeting", "microsoft teams", "- meet", "meet -"), sắp xếp hai tầng ưu tiên — cửa sổ Meet mở trong trình duyệt (Chrome/Edge/Firefox/Brave/Opera/Vivaldi) trước các cờ yếu; `window_exists(hwnd)` chặn bắt đầu phiên khi cửa sổ đã đóng.
2. **Chụp bằng `PrintWindow(hwnd, hdc, PW_RENDERFULLCONTENT)` + `GetDIBits` 32bpp top-down → BGR:** cách bắt được nội dung cửa sổ render GPU (đo trên Chrome thật: khung 1938×1158, mean 246,6, std 37,2), thay cho `QScreen.grabWindow` cho khung đen. Cửa sổ đóng/thu nhỏ giữa phiên → lần quét đó trả `None`, banner lỗi và thử lại sau 5 giây (giữ nhịp retry của ADR-055).
3. **`MeetingGuardDialog` ba nguồn:** thêm *Cửa sổ cuộc họp (Google Meet)* giữa *Màn hình cuộc họp* và *Camera trực tiếp*; combo tự chọn sẵn cửa sổ họp sau khi sắp xếp, nút **↻ Làm mới** để dò lại sau khi vào phòng họp; hint riêng cho từng nguồn; JSON/Markdown phiên ghi thêm `window_title`; không áp mask cửa sổ mình vì chỉ chụp đúng cửa sổ đã chọn.
4. **Tài liệu:** README và `docs/ung-dung-thuc-tien.md` chuyển "hai nguồn" → "ba nguồn" kèm bảng chọn; `docs/report/Huong_dan_Test_Meet_That.md` hướng dẫn máy B và kịch bản 1 laptop dùng nguồn cửa sổ (Ghim video của tôi cho self-view), thêm 2 dòng xử lý sự cố.

**Hệ quả.**

- Không cần quyền truy cập API của Meet/Zoom/Teams — đây là thu nhận đúng cái người dùng đang nhìn, sau nén của cuộc họp.
- Phần dò/chụp cửa sổ chỉ chạy trên Windows (`sys.platform == "win32"`); nền khác trả danh sách rỗng/khung `None` và UI gợi ý nguồn màn hình/camera.
- Cửa sổ chỉ được nhận diện khi tiêu đề chứa tên ứng dụng họp; các cửa sổ khác có chữ "meet" trong tiêu đề (ghi chú, tài liệu) vẫn được gắn cờ nhưng chỉ xếp sau cửa sổ trình duyệt thật nhờ mức ưu tiên hai tầng.
- Vẫn giữ nguyên ranh giới ADR-055: sàng lọc dấu hiệu, không phán quyết; nguồn đã qua nén/hiển thị nên tín hiệu vật lý cảm biến có thể mất; cảnh báo phải được xác minh qua kênh khác.

**Kiểm chứng.**

- `pytest tests/test_meeting_guard.py -q` → **15 passed**, gồm 5 test mới: matching tiêu đề (Meet/Zoom/Teams/dương tính giả), sắp xếp ưu tiên cửa sổ trình duyệt, phiên nguồn cửa sổ (payload `window:…` + `window_title` + Markdown "Cửa sổ"), nút ↻ Làm mới, chặn bắt đầu khi không có cửa sổ. `pytest tests/test_ui_a11y_strings.py tests/test_live_demo_studio.py -q` → **22 passed**. Ruff 0 lỗi trên 4 tệp thay đổi.
- **Xác thực thật trên Windows (platform thật, không offscreen):** máy đo đang mở cửa sổ `Google Meet - Google Chrome` → dò 8 cửa sổ, tự chọn đúng cửa sổ Meet (không chọn nhầm cửa sổ khác chứa chữ "Google Meet" nhờ ưu tiên trình duyệt); `PrintWindow(PW_RENDERFULLCONTENT)` chụp khung 1938×1158 không đen (mean 246,6, std 37,2; đối chứng `QScreen.grabWindow` mean 0,0; `PrintWindow` cổ điển flag 0 cũng mean 0,0); engine thật (`deepfake_effort + deepfake_physics + deepfake_screen`) nạp 2,7 giây và chấm khung đó 0,4 giây → `not_applicable`, 0 mặt (đúng vì đang ở trang chủ Meet, chưa vào phòng họp).

## ADR-057: Chất lượng ghép mặt live (XSeg + Laplacian + GFPGAN theo nhịp) & retry dò mặt trên cửa sổ họp

**Ngày:** 2026-12-08 | **Trạng thái:** Đã triển khai; kiểm chứng đích (64 test passed trên 4 file liên quan, Ruff 0 lỗi, đo thật CPU + E2E GUI trên cửa sổ thật)

**Bối cảnh.** Counter-demo: người dùng than "gắn mặt tệ", ảnh chụp cho thấy mặt giả bị lệch/xám và viền cứng — luồng live (mặc định bật "Nhanh") tạo `RealtimeFaceSwapper` với `use_xseg=False, use_laplacian=False`, trong khi class mặc định `use_laplacian=True`; mask ngữ nghĩa XSeg và pha Laplacian (khép biên mượt) bị tắt đúng ở chế độ đang dùng để phát lên Meet. Đồng thời Meeting Guard quét cửa sổ Meet báo "0 mặt" nếu ô video nhỏ vì `detect_faces_details` downscale về cạnh 1280 trước khi dò.

**Quyết định.**

1. **Luồng live luôn bật XSeg + Laplacian:** `_get_realtime_swapper` nay truyền `use_xseg=True, use_laplacian=True`. Đo CPU (1280×720, HyperSwap-256, donor p15): hai cờ này gần như miễn phí (~0,7 s/swap, mask cache sẵn) — lệch bbox mặt sau ghép 0,5–2 px, LAB vùng mặt khớp (Δ≈0). Ảnh so sánh: `data/live_swap_compare/` (1=cũ, 4=mới).
2. **GFPGAN 1.4 theo nhịp, không phải mỗi khung:** `RealtimeFaceSwapper` thêm `restore` + `restore_every` (mặc định 3 ở studio qua checkbox "Phục hồi mặt (GFPGAN)"); `_should_restore()` luôn phục hồi lần swap đầu rồi cách nhịp. Trên CPU GFPGAN ~3 s/lần nên chạy mỗi 3 lần → trung bình ~1,7 s/swap, tracker-compositor vẫn giữ hình mượt; meta có cờ `restored` (cả nhánh gate-reject). `_gfpgan_restore` fail-closed (thiếu model/lỗi → trả frame gốc).
3. **Retry dò mặt khi quét cửa sổ họp:** `detect_faces_details(..., upscale_retry=True)` — lượt đầu không thấy mặt thì dò lại ở cap gấp đôi (tối đa 2560); `FrameAnalyzer` bật sẵn. Khi khung hoàn toàn không có mặt, thêm warning có hướng dẫn ("ghim/phóng to ô video hoặc kiểm tra đúng cửa sổ/nguồn") vào banner và cột Ghi chú; `MEETING_GUARD_NO_FACE` cũng nêu cách xử lý.

**Hệ quả.**

- Trên CPU, mặt ghép nay khít viền + khớp màu + được GFPGAN làm nét định kỳ; trên GPU (TensorRT/DirectML) các bước còn rẻ hơn nhiều.
- Ảnh chụp F5/F9 và pipeline đầy đủ không đổi (vốn đã có enhance GFPGAN + expression sync).
- Live view vẫn mượt nhờ compositor: nền full-fps camera, mặt warp theo mốc hiện tại; nếu đầu quay quá nhanh (jump > 0,45 × khoảng cách 2 mắt) thì giữ khung gốc thay vì dán sai — tránh "ma l cô" khi vật thể chuyển động nhanh.
- Lưu ý triển khai: để tránh "ma kép" (ảnh của bạn), nên dùng checkbox **"Phát lên Virtual Camera cho Meet"** của app thay vì OBS Window Capture chụp cả cửa sổ app (có thể bắt cả preview đang chuyển tiếp).

**Kiểm chứng.**

- `pytest tests/test_realtime_swap.py tests/test_live_demo_studio.py tests/test_meeting_guard.py tests/test_ui_a11y_strings.py -q` → **64 passed**; Ruff 0 lỗi trên các tệp thay đổi.
- Đo thật CPU: base 764 ms, xseg-only 624 ms, lap-only 719 ms, restore-only 3797 ms, xseg+lap 1579 ms; cấu hình live cuối (xseg+lap, restore mỗi 3 lần): [629, 4087, 785, 711, 4348, 675] ms.
- E2E GUI thật (cửa sổ phát `webcam_face_deepfake.mp4` với tiêu đề dạng Meet): Meeting Guard tự chọn đúng cửa sổ, quét đầu chọn được mặt (Effort 0,9954, CoC 0,9594, verdict `suspicious_indication`, lưu evidence PNG); clip mẫu có mặt ở 10/10 khung.

## ADR-058: Chẩn đoán và khắc phục độ trễ + độ mềm của gắn mặt trực tiếp

**Ngày:** 2026-12-18 | **Trạng thái:** Đã triển khai; kiểm chứng đích (550 passed / 13 skipped trên bộ live/swap/UI, Ruff 0 lỗi, trace + benchmark clip cố định; chưa quay webcam thật sau sửa).

**Bối cảnh.** Người dùng báo bản live "gắn mặt realtime khá lag, lại còn nhòe". Trước đó nhánh W6 đã xử lý một nguyên nhân lag riêng: `IMAGEGUARD_SWAP_PROVIDER=auto` có thể âm thầm hạ CUDA → CPU (gen 461–655 ms so với 35–61 ms), kèm nhãn EP thật trên HUD, banner đỏ, launcher `Chay_Live_Demo_CUDA.bat` fail-closed và `PoseDeltaGate` opt-in (journal 18/12). Dù vậy, cùng thời điểm đo trên CUDA vẫn còn lag/nhòe. ADR này chốt ba nguyên nhân kỹ thuật còn lại và cách sửa.

**Bằng chứng trước sửa** (`tools/benchmark.py`, clip `speech-turn` 720p, 90 khung, CUDAExecutionProvider, RTX 3060 Laptop; `data/live_benchmark/w6-current-speech-turn/baseline.json`):
- Preview **20,99 FPS**; capture→preview p50 **85,6**/p95 **109,7 ms**; crop mới **9,66/s**; crop→pasted p50 **224,0**/p95 **303,3 ms**; `seq_gap` p50 4 / p95 6 khung.
- `model_child` p50 **81,9 ms**: generator 31,2 + model_color 14,8 + mask projection 2,3 + align 1,4 ms → còn **~32 ms chưa giải thích**. Microbench `FaceMeshTracker(still=True).detect(crop 256×256)` = p50 **26,7 ms** (max 46,4) khớp phần còn lại: `_fit_current_crop` chạy MediaPipe trên crop sinh, tuần tự trước postprocess.
- `paste_live` p50 **33,3** (p95 43,3) ms; preview image 7,6 ms. Microbench `_adapt_live_lighting` (float32 toàn ROI 252×207) = **5,86 ms**.
- Ảnh xem trước ở cửa sổ mặc định 1400×860: `lbl_live` 630×636 → ảnh 1280×720 bị thu còn **626×352**; phóng to 1920×1080 cũng chỉ **871×490** (đo bằng `_preview_fit_bounds`).
- Trace clip cố định: Laplacian vùng mặt sau ghép / camera ở 3 khung nhìn thẳng = **0,66 / 0,51 / 0,49**; tắt sharpen = 0,51 / 0,34 / 0,34. GFPGAN tắt mặc định ở live nên mặt ghép mềm hơn rõ rệt so với camera.

**Nguyên nhân kỹ thuật.**
1. **MediaPipe căn lưới crop sinh chạy tuần tự** (~27 ms) trong cùng luồng model, trước làm nét/khớp màu → model round-trip 86 ms, texture chỉ cập nhật ~10 lần/s và luôn cũ 4–6 khung. Đây là lỗi thiết kế xếp việc, không phải do máy yếu.
2. **Render worker đơn luồng quá tải**: compositor + HUD + scale preview ~40 ms/khung, vượt chu kỳ 33 ms của camera → preview ~21 FPS, hàng đợi 1–2 khung; `_adapt_live_lighting` còn chuyển LAB float32 toàn ROI mỗi khung.
3. **Viewfinder bị cột phải ép nhỏ**: `QSplitter.setSizes([660, 740])` + stretch 3:2 khiến ảnh 1280×720 chỉ được hiển thị 626×352 ở cửa sổ mặc định; người dùng nhìn nửa độ phân giải nên cảm giác "nhòe" dù khung nguồn nét.
4. **Ảnh sinh HyperSwap 256px + GFPGAN tắt mặc định** vốn mềm; bản làm nét 0,48/0,22 trước đó chỉ nâng Laplacian lên 0,49–0,66 lần camera.

**Quyết định.**
1. **Chạy fit MediaPipe song song với postprocess** (`realtime_swap.swap`, `crop_only=True`): thread `LiveGeneratedFit` đọc crop sinh gốc trong khi luồng chính chạy mask/khớp màu/`_match_local_shading`/`_sharpen_live_crop`/composite; join trước khi trả meta. `IMAGEGUARD_LIVE_FIT_ASYNC=0` giữ đường đồng bộ để A/B. Đo cùng process, 14 khung xen kẽ (host tải cao): p50 129,1→107,9 ms, paired diff p50 −21,9 ms; microbench tách riêng: 31,3→21,1 ms. Landmark trên crop gốc lệch 0,3–0,4 px mean (p95 ~1 px) so với crop sau sharpen; chất lượng benchmark không giảm: miệng 16,8→15,4%, mắt 8,3→7,1%, danh tính 0,619→0,622, flicker 9,6→6,9 (lông mày 63,8→68,3% trên 19 mẫu, nhiễu).
2. **LUT cho `_adapt_live_lighting`** (`tracker_compositor.py`): ba kênh LAB uint8 qua LUT 256 mục thay float32 toàn ROI + rint → 5,86→4,69 ms trên ROI trên, kết quả trùng bit-for-bit (maxdiff 0).
3. **Ưu tiên chiều ngang cho viewfinder** (`live_demo_dialog.py`): stretch 4:1, sizes `[1000, 400]` → `lbl_live` 963×636 tại 1400×860 (ảnh **959×539**, 2,35× diện tích pixel) và 1335×856 tại 1920×1080 (ảnh **nguyên bản 1280×720**, không scale). Cột phải vẫn cuộn được như trước.
4. **Tăng làm nét crop sinh** (`_sharpen_live_crop`): 0,48/0,22 → **0,72/0,30**, sigma 1,15/0,9 → 1,05/0,85, kẹp ±18/±6, rint; `IMAGEGUARD_LIVE_SHARPEN=0` để tắt. Trace cùng clip: Laplacian/camera ở 3 khung nhìn thẳng **0,80 / 0,65 / 0,56** (trước 0,66/0,51/0,49; tắt sharpen 0,51/0,34/0,34); ảnh phóng 2× không thấy halo rõ.
5. **Kết quả đo sau:** (a) lượt tải thấp hơn (`data/live_benchmark/w6-diagnosis/speech-turn-after-overlap/baseline.json`): preview **28,31 FPS** (86/90 khung), capture→preview p50 **62,1**/p95 **83,2 ms**, crop **16,98/s**, crop→pasted p50 **148,9**/p95 **182,4 ms**, `seq_gap` p50 **3**; `model_child` 81,9→**50,0 ms**, `model_round_trip` 86,2→**54,4 ms**, `paste_live` 33,3→**21,6 ms**; (b) lượt lặp lại cuối khi tải host tăng dần (~29→72%; `speech-turn-final`): preview **23,0 FPS**, capture→preview p50 **84,2**/p95 **100,7 ms**, crop **14,0/s**, crop→pasted p50 **174,4**/p95 **217,1 ms**, `seq_gap` p50 **3**, `model_child` **59,0 ms**, `paste_live` **28,9 ms** (preview image tăng 7,6→9,2 ms vì ảnh xem trước lớn hơn); so với baseline (20,99 FPS, p50 85,6/p95 109,7 ms, crop 9,66/s, crop→pasted p95 303,3 ms, model_child 81,9 ms) vẫn cải thiện rõ phần cập nhật mặt dù cùng điều kiện tải xấu. Số end-to-end dao động theo tải host; phần cắt riêng của fit được chứng minh bằng A/B cùng tải.

**Hệ quả và giới hạn.**
- Lag do xếp việc đã giảm: texture mới ~17/s thay vì ~10/s, trễ hiển thị p50 ~62 ms thay vì ~86 ms (vẫn là 2 khung ~33 ms; muốn nét hơn nữa có thể bật "Phục hồi mặt (GFPGAN)" nhưng đổi lại tụt nhịp vì GFPGAN ~0,4 s/lần).
- "Nhòe" được xử lý ở hai phía: hiển thị nhiều pixel hơn ~2,35× ở cửa sổ mặc định và làm nét crop sinh mạnh hơn ~20–30% Laplacian. Không khẳng định giống hệt camera: generator 256 px và GFPGAN tắt vẫn là giới hạn cố hữu.
- Chưa đo webcam thật/Meet sau sửa trong đợt này; các số trên là clip tái lập 720p. Nếu người dùng vẫn thấy chậm, kiểm tra pill EP: `CPU` = đang rơi CPU fallback (dùng `Chay_Live_Demo_CUDA.bat`), không phải cùng nguyên nhân đã sửa.
- Test hồi quy mới: `test_generated_face_fit_overlaps_postprocess_on_worker_thread`, `test_generated_face_fit_sync_fallback_keeps_offsets`, `test_live_viewfinder_gets_most_window_width`; chạy cùng bộ live/swap/UI: **550 passed, 13 skipped**; Ruff 0 lỗi; `git diff --check` sạch.

---

## ADR-059: Chẩn đoán camera thật (laptop + USB) sau ADR-058 — căn CUBIC, sửa GFPGAN crop, giảm tải render/HUD và chống kẹt guard khi detector trễ

**Ngày:** 2026-12-19 | **Trạng thái:** Đã triển khai & kiểm chứng hồi quy; đo lại trên cả 2 camera thật (máy dev còn tải nền cao)

**Bối cảnh.** Người dùng báo sau ADR-058, gắn mặt camera Realtime trên cả **Integrated Webcam** và **USB Camera** vẫn nhòe và chưa mượt. ADR-058 chỉ đo clip 720p tái lập, chưa quay webcam thật. Bốn subagent điều tra song song: camera thực tế, pipeline latency, chất lượng model, runtime/provider.

**Bằng chứng đo được (18–19/12/2026):**
- **Camera:** index 0 = Integrated Webcam (1280×720 MJPG, DSHOW, ~30,2–30,4 fps, 0 trùng/lỗi, ảnh raw nét); index 1 = USB Camera (1280×720 MJPG, ~25,7 fps thật, p95 ~55 ms, stall 90–252 ms, raw mềm/blocky — Laplacian mặt ~107–134 vs ~150–217 của laptop; 640×480 YUY2 nét/pixel hơn nhưng ít pixel và cháy sáng ~17,6%); index 2 = OBS Virtual Camera (không phải camera vật lý). **Kết luận:** camera laptop không phải nguyên nhân; camera USB góp phần thật vào độ mềm và nhịp không đều.
- **Chất lượng (clip 720p, CUDA, đo theo tỉ lệ Laplacian vùng mặt so với camera):** warp align `INTER_LINEAR` là mất nét kỹ thuật lớn nhất (round-trip chỉ còn ~0,40–0,55; đổi `INTER_CUBIC` đưa tỉ lệ sau ghép 0,849→0,969 và generator raw +20%, tốn ~1–2 ms). Checkbox *Phục hồi mặt (GFPGAN)* bị lỗi ngược: bỏ `crop_only`, bỏ sharpen, chạy GFPGAN trên full-frame đã mờ nửa phân giải rồi compositor vẫn lấy `face_crop` chưa phục hồi → tỉ lệ 0,807→0,513 kèm ~446 ms khựng mỗi lần. Fallback remap compositor `INTER_LINEAR` mất 14–28% nét khi thiếu `fit_offsets`. Model HyperSwap 256 px mềm hơn camera một phần; FaceDancer HQ-256 nhọn hơn (0,904 so với 0,570 khi chưa sharpen, generator 26 vs 34 ms) nhưng đánh đổi danh tính (cos thấp hơn) nên không đổi mặc định.
- **Pipeline/mượt (kể cả máy dev còn tiến trình Java/Chrome nền 40–100% CPU):** runtime chọn CUDA đúng ở cả `run_app.bat` (`auto`) và `Chay_Live_Demo_CUDA.bat` (`cuda`), GPU còn trống VRAM; tuy nhiên render worker đơn luồng tốn ~30 ms compositor khi người dùng đeo kính (ROI ~489×488, bật dò gọng/tròng/mắt/máy) + ~9–11 ms HUD/QImage preview, vượt ngân sách 33 ms; texture chỉ cập nhật ~11–17 lần/s (seq_gap 3–5 khung). Dưới tải CPU cao, `_schedule_live_neural_swap` bỏ inference khi detector trễ >1 khung → không có texture mới → `_profile_hold` giữ và loại texture cũ (`stale_profile`) khiến 0/50 khung được ghép, nháy mặt thật; sau sửa chỉ còn 154/161 khung pasted (6 held lost_lenses, 1 none). Kiểm tra interleaved trên khung kính thật: bỏ motion maps tiết kiệm ~3,9 ms, bỏ relight ~4,4 ms; các feature khác (model eyes/blink/lens/fringe) không đáng kể.

**Quyết định.**
1. **Căn mặt `INTER_CUBIC`** cho `align_face_gated` và `_align_face` (`neural_swap.py`) và fallback remap RGB của compositor (`tracker_compositor.py`).
2. **`_sharpen_live_crop` mức 0,90/0,34** (sigma 1,02/0,82, kẹp ±24/±7) — với align CUBIC đạt ~1,10 tỉ lệ Laplacian (halo trung bình 0,32 mức L, ~3,8% pixel vượt >2 mức, không clip đáng kể); `IMAGEGUARD_LIVE_SHARPEN=0` để tắt.
3. **Sửa đường GFPGAN live:** thêm `_gfpgan_restore_crop` chạy `enhance_face` trực tiếp trên crop 256 px đã căn template; `crop_only=True` luôn giữ đường crop (kể cả khi bật restore), không tắt sharpen ở các khung không restore, fail-closed về crop gốc nếu thiếu model/lỗi. Trên ảnh demo crop 256 px: `ok=True`, Laplacian 268→398 (+48%), thời gian ~0,45 s/lần sau lần nạp đầu (vẫn là lựa chọn chất lượng tối đa, mặc định tắt).
4. **Giảm tải render worker:** `_fit_live_preview_bgr` scale preview bằng `cv2.resize` (`INTER_LINEAR`, hoặc `INTER_AREA` khi thu nhỏ <0,6) + vẽ HUD trên ảnh preview nhỏ với toạ độ bbox/landmark đã scale + chuyển QImage không scale lại bằng Qt (trước đây Qt SmoothTransformation 1280×720→959×539 tốn ~22 ms so với ~1–3 ms cv2; tiết kiệm ~15 ms); throttle `LiveHands` mỗi 2 khung (`IMAGEGUARD_LIVE_HANDS_EVERY`) và không chặn render worker chờ future bàn tay (trước đây chờ tới 4 ms/khung).
5. **Chống kẹt guard do detector trễ:** model worker chấp nhận detector trễ tới 3 khung (`_LIVE_MAX_DET_LAG_FRAMES`, cùng ngưỡng renderer hiệu chỉnh pose) thay vì bỏ inference khi trễ >1; sau khi đã có texture live, một khung thiếu `fit_3d` ngắn không nháy về mặt thật (`waiting_3d` chỉ áp dụng trước texture đầu tiên; `_LiveProfileGuard` vẫn giữ giới hạn stale). Cập nhật tooltip "Nhanh"/"GFPGAN" cho đúng hành vi hiện tại.

**Đo lại trên camera thật (dialog Live Demo thật, provider `auto` → CUDA):**
- **Lượt đo cuối khi máy đủ RAM/CPU (10:05 ngày 19/12/2026: trống 11,85 GB RAM vật lý / 18,27 GB commit, CPU 23,3%, cả 2 camera thấy mặt):**
  - **Integrated Webcam:** raw 30,13 fps (p50 32,8 / p95 51,8 ms); gắn mặt **23,84 fps** (237/237 khung `pasted`, 0 held), p50 40,2 / p95 58,7 ms; texture **16,9/s**, seq_gap p50 3 / p95 4; CUDA `EP: CUDA · 26 ms` (generator 25,4 + postprocess 7,6 + composite 2,6 ms); tỉ lệ nét mặt sau ghép / raw **0,926**.
  - **USB Camera:** raw **17,4 fps** trong phiên này (p50 61,0 / p95 78,4 ms; thấp hơn mức 25,7 fps đo trước đó, phụ thuộc điều kiện/camera), gắn mặt **17,24 fps** (172/172 khung `pasted`) — pipeline bám sát 99% nhịp raw nên độ mượt bị chặn bởi chính camera USB; texture 14,64/s, seq_gap p50 2 / p95 2; `EP: CUDA · 25 ms` (25,7 + 10,9 + 3,7 ms); tỉ lệ nét sau ghép / raw **1,164** (raw USB vốn mềm).
- Lượt đo dưới tải nền nặng hơn trước đó (CPU 40–60%, chưa có sửa preview): Integrated giữ 154/161 khung pasted, texture 11,4/s, tỉ lệ nét 0,88–1,02, preview 16–18 fps; xác nhận các sửa preview/HUD + guard đưa lại **23,8 fps, 0 held** khi CPU thoáng.
- Giới hạn: chưa xác nhận trên Meet/OBS thật sau sửa; với người đeo kính, compositor ~30 ms nên Integrated đạt ~24 fps chứ chưa 30 fps trên host này; USB vẫn mềm/không đều do cảm biến/nén 720p (640×480 YUY2 chỉ nên thử như lựa chọn riêng, không đổi mặc định). Nếu người dùng vẫn chậm: kiểm tra pill `EP: CUDA` (không phải CPU), đóng tiến trình nền nặng, và cân nhắc tắt bớt hiệu ứng kính/tay nếu cần 30 fps.

**Kiểm chứng.** Thêm `tests/test_live_w6_quality_fixes.py` (căn CUBIC, compositor fallback CUBIC, sharpen halo, preview downscale+HUD, detector lag 3 khung, waiting_3d không nháy sau texture đầu) và cập nhật `tests/test_realtime_swap.py` cho contract `crop_only` khi restore; bộ live/swap/UI liên quan xanh (173 passed, 3 skipped trước đợt sửa tooltip; 115 passed, 3 skipped sau đợt tooltip + a11y).

---

## ADR-060: Nút tự kiểm tra đọc lại OBS Virtual Camera, sửa guard `lost_lenses` khi detector trễ và xác nhận `deepfake_effort` trên OBS live

**Ngày:** 2026-12-19 | **Trạng thái:** Đã triển khai & kiểm chứng hồi quy; đo live qua OBS Virtual Camera (không có cuộc gọi Meet thật trong phiên)

**Bối cảnh.** Đo Live Demo → OBS Virtual Camera → đọc lại OBS (đúng luồng webcam Meet nhận) trên camera 0/1 cho thấy: (1) nút *Kiểm tra Deepfake bằng model* trước đây chấm `_last_vcam_frame` BGR trước khi qua OBS nên báo suspicious dù khung OBS readback (NV12 4:2:0) có thể trượt `deepfake_physics` (0,24 no_indication khi thiếu model Effort); (2) khi máy tải cao/detector trễ >7 khung nhưng mesh hiệu chỉnh vẫn còn, guard gọng kính `lost_lenses` bật nhầm và đẩy placeholder “Đang chờ khung ghép mặt…” lên OBS (~0,47 s trong một cửa sổ 8,4 s ở lần đo trước); (3) model `deepfake_effort` optional chưa có trong workspace nên self-check chỉ còn physics.

**Quyết định.**
1. **`capture_obs_readback` (`evaluation/virtual_camera.py`) + `_VcamCheckWorker`:** worker đọc lại khung từ OBS Virtual Camera qua DirectShow (chỉ thử các index từ số webcam vật lý trở đi, bỏ qua camera nguồn, ưu tiên index đã biết, đối chiếu thumbnail với khung gửi để không nhận nhầm webcam vật lý), rồi chấm khung đó bằng `deepfake_effort + deepfake_physics`. Không đọc lại được thì fallback khung gửi trước OBS; nhãn ghi rõ `Tự kiểm tra (khung OBS)` hoặc `Tự kiểm tra (trước OBS)`. Cache index OBS thành công; reset khi dừng live.
2. **Sửa guard gọng kính (`live_demo_dialog.py::_compose_live_frame`):** `lost_lenses` chỉ kích hoạt khi tracker thực sự không có mesh (`mesh is None`) quá `max_untracked_frames`; trường hợp detector trễ nhưng vẫn có mesh hiệu chỉnh (`mesh_current=False`, `mesh` khác None) không còn bị coi là mất kính/che khuất nên không phát placeholder lên OBS. Mất mesh thật (che mặt/quay đi) vẫn giữ nguyên hành vi hold/fail-safe như test cũ.
3. **Tải model optional `deepfake_effort`** bằng `scripts/download_models.py --only effort` (606.827.883 B, SHA-256 pin khớp; `models/` nằm trong ignore, không commit).
4. **Giảm giật nhịp hiển thị còn lại:** tách dựng preview (HUD + `QImage`) sang `_live_preview_pool` riêng (vẫn ngoài GUI thread theo contract hiện có) và kích render kế tiếp ngay khi compose xong, trước khi dựng preview; thêm signal `_live_cam_frame_ready` phát từ camera reader để UI bắt đầu tick ngay theo nhịp camera thay vì chờ pha timer 16 ms. Preview chậm hiếm khi xảy ra thì chỉ giữ 1 khung chờ mới nhất (bounded queue), generation cũ bị bỏ qua theo token.
5. **Sửa nhòe khi giơ tay lên mặt:** `LiveHands` trước đây chỉ dò mỗi 2 khung render (`IMAGEGUARD_LIVE_HANDS_EVERY=2`) và khung xen kẽ **bỏ hẳn `preserve_hand`** — bàn tay bị mặt ghép đè lên xen kẽ với khung giữ bàn tay thật, gây nhòe/ma rõ khi tay che mặt. Nay vẫn dò mặc định **2 khung/lần** (giảm tải CPU MediaPipe ~20–36 ms, giữ ~30 fps; đặt `IMAGEGUARD_LIVE_HANDS_EVERY=1` để dò mọi khung) nhưng **mọi khung render đều được phủ bàn tay**: khung dò mới dùng mask cùng khung, khung xen kẽ hoặc future chưa xong dùng lại `HandMask` gần nhất (trễ ≤1 khung); schedule cho cả engine Nhanh/đầy đủ/classical, chờ future tối đa 6 ms rồi fail-open.
6. **Đo hiệu năng sau sửa (Live Demo thật, camera 0, CUDA, OBS 1280×720):** cửa sổ ghi nhận `present_fps_2s` **28,52–30,08 fps** (p50 **32,66–34,17 ms**, p95 **44,99–51,45 ms**); `apply_swap` 30,57–32,37 ms, `preview_build` 7,23–8,05 ms chồng lấp, `tick_total` 40,3–43,3 ms, `tick_ui` 0,12–0,17 ms; so với trước sửa nhịp hiển thị chỉ ~21–27 fps (p50 ~46,6 ms/p95 ~65,9 ms ở harness) người dùng xác nhận đã cải thiện rõ.
7. **Nguyên nhân chính vụ “giơ tay lên mặt là nhòe” (đo live + screenshot):** khi bàn tay che mắt/kính, FaceMesh mất dấu (`mesh=None`) quá 7 khung nên guard gọng kính vào `held/lost_lenses` và giữ raw camera suốt lúc tay che — status live ghi `held`, `reason=lost_lenses`, `frames_since_lenses=139`, `_live_swap_ready=False`; UI hiện raw camera (mờ/hạt) + HUD thay vì mặt ghép, OBS phát placeholder. Sửa:
   - Lưu `HandMask` bàn tay gần nhất + `hand_overlaps_face` (`live_hands.py`) để biết bàn tay đang giao hộp mặt; khi `hand_covering_face=True`, `_compose_live_frame` **không hold raw** do `lost_lenses`/`stale_profile` mà tiếp tục composite bằng 5 điểm + `preserve_hand` phủ bàn tay thật lên trên; tạm dừng model worker sinh texture mới từ crop dính bàn tay (giữ texture sạch cuối cùng, warp theo pose hiện tại).
   - Dò bàn tay cho **mọi engine** khi compositor có thể paste (không chỉ fast neural); mặc định dò 2 khung/lần nhưng dùng cache `_live_last_hand` phủ mọi khung xen kẽ (không bỏ khung nào), chờ future cùng khung tối đa **6 ms** rồi mới fail-open (`hand_timeout`/`hand_pending`), ghi `hand_busy` nếu worker đang bận, và lỗi inference tạm thời không tắt HandLandmarker cả phiên (chỉ tắt khi thiếu/hỏng model hoặc checksum).
   - Sửa hình học matte bàn tay (`hand_mask`): nới convex hull lòng bàn tay thêm `palm_margin=0.06×span` để lòng bàn tay đục tới mép da, giảm nhẹ bán kính ngón `(0.145,0.13,0.13,0.12,0.11)` để không phủ raw ra ngoài ngón, và `preserve_hand` blend cả vùng mềm `alpha>0.01` (không bỏ sót dải viền mỏng).
8. **Gia cố vòng đời preview theo audit subagent:** giữ tham chiếu `_live_preview_job` tới khi slot completion chạy, chỉ bật `cancelled` khi reset/discard; `_discard_live_preview` hủy preview cũ trước khi trình bày lỗi render/model-failure đồng bộ để preview cũ không ghi đè trạng thái lỗi/khung đã gửi OBS; `_build_live_preview` chuyển thành `staticmethod` không giữ `self`, mỗi job dùng signals riêng không parent; `_shutdown_workers` log cảnh báo nếu pool còn chạy quá 500 ms.
9. **Team 3 subagent (2026-12-19):** 3 subagent read-only chạy song song — audit blur bàn tay/che mặt, audit pipeline preview/threading/OOM, quét toàn repo phụ thuộc `IMAGEGUARD_LIVE_HANDS_EVERY` và tài liệu/test — đã tích hợp toàn bộ phát hiện high/medium-confidence ở mục 7–8; cập nhật `docs/demo-script.md`, `docs/user-guide.md`.
10. **Sửa rò rỉ bộ nhớ ~5 MB/khung làm OOM camera sau vài phút live:** `_StudioWorker` (và `_VcamCheckWorker`) gọi `setAutoDelete(False)` nên QThreadPool/PySide giữ wrapper + closure của **mọi** worker đã chạy (closure render giữ `frame`, closure preview giữ `raw`+`output` 720p ~5,4 MB); `_on_live_render_done`/`_on_live_preview_done` chỉ bỏ tuple job nhưng worker/closure vẫn bị giữ. Bằng chứng: cửa sổ live tăng từ ~2,1 GB lên ~9,0 GB RAM trong ~1 phút rồi `cv2.VideoCapture.read` ném `SystemError` (dừng live); harness tổng hợp 200 khung 720p (không camera) tăng **1071 MB** (`render_only` +396,8 MB, `preview_only` +793,1 MB). Sửa: `setAutoDelete(True)` cho `_StudioWorker` và `_VcamCheckWorker`; vẫn giữ tuple job để truy cập `cancelled`/token tới khi completion (thuộc tính Python còn nguyên sau khi C++ worker tự xoá). Đo lại cùng harness: `render_only` **+0,2 MB**, `preview_only` +5,7 MB, cả hai **+12,8 MB** sau 150 khung (hết rò rỉ ~5 MB/khung).
11. **Không mất mask bàn tay khi future xong muộn sau timeout 6 ms:** `LiveHands.latest()` harvest task đã hoàn tất (kể cả task trước vừa xong sau timeout) và trả `(mask, serial)`; dialog chỉ ghi đè cache khi `serial > 0` và khác serial đã dùng (serial 0 = chưa có task nào xong, không được xoá cache hiện có). Tránh trường hợp khung submit timeout rồi future xong ngay sau đó nhưng khung xen kẽ bị mất mask/không phủ tay.
12. **Kiểm chứng live bản cuối (2026-12-19 14:10–14:13, cửa sổ thật PID 16152, camera 0, CUDA, OBS 1280×720, cửa sổ vẫn mở sau khi bàn giao):** cửa sổ `visible=True`, `active=True`, `ready=True`, `error_label=''`, `compositor_state='pasted'`. Khi người dùng giơ tay che mặt, snapshot 3 giây/lần ghi `hands=1`, `hand_pixels≈7446–7663`, `hand_cached=True` ở khung xen kẽ — **không còn `held/lost_lenses`/raw**; RSS 411,5 → ~453–459 MB ổn định qua ~3 phút (hết phình bộ nhớ), tiến trình con `pythonw` 459 MB. FPS trong lúc đó 15,0–21,1 (p50 48–73 ms, p95 62–109 ms, `apply_swap` ~42–47 ms, `seq_gap` lớn do model worker tạm dừng sinh texture khi tay che mặt) trong bối cảnh **CPU hệ thống tải 87%** do tiến trình nền khác — không phải phép đo sạch; phép đo sạch trước đó vẫn 28,52–30,08 fps (mục 6). Người dùng xác nhận “đã cải thiện rõ ràng hơn”.

**Bằng chứng live (2026-12-19, Live Demo thật, CUDA, OBS Virtual Camera 1280×720):**
- **Nút tự kiểm tra (camera 0, `source=obs_readback`, `readback_index=2`):** nhãn `Tự kiểm tra (khung OBS): Có dấu hiệu nghi vấn · deepfake_effort=0,97 · deepfake_physics=0,76`; Effort `suspicious_indication` (0,9727), physics `inconclusive` (chroma 4:2:0 ratio 0,15, giữ thận trọng) — chứng minh nút đã chấm đúng khung OBS thay vì khung trước OBS.
- **Harness 8 mẫu/camera (đọc lại OBS + so khớp khung gửi):** trên camera 0 sạch (người ngồi thẳng, không che mặt): 175/175 khung `pasted`, 0 khung waiting trên OBS; readback 30,12 fps (unique 20,92 fps, trùng 30,6%); Effort readback **8/8 suspicious** (0,840–0,986), submitted 8/8 suspicious, raw thật 8/8 no_indication; physics readback chỉ 3/8 suspicious (còn lại inconclusive/no_indication do 4:2:0); cosine OBS↔submitted **0,942**, cosine OBS↔donor **0,555** (raw↔donor ~0,03–0,08 ở hiệu chuẩn trước), cosine OBS↔raw thật **0,259**. Trên camera 1 khi người dùng che mặt bằng tay (6/8 mẫu bị che): guard hold/none + placeholder OBS 5,56% (streak tối đa 0,202 s) hoạt động đúng chức năng an toàn; các khung còn mặt Effort readback 6/7 suspicious (1 inconclusive 0,65 khi tay che một phần).
- **Giới hạn:** chưa có cuộc gọi Google Meet thật với máy B trong phiên này (OBS Virtual Camera readback là thiết bị Meet tiêu thụ; lớp nén WebRTC/Meet chưa đo); Effort trên CPU mất ~0,15–0,44 s/khung tùy lần nạp nên lần bấm đầu có thể chậm vài giây; `deepfake_physics` một mình không đủ tin cậy sau 4:2:0 OBS.

**Kiểm chứng hồi quy.** Thêm test cho `capture_obs_readback` (chỉ dò index OBS, khớp/lệch khung, preferred), worker tự kiểm tra (chọn readback/fallback + source name), nhãn UI `(khung OBS)`/`(trước OBS)` và wiring nguồn/start_index/skip_index; thêm test `test_detector_lag_corrected_mesh_does_not_false_hold_glasses`, `test_live_camera_frame_signal_ticks_immediately_only_when_idle`, `test_live_render_done_kicks_next_render_before_preview_job`, `test_hand_over_face_keeps_compositing_instead_of_raw_hold`, `test_preview_done_after_error_is_discarded`, `test_reset_keeps_preview_worker_reference_until_completion`, `test_live_hands_submit_default_pacing_all_engines` (cả `_live_mesh_requested=False` và env override), `test_cached_hand_mask_restores_hand_on_non_submit_frame`, `test_late_hand_future_is_harvested_for_next_cached_frame`, `test_hand_overlaps_face_only_inside_bbox`, `test_hand_detect_transient_error_does_not_disable_for_session`, `test_fingertips_and_palm_visible_but_not_empty_space` (mép lòng bàn tay alpha>0.99), `test_live_studio_workers_auto_delete_enabled` và `test_vcam_check_*`; sau thay đổi harvest future muộn, bộ focused 4 file (`test_live_hands`, `test_live_demo_studio`, `test_live_w6_quality_fixes`, `test_virtual_camera`) **144 passed, 3 skipped**; broad 20-file **478 passed, 6 skipped** ở checkpoint trước; Ruff 0 lỗi trên file sửa; `git diff --check` sạch (chỉ cảnh báo CRLF).

## ADR-061: Hoàn thiện khớp mặt (YuNet anchor, kính khi mesh stale, pose sau held, One-Euro, foreground/mesh recovery) + tự kiểm tra đa khung + giảm jitter

**Ngày:** 2026-12-19 | **Trạng thái:** Đã triển khai & kiểm chứng hồi quy (bản live cuối chờ người dùng ngồi vào camera để chấm lại; hồi quy synthetic/unit đã xanh)

**Bối cảnh.** Đợt rà soát read-only thứ 2 gồm 3 subagent (chất lượng khớp mặt–hình học, model tự kiểm tra OBS, pipeline/mượt–vòng đời) tìm thêm các điểm chưa hoàn thiện có bằng chứng code/số liệu: (1) `_det_worker` trộn anchor 5 điểm MediaPipe `mesh_anchors` vào `det` khi tracker chạy, trái contract YuNet anchor của `test_live_neural_worker_registers_yunet_anchor_semantics` → lệch ~0,06 eye-span và méo khi quay đầu; (2) frame mesh-stale-liên-tiếp thứ 2 mất bảo vệ tròng kính do điều kiện `last_decision.mesh_current`; (3) bỏ hiệu chỉnh optical-flow khi frame trước `held` dù texture cũ còn; (4) filter One-Euro của `RealtimeFaceSwapper` không đồng bộ sau chuỗi `exact_mesh`; (5) `foreground` không bao giờ re-seed khi người dùng rời khung rồi quay lại vị trí khác; (6) một exception MediaPipe tạm thời khóa `mesh_failed=True` cả phiên; (7) tự kiểm tra chỉ chấm 1 khung đơn lẻ, bỏ qua `degraded`/verdict từng model, physics 4:2:0 có thể nâng verdict, chấm tới 4 mặt, đọc lại OBS chỉ so MAD 64×36 lỏng và không có tiến độ/hủy; (8) self-check/worker chưa hủy khi đóng, OBS Virtual Camera bị gác sau preview build (~11 ms), future bàn tay vẫn chờ 6 ms, cache tay không có hạn tuổi, shutdown chưa đóng tracker prewarm.

**Quyết định.**
1. **YuNet là nguồn anchor 5 điểm duy nhất (`live_demo_dialog.py::_det_worker`):** luôn chạy `detect_faces_details(frame, 640)` để chọn `det` (bbox + 5 mốc YuNet); MediaPipe chỉ gắn `mesh`/`mesh_view`/`mesh_depth` khi `matched_mesh(frame, det[0])` khớp hộp mặt. Không còn `det = mesh_result[0]`. Lỗi inference MediaPipe tăng đếm liên tiếp, chỉ khóa sau `_LIVE_MESH_ERROR_LIMIT=5` lỗi liền nhau; thành công reset đếm. Foreground chỉ re-seed sau `_LIVE_FOREGROUND_LOST_FRAMES=12` khung liên tiếp **không có mặt nào** (rời khung/che camera); nếu vẫn thấy mặt lạ không khớp foreground thì giữ mục tiêu cũ.
2. **Giữ bảo vệ kính qua chuỗi corrected stale mesh (`tracker_compositor.py`):** nhánh lens recheck dùng landmarks 5 điểm hiện tại (không dùng mesh stale) khi `last_decision.camera_lenses=True` và `now - _lens_confirmed_at <= eyewear.max_gap_s`; recheck không gia hạn `_lens_confirmed_at` nên vẫn đóng đúng deadline (không kéo dài vô hạn). Test `test_recheck_missing_mesh_frames_use_current_lenses_within_gap` thay assertion cũ khóa giới hạn 1 frame.
3. **Hiệu chỉnh pose stale kể cả sau frame `held`:** điều kiện vào block `correct_stale_pose_transform`/late-mesh đổi thành `swap_on and (self._live_swap_ready or has_texture) and det is not None and frames_behind > 0`; texture cũ không bị dán bằng mốc thô lệch 1–3 khung rồi giật về.
4. **Đồng bộ One-Euro sau exact mesh (`realtime_swap.py`):** nhánh `exact_mesh` gọi `self._filter.reset(); self._filter.filter(raw_pts)` trước `pts_f = raw_pts`, để lần fallback sau không trộn pose hiện tại với pose cũ trước chuỗi exact.
5. **Tự kiểm tra đa khung + chấm kĩ hơn (`virtual_camera.py`, `live_demo_dialog.py`):**
   - Thêm `capture_obs_readback_frames(expected_bgr, frames=3, ...)`: mở OBS một lần, khớp khung đầu bằng MAD 64×36 **và** tương quan luma chuẩn hoá (≥0,55 khi ảnh có cấu trúc; ảnh phẳng dùng MAD≤12), kiểm tra tỉ lệ khung, thu tiếp tối đa `frames` khung khác biệt (dedupe MAD ≥0,5, tránh khung trùng 30–36% của OBS) trong giới hạn số lần đọc; `capture_obs_readback` giữ nguyên API gọi lõi `frames=1`. Env `IMAGEGUARD_VCAM_CHECK_FRAMES` (mặc định 3, clamp 1–5).
   - `_VcamCheckWorker` đọc burst, chấm từng khung bằng `FrameAnalyzer` trên cfg clone `max_faces=1` cho Effort+Physics (chỉ mặt chính, không sửa cfg gốc), bỏ khung `face_count<=0`/không có điểm hợp lệ, lọc tương đối độ nét <25% khung nét nhất khi có ≥2 khung, tổng hợp **median điểm + bỏ phiếu đa số verdict** từng method. Effort là model quyết định trên OBS 4:2:0; Physics chỉ tham khảo, không tự nâng verdict khi Effort đã chấm được; thiếu Effort thì fallback verdict đa số kèm cảnh báo degraded. Toàn bộ khung không mặt trả `NOT_APPLICABLE` + lý do “không thấy mặt rõ”, không quy thành `NO_INDICATION`.
   - Nhãn UI hiển thị `Tự kiểm tra (khung OBS · k/n khung): <verdict> · Effort=0,xx (nghi vấn) · Physics=0,xx (chưa đủ cơ sở)` + ghi chú; tooltip có nguồn/khung hợp lệ/verdict từng method/degraded/lý do fallback; nút có tiến độ “Đang đọc lại OBS…”/“Đang chấm khung i/n…”, cancel event truyền vào `FrameAnalyzer.analyze` và `_shutdown_workers`; lỗi reset stylesheet; guard `_closed` ở các slot self-check.
6. **Giảm jitter & gửi Meet sớm hơn (`live_demo_dialog.py`):**
   - `_on_live_render_done` đẩy `result.output[0]` lên `_send_virtual_camera` ngay khi render xong (trước kick/preview), lưu map `_live_vcam_early_sent` (giữ tối đa 4 khung để không trùng id) để preview completion **không gửi trùng** và không ghi đè `_live_swap_ready`/`_swap_error_msg` mới hơn bằng tuple cũ; nhánh direct/error/model_failure vẫn gửi/clear_pending fail-safe như cũ.
   - `_submit_live_render`: bỏ chờ future bàn tay 6 ms (`result(timeout=0.0)` sau compose — nếu xong thì dùng mask cùng khung, chưa xong dùng cache/harvest kế); cache `_live_last_hand` có timestamp, hết hạn sau `IMAGEGUARD_LIVE_HANDS_MAX_AGE_MS` (mặc định 250 ms, clamp 50–2000) → clear mask + `_live_hand_covers_face=False` để model worker chạy lại và không phủ bàn tay “ma”.
7. **Vòng đời/shutdown:** `_shutdown_workers` set cancel vcam-check, `stop_live_preview()` trước khi trả model, chụp `model_failed` trước `_reset_live_swap` (sửa cả `stop_live_preview` vì reset xóa cờ lỗi), chờ neural thread tối đa 0,2 s trước khi trả shared pool (nếu còn chạy thì `keep_warm=False` để đóng an toàn), đóng `_mesh_prewarmed_video` còn sót, log cảnh báo nếu `_vcam_pool.waitForDone(3000)` hết hạn.

**Kiểm chứng hồi quy.** Test mới: `test_det_worker_keeps_yunet_anchors_when_mesh_present`, `test_mesh_tracker_transient_error_does_not_disable_session`, `test_foreground_reseeds_after_sustained_empty_frames`, `test_live_corrects_stale_pose_after_held_frame_with_texture`, `test_recheck_missing_mesh_frames_use_current_lenses_within_gap`, `test_live_fallback_after_exact_mesh_uses_current_pose`, `test_capture_obs_readback_frames_collects_unique_frames`, `test_capture_obs_readback_rejects_different_scene_with_similar_mean`, `test_vcam_aggregate_multiframe_median_and_effort_primary`, `test_vcam_check_labels_frames_verdicts_and_failure_reset`, `test_vcam_check_cfg_limits_to_primary_face_without_mutating`, `test_vcam_worker_cancel_stops_before_analyzing`, `test_live_render_publishes_virtual_camera_before_preview_and_dedupes`, `test_shutdown_releases_shared_model_after_stop_and_keeps_warm`, `test_shutdown_closes_unused_prewarmed_mesh_tracker`, `test_expired_cached_hand_mask_is_dropped_and_unlocks_model`, `test_pending_hand_future_does_not_block_render_wait`. Bộ broad 20-file live/swap/UI/virtual-camera/meeting-guard sau thay đổi cuối: **496 passed, 6 skipped**; Ruff 0 lỗi trên file sửa; `git diff --check` sạch (chỉ cảnh báo CRLF).

**Giới hạn / chưa làm.** Chưa gọi Google Meet thật với máy B (NOT_RUN); optical-flow correction vẫn chạy trên GUI thread (~vài ms/lần khi detector trễ) — chưa chuyển vào render worker do rủi ro cao với invariant pose/late-mesh/fail-closed, ghi nhận là residual risk; self-check đa khung vẫn do người dùng bấm nên có thể chiếm CPU ~vài trăm ms–vài giây (có tiến độ + cancel), không tự chạy nền liên tục; việc đọc lại OBS vẫn dựa trên `start_index = số webcam QtMultimedia` và đã đo đúng index 2 trên máy này.

## ADR-062: Team 4 subagent — giảm lag detector, cô lập self-check khỏi tiến trình UI, khôi phục 3D/stale_profile & chặn tự quay vòng OBS

**Ngày:** 2026-12-19 | **Trạng thái:** Đã triển khai & kiểm chứng live (Google Meet thật với máy B vẫn NOT_RUN)

**Bối cảnh.** Sau ADR-061, đo live thật (camera 0, OBS, RTX 3060 6GB, máy còn ~1–3GB RAM trống) phát hiện: `_det_worker` chạy YuNet@640 + MediaPipe tuần tự ~45–90ms/frame → det trễ 2–4 khung, `seq_gap` 7–13, guard `stale_profile` tự dời `hold[1]` mỗi lần cài fresh nên kẹt held; self-check trong tiến trình UI giữ ~1,2–1,8GB RSS + tranh `_DETECTOR_LOCK`/CUDA với swap child làm live tụt còn ~15 fps và held; idle không mặt render 2× mỗi khung camera; chọn OBS Virtual Camera làm camera nguồn gây tự quay vòng; lỗi fit MediaPipe đơn lẻ khóa fit 3D cả phiên; fallback warp RGB dùng INTER_LINEAR. 4 subagent read-only audit song song (detector lag/held, self-check/memory, Meet/OBS/3D UX, rò rỉ/lifecycle) đã chỉ ra nguyên nhân và test hồi quy.

**Quyết định.**
1. **Detector thích nghi (`live_demo_dialog.py::_det_worker`):** YuNet là nguồn anchor 5 điểm duy nhất; chạy YuNet đầy đủ theo chu kỳ `IMAGEGUARD_LIVE_YUNET_EVERY` (mặc định 3), các khung xen kẽ theo dõi chính anchor YuNet bằng `correct_stale_pose_transform` (flow fail → chạy YuNet ngay khung đó, fail-closed); stats có `yunet_ms/mesh_ms/flow_ms/tracked_anchors`. `MeshInputConfig.foreground_window` mặc định bật cho `FaceMeshTracker(track_view=True)` (live, pixel-identical với full resize theo test). Mesh wait dùng deadline thích nghi `min(45ms, max(24ms, det_ms+8ms))`, bỏ wait khi det đã trễ >1 khung; thay literal 3 bằng `_LIVE_MAX_DET_LAG_FRAMES`; siết guard refine để không render lặp 2×/seq khi det/mesh đều None (idle).
2. **Stale profile có ngữ cảnh 3D:** texture đủ 3D (`_live_comp_has_mesh and _live_comp_has_depth`) dùng `_live_comp_view` + tuổi texture/yaw của guard thay vì kẹt `frame_gap>7` khi `mesh_current=False`; texture thiếu mesh vẫn fail-closed theo gap.
3. **Self-check cô lập (`evaluation/vcam_self_check.py` mới, Qt-free):** toàn bộ đọc burst OBS + `FrameAnalyzer` Effort/Physics + aggregation chạy trong tiến trình `spawn` ngắn hạn (`_vcam_self_check_child`) có timeout/cancel/kill, priority BELOW_NORMAL, ORT `IMAGEGUARD_ORT_INTRA_THREADS=2` + `IMAGEGUARD_ORT_COMPACT=1` (tắt arena/mem-pattern), nghỉ 120ms giữa khung; parent chỉ nhận dict thuần (round-trip qua `result_to_payload/from_payload`), không lưu `_vcam_check_analyzer` (`=None`), guard bỏ qua khi model đang warming; env mới `IMAGEGUARD_ORT_INTRA_THREADS`, `IMAGEGUARD_ORT_COMPACT`, `IMAGEGUARD_VCAM_CHECK_TIMEOUT_S` (mặc định 45s). Giữ nguyên thuật toán Effort-primary/median/đa số + max_faces=1 + nhãn/tooltip hiện có.
4. **Khớp 3D/nét & ổn định:** `RealtimeFaceSwapper._fit_current_crop` đếm lỗi liên tiếp (chỉ khóa sau 5 lỗi, reset khi thành công/`reset()`); fallback warp RGB (không mask) đổi sang `INTER_CUBIC` cho cả texture hiện tại và texture fade trước (tránh lệch baseline fade).
5. **UX/Meet an toàn:** chặn `_start_meet_camera` nếu camera nguồn tên OBS/Virtual Camera (kèm thông báo tự quay vòng), `_physical_camera_count()` loại tên ảo khi tính `readback_start_index`; cảnh báo camera đã lưu không khả dụng được hoãn tới sau khi `lbl_err` tồn tại (sửa crash `AttributeError` khi khởi tạo dialog với preferred camera vắng).
6. **Giảm tranh chấp CPU khi live:** đặt tiến trình live AboveNormal khi đang phát và trả Normal khi dừng; OpenCV threads tiến trình UI mặc định **4** (`IMAGEGUARD_LIVE_CV_THREADS`) còn swap child mặc định **2** (`IMAGEGUARD_LIVE_CHILD_CV_THREADS`), khôi phục số thread cũ khi dừng. Đo YuNet@640: 2 thread ~26ms → 4 thread **13–19ms** (bench + live 18:19), nên detector avg ~20–28ms < chu kỳ camera 33ms thay vì ~36–40ms trước đây.
7. **Đồng bộ chuyển động stale + tối ưu compositor:** `_live_motion_maps` với `mesh_current=False` ưu tiên DIS optical-flow residual từ texture reference (tránh TPS gần identity của stale-mesh che mất chuyển động môi/mắt), fallback mesh TPS nếu flow fail; `_adapt_live_lighting` dựng LUT trước và bỏ qua toàn bộ LAB/LUT khi LUT identity; `_clip_to_face_oval` blur trực tiếp uint8 thay float32; `_compact_frame_roi` nâng ngưỡng diện tích ROI 0,65→0,85 để giảm bytes IPC cho close-up.
8. **Scheduling mesh exact:** đếm `active_seq/started/yunet` của detector worker, ước lượng thời gian còn lại thật theo loại frame (YuNet vs tracked) và chỉ chờ nếu còn ≤40ms (cap 38ms); `_on_live_det_ready` đánh thức tick tới lag 5; nhận mesh exact đã publish tới `_LIVE_MAX_DET_LAG_FRAMES=5` và tuổi `_LIVE_MESH_MAX_AGE_S=120ms` thay vì 75ms/1 khung, để tải cao vẫn dùng 3D exact thay vì warp stale/raw-flash.
9. **Self-check chặt & nhất quán:** verdict Effort cuối lấy từ median score theo đúng `real_thresh/fake_thresh` của cfg (hết mâu thuẫn kiểu điểm 0,50 nhưng verdict đa số khác), loại điểm từ khung `error/not_applicable/non-finite` khỏi median, ghi chú rõ khi Effort lỗi/all-frame lỗi/chỉ 1 khung đủ nét; timeout mặc định scale theo số khung (45s + 8s/khung, env override vẫn ưu tiên, clamp 10–180s); thêm `upscale_retry=True` cho detector nội bộ Effort/Physics để không bỏ sót mặt nhỏ; nhịp dò tay khi idle giảm còn mỗi 4 khung (`_live_hand_idle_frames>=20`).

**Kiểm chứng hồi quy.** Thêm test: `test_vcam_check_worker_uses_isolated_runner_and_reports`, `test_vcam_check_worker_isolated_cancel_and_error`, `test_vcam_result_payload_roundtrip_preserves_fields`, `test_ort_runtime_thread_override_and_selfcheck_timeout_env`, `test_run_vcam_self_check_skips_while_model_is_warming`, `test_live_det_worker_adaptive_yunet_stride_uses_flow_and_fallbacks`, `test_complete_3d_texture_with_stale_mesh_uses_age_guard_not_gap`, `test_live_preview_does_not_double_render_without_face_or_mesh`, `test_meet_camera_blocks_virtual_camera_as_source`, `test_physical_camera_count_excludes_virtual`, `test_generated_fit_transient_errors_do_not_lock_and_reset_clears`, `test_live_waits_for_active_detector_one_frame_behind_and_renders_exact`, `test_live_reuses_exact_mesh_with_lag_and_age_and_skips_slow_wait`, `test_live_thread_and_detect_side_env_defaults`, `test_vcam_aggregate_effort_median_controls_verdict_and_excludes_errors`, timeout scale, all-error/Effort-error notes; cập nhật mock `detect_faces_details(..., upscale_retry=True)`. Bộ broad 27-file live/swap/UI/virtual-camera/meeting-guard/face-mesh/effort/physics: **599 passed, 12 skipped**; Ruff 0 lỗi trên file sửa; `git diff --check` sạch (chỉ cảnh báo CRLF).

**Bằng chứng live thật (2026-12-19 17:32 & 17:41–17:44, cửa sổ Live Demo thật, camera 0, CUDA, OBS 1280×720):**
- **Self-check cô lập:** lúc 17:41:44–17:41:54 chạy 3 khung trong lúc live đang phát; mọi snapshot trong lúc check đều `state=pasted` (không `held/stale_profile`), nhãn `Tự kiểm tra (khung OBS · 3/3 khung): Có dấu hiệu nghi vấn · Effort=0,96 (nghi vấn) · Physics=0,15 (sạch)`; main RSS chỉ ~514→576MB trong lúc check và ~683MB sau đó (trước đây 423→1656–1827MB giữ lại), child self-check thoát sau khi trả kết quả (chỉ còn swap child 1.4GB); ở lần đo 17:32 nhãn là `Effort=0,94 (nghi vấn) · Physics=0,71 (nghi vấn)` 3/3 khung, live vẫn `pasted` liên tục.
- **Detector & 3D:** stats tracked frame ~24–31ms (mesh ~19–25ms + flow ~4–11ms), YuNet frame ~44–60ms (YuNet ~21–38ms + mesh ~20–26ms), count/seq ~1372/1531; sau khi tăng deadline wait 45ms, log 17:41–17:42 có các khung `mesh_current=True, fit_3d=True, camera_lenses=True` xen kẽ (khoảng 1/3 mẫu; phần còn lại là mesh hiệu chỉnh flow `mesh_current=False`), 17:44:17 snapshot cuối `ready=True, state=pasted, mesh_current=True, fit_3d=True, camera_lenses=True, render_scale=0.75, seq_gap=5, texture_age=56ms`, FPS hiển thị 24.6 (p50 35.7ms, `apply_swap` 29.8ms, `preview_build` 13.8ms, `correction` 7.1ms UI), RSS main 432MB sau khi khởi động sạch.
- **Bổ sung đo live (18:06–18:07, 18:19, và 18:44:26–18:48:18 khi người dùng ngồi trước camera):** 18:06–18:07 `generator_ms 32,5–33,6ms`, 21,7–22,1 fps, p50 44,6–46,5ms, `apply_swap` 29,3–36,7ms, `preview_build` 7,4–9,9ms, RSS main 396–437MB; 18:19 không có mặt trước camera (YuNet **13–19ms/khung** với 4 threads, raw preview 30,2–30,5 fps). **18:44:26–18:48:18 có mặt:** log 81 mẫu `face=True`, **80/81 `state=pasted`** (1 `none` lúc rời khung), **65/81 `mesh_current=True` (81%)**, **64/81 `fit_3d=True` (~80%)**, median FPS **~25,7**, `apply_swap` **~17–19ms**, `preview_build` 8–11ms, `correction` ~5–13ms UI, RSS main ~575–651MB. Người dùng xác nhận **Google Meet (qua OBS Virtual Camera) đã thấy mặt ghép** và model nhận diện được; log in-app `lbl_vcam_check` trống trong phiên này (chưa bấm nút Tự kiểm tra; bằng chứng self-check cô lập vẫn ở 17:32/17:41). Chưa tự đo trực tiếp đầu nhận Meet ở máy B (remote), nên vẫn ghi nhận là user-confirmed thay vì fully observed từ phía máy B.
- **Bổ sung 19:04–19:18 (đang mở Chrome/Google Meet, người dùng ngồi trước camera nhiều đợt):** tổng cả phiên 18:44–19:18 có **533 mẫu `face=True`**: **473 `pasted` (88,7%)**, 54 `held/lost_lenses` (10,1% lúc quay/che/mất mesh), 2 `stale_profile`, 1 `extreme_turn`, 3 `none`; **359/473 `mesh_current=True` (75,9%)**, **346/473 `fit_3d=True` (73,2%)**, `camera_lenses` 359/473; không có `error`. FPS p50 **16,5** (p10 12,5, p90 24,4), present p50 **61,6ms**, p95 130,8ms, `apply_swap` p50 15,5ms; `neural` p50 ~92ms (generator ~46ms, postprocess ~21ms) dưới tải Chrome/Meet. RSS main tăng 479→~958MB (đỉnh 965MB) sau ~48 phút, rồi dao động ~930–941MB WS / ~1,40–1,42GB private trong phút cuối (không còn tăng tuyến tính rõ; chưa xác định có phải rò rỉ native hay chỉ high-water/fragmentation, cần soak dài nếu muốn xác nhận).
- **Bổ sung 19:34–19:41 (vòng sửa mắt/kính sau khi phát hiện khung stale đổi lớp mắt):** chẩn đoán cho thấy khung exact dùng mắt model (`model_eyes=2`) còn khung stale dùng recheck mắt camera nên mắt bị đổi qua lại; stale chỉ được bảo vệ kính 23/134 khung (~17%) vì `max_gap_s=0.15` + gate `last_decision.camera_lenses`. Sửa: live compositor đặt `model_eyes=False` (giữ mắt camera sau kính ở cả exact lẫn stale), thêm `EyewearConfig.stale_recheck_gap_s=0.30` riêng cho recheck stale, lưu `_lens_confirmed_eyes` từ lần xác nhận exact và dùng làm reference shift-check để recheck chạy tiếp qua khung stale kế tiếp (kể cả khi khung trước mất `camera_lenses`), vẫn fail-closed khi quá grace hoặc mắt lệch >15% span. Kết quả live 19:34–19:41 (303 mẫu có mặt): **294 pasted (97,0%)**, 9 `none` lúc khởi động, **0 held/lost_lenses**, **254/294 `mesh_current=True` (86,4%)**, **287/294 `camera_lenses` (97,6%)**, stale có kính bảo vệ **35/40 (87,5%)** thay vì 17%; không có `error`; FPS med ~21,4 (dao động 14–27 theo tải Chrome/Meet), RSS ~425–445MB sau ~7 phút (đỉnh khởi động 879MB rồi giảm). Probe OBS mới: mắt lap_var **792,9/460,9**, hf_std **9,44/7,02** (trước 190/272, 5,2/6,2); series 10 khung: lap med mắt **349,4/333,6** (min 290–319), temporal MAD med **4,4/4,18** (trước 6,16/8,8), ảnh OBS cho thấy mắt camera tối/tự nhiên 1 lớp, không nhiễu hạt/không đúp, đồng nhất hơn rõ rệt. 602 test pass, 12 skipped (27 file).
- **Sửa nhòe/lỗi sau phản hồi ảnh người dùng (21:10):** phát hiện `_live_hand_covers_face` (chỉ cần 256 px/25% opacity trong hộp mặt) làm `_schedule_live_neural_swap` dừng sinh texture vô hạn khi tay áp gần mặt → log thấy `texture_age_ms=18.468ms`, `seq_gap=557`, texture đóng băng 18s nhưng compositor vẫn warp lên khung mới (nhòe/đúp) và warning `stale_profile`; đồng thời preview throttle 80ms làm cửa sổ Live Demo (có HUD) chỉ ~12fps nên nhìn giật/nhòe. Sửa: (a) tách `_live_hand_blocks_model()` chỉ khóa model khi tay che **≥35% diện tích hộp mặt** (`min_opacity=0.35`), và có trần `_live_hand_pause_max_s=0.8s` (env `IMAGEGUARD_LIVE_HAND_PAUSE_MAX_S`) để texture không đóng băng lâu; guard bypass hold dùng coverage chặt này; (b) `_live_preview_throttled()` **không throttle khi cửa sổ Live đang active** — chỉ throttle 80ms khi user chuyển sang Chrome/Meet; (c) `_LiveProfileGuard` thêm **hard cap 1,0s** cho mọi texture (kể cả frontal, trước đây chỉ hold khi tuổi>250ms + yaw≥45°) để không bao giờ dán texture cũ nhiều giây; (d) `stale_recheck_gap_s` nâng 0,30→**0,80s** (vẫn cần bằng chứng camera mỗi khung + mắt lệch ≤15% reference exact) để mắt/kính không mất bảo vệ khi detector trễ lâu; (e) chờ mesh bị giới hạn theo `apply_swap` EWMA: khi apply>26ms, `wait_cap` giảm còn `max(6ms, 36ms-apply)`, tránh cộng dồn 38ms wait + 44ms apply dưới tải nặng; (f) khi `comp=None`/`det=None` tạm thời nhưng còn texture sạch và khung `pasted` ≤120ms (không có hold active, lens/profile guard chưa hết hạn), giữ khung đã ghép (`held/det_stale/hold_frozen`) thay vì flash raw camera lên OBS; quá 120ms hoặc guard fail-closed vẫn trả waiting/none. Test mới: `test_live_hand_blocks_model_needs_large_coverage_and_stale_has_hard_age_cap`, `test_live_preview_throttled_only_when_visible_and_running` (active window không throttle), `test_live_frozen_hold_keeps_last_pasted_frame_only_when_guards_allow`; cập nhật test hết hạn theo `stale_recheck_gap_s`. Broad 27-file sau bản cuối: **606 passed, 12 skipped**; Ruff sạch.
- **Sửa giật preview (23:00–23:12):** bỏ mặc định throttle preview 80→**0ms** (env `IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS` chỉ dùng khi cố tình bật >0); trước đó khi cửa sổ Live không giữ focus, interval bị nhân đôi lên 160ms làm preview chỉ còn **5,5–6,5 FPS / p50 180–220ms** dù render ~45–50ms. Thêm cache RGBA text HUD theo chuỗi + vẽ trực tiếp trên ảnh preview đã resize; FPS HUD làm tròn số nguyên. Test live/UI/HUD **150 passed, 3 skipped**; Ruff sạch.
- **Sửa nhiễu mắt stale + preview cap + giữ khung OBS (22:28–22:32):** thêm fallback `recheck_lenses` đồng bộ trên ảnh camera hiện tại khi `LensWorker` async chưa xong/còn bận, kèm cờ hủy job cũ (`LensWorker.cancel_pending`, `_eye_layers(cancel=...)`); `stale_recheck_gap_s` 0,80→**1,20s** (phủ hard cap texture 1,0s; vẫn cần bằng chứng camera mỗi khung + mắt lệch ≤15%). Sửa `_live_preview_throttled()` bỏ bypass `_live_preview_job is not None`, kiểm tra lại throttle cho pending trong `_on_live_preview_done`, signals preview cố định; tải nặng (`apply_ewma≥45ms` hoặc preview≥16ms) cap preview ≤640×360 + giãn interval 2× (tối đa 220ms) khi cửa sổ không active (active vẫn mượt). Frozen hold 120→**250ms**, `_send_virtual_camera(..., allow_frozen=True)` gửi khung giữ lên OBS thay bảng chờ (vẫn fail-closed, `live_swap_ready=False`). Test mới `test_stale_lens_worker_miss_falls_back_to_sync_current_camera`, `test_live_preview_bounds_capped_only_under_load`, `test_live_hold_frozen_sends_actual_frame_without_waiting`; 43 file **768 passed, 15 skipped** + UI/e2e **112 passed**; Ruff sạch. Live dưới tải 96%: preview 15–22ms (trước 30–32ms), main ~3,2 cores (trước ~4,1), 40/48 `pasted`, exact 19/19 kính, stale 14/21 kính (7 stale miss còn lại do detector 5 điểm — chưa xử lý); chưa có xác nhận Meet mới.
- **Tối ưu tải nặng + throttle preview UI (20:48–20:53):** `_adapt_live_lighting` lấy mẫu strided (~64 mẫu/trục) thay 3 lần resize INTER_AREA (cProfile 7,2→**0,93ms**), `_clip_to_face_oval` không còn tạo/fillPoly full-res khi đã dùng half-grid (3,2→**1,3ms**), thêm `_live_preview_throttled()` giới hạn dựng preview UI còn mỗi **80ms** (`IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS`, chỉ khi cửa sổ visible + live running; OBS/Meet vẫn nhận mọi khung qua `_vcam` trước đó) kèm test `test_live_preview_throttled_only_when_visible_and_running`. Live 20:48–20:49 đo trực tiếp `perf_ticks.vcam_send`: **31,4 fps** (apply_swap 157 ticks/5s ≈ 31,4/s, preview_build chỉ 12/s) dù `apply_swap` ~32ms; phiên 20:48–20:53 (199 mẫu mặt): 191 pasted, 8 `none` lúc khởi động, 0 held, mesh exact 104/191 (54,5%), camera_lenses 146/191, RSS 298→477MB (max 482), không lỗi. Dưới tải ngoài nặng hơn lúc 20:53 (system 82%+, main 3,72 cores + child 1,09 cores), vcam tụt còn 11,5fps (apply 44ms, det 52ms, neural 129ms) — giới hạn CPU ngoài app vẫn còn. OBS probe lúc 20:50 (đang vẫy tay, ánh sáng yếu): mắt lap_var 258/188, hf 5,5/5,2, ảnh mắt camera sạch 1 lớp; broad 27-file **604 passed, 12 skipped**.
- **Tối ưu compose + postprocess (19:56–20:01):** `_adapt_live_lighting` đổi sang **1 pass BGR LUT** theo kênh (bỏ 2 lần cvtColor BGR↔LAB toàn ROI), `_clip_to_face_oval` half-grid cho ROI ≥160, `_feather_mask` half-grid từ sigma≥3,0/min≥128, `_match_pure_skin_lab(use_lut=True)` dùng LUT cả khi có EMA `target_stats` (kiểm chứng bằng `assert_array_equal` với float path). Compose synthetic giảm **27 → 18,4ms** (~32%). Live 19:56:55–20:01:31 (183 mẫu mặt): 177 pasted (96,7%), 6 `none` lúc khởi động, 0 held, **155/177 `mesh_current=True` (87,6%)**, **169/177 `camera_lenses` (95,5%)**, stale có kính 14/22; FPS med **21,3** (p50 46,1ms, `apply_swap` 35,9ms; lúc nhẹ 27,7fps/apply 29,5–32,9ms; lúc Chrome nặng 14,7fps/apply 39ms), RSS 288→441MB cuối (max 492MB), không lỗi. OBS probe sau tối ưu: mắt lap_var **1000,4/678,3**, hf **10,55/8,51**; series 10 khung lap med **324,6/347,1**, temporal MAD med **3,22/3,96** (trước 4,4/4,18 rồi 6,16/8,8); ảnh mắt camera tự nhiên 1 lớp. Tests: focused 9 file 241 passed/5 skipped + test mới; broad 27-file **603 passed, 12 skipped**; Ruff sạch. Vẫn cần người dùng xác nhận trên Meet web và soak RSS >10 phút.
- **Đo mắt trên OBS readback (probe tạm, không lưu ảnh vào repo):** lúc 19:07:04 khung exact (`mc=fit=lens=True`, `model_eyes=2`): Laplacian variance mắt trái/phải **190/272**, hf_std **5,2/6,2**, má 338–377; ảnh OBS quan sát được mắt 1 lớp, **không nhiễu hạt/không đúp viền**, nhưng hơi mềm/nhạt màu sau kính. Series 19:11:27 trên khung stale (`mc=False`): mắt tụt còn lap_var 192/155, hf 4,8/3,8, temporal MAD mắt ~6–9 mức xám → còn **rung nhẹ vùng mắt khi rơi vào ~24% khung stale** (các bảo vệ mắt hiện exact-only). Kết luận sau vòng sửa 19:34 + tối ưu 19:57: mắt camera tự nhiên, nét/ổn định hơn nhiều, không còn đổi lớp model↔camera; FPS còn phụ thuộc tải Chrome/Meet.
- **Giới hạn còn lại:** Google Meet phía máy B remote chưa được tự đo trực tiếp từ phiên này (chỉ user-confirmed); optical-flow correction vẫn trên GUI thread (~3–13ms tùy tải); dưới tải Chrome/Meet nặng FPS còn ~14–27 (lúc nhẹ 27,7fps/apply ~30ms; lúc nặng 14,7fps/apply ~39–50ms, neural 95–123ms) dù mesh exact ~86–88% và mắt/kính đã đồng nhất; phiên 20:06–20:21 khi tiến trình ngoài (java ~4,3 cores + qemu ~1,2 cores) đẩy CPU hệ thống 100%: FPS med 11,2, p50 87ms, mesh exact 133/353 (37,7%), 47/408 `none`, 0 error — giới hạn tải máy ngoài app, không phải lỗi pipeline; vùng mắt là độ phân giải camera sau kính, không nhiễu hạt/đúp/lớp model↔camera nhưng chưa thể nét như ảnh gốc; RSS ~440MB sau ~5 phút phiên mới (max 492MB) nhưng phiên soak 48 phút trước đó chạm ~958MB, phiên 20:06–20:21 lên ~763MB sau 15 phút dưới tải nặng nên vẫn cần soak dài/restart định kỳ nếu họp rất dài; fit `max_faces=1`, self-check OBS index dựa trên số webcam vật lý Qt.


## ADR-063: Khớp mặt 3D toàn diện theo plan 261220 — scheduler exact-mesh, transport SHM, zero-cutout v2 & adapter model 3D-aware

**Ngày** 2026-12-20 · **Trạng thái** Đã kiểm tra bằng CUDA, video cục bộ và một webcam. Chưa đạt mục tiêu thời gian thực. Chưa kiểm tra máy nhận Meet.

**Bối cảnh.** Người dùng báo trên Google Meet mặt ghép không khớp / có lúc không thấy mặt; ảnh chụp Meet hiển thị mặt thật 1080p. Audit mã + log live cho thấy hai nhóm nguyên nhân chính: (1) scheduler live chỉ dùng `fit_3d` ~31% số khung thực tế (và chỉ 11,1% trong harness 720p tái hiện) do điều kiện tái dùng mesh so với watermark camera `_live_processed_seq` cùng wait cap bị co còn 6ms khi `apply_swap > 26ms`; (2) Meet có khả năng đang chọn camera vật lý/điện thoại (`1080p`) thay vì **OBS Virtual Camera** (`1280×720`), trong khi app chỉ gửi khung swapped hoặc bảng chờ lên OBS, không bao giờ gửi raw; thêm đó các guard ngắn trước đây thay khung ghép bằng bảng chờ và early-send dùng `dict[id(frame)]` có thể gửi đè bảng chờ khi frozen.

**Quyết định.**
1. **Sửa scheduler 3D (main):** `_on_live_tick_impl` dùng `_live_rendered_det_seq` để nhận mesh exact (≤180ms, ≤5 khung), wait cap cố định 38ms, trì hoãn render stale tối đa 220ms chỉ khi detector đang xử lý còn ≤120ms; watermark không lùi. Thêm `tests/test_live_frame_sync_regression.py`.
2. **OBS/Meet frozen an toàn:** `_frozen_live_frame(..., allow_guard_holds=True)` phát lại khung swapped gần nhất ≤250ms cho mọi guard ngắn (không raw, vẫn `_live_swap_ready=False`); early-send dùng list; `_poll_virtual_camera` giữ frame frozen khi `ready=False`; xoá text warning cũ; tài liệu chỉ rõ phải chọn đúng **OBS Virtual Camera**, tránh Integrated/A05s.
3. **Phase 1–6 theo plan:** thêm `facefit_3d_metrics.py` + `verify_3d_realtime_fit.py`; `shm_transport.py` + tích hợp `live_swap_process.py`/`ort_runtime.py`/`neural_swap.py` (SHM double-slot, fallback Pipe, timeout compile TRT 600s vs request 15s, heartbeat, FP16/timing cache, `OrtGpuIoRunner`); `face_3dmm.py` + trích pose 4×4 trong `face_mesh.py` + `live_metric_pose.py`/`live_3d_frame.py`; `ort_4d_engine.py`/`donor_bank.py`/adapter HifiFace-GHOST-ReSwapper-GPEN + preset 3D-aware; `expression_sync.py` organ sync + `coherent_3d_mode`/`fast_two_band_blend_roi`; `face_renderer_3d.py` + `sh_relighting.py`; CLI v2 và test e2e.
4. **Cấu hình mặc định.** `IMAGEGUARD_LIVE_3D_PIPELINE` mặc định `v1`. Đặt `v2` trước khi mở ứng dụng để dùng tư thế 3D khi cắt và trộn hai dải. Hộp chọn GPU chỉ đặt bộ thực thi. Giữ nguyên ngưỡng pháp y.
5. **Hoàn thiện hợp đồng 21/12:** `face_3dmm.unload_3d_sessions()` có registry thật cho scrfd/3ddfa_v2/1k3d68/2d106det; `ort_4d_engine` từ chối `chunk_d` khác cấu hình export, có `close()`/`unload_sessions()` và `LivePortrait4DSwapper` contract `prepare_source()/swap()/close()` với `feature_adapter`/`engine` inject được (mặc định fail-closed vì thiếu mạng trích đặc trưng); `build_swapper("full_3d_avatar")` trả adapter khi có đủ engine+feature_adapter hoặc fallback tường minh; GPEN-BFR-256 được ưu tiên trong crop restore live (fallback GFPGAN) và `neural_swap_error` báo đúng model `gpen`/`liveportrait4d`/không hỗ trợ; ReSwapper đọc emap từ file riêng trước; Studio combo hiện preset 3D mới khi có weights; `LiveSwapProcess` reset ngân sách compile TensorRT khi đổi model/goal; CLI v2 dừng ngay khi worker lỗi và dùng `frame_sync=True`; `generated_face_offsets_status` phân biệt mesh đã khớp (<1,25px) với fit lỗi để `_fit_crop_offsets` phát offset 0 hợp lệ, tránh `_complete_live_3d_crop` loại oan crop và rơi về `waiting_3d`.
6. **DonorLatentBank vào live/CLI 21/12:** `RealtimeFaceSwapper(donor_bank=...)` dùng `bank.query(yaw)` theo `LiveMetricPose.gate_yaw` hoặc yaw cổng khung, ghi meta `donor_bank.used/yaw_deg` và fallback embedding gốc có lý do khi bank lỗi; `LiveSwapProcess._LiveModels.prepare_realtime` nhận thư mục ảnh nguồn, nạp `DonorLatentBank` (bỏ qua cache embedding đơn ảnh, dùng ảnh đầu cho donor detail); CLI `--face <thư-mục>` dùng bank ở pipeline v1, còn v2 xử lý trong tiến trình mô hình. Bổ sung `resolve_view_synthesizer(spec)` (`module:callable`/`off`/callable) và CLI `--donor-view-synth`/env `IMAGEGUARD_DONOR_VIEW_SYNTH` để inject hàm tổng hợp góc nhìn vào bank cho cả v1 và child v2 (test synthetic resolver/CLI/worker); tổng hợp góc nhìn thật vẫn cần plugin/model weights ngoài repo.
7. **3DDFA decoder & hybrid ONNX tracker 21/12:** `face_3dmm.py` có `parse_3ddfa_params`/`infer_3ddfa_params`/`infer_3ddfa_observation`/`Onnx3DModels.decode_3ddfa_crop` giải mã output 62 chiều (pose 3×4 qua SVD thành rotation chuẩn + scale + t, 40 shape, 10 expression), kiểm chứng bằng ONNX đồ thị tổng hợp; chưa có BFM basis/weights nên không dựng vertices. `Unified3DTracker(hybrid_dense=True)` kết hợp pose/anchors InsightFace ONNX 68 điểm với lưới dày MediaPipe 478 điểm cho renderer, fallback dense khi thiếu weights/lỗi ONNX; CLI v2 gọi `Onnx3DModels.discover()` và bật hybrid (rơi về MediaPipe khi không có weights); Studio `_det_worker` cũng tự discover ONNX, dùng pose hybrid/anchors ONNX khi đủ stack (tắt bằng `IMAGEGUARD_LIVE_ONNX_TRACKER=0`) và ghi `pose_source`/`onnx_pose`. Test synthetic hybrid + renderer, decoder 3DDFA, CLI kwargs, Studio `_det_worker` hybrid và tích hợp `LiveSwapProcess.prepare_full("full_3d_avatar")` với adapter synthetic + đóng engine. Bổ sung `infer_3ddfa_pose` (SCRFD box → crop 120×120 → decoder 62 tham số) và `Unified3DTracker(use_3ddfa=True)` backend `onnx_3ddfa_pose` pose-only, fallback MediaPipe khi thiếu weights/lỗi; không có BFM nên observation không có vertices/anchors.
8. **Gia cố DonorBank/view 4D/căn mặt/finetune 21/12:** `DonorLatentBank` có `synthesize_donor_view_with_liveportrait_4d` (alias `builtin`/`liveportrait4d`, fail-closed khi thiếu engine/aux/face/yaw >45°, warp lại bằng mask ellipse feather), `resolve_view_synthesizer` nhận chuỗi ngay trong constructor, metadata `view_synthesizer_id` buộc rebuild cache khi đổi synthesizer và không ghi cache khi synth lỗi/partial; CLI `--donor-view-synth builtin`/env truyền được sang cả child v2. `LivePortrait4DSwapper`/`LivePortrait4DOnnxEngine` sửa seam mask ở biên crop, validate shape/kênh paste, chọn output `image`, clear source cache fail-closed, `close()` idempotent và lỗi `source_cache_miss` rõ ràng. `align_face_3d_metric` fallback an toàn với input lỗi/pose sau camera, `FaceObservation3D` copy buffer pose, `slerp_quaternion` từ chối non-finite, `LiveMetricPose` từ chối pose/crop không hữu hạn. `scripts/finetune_3d_aware_swapper.py` thêm manifest JSONL validate + split identity tất định + `--plan`/`--output` ghi nguyên tử, vẫn `BLOCKED/NOT_RUN` khi thiếu torch/CUDA/trainer. Built-in view synth mới kiểm chứng synthetic (chưa có weights thật để xác nhận hướng yaw).
9. **Ổn định Meet P1–P8 21/12:** `_det_worker` đọc lại `metric_pose_enabled()` mỗi khung, khởi tạo ONNX pose tracker lazy khi chuyển v1→v2 và `_on_live_pipeline_changed` xóa `_live_metric_pose` cũ/bật mesh; CLI v2 neo freshness vào lúc worker hoàn tất (`_metric_hold_output`, 0,25 s) và bỏ composite 5 điểm khi trễ, mặc định `IMAGEGUARD_SWAP_PROVIDER=auto` kèm `--provider`; `LiveForeground`/Studio re-seed sau chuỗi lệch nếu hộp mới còn overlap vùng cũ (vẫn chặn người lạ ở xa); CLI v1 `_MAX_SWAP_ERRORS` dừng khi lỗi lặp lại và `_v1_texture_fresh` đưa về placeholder khi texture quá hạn/qua mất camera; `render_metric_frame` ưu tiên `tracker.depth` cho hybrid; `_start_meet_camera` return fail-closed với index >0 khi thiếu tên camera; `_det_worker` bọc lỗi hybrid/publish và phát `_live_cam_failed` nếu lỗi nghiêm trọng; `_present_live_frame_impl` luôn `clear_pending()` khi model lỗi. Test synthetic cho P1–P8 đã bổ sung.

**Kiểm chứng local.** bộ test trọng tâm (21 file) **543 passed, 10 skipped**; harness `speech-turn` 720p 30s: `fit_3d/exact` từ **19/171 (11,1%) → 285/285 (100%)** lần rảnh / 115/125 (92%) lần tải; `texture_age` med 137,9→51,6ms; `seq_gap` med 10→3; v2 97/125 exact, không lỗi. Ruff sạch trên toàn bộ file sửa; `git diff --check` chỉ cảnh báo CRLF dự kiến. Bổ sung 21/12: test hồi quy cho unload thật, `chunk_d`, preset `full_3d_avatar`, lỗi `gpen`/`liveportrait4d`, emap ReSwapper, GPEN restore, reset ngân sách TRT, CLI dừng khi worker lỗi, `frame_sync`, offset 0 khi mesh đã khớp, `LivePortrait4DSwapper` synthetic, `donor_bank` trong constructor/swap/worker/CLI, decoder 3DDFA ONNX tổng hợp, hybrid ONNX-pose + MediaPipe-surface và tích hợp adapter trong `LiveSwapProcess` đều đạt; `ruff check src tests scripts tools` sạch.

**Kết quả & giới hạn:** provider TensorRT thật đã thử với DLL NVIDIA có chữ ký + engine cục bộ: mở phiên 36,86s, output đầu sau 44,79s, 14,06 FPS, p95 219,14ms (69/69 lượt sinh mặt thành công nhưng chưa đạt mục tiêu khởi động ≤15s/FPS); IOBinding GPU thật chưa xác nhận. Weights mới (HifiFace/GHOST/ReSwapper/GPEN/SCRFD/3DDFA/1k3d68/2d106det/LivePortrait 4D) chưa có và không bịa URL/SHA-256 nên adapter fallback/local-only chưa được chạy inference thật; `full_3d_avatar` có adapter contract `LivePortrait4DSwapper` nhưng thiếu mạng ONNX appearance/motion để trích `f_s/kp_source/kp_driving` nên inference thật vẫn **BLOCKED**; `DonorLatentBank` đã nối live/CLI, chọn embedding theo yaw và có built-in `synthesize_donor_view_with_liveportrait_4d` (fail-closed, test synthetic) nhưng thiếu weights LivePortrait 4D để tổng hợp 5 góc thật và xác nhận hướng yaw; 3DDFA decoder đã kiểm chứng bằng ONNX tổng hợp nhưng thiếu weights/BFM nên chưa có lưới đỉnh 3DMM thật; hybrid ONNX tracker mới kiểm chứng synthetic, chưa chạy với weights InsightFace thật; dense `FaceRenderer3D` chưa nối vào live compositor (đo dưới tải ~85–165ms/ROI, vượt mục tiêu ≤5ms); SH relight và sensor micrograin đã nối trong `coherent_3d_mode` (mặc định bật, có test) nhưng chưa đo ngân sách ≤5ms; `jacobian_fold_count` của renderer chỉ đếm tam giác sống sót; đo pose Boston (`verify_live_pose.py`) MAE 3,817°/4,146°/2,468° chưa đạt ≤3°; chưa có xác nhận Google Meet web thủ công với máy B sau bản này, chưa soak 30–60 phút, chưa thử OBS thật sau thay đổi này. Không khẳng định đạt 30 FPS/p95 ≤45ms cho tới khi đo trên máy rảnh với weights/TensorRT đầy đủ. Không sửa `configs/thresholds.yaml` hay logic pháp y.

### Kiểm tra lại mắt sau kính và độ nét

Trong `86fbb31`, Studio giữ vùng trong tròng từ camera. Cách này giúp tránh gọng kép nhưng làm mất mắt ghép khi đeo kính trong. Studio hiện tách `full_face` khỏi `rim_only` và có cờ `protect_rims`. Tùy chọn **Giữ gọng kính thật từ camera** dùng gọng thật + mắt sinh (`rim_only`). Khi chưa có lựa chọn, Studio ghép toàn mặt kể cả kính từ ảnh sinh (`keep_lenses=False`, `protect_rims=False`) và chỉ giữ trán/tóc từ camera. Thao tác chọn trực tiếp được lưu bằng QSettings ở `live/swap_eyes`. Biến `IMAGEGUARD_LIVE_SWAP_EYES` nhận 0 hoặc 1 để ưu tiên cho lần khởi động mà vẫn giữ lựa chọn đã lưu. Chuyển chế độ sẽ loại kết quả cũ và tạo lại bộ dựng. Khi bật giữ gọng và lưới trễ, xác minh lại gọng trên khung hiện tại và bảo vệ tròng bị che. Giữ hạn 250 ms khi lấy ảnh khỏi hàng chờ.

Đường chuyển tiếp từ trán camera tới lông mày được tính theo tọa độ khung gốc. Kết thúc dải pha trước điểm cao nhất của mỗi cung mày. Bỏ qua điều chỉnh nếu các mốc mày trùng nhau hoặc khoảng ngang quá hẹp. Đổi kích thước vùng dựng vẫn dùng cùng đường biên trong ảnh.

Trên webcam thật với HyperSwap 1c + VN 01, embedding donor và cache khớp tuyệt đối (cosine 1.0), crop sinh đạt `cos_src` 0.7595/`cos_tgt` 0.0477. Che toàn bộ tròng kính camera làm `cos_src` tụt còn 0.4186 (`cos_tgt` 0.3751); bỏ che tròng nhưng giữ trán/tóc camera cho `cos_src` 0.6166 (`cos_tgt` 0.1689) và vẫn chỉ một lớp kính. Vì vậy mặc định mới ghép toàn mặt kể cả kính từ ảnh sinh, giữ trán/tóc từ camera; tùy chọn giữ gọng thật (`rim_only`) cho người muốn ưu tiên gọng camera. Phiên live thật sau đổi (10 cặp, yaw -1.2° đến +10.1°): `cos_src` 0.507–0.674 (trung bình ~0.59), `cos_tgt` 0.077–0.235, tất cả `pasted`/`fit_3d`, không lỗi; khung quay nhẹ 10.1° đạt 0.674/0.103 và không thấy đường may viền hàm rõ.

Trong phiên webcam số 0 với HyperSwap nhanh, v2, CUDA bắt buộc và camera ảo tắt, 877/936 lượt ghép dùng căn 3D. Trên 872 mẫu kính trong, trung vị trọng số ảnh sinh trước khi xử lý tay đạt 98,6% và 99,1% ở hai mắt. Trên 83 mẫu so cùng vùng ảnh trước và sau tăng nét, độ mạnh biên Sobel tăng 25,9%, 19,9% và 17,9% ở hai mắt và môi. Các số này là trung vị của chín cửa sổ 10 giây. Chưa suy ra độ giống danh tính hoặc độ ổn định phiên dài. Một lượt trước đó mất tiến trình model, nguyên nhân chưa xác định.

Bản mã `651223c04d78` phát lại 720p khi Studio đang mở webcam. Có 175/181 khung ghép dùng căn 3D khi nói và quay đầu, 90/91 khi cười, 67/67 khi đeo kính. Clip đeo kính đạt 11,68 khung ghép riêng biệt mỗi giây, 8,99 lần dùng ảnh model mới mỗi giây và p95 từ thu đến hiển thị 193,7 ms. Ba clip đều chưa đạt đồng thời 28 FPS và 45 ms. Kiểm tra riêng 50 vòng bộ nhớ chia sẻ trên Windows tái tạo được cùng tên sau 17 lần đóng, 17 lần thoát đột ngột và 16 lần cưỡng bức dừng. Chưa xác nhận OBS hoặc Meet với bản sửa này.

### Xem trước trên màn hình 125% và nhịp khung khi máy bận

Qt dùng đơn vị hiển thị độc lập với điểm ảnh vật lý. Tại vùng xem 1056×637, bản cũ thu nhỏ nguồn 720p thành 1056×594 rồi hệ thống phóng lại. Bản mới giữ ảnh 1280×720 và gắn đúng tỷ lệ 1,25. Bộ ghép tính vùng chuyển động bên trong giới hạn viền mặt có lề. Khi bộ dò luôn chậm hai khung, v2 lấy ngay cặp ảnh và lưới hợp lệ chưa xử lý, giữ kiểm tra thứ tự và tuổi ảnh. Kiểm thử lịch khung trước sửa chỉ xuất khung 14, sau sửa xuất 10, 12, 14 mỗi khung một lần.

Trong một phút đo trên webcam sau sửa dưới tải, Studio hiển thị 744 khung ghép riêng biệt (12,4 FPS). Trong 826 lượt ghép có 742 lượt căn 3D. Trung vị của sáu giá trị p95 từ thu đến hiển thị theo cửa sổ 10 giây là 233 ms. Tín hiệu phản hồi vẫn chậm hơn mục tiêu. Chưa thể khẳng định độ nét chuyển động hoặc độ mượt đạt yêu cầu.

### Dữ liệu căn mặt, gọng kính và lưới qua bộ nhớ dùng chung

Ở đường ghép nhanh 1280 × 720 BGR uint8 có lưới và gói tư thế 3D,
khi bật truyền gọn và không dùng phục hồi, Studio chép một lần cả khung
vào khe nhớ cục bộ. Tiến trình mô hình đọc khung ở đúng gốc tọa độ camera
và tự tính phép căn 3D. Cách này bỏ lần chiếu 3D ở bên gửi và lần chép
vùng mặt vào ảnh đệm ở bên nhận. Nó dùng thêm bộ nhớ so với khe chỉ đủ
chứa vùng mặt. Nếu không cấp phát hoặc không mở được vùng nhớ chung,
Studio tính lại vùng cắt cho Pipe theo cách cũ. Trường hợp phép chiếu
chạm biên cần giữ đủ dữ liệu để nội suy sẽ dùng đường gửi cả khung.
Ở V1, khung 1280 × 720 có lưới và thời điểm thu cũng dùng cả
khung qua bộ nhớ chung nếu vùng cắt chiếm ít nhất nửa diện tích.
Khi đó, chép vùng cắt hai lần tốn ít nhất bằng chép cả khung một
lần. Nếu phải dùng Pipe, Studio gửi lại vùng cắt với đúng thời
điểm thu. Khi mặt quay làm vùng cắt lúc cao, lúc rộng, Studio
giữ dung lượng lớn nhất theo mỗi chiều trong giới hạn 768 × 1280
đã tính phần đệm. Các kích thước lớn hơn giữ cách cấp phát cũ.

Trước đây, khi cùng có trường dịch chuyển và mặt nạ gọng kính lớn, tiến trình con gửi lại toàn bộ kết quả qua Pipe. Phiên bản 2 của vùng nhớ dành riêng chỗ cho tư thế đầu vào, sau đó cho các mảng phụ và thông tin đầu ra. Mỗi lần ghi kiểm tra loại bản tin, số khung, kích thước và kiểu dữ liệu. Khi dùng lại khe, bản ghi cũ hết hiệu lực. Lưới được sao chép riêng cho luồng căn mặt vì luồng này có thể chạy tiếp sau lỗi tạo mặt nạ. Vùng ảnh còn được mượn trong thời gian xử lý đồng bộ. Lượt cận mặt có thể dùng trọn khung trong cùng cơ chế.

Nếu kết quả vượt dung lượng hoặc có dữ liệu mà JSON sẽ đổi kiểu, tiến trình con gửi kết quả sẵn có qua Pipe một lần. Với đầu ra thử nghiệm có gọng, trường dịch chuyển và ảnh chuyển động, phần truyền qua Pipe giảm từ 1.265.920 xuống 172 byte. Còn chi phí sao chép qua vùng nhớ. Trong 300 lần đo sau 30 lần làm nóng với vùng cắt 512×512, không chạy mô hình, thời gian trung vị giảm từ 10,118 xuống 2,315 ms.

### Ảnh nguồn cận mặt và ánh sáng trong miệng

Một số ảnh chính diện lớn làm YuNet trả về hai vùng chồng lên nhau. Khi điểm dò ảnh nguồn dưới 0,90 và cạnh dài trên 640 px, kiểm tra lại ở cạnh 640 px. Chỉ dùng kết quả mới khi có duy nhất một mặt, điểm cao hơn và mỗi mắt dịch không quá một phần tư khoảng cách giữa hai mắt. Vẫn căn trên ảnh gốc. Khóa bộ nhớ đệm ảnh nguồn được đổi phiên bản. Cách dò khung webcam và ngưỡng phân tích pháp y giữ nguyên.

Khi miệng mở, giảm lượng màu tối pha lên vùng sáng có độ bão hòa thấp ở bên trong môi. Giảm tăng nét ở khe răng, nâng nhẹ tông trung gian và hạ phản sáng trên vùng ảnh sinh. Giữ cơ chế che vệt răng khi người nói khép môi. Màu và độ sáng chỉ giúp ước lượng vị trí răng, đặc biệt khi ánh sáng có màu hoặc môi bị che.

### Tính mặt nạ theo vùng kiểm tra che khuất

Khi Studio chỉ nhận ảnh mặt và mặt nạ của ảnh mặt, tiến trình con giữ vùng mặt nạ đã chiếu cùng tọa độ gốc. Tới lần nhận diện tiếp theo, nó làm mờ phần cần đọc theo kích thước hộp mới, có lề cho nhân Gaussian. Vùng vượt biên vẫn bằng 0. Chế độ trả mặt nạ toàn khung, ảnh ghép tĩnh và đường xử lý mặt nạ ở nửa độ phân giải giữ cách tính cũ.

Đo hiệu năng bằng thời gian toàn vòng của tiến trình hoặc thời gian từ thu tới hiển thị. Riêng `composite_ms` không bao gồm việc đọc mặt nạ ở lần nhận diện tiếp theo. So sánh nó với số đo cũ sẽ phóng đại phần thời gian tiết kiệm được.

### Dùng trực tiếp mặt nạ khi trộn hai dải

Khi hai chiều đều từ 8 px, bước thu nhỏ tạo vùng nhớ riêng cho dải thấp. Vì thế bộ trộn có thể đọc trực tiếp mặt nạ float32 hữu hạn trong đoạn [0, 1] mà không thay đổi dữ liệu đầu vào. Mặt nạ float chứa giá trị bất thường và vùng quá nhỏ vẫn được sao chép trước khi chuẩn hóa. Ở độ tương phản mặc định 2, dải cao dùng công thức `clip(2m − 0,5, 0, 1)`. Tại m = 0 và m = 1, trọng số hiệu chỉnh dải thấp luôn bằng 0 để giữ đúng điểm ảnh camera hoặc mặt ghép.

### CUDA Graphs trong tiến trình tạo mặt trực tiếp

Chỉ thử phát lại khi người dùng yêu cầu CUDA, mô hình là HyperSwap 1C và
IOBinding đang bật. Tiến trình con nạp, làm nóng và chạy mô hình trên cùng
một luồng. Giữ phiên và các tensor GPU trong cùng đối tượng để các lần chạy
lại dùng đúng địa chỉ đã ghi. Cập nhật cả ảnh đích và đặc trưng ảnh nguồn
ở từng lần gọi. Xem [điều kiện của ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#using-cuda-graphs-preview).

Khi không thể tạo graph, dùng CUDA thường. Nếu đổi luồng, đổi kích thước
tensor hoặc phát lại thất bại, bỏ đường chạy đã ghi và tạo phiên CUDA mới.
Chế độ CUDA bắt buộc vô hiệu hóa việc ONNX Runtime tự đổi provider rồi
chạy lại sau lỗi EP. Trường `cuda_graph` trong kết quả HyperSwap trực tiếp
phân biệt hai đường chạy. Đặt `IMAGEGUARD_LIVE_CUDA_GRAPH=0` trước khi mở
Studio để chạy đối chiếu. Không thay đổi cài đặt GPU toàn máy.

### Thời gian căn mặt trên ảnh sinh

Khi chỉ trả ảnh cắt, Studio chiếu mặt nạ để kiểm tra che khuất cho khung
kế tiếp trong lúc chờ lưới MediaPipe. Phép chiếu chỉ cần ma trận căn mặt và
mặt nạ. Sau khi nhận lưới, Studio đồng bộ mắt và miệng rồi tính trường dịch
trên các mốc đã cập nhật. Nếu phép chiếu nằm ngoài ảnh thì vẫn loại kết quả.
Khâu khớp biểu cảm chỉ tính vùng khoang miệng có độ phủ khác không. Chế độ
trực tiếp dùng `include_maps=False` để bỏ bản đồ chẩn đoán trong kết quả.

Các số đo trong kết quả ghép dùng mili giây. Khi không thực hiện bước nào
thì bỏ qua trường tương ứng.

| Trường | Ý nghĩa |
| --- | --- |
| `generated_fit_ms` | Thời gian chạy bước tìm mốc và khớp ban đầu trên ảnh sinh |
| `fit_wait_ms` | Thời gian đợi luồng tìm mốc kết thúc, bằng 0 nếu chạy tuần tự |
| `organ_sync_ms` | Thời gian đồng bộ mắt và miệng |
| `surface_fit_ms` | Thời gian tính trường dịch và cập nhật mốc sau khi khớp biểu cảm |

Không cộng `generated_fit_ms` với `fit_wait_ms` hoặc toàn bộ thời gian chỉnh màu.
Các khoảng này có thể trùng nhau. So sánh độ trễ toàn vòng trên cùng đầu vào.

### Dùng chung ảnh Lab khi chỉnh sáng và làm nét

Khi Studio v2 dùng HyperSwap ở chế độ trả vùng mặt và bật làm nét, bước
chỉnh sáng giữ ảnh Lab riêng ở độ chính xác float32 cho đến khi làm nét
xong kênh L. Hai bước dùng cùng mặt nạ và các hệ số cũ. Chỉ làm tròn một
lần trước khi đổi về BGR. Ảnh sinh đầu tiên vẫn được chuyển nguyên vẹn
cho bộ dò lưới chạy song song. Nếu vùng sáng quá nhỏ để tính trường
chiếu sáng, dùng bước làm nét thông thường. Luồng v1, ghép toàn khung và
cấu hình tắt làm nét vẫn dùng cách xử lý trước đây.

Việc giảm một lần làm tròn có thể làm thay đổi vài mức màu ở từng điểm
ảnh. Khi đo, đối chiếu độ nét và màu trên cùng vùng mặt, đồng thời kiểm
tra tính nhất quán của mặt nạ, mốc, trường dịch và quyết định ghép.

### Giới hạn bộ nhớ tạm khi tính lưới và hiển thị thông số

Với `IMAGEGUARD_TPS_SHARED_AXES=1`, hai bước khớp mặt sinh và bù chuyển
động tính khoảng cách theo từng nhóm hàng. Bộ đệm khoảng cách giữ tối đa
32.768 số float64 hoặc một hàng nếu hàng rộng hơn. Ma trận cơ sở TPS
vẫn giữ toàn bộ điểm và đúng thứ tự cho phép nhân ma trận. Bình phương
khoảng cách không quá 1e-10 đóng góp bằng không. Chọn `0` để đối chiếu
với cách tính trực tiếp.

Trong ảnh xem trước BGR 8 bit có bật thông số, Studio tô nền cả thanh
và chỉ pha chữ trong khung bao ký tự. Bộ đệm dùng chung lưu nền riêng
và các hệ số pha chữ theo nội dung và kích thước. Từng ảnh camera được
đọc lại khi vẽ. Cách này không thay đổi ảnh chuyển cho camera ảo.

### Căn tọa độ lưới và kiểm tra chiều tam giác

Khi ghép trực tiếp, trường dịch TPS đặt nút đầu tại điểm ảnh 0 và nút
cuối tại chiều dài trục trừ một. Cả bước căn ảnh sinh và bù chuyển động
đều nội suy theo đúng hai đầu mút đó. Chỉ nội suy trường dịch. Màu của
ảnh sinh được lấy sau khi kiểm tra lưới và điều chỉnh vị trí mắt.

Với V2 và `IMAGEGUARD_TPS_SHARED_AXES=1`, trường dịch của ảnh sinh
128 hoặc 256 pixel dùng lại trọng số nội suy cubic của OpenCV theo
từng trục. Hai bảng trọng số không chứa ảnh, danh tính hay mốc mặt.
Mỗi khung tính lại cả hai thành phần dịch. Thứ tự cộng thay đổi nên
có thể khác vài phần triệu pixel. Đặt `IMAGEGUARD_TPS_SHARED_AXES=0`
trước khi mở Studio để đối chiếu bằng phép chiếu trực tiếp. V1, lưới
bù chuyển động tuyến tính và kích thước khác vẫn dùng phép chiếu cũ.

Bộ dựng thử `FaceRenderer3D` kiểm tra cả tọa độ lấy mẫu trên ảnh nguồn
trước khi so độ sâu. Tam giác bị đảo hoặc bẹp trên ảnh nguồn không được
che phần hợp lệ phía sau. Khi chỉ có lưới đích, tọa độ lấy màu được suy
ra từ lưới đã sửa. Số tam giác thực sự hiển thị tính theo những tam giác
sở hữu ít nhất một điểm ảnh sau khi so độ sâu. Cần kiểm tra riêng các
điểm giáp ranh giữa nhiều tam giác và số vùng bỏ qua. Studio vẫn dùng
đường ghép hiện có trong khi đánh giá bộ dựng thử.

Trong bộ dựng thử, dịch toàn bộ đỉnh kề về trung bình có thể kéo cả
viền mặt, thay đổi thứ tự che khuất và làm gập một tam giác khác.
Khi sửa phép chiếu, giữ nguyên Z và khóa các cạnh không có đúng hai
tam giác dùng chung, kể cả mép hở sau khi lọc UV nguồn. Chỉ nhận bước
dịch XY ở bên trong khi mở được tam giác gập, các tam giác đang hợp lệ
vẫn đúng chiều và giữ ít nhất nửa diện tích lúc bắt đầu hợp lệ.
Kiểm tra lại cả vùng lân cận sau khi giảm hoặc bỏ bước dịch. Tam giác
không thể sửa vẫn được ghi nhận và loại trước khi so độ sâu.

### Thu hồi phiên GPU khi đổi mô hình trong Studio

Tiến trình tạo mặt giữ lại bộ bám dùng chung và tối đa bốn ảnh nguồn
khi chỉ đổi chân dung trong cùng chế độ nhanh. Khi đổi mô hình, đổi chế
độ hoặc bật tắt phục hồi, tiến trình đóng bộ ghép cũ trước khi nạp bộ
mới. Ở chế độ đầy đủ, phiên thực tế có thể khác nhãn yêu cầu khi thiếu
trọng số. Vì vậy không giữ bộ sinh cũ dựa trên tên của lựa chọn mới.

`unload_swap_sessions` giữ cả bộ đệm GPU cho những phiên còn được dùng.
Khóa `liveportrait_4d` giữ bộ trung tính hóa và bốn phiên phụ của ngân
hàng ảnh nguồn. Các phiên trong mỗi bộ được công bố cùng lúc sau khi
nạp đủ. Khi dọn bộ nhớ đệm, lần xử lý đã bắt đầu vẫn giữ tham chiếu
riêng đến khi hoàn tất. Tracker và decoder do bên gọi cấp vẫn thuộc
trách nhiệm của bên gọi. Tệp tạm khi ghi embedding dùng tên ngắn trong
cùng thư mục để tránh vượt giới hạn đường dẫn Windows.

Kiểm tra cục bộ trên Windows với dữ liệu số giả lập và suy luận CUDA
thật, đổi HyperSwap → InSwapper → FaceDancer → HyperSwap. Mỗi lượt chỉ
còn một bộ sinh trong danh sách phiên hoạt động. Sau khi đóng không còn
phiên hoặc bộ đệm I/O trong danh sách, tiến trình vẫn dùng 133 MiB bộ
nhớ GPU riêng theo bộ đếm Windows. Chưa xác nhận mức dùng VRAM của
các bộ sinh 3D thiếu trọng số hoặc độ ổn định trong phiên dài.

### Vòng đời khung hình trong hàng đợi Studio

Qt có thể đã thu hồi tác vụ nền trong khi bộ quản lý luồng vẫn giữ
đối tượng Python tương ứng. Hàm dựng hoặc xem trước gắn với tác vụ
có thể giữ cả ảnh camera và ảnh ghép. Vì vậy, khi công việc kết thúc,
`_StudioWorker` bỏ tham chiếu đến hàm xử lý trước khi phát tín hiệu,
kể cả nếu công việc bị hủy hoặc phát sinh lỗi. Không sửa mảng ảnh tại
chỗ. Kết quả trong hàng đợi vẫn hợp lệ đến khi giao diện nhận xong.
Kiểm tra độc lập việc nhả ảnh và tốc độ hiển thị vì thu hồi được bộ
nhớ chưa bảo đảm mô hình sinh kịp ảnh mới.

### Luồng dò lưới ảnh sinh

Mỗi bộ ghép khởi tạo tối đa một luồng cho lưới ảnh sinh khi cần.
Trong lúc dò lưới, luồng chính tính mặt nạ, màu và phép chiếu.
Khung kế tiếp chỉ được dùng bộ dò sau khi tác vụ trước hoàn tất,
kể cả khi một trong ba phép tính trên gặp lỗi. Nếu Windows không
tạo được luồng, bỏ việc đã xếp hàng trước khi chạy đồng bộ. Khi hết
thời gian chờ đóng, tác vụ đang chạy sẽ thử thu hồi bộ dò và luồng
ngay sau khi nhả khóa. Giữ `IMAGEGUARD_LIVE_FIT_ASYNC=0` để đối chiếu.

### Ưu tiên xử lý khi mở Studio trên Windows

Studio và tiến trình mô hình dùng chung hàm Windows nhận HANDLE đúng
độ rộng con trỏ. Ở máy 64 bit, kiểu số nguyên mặc định từng khiến lệnh
đặt ưu tiên thất bại với mã 6. Chỉ chuyển từ Normal lên AboveNormal
trong khi xem trực tiếp hoặc phục vụ yêu cầu mô hình. Chỉ trả lại
Normal nếu chính phiên này đã đổi mức và không có thay đổi khác.
Không lưu cấu hình hệ thống. Nếu không thể đổi ưu tiên, camera tiếp tục
với mức hiện có. Cửa sổ chỉ yêu cầu đổi mức sau khi khởi động cả luồng
đọc camera và luồng dò mặt. Nếu khởi động lỗi, hủy phiên đó và để
luồng đã mở thiết bị tự nhả camera.

### Chọn khung khi lưới khuôn mặt về trễ

Khi đã có ảnh camera mới, Studio không dựng lại một ảnh cũ đã dán
thành công chỉ vì vừa nhận lưới chi tiết hơn của chính ảnh cũ. Vẫn
cho phép tinh chỉnh ảnh mới nhất và khôi phục sau một lần giữ hình.
Khi chờ lưới 3D với hạn ngắn đã đặt từ trước, camera có thể đi từ
trước bộ dò một khung lên hai khung. Nếu bộ dò đang xử lý ảnh mới
hơn ảnh đã dựng và chưa quá hạn, Studio dùng phần thời gian còn lại
của lần chờ đó. Không đặt lại mốc hết hạn. Hết thời gian này, lưới
đã bù chuyển động vẫn chỉ dùng cho bám hình. Chỉ lưới đúng số thứ
tự khung mới được tính là khớp 3D hiện tại.

### Bám lông mày khi chuyển động nhẹ

Với đầu di chuyển đều, bộ lọc cũ có thể trả về một bước ngắn rồi một
bước dài. Khi mũi hoặc một khóe mắt lệch, toàn bộ lưới cũng có thể
ngừng lọc. Trong `FaceMeshTracker._steady_mesh`, lấy trung vị theo từng
trục của sáu mốc mắt và mũi để giảm dần ảnh hưởng của khung trước.
Khi dịch chuyển chung đạt 1,2 lần bán kính lọc hoặc có hai mốc dịch
ít nhất hai bán kính trên một trục, dùng ngay lưới hiện tại. Một điểm
dịch mạnh vẫn được cập nhật riêng. Giữ nhánh xử lý nhắm mắt độc lập.

Trong dải chuyển tiếp của từng điểm, cho khoảng cách còn giữ lại giảm
tuyến tính về 0. Cách này hạn chế khuếch đại sai lệch từ khung trước
và không cần giữ thêm ảnh camera. Phép kiểm tra lưới độc lập với tốc độ
hiển thị của Studio. Xem `tests/test_face_mesh_foreground.py`.

### Kiểm tra tư thế ONNX trước khi ghép với lưới MediaPipe

Hai bộ dò có thể chọn hai mặt khác nhau dù hộp bao còn giao nhau.
Trước khi dùng chung tư thế và lưới, Studio và công cụ dòng lệnh
đối chiếu năm mốc trên ảnh, thứ tự hai mắt, góc quay ngang và lưới
đã sinh ra tư thế MediaPipe. Chỉ ghép khi sai lệch lớn nhất của năm
mốc không quá 15% khoảng cách hai mắt trên lưới và hai góc ngang
chênh tối đa 10°. Đây là các giới hạn đã dùng khi thử bộ bám 68 điểm.

Khi không đủ dữ liệu so sánh, giữ kết quả bám hiện tại. Một lưới
thiếu tư thế hợp lệ không được xác nhận khớp 3D bằng cách gắn cho nó
tư thế của bộ bám khác. Xem `tests/test_insight_tracker.py` và
`tests/test_live_demo_studio.py`.

### Giữ hình dạng mặt khi nghiêng đầu và thay đổi khoảng cách

Khi hai bên mặt chuyển động ngược chiều, độ dịch trung vị có thể
gần bằng 0. Để mắt, mày và cằm cùng theo đầu, bộ lọc đo thêm mức
thay đổi của đoạn nối hai khóe mắt ngoài. Cả hai phía phải chuyển
động đối nhau sau khi trừ phần dịch chung. Hai bên má xác nhận hướng
thay đổi để một mốc nhiễu không làm toàn bộ khuôn mặt giật theo.
Các mốc mí mắt vẫn có thể phản ứng riêng khi chớp mắt. Xem
`tests/test_face_mesh_foreground.py` và
[đo trên lưới và video](../plans/261220-0036-realtime-3d-full-face-alignment-and-model-upgrade/reports/studio-glasses-cuda.md#khớp-hai-bên-mặt-khi-nghiêng-đầu-và-tiến-gần).

### Hạn chế biến dạng khi ghép lại ảnh sinh đến trễ

V2 dùng cùng cách sửa cục bộ với V1 trên trường bù chuyển động.
Khi má bị nén hoặc kéo giãn, ưu tiên sửa vùng đó để không làm mắt
phía đối diện xê dịch. Độ tin cậy phụ thuộc vào dữ liệu thực sự dùng
để ước lượng. Nếu khớp lưới thất bại và phải dùng luồng quang học
thì dùng giới hạn diện tích chặt hơn, kể cả khi bộ dò vừa trả về
lưới mới. Trường khớp ảnh sinh ban đầu và bước kiểm tra bốn góc trước
khi lấy màu vẫn được giữ. Xem `tests/test_tracker_coherent_3d_mode.py`.
