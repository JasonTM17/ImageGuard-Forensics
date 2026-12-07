# ADR — quyết định kỹ thuật (ImageGuard_Forensics, 2026-12-05)

Mỗi ADR: Bối cảnh / Phương án đã xét / Quyết định / Lý do / Bằng chứng. Số liệu chỉ ghi khi đã có
lệnh + log kèm theo; chưa kiểm chứng thì ghi rõ **CHƯA XÁC MINH**.

---

## ADR-001 — Worker swap dùng `opencode-go/glm-5.3` thay `GLM-5.3-Max`

- **Bối cảnh:** Người dùng yêu cầu worker swap chạy GLM-5.3-Max qua OpenCode provider `opencode-go`.
- **Phương án:** (a) `opencode-go/glm-5.3`; (b) `opencode-go/glm-5.4`; (c) bỏ worker GLM;
  (d) dùng `alibaba/glm-5.3-prime` ngoài provider chỉ định.
- **Quyết định:** (a) — user duyệt ngày 2026-12-05.
- **Lý do:** Đúng nhánh 5.3 như yêu cầu, cùng provider `opencode-go`; (d) vi phạm ràng buộc provider.
- **Bằng chứng:** `opencode models` liệt kê `opencode-go/glm-5.3`, `glm-5.3-flash`, `glm-5.4` —
  **không có** `glm-5.3-max`. Smoke: `opencode run -m opencode-go/glm-5.3#max ...` → `GLM_SMOKE_OK`,
  exit 0 (`docs/worker-logs/smoke-opencode-glm.txt`).

## ADR-002 — Advisor là `mistral/zai-glm-5-4`, chỉ đọc, không ghi file

- **Bối cảnh:** Người dùng thêm vai trò cố vấn sâu cho các ca swap lệch.
- **Phương án:** (a) `mistral/zai-glm-5-4` qua OpenCode; (b) `opencode-go/glm-5.4`;
  (c) Vibe `zai-glm-5-3`.
- **Quyết định:** (a) theo đúng chỉ định "provider mistral, model GLM-5.4" trong OpenCode.
- **Bằng chứng:** `opencode models | grep -i '^mistral/.*glm'` → `mistral/zai-glm-5-3`,
  `mistral/zai-glm-5-3-flash`, `mistral/zai-glm-5-4`. Smoke → `ADVISOR_SMOKE_OK` / `GLM-5.4`, exit 0
  (`docs/worker-logs/smoke-opencode-advisor.txt`). Quy trình + mẫu biên bản: `docs/advisory/README.md`.

## ADR-003 — Cô lập worker bằng git worktree, không commit

- **Bối cảnh:** Ba hướng sửa code song song trên cùng repo; người dùng yêu cầu mỗi worker một
  nhánh/worktree, không trùng file.
- **Phương án:** (a) worktree thật ngoài repo; (b) cùng working tree nhưng different files;
  (c) commit tạm rồi merge.
- **Quyết định:** (a) `D:/ImageGuard_Forensics_wt/{swap,sbi,docs}` trên các nhánh
  `fix/swap-align-blend`, `feat/sbi-detector-eval`, `docs/eval-protocol`. Không commit (theo yêu cầu).
- **Lý do:** (b) từng gây hỏng chéo khi nhiều agent ghi/compile chung; (c) vi phạm ràng buộc
  "không commit khi chưa được yêu cầu".
- **Bằng chứng:** `git worktree list` in đủ 4 worktree. File untracked/dang dở của người dùng được
  **copy** vào worktree (không commit), main giữ nguyên trạng thái dirty.

## ADR-004 — Chạy worker bằng CLI nền có timeout dài, foreground là fallback

- **Bối cảnh:** Hai lượt chạy nền đầu tiên (W1/W2) bị kill ở ranh giới lượt; W1 chưa kịp sửa file nào,
  W2 chết giữa chừng vì lỗi đường dẫn.
- **Phương án:** (a) foreground chunk ≤ 9 phút; (b) background task timeout dài + kiểm tra tiến độ
  bằng mtime/log; (c) chia nhỏ nhiệm vụ hơn nữa.
- **Quyết định:** (b) + (c): brief ngắn gọn hơn, ghi rõ đường dẫn slash, session chạy nền;
  foreground chỉ khi cần kết quả ngay.
- **Bằng chứng:** Lần chạy lại `w1-glm-run2.log` cho thấy W1 sửa được 4 file + tạo
  `tests/test_swap_alignment_temporal.py`; tiến trình `opencode.exe` còn sống.
  Lỗi ghi nhận: `opencode run -s <id>` đòi id bắt đầu bằng `ses` → không dùng id tự đặt;
  worker dùng đường dẫn backslash nên Python không mở được file (`w2-deepseek-run.log`).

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
- **Bằng chứng:** Kiểm tra của Lead trên 200 điểm ngẫu nhiên:
  `auc_rank` = 0.5041065705128205 = `roc_auc_score`; `average_precision` = 0.5588146213418415 =
  `average_precision_score` (khớp tuyệt đối, chưa phải kết luận cuối — cần test chính thức của W2).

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

- **Bối cảnh:** W1 đặt cổng `ALIGN_MAX_REPROJ_PX = 3.0` trên sai số đo trong không gian crop
  `dst` (với realtime là `ARC128_DST × 2`, crop 256). Lead đo thật 26 ảnh camera
  (`data/camera_demo/dev0`, `dev1`; lệnh `PYTHONPATH=src python .tmp_gates/measure_reproj.py`):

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

- **Bối cảnh:** Cổng nghiệm thu dùng `jitter_std` (std toạ độ mốc qua các khung). Test của W1
  đạt 48,5 % nhưng trên chuỗi **tĩnh**. Lead đo chuỗi **có chuyển động thật** (5 mốc tịnh tiến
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

## ADR-013 — Nối EMA thống kê màu vào bước chuyển màu (sửa S1 của W3)

- **Bối cảnh:** W3 (Mistral Large 4) chỉ ra `lab_stats` được EMA nhưng **không truyền vào**
  `_match_pure_skin_lab`, hàm này tự tính lại thống kê từ khung hiện tại → EMA không có tác dụng
  lên ảnh đầu ra, trong khi plan §2.1 mục 5 hứa "EMA cho alpha mask & color stats".
- **Phương án:** (a) sửa tài liệu thành "chỉ đo/báo cáo"; (b) thêm tham số `target_stats` và
  truyền thống kê đã EMA vào.
- **Quyết định:** (b).
- **Lý do:** (a) là hạ yêu cầu để khớp code; (b) mới thực sự dập nhấp nháy tông da giữa các khung.
- **Bằng chứng:** `test_realtime_passes_ema_color_stats_into_blend` (spy trên hàm chuyển màu,
  khẳng định `target_stats` chính là giá trị EMA trong meta) — test này **fail trước khi sửa**;
  `test_match_pure_skin_lab_rejects_bad_target_stats` (shape sai/NaN/std âm → bỏ qua, kết quả
  giống hệt đường cũ). `65 passed`.

## ADR-014 — Không trình bày hiệu chuẩn in-sample như calibration trên validation (sửa D1 của W3)

- **Bối cảnh:** `summarize()` tự fit temperature trên chính split đang chấm rồi ghi
  `temperature` / `ece_calibrated` — vi phạm plan §2.2 ("temperature scaling trên val").
  Hai nguồn độc lập xác nhận tác hại:
  - W3: đọc code, chỉ ra `main()` gọi `summarize` trên benchmark ⇒ test-set calibration.
  - Advisor GLM-5.4 (đo độc lập): `ECE raw 0.0499 | T(val) held-out 0.0439 | T(test) in-sample
    0.0176` ⇒ in-sample hạ ECE **giả tạo** ~2,5 lần.
  - Lead tự đo lại (`.tmp_gates/lead_verify_advisor.log`, n=4000, chia val/test):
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

- **Bối cảnh:** Advisor GLM-5.4 đo `seam_gradient_score` theo feather sigma và thấy **không đơn
  điệu, có thể âm** (sigma 6 → 0.67; 12 → −8.74; 48 → −3.10; ring nằm trọn trong patch → −0.3).
- **Lead tự đo lại với fixture khác** (nền có gradient + nhiễu, patch = ảnh đảo sáng để seam rõ;
  `.tmp_gates/lead_verify_advisor2.log`): sigma 0 → **110.73**, 2 → 63.65, 4 → 27.14, 6 → 12.70,
  12 → **0.18**, 48 → **−0.10**; control không có seam thật → **1.19**.
- **Kết luận:** metric **đơn điệu giảm** trên fixture có kiểm soát (khác kết luận của advisor),
  nhưng thang giá trị phụ thuộc nội dung ảnh và vẫn có thể hơi âm khi feather rất rộng.
- **Quyết định:** dùng `seam_gradient_score` như **chỉ số so sánh tương đối** (cùng một cặp ảnh,
  so phương án blend A vs B), **không** đặt ngưỡng tuyệt đối toàn cục. Chưa đổi công thức metric
  trong vòng này; ghi nhận là việc cần làm (xem §8 báo cáo vòng 3).
- **Lý do:** hai fixture cho hai hành vi khác nhau ⇒ mọi ngưỡng tuyệt đối đều không đáng tin;
  so sánh cùng cặp ảnh thì robust.

## ADR-016 — Video-level: không dùng ngưỡng frame cho điểm max của video

- **Bối cảnh:** Advisor GLM-5.4 đo: với ngưỡng chọn ở mức frame để FPR = 1 %, FPR ở mức video
  khi lấy **max của 32 khung** là **27.7 %** (tương quan nội video ρ=0), 13.8 % (ρ=0.5),
  4.0 % (ρ=0.9).
- **Lead tự đo lại độc lập** (`.tmp_gates/lead_verify_advisor2.log`, cùng thiết kế mô phỏng):
  `rho=0.0: frame FPR=1.00% video FPR(max)=27.7% video FPR(mean, ngưỡng frame)=0.00%`;
  `rho=0.5: 1.00% / 13.8% / 0.08%`; `rho=0.9: 1.00% / 4.0% / 0.74%` ⇒ **khớp tuyệt đối**.
- **Quyết định:** khi chuyển sang protocol FF++ video-level, ngưỡng vận hành **phải chọn trên
  phân phối điểm video của validation** (với đúng statistics mean/max sẽ dùng), không tái dùng
  ngưỡng frame. `aggregate_video_scores` đã có; phần chọn ngưỡng video-level nằm trong notebook.
- **Lý do:** sai số này làm FPR thực tế cao gấp ~28 lần công bố ở ρ=0 — lỗi loại nghiêm trọng
  nhất trong đánh giá deepfake theo video.

## ADR-017 — Đổi advisor: bỏ GLM-5.4, chuyển sang Codex `gpt-6.2-sol` (đang BỊ CHẶN)

- **Bối cảnh:** Người dùng yêu cầu bỏ advisor GLM-5.4, thay bằng GPT "sol 6.2 max" qua Codex CLI.
- **Kiểm tra thật:**
  - `codex --version` → `codex-cli 0.164.0`; `codex login status` → `Logged in using ChatGPT`.
  - `~/.codex/config.toml`: `model = "gpt-6.2-sol"`, `model_reasoning_effort = "ultra"`,
    `sandbox_mode = "danger-full-access"`, `approval_policy = "never"`, `service_tier = "priority"`.
  - Smoke thật (`codex exec --sandbox read-only -C <docs worktree> -o <file> "..."`) in đúng
    định danh: `model: gpt-6.2-sol | provider: openai | reasoning effort: ultra |
    sandbox: read-only`, **nhưng EXIT=1** với lỗi API:
    `{"type":"error","status":400,"error":{"type":"invalid_request_error","message":"The
    'gpt-6.2-sol' model is not supported when using Codex with a ChatGPT account.",
    "code":"model_not_found","subreason":"model_not_in_accessible_catalog"}}`
  - Kèm theo: `warning: Model metadata for 'gpt-6.2-sol' not found`;
    `warning: Configured service tier 'priority' is not advertised as supported for model
    'gpt-6.2-sol'`.
  - `OPENAI_API_KEY` / `CODEX_API_KEY`: **không có** (cả process env lẫn User env).
- **Quyết định:** **DỪNG** phần advisor, **không tự thay bằng model khác** (đúng chỉ thị).
  GLM-5.4 đã bị dừng (`TaskStop` task `bbaro33cq`, log `advisor-glm54-bounded.log`), và
  **không có `ADVISORY_GLM54.md`** — advisor cũ timeout 50 phút trước khi kịp ghi báo cáo;
  các số đo của nó chỉ tồn tại trong log và đã được Lead kiểm chứng độc lập ở ADR-014/015/016.
- **Cần người dùng xử lý (một trong ba):**
  1. Cấp API key OpenAI có `gpt-6.2-sol` trong catalog:
     `printenv OPENAI_API_KEY | codex login --with-api-key` (flag này có thật, xem
     `codex login --help`), rồi Lead chạy lại;
  2. hoặc nâng Codex (`codex update`; doctor báo có 0.174.0 so với 0.164.0 hiện tại) nếu ràng
     buộc catalog là do phiên bản;
  3. hoặc cho Lead **định danh model chính xác** đang có trong tài khoản ChatGPT đó.
- **Vai trò sau khi đổi (ghi rõ):** **Lead** = phiên Qoder này (tự quyết kỹ thuật, tự chạy
  test/đo, là người duy nhất tích hợp). **Worker code** = OpenCode `opencode-go/glm-5.3` (swap,
  nhánh `fix/swap-align-blend`) và `opencode-go/deepseek-v4.1-flash` (detector eval, nhánh
  `feat/sbi-detector-eval`). **Reviewer độc lập** = Vibe `Mistral Large 4` (W3, đã giao
  `REVIEW_REPORT.md`) và Vibe `zai-glm-5-3` (W4, **fail**: `Stopped: turn_limit`, chưa có báo
  cáo). **Advisor** = Codex `gpt-6.2-sol` (chờ mở khoá auth) — thay chỗ GLM-5.4 đã bỏ.
- **Nhiễu không liên quan:** log Codex có lỗi MCP supabase `invalid_token` (3 lần) — do MCP server
  cấu hình toàn cục hết token, **không** ảnh hưởng advisor; ghi lại để khỏi nhầm là lỗi model.

## ADR-018 — Advisor chính thức: Codex `gpt-6.1-sol`, reasoning `max`, read-only

- **Bối cảnh:** Người dùng bỏ `gpt-6.2-sol` (bị chặn với auth ChatGPT) và chọn **GPT Sol 6.1 max**.
- **Định danh bằng lệnh thật, không đoán:** `codex debug models` ("Render the raw model catalog as
  JSON", 838.048 bytes, lưu `.tmp_gates/codex_models.json") → entry
  `{"slug":"gpt-6.1-sol","display_name":"GPT-6.1-Sol","supported_in_api":true,
  "supported_reasoning_levels":["low","medium","high","xhigh","max","ultra"],
  "service_tiers":[{"id":"priority","name":"Fast"}]}`.
  ⇒ gọi `-m gpt-6.1-sol -c model_reasoning_effort="max"`.
- **Smoke:** `EXIT=0`, `CODEX_SMOKE_OK`, header `model: gpt-6.1-sol | provider: openai |
  sandbox: read-only`.
- **Advisory đầu tiên:** `EXIT=0`, `reasoning effort: max`, session
  `01a245d8-4811-7511-8fdc-c634f9a0fcde` → `docs/advisory/ADVISORY_GPT_SOL61.md` (7.929 bytes).
  Brief giới hạn cứng: cấm thí nghiệm mới, ≤1200 từ, mọi số phải là số Lead đã đo hoặc UNVERIFIED.
- **Lead tự kiểm chứng độc lập** (`.tmp_gates/lead_verify_sol61.py`, log
  `.tmp_gates/lead_verify_sol61.log`, `EXIT=0`):

  | Phát hiện của advisor | Lead đo lại | Kết luận |
  | --- | --- | --- |
  | 299 video thật, 0 false alarm → upper bound FPR 95 % một phía < 1 % | `1 − 0.05^(1/n)`: n=298 → **1.0002 %**, n=299 → **0.9969 %**, n=300 → 0.9936 %; n tối thiểu = **299** | **XÁC NHẬN chính xác** |
  | Temperature scaling dương không sửa được ranking | AUC = **0.9852317637** bất biến với T = 0.2 / 1.0 / 3.9251 / 20.0, delta **0.00e+00** | **XÁC NHẬN** |
  | Proxy occlusion lẫn chuyển động/tracking với che khuất thật | 6 khung thật dev0: tất cả `gate_ok=True`, yaw 6.4–12.8°, occ **0.252–0.281** (<0.40), dịch bbox ±2…±14 px | **KHÔNG tái hiện từ chối oan trên vật liệu này**. Cơ chế có thật về mặt cấu trúc (mask khung trước không bù chuyển động) nhưng chưa gây lỗi quan sát được |

- **Số đo kèm theo (giá trị mới):** 6 khung thật đều có `alignment_error_norm_px` trong
  **2.042–2.314 px** (< 3) ⇒ củng cố ADR-011 với n=6 thay vì n=1. Và **occ nền của mặt không bị che
  ≈ 0.26**, nên ngưỡng 0.40 chỉ hơn nền ~1.5× — biên an toàn mỏng, ủng hộ khuyến nghị của advisor
  về việc coi đây là *quality proxy* chứ không phải "tỉ lệ che khuất đã hiệu chuẩn".
- **Quyết định tiếp nhận từ advisor (đã/ sẽ làm):**
  1. Ưu tiên #1 **đóng băng provenance + audit hợp đồng inference/export** → đã làm, xem ADR-019.
  2. Ưu tiên #2 **không tuyên bố bảo đảm**: docs phải nói rõ điểm SBI là chỉ số thăm dò trên miền
     camera, không phải xác suất giả mạo đã hiệu chuẩn; không claim FPR 1 % mức video.
  3. Ưu tiên #3 **validation video tách nguồn/danh tính** + chốt quy tắc aggregation trước khi chọn
     ngưỡng; ghi nhận con số **299 video thật** là mức tối thiểu lý thuyết cho upper bound < 1 %.
  4. Ưu tiên #4 **sửa ngữ nghĩa frame-quality**: đổi nhãn `occlusion_frac` thành proxy chất lượng,
     thêm abstention cho mặt nhỏ (< ~96 px, UNVERIFIED), bù chuyển động cho mask khung trước.
  5. Ưu tiên #5 **đo cặp jitter + lag**, identity so với baseline genuine/impostor, seam kèm bảo toàn
     chi tiết — chưa làm hết, ghi trong báo cáo vòng 5.
- **Không tiếp nhận:** khuyến nghị thay hard gate identity 0.5 bằng "chỉ báo cáo phân phối" — giữ
  `identity_ok` nhưng **báo cáo kèm phân phối và baseline**, vì cổng nghiệm thu của người dùng vẫn
  yêu cầu cos > 0.5; bỏ cổng sẽ hạ yêu cầu đã chốt.

## ADR-020 — Waiver bypass sandbox cho Codex (user ủy quyền), vẫn cô lập worktree

- **Bối cảnh:** User cho phép `--dangerously-bypass-approvals-and-sandbox` để Codex profiling tự do.
  Mặc định toàn cục chỉ cho bypass trong container/VM cô lập; đây là **waiver do user cấp trong
  phiên này** (ghi nhận theo đúng quy tắc waiver).
- **Ràng buộc giữ nguyên dù bypass:** `-C D:/ImageGuard_Forensics_wt_gpt` (worktree riêng, nhánh
  `fix/swap-gate-quality-gpt`); cấm push; cấm xoá/ghi đè weights/dataset; cấm sửa pin; cấm revert.
  Weights trong worktree là **bản copy thật** (không junction/hardlink) nên Codex không thể đụng
  weights của main. Không junction `models/`/`data/` vào worktree Codex.
- **Bằng chứng:** `git worktree list` có `D:/ImageGuard_Forensics_wt_gpt [fix/swap-gate-quality-gpt]`;
  worktree không có junction models; copy 7 ONNX + 7 ảnh mẫu.
- **Model:** `gpt-6.2-sol` max **giờ chạy được** (smoke `CODEX62_SMOKE_OK`, EXIT=0) — giới hạn
  `model_not_in_accessible_catalog` trước đó đã hết. Codex perf đang chạy 6.1 (phóng trước khi 6.2
  mở khoá); các lượt sau dùng 6.2 max. Ghi rõ để không nhầm model nào chạy lượt nào.

## ADR-021 — Thêm `tps_jaw_alpha` (mặc định 0.92) và sweep chọn bằng số đo

- **Bối cảnh:** Đo thật tắt TPS kéo-jaw tăng cos_src +0.042…+0.113 trên 4 donor; Codex xác nhận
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
  Tree file public nhưng **tải weights cần auth HF + đã agree**. Lead không có token HF và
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

## ADR-029 — Feather probe âm; train camera-aug partial; protocol Lead+Codex cùng sửa clip

- **Feather probe (8 ca, `.tmp_gates/feather_probe.log`):** feather_scale 0.02 → seam_lower 6/8,
  cos_med 0.7750; 0.04 → seam_lower 6/8 (không cải thiện), cos_med 0.7595 (tệ hơn).
  ⇒ **giữ feather_scale 0.02**; tăng feather không đóng cổng B seam. Tham số `feather_scale`
  giữ làm knob tùy chọn, không đổi mặc định.
- **Train camera-aug (`sbi_b0_cam`):** step500 val_auc 0.9336, step1000 val_auc 0.9695 (in-domain);
  ~3s/step nên 4000 step ≈ 3.4h — **đã dừng** để nhường GPU cho việc clip end-to-end (ưu tiên
  user). Bằng chứng partial giữ trong `.tmp_gates/train_sbi_cam.log`; chưa eval camera held-out.
  Cổng C vẫn chặn ở data có phép + compute.
- **Protocol clip end-to-end (user yêu cầu cả Lead + Codex cùng sửa):**
  - Lead chạy `.tmp_gates/lead_clip_swap.py` trên clip USB → `data/clip_swap_lead.mp4` +
    `data/clip_compare_lead_*.png` + `data/clip_swap_lead_metrics.json`.
  - Codex `gpt-6.2-sol` max (đã xác nhận chạy được, `CODEX62_OK`) sửa độc lập trong worktree
    `D:/ImageGuard_Forensics_wt_gpt` (sandbox workspace-write, chỉ ghi trong worktree) →
    `data/clip_swap_codex.mp4` + frames + metrics + `CODEX_CLIP_REPORT.md`.
  - Lead đối chiếu hai bản, merge bản tốt hơn / kết hợp, đo lại, ghi rõ phần nào do bên nào sửa.
  - Không commit clip/video (dữ liệu thật, giữ local).

## ADR-019 — Audit hợp đồng inference của ONNX SBI: ĐẠT; provenance train: còn thiếu

- **Bối cảnh:** File `models/deepfake_sbi_efficientnet_b0.onnx` do một phiên song song tạo ra;
  comment pin trích run `sbi_b0_256` "val AUC 0,9898" nhưng `docs/deepfake-sbi-evaluation.md` và
  `data/runs/` **không tồn tại**. Advisor xếp "đóng băng provenance + audit contract" là ưu tiên #1.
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
  được split không rò rỉ. Lead **không xoá/không revert** file và pin (việc của phiên khác đang chạy),
  chỉ ghi nhận và từ chối trích dẫn con số chưa kiểm chứng.
- **Quyết định:** mọi báo cáo của đồ án phải (a) nêu rõ weights này do phiên song song tạo, provenance
  chưa đầy đủ; (b) chỉ dùng số Lead tự đo (AUC 0.57 trên 20 khung camera, n nhỏ, in-domain);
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
  1. Mọi A/B "sửa artifact trên clip thật" giữa Lead và Codex phải chạy **cùng một
     protocol**: `NeuralFaceSwapper(inswapper)`, `boost=2`, `nonrigid_align=False`,
     `color_alpha_override=0.92`, xử lý khung `idx % 4 == 0`, video xuất ở `FPS/4`
     để giữ đúng thời lượng thật; metric đo trên **cùng tập khung** của cả hai bên.
     Lead tự chạy lại cả hai biến thể trong cây chính trước khi kết luận bên nào tốt hơn.
  2. **Không** đổi engine mặc định của đường realtime trong vòng này: port inswapper
     sang realtime đòi hỏi lưới 128 + ngữ nghĩa mask + đường blend khác, là thay đổi
     kiến trúc có rủi ro hồi quy latency (cổng D) và seam (cổng B). Ghi nhận là việc
     cần làm có kế hoạch riêng, không làm vội khi đang đo A/B.
  3. Số liệu realtime HyperSwap và offline inswapper phải được báo cáo **tách riêng**,
     kèm engine + stride + số khung chấm; không gộp thành một con số "chất lượng swap".
- **Trạng thái:** quyết định protocol đã áp dụng cho vòng 12; port engine realtime = chờ.

## ADR-031 — Neck taper (nhánh Codex): đo trung tính/hơi âm trên khung thật → giữ opt-in, KHÔNG bật mặc định

- **Thay đổi được port:** `_taper_laplacian_below_face` (Codex gpt-6.2-sol, worktree
  `fix/swap-gate-quality-gpt`) — smoothstep trả màu phần spill của Laplacian pyramid
  về ảnh gốc trong dải `width = 2.5 × feather_sigma` ngay dưới hàng cuối của mask.
  Lead port vào cây chính thành kwarg **`neck_taper` (mặc định 0.0 = tắt)** ở
  `NeuralFaceSwapper.swap` / `_finish_swap_composite`, kèm 6 test
  (`tests/test_neck_taper.py`, **6 passed**, 20.16s).
- **Đo độc lập của Lead** (`.tmp_gates/neck_taper_probe.py` →
  `.tmp_gates/neck_taper_probe.log`, EXIT=0, 257.6s): inswapper boost 2,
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

### Đính chính + bằng chứng 53 khung paired của Codex (Lead tự tổng hợp)

Codex **hết giờ 40 phút** và bị dừng, `CODEX_CLIP_REPORT.md` = 0 byte. Lead vớt
bằng chứng thật còn lại: `data/.clip_codex_work/cpu_pair/pair_000_053/rows.json`
(53 khung paired, `options={boost:2, nonrigid_align:False, color_alpha_override:0.92}`,
`model=inswapper`, stride 4, output_fps 6.625) + `baseline.mp4` / `candidate.mp4`.
Lead tự tổng hợp độc lập → `data/codex_pair_salvage.json`:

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

- **ĐÍNH CHÍNH nhận định "trung tính/hơi âm" ở trên:** probe 5 khung của Lead đo
  `tone_gap` = ΔE cằm↔cổ **bên trong ảnh swap** — thước đo đó taper không sửa được
  (đã giải thích). Thước đo Codex nhắm tới là **MAE dải cổ so với ảnh gốc**, và ở
  đó taper **cải thiện thật, đều đặn 53/53 khung, giảm 43%**. Kết luận đúng:
  taper **giảm spill màu xuống cổ**, không phải "vô tác dụng".
- **Chi phí:** cos_src mean −0.00097 (nhiễu) nhưng khung xấu nhất **−0.0304**;
  candidate tốt hơn chỉ 21/53 khung. Seam không đổi chút nào.
- **Quyết định merge (giữ mặc định tắt):** `neck_taper` opt-in, default 0.0.
  Lý do: (a) cải thiện nằm ở fidelity dải cổ, **không đóng cổng nào** (seam bất biến,
  cos_src nhích xuống); (b) cổng A đang thiếu min cos_src nên không chấp nhận đánh
  đổi identity dù nhỏ; (c) giữ kwarg + test để bật khi cần neck fidelity và đo lại.
  Ghi công: thiết kế + bằng chứng 53 khung là của Codex; port, test, tổng hợp độc
  lập và quyết định mặc định là của Lead.
- **Giới hạn bằng chứng:** segment 2 (khung 53–126) **dở dang** khi bị dừng; mới có
  53/126 khung paired. Định nghĩa `seam_score` của Codex khác Lead (frame 0:
  original 63.2387, baseline 58.0830 ⇒ −5.156 so với −1.6028 của Lead) nên
  **không trộn số seam hai bên**; chỉ so trong cùng một định nghĩa.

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
- bbox mặt thật: 720p ≈ 225×322 (Codex đo `(511,113,225,322)`). Ở 1080p, diện tích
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

### Hướng tách coupling: `boundary_detail` (Lead triển khai, opt-in)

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
  cos_src mean giảm ≤0.01 và min ≥0.60, bg_mae bất biến, advisor không falsify C5.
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

## ADR-035 — Tiếp nhận phản biện advisor gpt-6.1-sol: jump KHÔNG đủ làm oracle; thêm seam_edge_gradient; bác boost-adaptive

Nguồn: `.tmp_gates/advisor_seam_oracle.md` (read-only, EXIT=0). Verdict từng claim:

| Claim | Verdict advisor | Hành động của Lead |
| --- | --- | --- |
| C1 oracle cũ confound | NOT_FALSIFIED (advisor tái hiện sign-flip +20.431→−56.594 chỉ bằng texture lõi) | giữ kết luận confound |
| C2 jump là oracle đủ | **FALSIFIED** | sửa claim, thêm oracle mới + test counterexample |
| C3 mask diff>6 chấp nhận được | INCONCLUSIVE (mask phụ thuộc output; không lưu geometry) | ghi hạn chế; yêu cầu freeze mask khi đo lại |
| C4 frontier detail_transfer | NOT_FALSIFIED (trong 5 khung/3 mức) | giữ mặc định tắt |
| C5 boundary_detail tách coupling | INCONCLUSIVE (bất biến tương đối composite đầu vào, không phải ảnh gốc; bg_mae nhỏ ≠ bit-identity; chọn strength vẫn bám chính metric jump) | thêm test pixel-equality; không claim quá mức |

**Đính chính claim của Lead:** "8/10 khung seam thật xấu hơn" **vượt bằng chứng** —
jump âm không chứng minh gián đoạn thật tăng (advisor: inject texture cách biên 2px
đổi jump 0→−1 dù pixel biên giữ nguyên). Số 2/10 vẫn đúng như đo, nhưng diễn giải
phải là "jump cải thiện ở 2/10", không phải "8 khung seam xấu".

**Counterexample advisor — tái hiện được một phần:**
- Inject texture cách biên 2px: **tái hiện được** (`tests/test_seam_edge_gradient.py::test_advisor_counterexample_texture_two_px_inside_edge_invariant`): jump đổi, edge bất biến.
- Stripe cứng cho jump=0: Lead **KHÔNG tái hiện** với 2 construction (step tại biên jump −9.0808; stripe 2px jump +9.0446). Ghi trung thực, không ép test xanh.
- **Blind spot mới của chính oracle mới:** contour width=1 nằm lọt trong stripe 2px
  (toàn 255) ⇒ edge ≈ 0; width=2 mới bắt được. ⇒ **không scalar band đơn lẻ nào đủ**;
  cổng B cần đo đa scale + review mù + ≥50 ca độc lập (đúng khuyến nghị advisor).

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

**Khuyến nghị cổng B của advisor (nhận làm tiêu chí đo lại):** validate oracle với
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
theo advisor trước khi nâng thành mặc định.

## ADR-037 — Cross-review Codex vòng 4: xác nhận counterexample, phát hiện boundary_detail có thể làm xấu texture đã khớp

Nguồn: `wt_gpt/CODEX_CLIP_REPORT.md` (mục Step 4) +
`wt_gpt/data/.clip_codex_work/cpu_pair/lead_boundary_review.json` / `.log`.
Codex chạy lại test của Lead trên bản copy: **11 passed, exit 0**.

1. **Counterexample stripe của advisor TÁI HIỆN ĐƯỢC bởi Codex** (fixture khác Lead):
   ảnh phẳng và biên cứng 127 mức đều cho `jump = 0` (ring = inner_band = 254);
   thêm stripe cách biên 2px đổi jump sang **−64** trong khi oracle contour của Lead
   giữ **508** ở cả hai biến thể biên cứng và **0** ở phẳng. ⇒ claim C2-FALSIFIED
   đứng vững; việc Lead không tái hiện ở ADR-035 là do **construction khác**, không
   phải phản biện sai. Đính chính ghi nhận tại đây.
2. **Bất biến exact-support của `_match_boundary_detail` được xác minh độc lập:**
   0/10.416 pixel nền và 0/2.548 pixel lõi đúng nghĩa không đổi; 860 pixel trong dải
   đổi. Khẳng định bất biến là **tương đối đầu vào helper**; compositor còn enhance/
   micrograin/glasses phía sau (đã nêu ở ADR-035/C5).
3. **Giới hạn MỚI của boundary_detail:** trên fixture texture **đã khớp**, bật helper
   làm MAE dải biên tăng **0 → 26.9860** — tức nó **thêm lệch** khi không có lệch để
   sửa. ⇒ không được bật vô điều kiện; hướng đúng là **áp dụng có điều kiện theo
   lệch đo được** (chỉ inject khi band mismatch vượt ngưỡng), hoặc giữ opt-in.
   Củng cố quyết định mặc định tắt và cảnh báo metric-tuning của advisor.
4. **Taper:** thay đổi seam score trung bình **+0.00205**, |Δ| max **0.01244** (53 khung)
   ⇒ hiệu ứng seam không đáng kể; hiệu ứng thật và nhất quán là **phục hồi pixel dải cổ**
   (−42.93% MAE). Nhất quán ADR-031/036.
5. **Phân định công** (Codex tự ghi, Lead đối chiếu khớp): Codex = thiết kế taper +
   đo 53 khung + probe oracle độc lập + review; Lead = preset identity chung, port
   taper/boundary_detail vào cây chính + test + ADR-030…036 + tổng hợp độc lập.

**Hệ quả cho preset:** `bd03+taper` chỉ nên là **ứng viên opt-in có điều kiện**;
trước khi nâng mặc định phải (a) đủ 25 hàng combo, (b) seam-64 với oracle chuẩn hoá,
(c) thêm cơ chế chỉ inject khi mismatch đo được vượt ngưỡng, (d) advisor/Codex không
phản biện mới. Chưa thỏa ⇒ giữ mặc định hiện hành.

## ADR-038 — Số ≥50 ca cổng B, benchmark cổng D, detector miền camera: seam 38/64 vẫn NOT MET, SSIM PASS 64/64, cổng D FAIL 1.12 FPS, cổng C FAIL vì confound miền camera

**Bối cảnh.** Vòng 12 park lúc 21:22 với 5 job đang chạy. Tất cả đã về đích
(21:22–21:28) và Lead thu số, KHÔNG điều chỉnh oracle hay ngưỡng nào để "xanh".

**1. Seam 64 ca — hai oracle song song, mask đóng băng trong cặp.**
Cấu hình: `inswapper`, `boost=2`, `nonrigid_align=False`, `color_alpha_override=0.92`;
16 donor × 4 target = **64 ca ảnh tĩnh**; mask proxy `diff>6` + close 5×5, **dùng
chung một mask cho cả swapped và original** (thoả yêu cầu C3 của advisor ở mức cặp).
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

**2. Parity Lead ↔ Codex trên cùng 53 sample — pipeline tất định.**
Lead chạy lại độc lập trong cây chính (`lead_clip_inswapper53.py`, clip USB thật
503 khung, stride 4, 53 sample trùng tập Codex): mean **0.6461**, median **0.6473**,
min **0.5627**, std **0.0385**, cos_tgt max **0.3728** — **trùng khớp 4 chữ số** với
baseline Codex đã vớt. ⇒ số của Codex không phải artefact worktree; hai nhánh cho
cùng kết quả. Trên chính 53 khung đó oracle CŨ báo **53/53** seam thấp hơn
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

**6. Codex vòng 4 hoàn tất cả 4 bước** (`wt_gpt/CODEX_CLIP_REPORT.md`, không commit/push):
taper giảm MAE dải cổ trên **77 cặp khung** — seg1 **−42.93%**, seg2 **−44.74%**
(CPU rerun đúng samples 53–76, 14m30s), cos_src giảm nhẹ ở cả hai segment; Codex độc
lập tái hiện biên cứng cho `jump = 0` (xác nhận C2-FALSIFIED, khớp ADR-035/037);
review code Lead: `boundary_detail` bảo toàn nền+lõi, **tăng** lỗi trên dải texture đã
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
2. Chuẩn hoá oracle seam theo advisor (đa scale, freeze mask xuyên treatment, pixel-equality
   trên vùng cố định, ≥50 ca **chuỗi thật** kèm review biên có blinding) rồi mới xét lại preset.
3. `boundary_detail` có điều kiện (chỉ inject khi mismatch đo được vượt ngưỡng) — vì
   ADR-037 chứng minh nó làm xấu dải đã khớp.
4. Chờ user: HF gated generator FaceDancer; agreement WildDeepfake/FF++/DFDC cho C/E.

## ADR-039 — Số cổng D công bố phải là số đo lúc máy rỗi: 1.87 FPS CUDA; profile bác chẩn đoán "compositor/ArcFace"

**Bối cảnh.** ADR-038 công bố 1.12 FPS CUDA nhưng bản thân số đó đo lúc chồng lấn một
job CPU (camera-domain eval). Nguyên tắc đã dùng suốt vòng 12 — "không công bố số timing
đo dưới tải" — phải áp dụng cho **cả số của chính Lead**, không chỉ số của worker.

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
   - Xóa `.tmp_gates/`, `docs/worker-logs/` (~3,2 MB log tạm) và 4 ảnh debug cũ (~23,5 MB trong `data/`); bổ sung `.tmp_gates/` và `/docs/evidence/*.png` vào `.gitignore` để không bao giờ đẩy ảnh mặt cá nhân hay tệp tạm lên GitHub.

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

Sau kiểm toán đa tác nhân toàn kho mã nguồn (forensics/ML, swap/runtime/security, UI/packaging + adversarial verifier), hệ thống đã xử lý dứt điểm 6 nhóm kỹ thuật:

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
