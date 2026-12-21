# Changelog

Định dạng dựa trên [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Dự án tuân [Semantic Versioning](https://semver.org/spec/v2.0.0.html) khi có tag; hiện **chưa** có tag phát hành — mọi thay đổi nằm dưới **Unreleased**.

## [Unreleased]

### Plan 261220 — Khớp mặt 3D toàn diện: scheduler exact-mesh, SHM IPC, 3DMM/zero-cutout & adapter model 3D-aware - 2026-12-20 (ADR-063)

- **Sửa gốc lỗi 3D trên live (ưu tiên cao):** `LiveDemoStudioDialog._on_live_tick_impl` trước đây so điều kiện tái dùng mesh exact với `_live_processed_seq` (watermark khung camera) và co thời gian chờ còn 6ms khi `apply_swap > 26ms`, khiến dưới tải chỉ ~11% khung `pasted` có `fit_3d`. Nay dùng `_live_rendered_det_seq`, nhận mesh exact ≤180ms/≤5 khung, cap chờ cố định 38ms, trì hoãn render stale có kiểm soát trong ngân sách 220ms khi detector đang xử lý gần xong (chỉ khi còn ≤120ms), watermark không lùi. Đo harness 720p `speech-turn` 30s: `fit_3d/exact` **19/171 (11,1%) → 285/285 (100%)** ở lần đo rảnh (115/125 = 92% dưới tải), hàng render 15,0→18,1/s, `texture_age` med 137,9→51,6ms, `seq_gap` med 10→3, FPS telemetry 26,4. Chế độ thử nghiệm `v2` (`IMAGEGUARD_LIVE_3D_PIPELINE=v2`) chạy ổn định, 97/125 khung exact, không lỗi; mặc định vẫn `v1`.
- **OBS/Meet không mất mặt tạm thời:** guard ngắn (lens/profile/det_stale ≤250ms) phát lại đúng khung đã ghép gần nhất lên OBS bằng `allow_frozen=True` (không bao giờ raw; `_live_swap_ready` vẫn `False`, quá hạn về bảng chờ); danh sách early-send theo object thay vì `dict[id]` nên nhiều khung frozen dùng chung ảnh không bị gửi đè bảng chờ; `_poll_virtual_camera` giữ khung frozen hợp lệ khi `ready=False`; xoá text cảnh báo cũ. Ảnh Meet 1080p mặt thật trong khi app phát OBS 1280×720 là do Meet chọn nhầm camera (Integrated/A05s…) — app không bao giờ gửi raw.
- **Phase 1 (metrics):** thêm `evaluation/facefit_3d_metrics.py` (Jacobian folds, 6 vùng NME, EAR/MAR/gaze, cutout audit, yaw-binned cosine, telemetry), `scripts/verify_3d_realtime_fit.py` + 27 test; synthetic baseline `cutout_ratio=0,404`, `seq_gap_p95=5,0`, cũ 573 folds → tham chiếu 0 folds.
- **Phase 2 (IPC/GPU):** thêm `evaluation/shm_transport.py` — SharedMemory double-buffer slot theo `seq&1`, tên `ig_live_{pid}_{gen}_{nonce}`, copy-out an toàn tránh `BufferError` Python 3.14, fallback Pipe; tích hợp `live_swap_process.py` (kèm timeout compile TensorRT 600s tách khỏi request 15s, heartbeat, precompile); `ort_runtime.py` bật TRT FP16/timing cache/builder level 3, dò DLL `tensorrt_libs`/`nvidia`, thêm `OrtGpuIoRunner` IOBinding fallback an toàn; `neural_swap.py` dùng IOBinding + provider TRT mới và hỗ trợ `IMAGEGUARD_ORT_IO_BINDING=0`.
- **Phase 3 (3DMM fallback):** thêm `evaluation/face_3dmm.py` (`FaceObservation3D`, `SE3OneEuroFilter`, `align_face_3d_metric`, `Unified3DTracker` fallback MediaPipe, loader ONNX local-only không URL/hash bịa); `face_mesh.py` trích ma trận 4×4, R/t, Euler, đỉnh metric chuẩn; `live_metric_pose.py`/`live_3d_frame.py` + `tools/verify_live_pose.py` + tích hợp `realtime_swap.py`/`live_swap_process.py`/CLI `--pipeline v2`. Model SCRFD/3DDFA/1k3d68/2d106det không có trên máy → inference ONNX thật **NOT_RUN**.
- **Phase 4 (model 3D-aware):** thêm `forensics/ml/liveportrait/ort_4d_engine.py` (phân rã 5D→4D GridSample/GatherElements, micro-tiling `chunk_d=4`, không import torch; từ chối `chunk_d` khác cấu hình export thay vì bỏ qua im lặng; `close()` giải phóng session/cache; hook `unload_sessions()`; `LivePortrait4DSwapper` cung cấp contract `prepare_source()/swap()/close()` với `feature_adapter` inject được, fail-closed rõ ràng khi thiếu adapter/mạng appearance–motion ONNX), `scripts/export_liveportrait_4d_onnx.py` (self-test toán học + export cần torch), `evaluation/donor_bank.py` (SLERP đa góc, cache atomic — **đã nối** vào `RealtimeFaceSwapper`/`LiveSwapProcess`/CLI `--face <thư-mục>`: chọn embedding theo `donor_bank.query(yaw)` từ pose/frame gate, test synthetic; tổng hợp view thật vẫn cần `view_synthesizer`/LivePortrait), `scripts/finetune_3d_aware_swapper.py` (scaffold báo BLOCKED khi thiếu torch); adapter `hififace`, `ghost_3/2`, `reswapper` (emap ưu tiên đọc từ file ReSwapper, fallback inswapper), `gpen_bfr_256` (đã nối ưu tiên trong đường crop restore live, fallback GFPGAN; `neural_swap_error("gpen")` báo đúng thiếu file), preset `3d_shape`/`live_expression`/`max_identity`/`full_3d_avatar` (combo Studio hiện mục mới khi có weights, map thẳng model không ép ngầm); `full_3d_avatar` dùng adapter contract thay vì engine thiếu phương thức; weights mới chưa tải (không có URL/SHA-256 đã xác minh) → chạy thật **BLOCKED/NOT_RUN**.
- **Phase 5 (zero-cutout):** `expression_sync.py` thêm `sync_eyelid_and_gaze_3d` (Jacobian đơn điệu >0.15, hỗ trợ wink/gaze/confidence), nâng `sync_mouth_expression_gated` nhận trực tiếp mốc 68/106/478, khoang miệng chỉ trong viền môi trong đã co; `FaceTrackerCompositor(coherent_3d_mode=True)` bỏ `_camera_brow`/cheek/nose/outer-lip cutouts, dùng `fast_two_band_blend_roi`; `RealtimeFaceSwapper` nối sync mắt/môi + neutralization donor; `LiveDemoStudioDialog` bật `model_eyes=True`/`coherent_3d_mode` khi `v2` (`v1` giữ hành vi cũ).
- **Phase 6 (render/hài):** thêm `evaluation/face_renderer_3d.py` (rasterizer tam giác UV Z-buffer, backface culling, khóa Jacobian gập, `fast_two_band_blend_roi`, micrograin) và `evaluation/sh_relighting.py` (9-band SH, Tikhonov λ=0.05, EMA 0.35, fallback bậc 1); đã tích hợp fast blend + SH relight (`IMAGEGUARD_LIVE_SH_RELIGHT`, mặc định bật) + sensor micrograin (`IMAGEGUARD_LIVE_MICROGRAIN`, mặc định bật) vào compositor `coherent_3d_mode`; **chưa nối** dense rasterizer `FaceRenderer3D` vào live compositor (đo ~85–165ms/ROI, vượt mục tiêu ≤5ms) — giữ module opt-in, ngân sách thời gian SH/micrograin chưa đạt mục tiêu ≤5ms; `jacobian_fold_count` của renderer chỉ đếm tam giác sống sót nên cần đọc thêm `detected_fold_count`/`skipped_fold_count`.
- **Phase 7 (e2e/tài liệu):** CLI `scripts/send_live_deepfake_camera.py` có `--pipeline v2` (30 FPS, chống raw face/waiting an toàn; dừng ngay khi worker lỗi; truyền `frame_sync=True` cho `render_metric_frame`; lưu ý tracker hiện vẫn là MediaPipe fallback, chưa nối ONNX 3D tracker) + `tests/test_live_3d_sender.py`; `unload_swap_sessions` dùng hook thật: `_SESSION_GLOBALS` (hififace/ghost/reswapper/gpen/bisenet18), `face_3dmm.unload_3d_sessions()` có registry session thật (scrfd/3ddfa_v2/1k3d68/2d106det), `expression_sync`/`donor_bank` và `ort_4d_engine.unload_sessions()`; `_LiveModels._clear_sources` đóng cả swapper `full`; thêm `tests/test_live_3d_e2e_pipeline.py`, test unload dùng module thật; tài liệu user guide/third-party models/ADR-063.
- **Hoàn thiện hợp đồng 21/12:** `_complete_live_3d_crop` không còn loại oan crop đã khớp khi `generated_face_offsets` trả `None` vì sai số <1,25px — `face_mesh.generated_face_offsets_status` phân biệt `aligned` với fit lỗi, `realtime_swap._fit_crop_offsets` phát trường offset 0 hợp lệ để giữ đường `frame_sync`; `LiveSwapProcess` cấp lại ngân sách compile TensorRT 600s + heartbeat khi đổi model/goal (`_note_trt_target`) thay vì kế thừa cờ `_trt_compiled` của model cũ; sửa 13 lỗi lint tồn đọng (`ruff check` sạch); thêm test hồi quy cho từng mục.
- **Bổ sung hợp đồng 21/12 (đợt 2):** `LivePortrait4DSwapper` (engine giải mã 4D + `feature_adapter` trích `f_s/kp_source/kp_driving`) thực thi đủ `prepare_source()/swap()/close()` và nhận `swapper_options` từ `build_swapper("full_3d_avatar")`; `RealtimeFaceSwapper(donor_bank=...)` chọn embedding theo yaw qua `donor_bank.query()` (fallback embedding gốc + meta `donor_bank.reason` nếu bank lỗi); `LiveSwapProcess._LiveModels.prepare_realtime` nạp `DonorLatentBank` khi ảnh nguồn là thư mục (bỏ qua cache embedding đơn ảnh, dùng ảnh đầu cho donor detail) và CLI `--face <thư-mục>` dùng bank ở pipeline v1; thêm test synthetic cho constructor/swap/CLI/worker và adapter.
- **Bổ sung giải mã 3DDFA & hybrid ONNX tracker 21/12 (đợt 3):** `face_3dmm.py` thêm `D3DFAParams`, `parse_3ddfa_params`, `infer_3ddfa_params`, `infer_3ddfa_observation`, `Onnx3DModels.decode_3ddfa_crop` cho output 62 chiều (12 pose ma trận 3×4 → SVD rotation/scale/t, 40 shape, 10 expression) kèm test synthetic ONNX; chưa dựng vertices vì thiếu BFM/weights. `Unified3DTracker(hybrid_dense=True)` kết hợp pose/anchors InsightFace ONNX (68 điểm) với bề mặt dày MediaPipe 478 điểm khi có đủ stack ONNX, tự rơi về MediaPipe nếu thiếu weights/lỗi ONNX; CLI `--pipeline v2` gọi `Onnx3DModels.discover()` và bật `use_insightface=True, hybrid_dense=True` (fallback MediaPipe khi thiếu model). `LiveDemoStudioDialog._det_worker` cũng tự discover ONNX khi v2 (tắt bằng `IMAGEGUARD_LIVE_ONNX_TRACKER=0`), dùng pose hybrid + anchors ONNX nếu có đủ `scrfd/1k3d68/2d106det`, ghi `pose_source`/`onnx_pose` vào `_det_worker_stats`, fallback nguyên trạng khi thiếu weights. Thêm test `tests/test_3ddfa_decoder.py`, `test_hybrid_tracker_uses_onnx_pose_and_dense_mediapipe_surface`, `test_det_worker_uses_optional_onnx_pose_with_dense_mesh`, test tích hợp `LiveSwapProcess.prepare_full("full_3d_avatar")` với `LivePortrait4DSwapper` synthetic + đóng engine, và cập nhật test CLI kiểm tra kwargs tracker. Bổ sung đường **3DDFA pose-only** (`infer_3ddfa_pose`: SCRFD box → crop 120×120 → `decode_3ddfa_crop`) vào `Unified3DTracker(use_3ddfa=True)` với backend `onnx_3ddfa_pose`, fallback MediaPipe khi thiếu model/lỗi inference (`onnx_models_missing`/`onnx_infer_failed`), `using_fallback=False`; không dựng vertices/anchors vì thiếu BFM; test synthetic `test_unified_tracker_uses_scrfd_and_3ddfa_pose_with_fallback`. **Inject `view_synthesizer` cho `DonorLatentBank`:** thêm `donor_bank.resolve_view_synthesizer(spec)` hỗ trợ `module:callable`/`off`/`none`/callable trực tiếp; CLI `--donor-view-synth` (alias `--donor-view-synthesizer`) truyền vào bank cho `--face <thư-mục>` pipeline v1 và đặt `IMAGEGUARD_DONOR_VIEW_SYNTH` để tiến trình v2 tự resolve; test synthetic cho resolver, CLI v1/truyền env, worker `_load_donor_bank` (kết quả thật vẫn cần synthesizer/LivePortrait weights).
- **Bổ sung 21/12 (đợt 4):** `DonorLatentBank` có built-in `synthesize_donor_view_with_liveportrait_4d` (alias `builtin`/`liveportrait4d`, fail-closed khi thiếu engine/aux/face hoặc yaw >45°, warp full-face mask feather; xác nhận bằng engine/session giả), `view_synthesizer_id` trong metadata/cache để không tái dùng cache sai cấu hình và không ghi cache khi synth lỗi/partial; `resolve_view_synthesizer` nhận chuỗi ngay trong constructor; CLI `--donor-view-synth builtin`. Sửa cứng `LivePortrait4DSwapper`/`LivePortrait4DOnnxEngine`: taper mask ở biên crop, validate paste/định dạng kênh, chọn output `image`, clear source cache fail-closed, `close()` idempotent, lỗi `source_cache_miss`. Gia cố `align_face_3d_metric` (fallback 2D với input lỗi/pose sau camera), copy pose trong `FaceObservation3D`, `slerp_quaternion`/`LiveMetricPose` từ chối dữ liệu không hữu hạn, `LiveMetricPose.crop` trả `None` an toàn. `scripts/finetune_3d_aware_swapper.py` có manifest JSONL validate, split identity tất định, `--plan`/`--output` JSON nguyên tử, giữ trung thực `BLOCKED/NOT_RUN`. Kiểm chứng bằng bộ test synthetic/offline; vẫn **BLOCKED/NOT_RUN** inference LivePortrait 4D/3DDFA/weights thật, hướng yaw thật của built-in synth, OBS/Meet thật và soak.
- **Kiểm chứng local:** bộ test trọng tâm (21 file) **543 passed, 10 skipped** (gồm live demo/studio, realtime swap, neural swap, eyewear, face mesh, metrics, SHM/TRT lifecycle, renderer/SH, expression/zero-cutout, liveportrait 4D/DonorBank, e2e v1/v2, meeting guard); `ruff check` sạch; `git diff --check` chỉ báo CRLF dự kiến. **Kết quả & giới hạn:** provider TensorRT thật đã thử với DLL NVIDIA có chữ ký + engine cục bộ: mở phiên 36,86s, output đầu sau 44,79s, 14,06 FPS, p95 219,14ms (69/69 thành công nhưng chưa đạt mục tiêu khởi động ≤15s/FPS); IOBinding GPU thật chưa xác nhận; weights mới/SCRFD/3DDFA/LivePortrait chưa có; đo pose Boston MAE 3,817°/4,146°/2,468° chưa đạt ≤3°; dense FaceRenderer3D/SH chưa nối live do ~85–165ms/ROI; Google Meet web với máy B sau bản này và soak 30–60 phút vẫn **NOT_RUN** (cần thao tác chọn đúng OBS Virtual Camera trong Meet). Không sửa bất kỳ `configs/thresholds.yaml` hay logic pháp y.


### Team 4 subagent: giảm lag detector, cô lập self-check, khôi phục 3D & chặn OBS tự quay vòng — 2026-12-19 (ADR-062)

- **Detector thích nghi:** YuNet anchor 5 điểm chạy theo chu kỳ `IMAGEGUARD_LIVE_YUNET_EVERY` (mặc định 3), khung xen kẽ theo dõi anchor YuNet bằng optical-flow (fail → YuNet ngay khung đó); stats tách `yunet_ms/mesh_ms/flow_ms/tracked_anchors`; `FaceMeshTracker(track_view=True)` mặc định dùng cửa sổ foreground pixel-identical; mesh wait thích nghi tối đa 45ms theo `det_ms`, bỏ wait khi det trễ >1 khung; sửa literal lag và guard refine tránh render lặp 2×/seq khi không có mặt/mesh. Đo live: tracked frame 24–31ms (mesh ~20 + flow ~5), YuNet frame 44–60ms, `seq_gap` 5–9 thay vì 11–13.
- **Stale profile 3D:** texture đủ mesh+depth dùng `_live_comp_view` + tuổi texture/yaw thay vì kẹt `frame_gap>7` khi `mesh_current=False`; hết hold loop.
- **Self-check tách tiến trình con (`evaluation/vcam_self_check.py`):** spawn ngắn hạn có timeout 45s/cancel/kill, priority dưới normal, ORT 2 thread + compact (tắt arena/mem-pattern) qua env `IMAGEGUARD_ORT_INTRA_THREADS`/`IMAGEGUARD_ORT_COMPACT`, nghỉ 120ms giữa khung, trả dict thuần; không cache analyzer trong process UI, bỏ qua khi model warming; env `IMAGEGUARD_VCAM_CHECK_TIMEOUT_S`. Live: self-check 3/3 khung `Effort=0,96 (nghi vấn) · Physics=0,15/0,71` (2 lần đo) trong khi live vẫn `pasted` liên tục, main RSS 404–576MB thay vì 1,6–1,8GB giữ lại, child tự thoát.
- **Khớp 3D/nét:** fit MediaPipe lỗi tạm thời chỉ khóa sau 5 lỗi liên tiếp + `reset()` mở lại; fallback warp RGB đổi `INTER_CUBIC` (cả texture fade trước) thay LINEAR.
- **UX/Meet:** chặn chọn OBS Virtual Camera làm camera nguồn (báo tự quay vòng); `_physical_camera_count()` loại thiết bị ảo khi chọn index đọc lại OBS; hoãn cảnh báo camera đã lưu không khả dụng tới sau khi `lbl_err` tồn tại (sửa crash khi mở dialog với preferred camera vắng).
- **Ưu tiên CPU live:** AboveNormal khi phát/restore Normal khi dừng; OpenCV threads tiến trình UI mặc định **4** (`IMAGEGUARD_LIVE_CV_THREADS`), swap child mặc định **2** (`IMAGEGUARD_LIVE_CHILD_CV_THREADS`); bench/live 18:19 YuNet@640 2→4 threads: 26→13–19ms. Máy bị tiến trình ngoài chiếm 85–100% vẫn tụt FPS; cần máy rảnh/ưu tiên live để đạt 25–30 fps.
- **Giảm ghosting khung stale + tối ưu render:** `_live_motion_maps` với `mesh_current=False` ưu tiên DIS flow residual thay TPS gần identity; `_adapt_live_lighting` bỏ LAB/LUT khi LUT identity; `_clip_to_face_oval` blur uint8; compact ROI cap 0,85.
- **Scheduling mesh exact:** detector công bố `active_seq/started`; tick chỉ chờ mesh nếu frame đang chạy còn ≤40ms; `_on_live_det_ready` đánh thức tới lag 5; tái dùng exact mesh tới lag 5 + tuổi 120ms (trước 1 khung/75ms).
- **Self-check chặt hơn:** verdict Effort theo median score + đúng ngưỡng cfg; loại error/NA/non-finite khỏi median; ghi chú lỗi/1 khung; timeout mặc định 45s+8s/khung; `upscale_retry=True` cho detector nội bộ Effort/Physics.
- **Sửa nhòe/đóng băng texture khi tay gần mặt + preview active (21:10):** tách `_live_hand_blocks_model` (chỉ khóa model khi tay che ≥35% hộp mặt, opacity≥0,35) + trần khóa 0,8s (`IMAGEGUARD_LIVE_HAND_PAUSE_MAX_S`); `_live_preview_throttled` không throttle khi cửa sổ Live active (chỉ throttle khi ở Chrome/Meet); `_LiveProfileGuard` hard cap 1,0s mọi hướng nhìn; `stale_recheck_gap_s` 0,30→0,80s; wait mesh giới hạn theo EWMA `apply_swap` (apply>26ms → wait cap 6–10ms thay vì 38ms); frozen hold ≤120ms (`held/det_stale`) khi det thiếu tạm thời, fail-closed theo guard. Test mới hand-block/hard-age/preview-active/frozen-hold; broad 27-file **606 passed, 12 skipped**; Ruff sạch.
- **Sửa giật preview sau commit 86fbb31 (23:00–23:12):** phát hiện nguyên nhân giật mạnh là `_live_preview_throttled()` mặc định 80ms (và tự nhân đôi lên 160ms khi tải nặng) nếu cửa sổ Live không giữ focus — thực đo 22:55–22:57 cho preview tụt còn **~5,5–6,5 FPS, p50 180–220ms** dù render/swap vẫn ~45–50ms. Đổi mặc định `IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS` thành **0** (tắt throttle; preview luôn theo mỗi khung đã xử lý khi cửa sổ hiển thị; env >0 vẫn bật được) và tối ưu HUD: cache lớp text PIL theo `(status_line, warning_line, kích thước)`, làm tròn FPS hiển thị về số nguyên, vẽ HUD trực tiếp trên ảnh preview đã resize thay vì copy full-frame thêm lần nữa. Test `test_live_preview_throttled_only_when_visible_and_running` bổ sung kiểm tra mặc định không throttle. Live/UI/HUD test: **150 passed, 3 skipped**; Ruff sạch.
- **Sửa nhiễu mắt stale + preview cap + giữ khung OBS (22:28–22:32):** lens worker async có thể chưa xong khi compose kết thúc dưới tải nặng → `camera_lenses` rơi khỏi khung stale; thêm fallback `recheck_lenses` đồng bộ trên đúng ảnh camera hiện tại + cờ hủy job async đã lỡ hạn (`LensWorker.cancel_pending`, `_eye_layers(cancel=...)`), `stale_recheck_gap_s` 0,80→**1,20s** để phủ hết hard cap texture 1,0s, thêm test `test_stale_lens_worker_miss_falls_back_to_sync_current_camera`. Sửa lỗi `_live_preview_throttled()` trả `False` mỗi khi có preview job đang chạy (làm preview nối đuôi full-rate): bỏ bypass job, kiểm tra lại throttle khi chạy pending trong `_on_live_preview_done`, dùng signals preview cố định; khi tải nặng (`apply_ewma≥45ms` hoặc preview≥16ms) cap preview ≤640×360 và giãn interval 2× (tối đa 220ms) lúc cửa sổ không active, cửa sổ Live active vẫn không throttle. Frozen hold tăng 120→**250ms** và truyền `allow_frozen=True` để OBS nhận khung đã ghép đang giữ thay vì bảng chờ đen (vẫn `_live_swap_ready=False`, fail-closed theo guard); test mới `test_live_preview_bounds_capped_only_under_load`, `test_live_hold_frozen_sends_actual_frame_without_waiting`. Hồi quy 43 file live/swap/UI/forensics: **768 passed, 15 skipped**; thêm toàn bộ `tests/test_ui*.py` + e2e enhance: **112 passed**; Ruff sạch. Live 22:28–22:29 dưới tải ngoài 96%: preview_build 15–22ms (trước 30–32ms), main ~3,2 cores (trước ~4,1), 40/48 mẫu `pasted`, exact 19/19 có kính, stale 14/21 có kính (còn 7 khung stale lens miss do detector trên mốc 5 điểm — giới hạn chưa xử lý); chưa có xác nhận Meet mới của người dùng.
- **Tối ưu tải nặng + throttle preview (20:48–20:53):** relight strided sampling 7,2→0,93ms; clip oval bỏ fillPoly full-res 3,2→1,3ms; preview UI throttle 80ms (`IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS`) chỉ cửa sổ visible/live, OBS vẫn full rate (test mới `test_live_preview_throttled_only_when_visible_and_running`). Live 20:48–20:49: vcam_send **31,4 fps** (apply 32ms, preview UI 12fps); phiên 20:48–20:53: 191/199 pasted, 8 none startup, 0 held, mc 104/191, lens 146/191, RSS 298→477MB (max 482), 0 lỗi; dưới tải ngoài nặng 20:53 còn 11,5fps vcam (apply 44ms, det 52, neural 129; main 3,72 + child 1,09 cores). Broad 27-file **604 passed, 12 skipped**; Ruff sạch.
- **Tối ưu compose/postprocess (19:56–20:01) + chốt test:** relight 1-pass BGR LUT (bỏ 2 cvtColor LAB toàn ROI), face-oval half-grid, feather half-grid từ sigma≥3,0, skin color LUT cả khi có EMA stats (tương đương bit-for-bit). Compose synthetic 27→18,4ms; live 19:56:55–20:01:31: 177/183 pasted, 0 held, mc 155/177 (87,6%), lens 169/177 (95,5%), FPS med 21,3 (lúc nhẹ 27,7fps/apply 29,5–32,9ms, lúc Chrome nặng 14,7fps), RSS 288→441MB cuối (max 492), không lỗi; OBS probe mắt lap_var 1000,4/678,3 hf 10,55/8,51; series 10 khung lap med 324,6/347,1 temporal MAD med 3,22/3,96; ảnh OBS mắt camera 1 lớp. Focused 9-file 241 passed/5 skipped; broad 27-file **603 passed, 12 skipped**; Ruff sạch. Còn cần user xác nhận Meet web + soak RSS dài.
- **Sửa nhiễu/rung vùng mắt giữa khung exact và stale (19:34–19:41):** live compositor dùng `model_eyes=False` để giữ mắt camera sau kính ở cả khung exact lẫn stale (trước đây exact dùng mắt model 256px còn stale dùng mắt camera → đổi lớp); thêm `EyewearConfig.stale_recheck_gap_s=0.30` và lưu `_lens_confirmed_eyes` làm mốc shift-check để recheck kính chạy tiếp qua khung stale/khung trước mất `camera_lenses` (vẫn fail-closed khi quá grace hoặc mắt lệch >15% span). Live 19:34–19:41: 303 mẫu mặt, 294 pasted (97%), 0 held/lost_lenses, 254/294 mesh exact (86,4%), 287/294 camera_lenses (97,6%), stale có kính bảo vệ 35/40 (87,5% so với 17%); OBS probe mắt lap_var 792,9/460,9 hf 9,44/7,02 (trước 190/272, 5,2/6,2); series 10 khung mắt lap_med 349,4/333,6 temporal MAD med 4,4/4,18 (trước 6,16/8,8); ảnh OBS mắt camera 1 lớp, không nhiễu hạt/không đúp. Focused 166 passed; broad 27-file **602 passed, 12 skipped**; Ruff sạch. Giới hạn: FPS còn 14–27 dưới tải Chrome/Meet (apply_swap 39–50ms), RSS dài hạn cần soak, chưa tự đo đầu nhận máy B remote.
- **Hồi quy:** broad 27-file live/swap/UI/virtual-camera/meeting-guard/face-mesh/effort/physics **599 passed, 12 skipped** (trước đó 516/6); Ruff 0; `git diff --check` sạch. Live 18:44–19:18 có mặt: **533 mẫu face**, **473 pasted (88,7%)**, 54 held/lost_lenses, **359/473 `mesh_current=True` (75,9%)**, 346/473 `fit_3d=True`, không có error; FPS p50 **16,5** dưới tải Chrome/Meet, `apply_swap` 15,5ms, RSS đỉnh 965MB (ổn định quanh ~930–941MB WS cuối phiên). Người dùng xác nhận Google Meet qua OBS Virtual Camera đã thấy mặt ghép và model nhận diện được. Probe OBS: mắt khung exact không nhiễu hạt/không đúp, hơi mềm/nhạt sau kính; khung stale (~24%) làm mắt mềm/rung nhẹ hơn. Giới hạn: chưa tự đo trực tiếp đầu nhận Meet máy B; optical-flow correction vẫn UI thread; RSS cần soak dài.

### Hoàn thiện khớp mặt + tự kiểm tra đa khung + giảm jitter — 2026-12-19 (ADR-061)

- **YuNet anchor duy nhất cho khớp mặt:** `_det_worker` luôn lấy `det` (bbox + 5 mốc) từ YuNet `detect_faces_details(frame, 640)`; MediaPipe chỉ gắn `mesh`/`mesh_view`/`mesh_depth` khi hộp mặt khớp, không còn trộn `mesh_anchors` vào anchor đăng ký texture (lệch ~0,06 eye-span gây méo khi quay đầu). Lỗi inference MediaPipe tăng đếm và chỉ khóa sau 5 lỗi liên tiếp; foreground chỉ re-seed sau 12 khung liên tiếp không có mặt nào (không đổi mục tiêu khi còn mặt lạ).
- **Giữ bảo vệ kính khi mesh stale liên tiếp:** lens recheck trong `tracker_compositor.py` dùng landmarks 5 điểm hiện tại khi `last_decision.camera_lenses=True` và còn trong `max_gap_s` kể từ `_lens_confirmed_at` thật gần nhất (không gia hạn deadline), nên frame stale thứ 2+ không còn để mắt/gọng model đè lên tròng kính thật.
- **Hiệu chỉnh pose stale sau frame `held`:** block `correct_stale_pose_transform`/late-mesh chạy khi `self._live_swap_ready or has_texture`, tránh dán texture cũ bằng mốc thô lệch 1–3 khung rồi giật về.
- **Đồng bộ One-Euro sau `exact_mesh`:** `RealtimeFaceSwapper` reset + seed `self._filter` bằng `raw_pts` ở nhánh exact để fallback kế tiếp không trộn pose cũ trước chuỗi exact.
- **Tự kiểm tra đa khung + chấm kĩ hơn:** thêm `capture_obs_readback_frames` (khớp MAD 64×36 + tương quan luma chuẩn hoá + kiểm tra tỉ lệ, thu tối đa 3 khung khác biệt, dedupe khung trùng OBS); `_VcamCheckWorker` chấm từng khung với `max_faces=1` (clone cfg, không sửa cfg gốc), bỏ khung không mặt/kém nét tương đối, tổng hợp median điểm + bỏ phiếu đa số, Effort quyết định và Physics tham khảo trên 4:2:0 (không tự nâng verdict), fallback degraded rõ ràng; nhãn `(khung OBS · k/n khung)` + verdict từng model + tooltip chi tiết + tiến độ/cancel + reset lỗi. Env `IMAGEGUARD_VCAM_CHECK_FRAMES` (mặc định 3).
- **Giảm jitter & gửi OBS/Meet sớm:** `_on_live_render_done` đẩy khung đã ghép lên Virtual Camera ngay trước preview (preview completion không gửi trùng, không ghi đè `_live_swap_ready`/`_swap_error_msg` mới hơn); bỏ chờ future bàn tay 6 ms (timeout 0 sau compose); cache `_live_last_hand` có hạn tuổi 250 ms (`IMAGEGUARD_LIVE_HANDS_MAX_AGE_MS`) chống kẹt mask/model.
- **Vòng đời/shutdown:** `_shutdown_workers` hủy vcam-check, `stop_live_preview()` trước khi trả model, giữ cờ `model_failed` trước reset, chờ neural thread tối đa 0,2 s (nếu còn chạy thì đóng thay vì trả shared pool), đóng tracker prewarm còn sót, log nếu pool self-check quá 3 s.
- **Hồi quy:** thêm 17 test cho YuNet anchor, mesh transient error, foreground re-seed, correction sau held, lens stale-chain, One-Euro sync, readback burst/correlation, aggregate self-check, nhãn/tooltip/failure reset, max_faces=1, cancel worker, early vcam send/dedupe, shutdown shared warm/mesh prewarm, cache bàn tay hết hạn & zero-wait. Bộ broad 20-file live/swap/UI/virtual-camera/meeting-guard **496 passed, 6 skipped**; Ruff 0 lỗi; `git diff --check` sạch (chỉ cảnh báo CRLF).

### Tự kiểm tra đọc lại OBS Virtual Camera + sửa `lost_lenses` giả khi detector trễ + Effort trên OBS live — 2026-12-19 (ADR-060)

- **Tự kiểm tra đúng khung Meet nhận:** thêm `capture_obs_readback` (`evaluation/virtual_camera.py`) đọc lại OBS Virtual Camera qua DirectShow (chỉ dò index từ số webcam vật lý, bỏ camera nguồn, đối chiếu thumbnail với khung gửi để không mở nhầm webcam vật lý); `_VcamCheckWorker` chấm khung OBS đọc lại bằng `deepfake_effort + deepfake_physics`, fallback khung gửi trước OBS khi không đọc lại được. Nhãn ghi rõ `Tự kiểm tra (khung OBS)` / `(trước OBS)`; cache index OBS, reset khi dừng live. Live camera 0: `source=obs_readback`, index 2, `Tự kiểm tra (khung OBS): Có dấu hiệu nghi vấn · deepfake_effort=0,97 · deepfake_physics=0,76` (Effort 0,9727 suspicious; physics 0,76 inconclusive do 4:2:0).
- **Hết nháy placeholder `lost_lenses` khi detector trễ:** guard gọng kính chỉ kích hoạt khi tracker thực sự không có mesh (`mesh is None`) quá ngưỡng; mesh hiệu chỉnh còn hiện diện (`mesh_current=False`, `mesh` khác None) không bị coi là mất kính/che khuất nên không đẩy khung chờ lên OBS. Mất mesh thật (che mặt/quay đi) vẫn hold fail-safe như cũ. Đo live camera 0 sạch: 175/175 `pasted`, 0 waiting trên OBS, readback 30,12 fps (unique 20,92 fps, trùng 30,6%); khi che mặt thật (camera 1) guard vẫn hold + placeholder đúng an toàn (5,56% cửa sổ, streak tối đa 0,202 s).
- **Model optional Effort & đo OBS live:** tải `deepfake_effort_clip_l14.onnx` bằng `scripts/download_models.py --only effort` (SHA-256 khớp, `models/` ignore, không commit). Harness 8 mẫu trên camera 0 sạch: Effort trên OBS readback **8/8 suspicious** (0,840–0,986), submitted 8/8 suspicious, raw thật 8/8 no_indication; physics readback chỉ 3/8 suspicious (4:2:0); cosine OBS↔submitted **0,942**, OBS↔donor **0,555**, OBS↔raw thật **0,259**. Giới hạn: chưa gọi Meet thật với máy B (chưa đo nén WebRTC/Meet); Effort CPU ~0,15–0,44 s/khung tùy lần nạp.
- **Giảm giật nhịp hiển thị:** tách preview (HUD + `QImage`) sang `_live_preview_pool` riêng ngoài GUI thread, kích render kế tiếp ngay khi compose xong để chồng lấp với dựng preview (bounded pending 1 khung, token generation chống stale), thêm signal `_live_cam_frame_ready` bám nhịp camera thay vì chờ pha timer 16 ms. Đo live camera 0: `present_fps_2s` **28,52–30,08 fps**, p50 **32,66–34,17 ms**, p95 **44,99–51,45 ms**; `apply_swap` 30,57–32,37 ms, `preview_build` 7,23–8,05 ms chồng lấp, `tick_total` 40,3–43,3 ms, `tick_ui` 0,12–0,17 ms (trước sửa ~21–27 fps, p50 ~46,6/p95 ~65,9 ms).
- **Sửa nhòe khi giơ tay lên mặt:** `LiveHands` chỉ dò mỗi 2 khung render (`IMAGEGUARD_LIVE_HANDS_EVERY=2`) nên nửa số khung không có `preserve_hand`, bàn tay bị mặt ghép đè lên xen kẽ với khung giữ tay thật gây nhòe/ma khi tay che mặt. Giữ nhịp dò mặc định 2 khung/lần (`IMAGEGUARD_LIVE_HANDS_EVERY=2`, env `=1` để dò mọi khung) nhưng **mọi khung đều được phủ tay**: khung dò mới dùng mask cùng khung, khung xen kẽ/future chưa xong dùng lại `HandMask` gần nhất (trễ ≤1 khung) — trước đây khung xen kẽ bỏ hẳn preserve_hand; dò cho cả engine không-nhanh/classical, chờ future cùng khung tối đa 6 ms rồi fail-open (`hand_pending`/`hand_busy`), lỗi inference tạm thời không tắt HandLandmarker cả phiên; nới `palm_margin=0.06×span`, giảm nhẹ bán kính ngón và blend cả dải mềm `alpha>0.01`.
- **Nguyên nhân chính “giơ tay lên mặt là nhòe” (đo live):** khi bàn tay che mắt/kính, FaceMesh mất dấu → guard gọng kính vào `held/lost_lenses` (`frames_since_lenses=139`, `_live_swap_ready=False`) giữ raw camera mờ/hạt thay vì mặt ghép. Sửa: lưu `HandMask` gần nhất + `hand_overlaps_face`; khi tay giao hộp mặt (`hand_covering_face=True`) bypass hold raw `lost_lenses`/`stale_profile`, tạm dừng model worker sinh texture từ crop dính tay (giữ texture sạch cuối), compositor warp 5 điểm + `preserve_hand` phủ bàn tay thật lên trên.
- **Gia cố vòng đời preview (audit subagent):** giữ ref `_live_preview_job` tới khi completion chạy; `_discard_live_preview` hủy preview cũ trước khi trình bày lỗi render/model-failure đồng bộ để preview cũ không ghi đè trạng thái lỗi/khung đã gửi OBS; `_build_live_preview` thành `staticmethod` không giữ `self`, mỗi job signals riêng không parent; `_shutdown_workers` log cảnh báo nếu pool quá 500 ms.
- **Team 3 subagent read-only:** audit blur bàn tay, audit pipeline preview/threading/OOM, quét repo phụ thuộc `IMAGEGUARD_LIVE_HANDS_EVERY`/tài liệu; tích hợp toàn bộ phát hiện high/medium-confidence và cập nhật `docs/demo-script.md`, `docs/user-guide.md`.
- **Sửa rò rỉ bộ nhớ ~5 MB/khung gây OOM camera sau vài phút live:** `_StudioWorker` và `_VcamCheckWorker` gọi `setAutoDelete(False)` khiến QThreadPool/PySide giữ wrapper + closure của mọi worker đã chạy (closure render giữ `frame`, closure preview giữ `raw`+`output` 720p ~5,4 MB). Cửa sổ live tăng ~2,1 GB→~9,0 GB RAM trong ~1 phút rồi `cv2.VideoCapture.read` ném `SystemError`; harness 200 khung 720p tăng **1071 MB** (`render_only` +396,8 MB, `preview_only` +793,1 MB). Sửa `setAutoDelete(True)` cho cả hai worker, vẫn giữ tuple job để đọc `cancelled`/token tới khi completion. Đo lại: `render_only` **+0,2 MB**, `preview_only` +5,7 MB, cả hai **+12,8 MB** sau 150 khung. Cửa sổ live bản cuối ổn định ~453–459 MB qua ~3 phút (trước đó ~2,1→9,0 GB).
- **Harvest future bàn tay xong muộn sau timeout 6 ms:** `LiveHands.latest()` trả mask mới nhất đã hoàn tất kèm serial; dialog chỉ cập nhật cache khi `serial > 0` (không xoá cache hiện có bằng `None`), để khung xen kẽ vẫn phủ bàn tay thật (`hand_cached`) dù future của khung trước xong sau 6 ms.
- **Kiểm chứng live bản cuối (2026-12-19 14:10–14:13, Live Demo thật, camera 0, CUDA, OBS 1280×720):** cửa sổ `visible/active/ready=True`, `pasted`; khi tay che mặt: `hands=1`, `hand_pixels≈7446–7663`, `hand_cached=True` ở khung xen kẽ, không còn `held/lost_lenses`/raw; RSS 411,5→~453–459 MB ổn định. FPS 15–21 trong lúc CPU hệ thống tải 87% (không phải phép đo sạch; đo sạch trước đó 28,52–30,08 fps). Người dùng xác nhận đã cải thiện rõ.
- **Tài liệu & test:** ADR-060 (`docs/decisions.md`), cập nhật hướng dẫn test Meet; thêm test `capture_obs_readback`, worker readback/fallback, nhãn nguồn, wiring, `test_detector_lag_corrected_mesh_does_not_false_hold_glasses`, signal camera, thứ tự kick-render-trước-preview, `test_hand_over_face_keeps_compositing_instead_of_raw_hold`, `test_preview_done_after_error_is_discarded`, `test_reset_keeps_preview_worker_reference_until_completion`, `test_live_hands_submit_default_pacing_all_engines`, `test_cached_hand_mask_restores_hand_on_non_submit_frame`, `test_late_hand_future_is_harvested_for_next_cached_frame`, `test_hand_overlaps_face_only_inside_bbox`, transient detect error, hình học palm margin và `test_live_studio_workers_auto_delete_enabled`; sau thay đổi harvest future muộn, focused 4 file **144 passed, 3 skipped**, broad 20-file **478 passed, 6 skipped** ở checkpoint trước (broad sau thay đổi cuối NOT_RUN để không chiếm CPU lúc cửa sổ live đang mở); Ruff 0 lỗi trên file sửa.

### Gắn mặt camera thật (Laptop + USB): căn CUBIC, sửa GFPGAN crop, giảm tải HUD/preview, chống kẹt guard — 2026-12-19 (ADR-059)

- **Nguyên nhân nhòe (đã đo):** warp align `INTER_LINEAR` là mất nét kỹ thuật lớn nhất (round-trip chỉ còn ~0,40–0,55 so với camera); đổi `INTER_CUBIC` (`neural_swap.py`, cả `_align_face` fallback) đưa tỉ lệ sau ghép 0,849→0,969, generator raw +20% Laplacian, tốn ~1–2 ms. Fallback remap compositor cũng đổi sang `INTER_CUBIC`. `_sharpen_live_crop` tăng 0,72/0,30→**0,90/0,34** (sigma 1,02/0,82, kẹp ±24/±7) → ~1,10 tỉ lệ Laplacian với halo nhỏ (~3,8% pixel vượt >2 mức L).
- **Sửa checkbox *Phục hồi mặt (GFPGAN)*:** trước đây bỏ `crop_only`, bỏ sharpen, chạy GFPGAN trên full-frame mờ nửa phân giải rồi compositor vẫn lấy `face_crop` chưa phục hồi → nét 0,807→0,513 + ~446 ms khựng mỗi lần. Nay `_gfpgan_restore_crop` phục hồi trực tiếp crop 256 px đã căn, giữ đường crop và sharpen các khung không restore; fail-closed. Crop demo 256 px: Laplacian 268→398 (+48%), ~0,45 s/lần; vẫn mặc định tắt vì giá thành nhịp.
- **Giảm tải render/HUD:** preview scale bằng `cv2.resize` (`INTER_LINEAR`, `<0,6` dùng `INTER_AREA`) + vẽ HUD trên ảnh nhỏ (scale bbox/landmark) + QImage không scale lại Qt (Qt Smooth ~22 ms → cv2 ~1–3 ms; tiết kiệm ~15 ms/khung). `LiveHands` dò mỗi 2 khung (`IMAGEGUARD_LIVE_HANDS_EVERY`) và render worker không chờ future bàn tay (bỏ tối đa 4 ms/khung).
- **Chống kẹt guard khi detector trễ:** model worker chấp nhận detector trễ tới 3 khung (`_LIVE_MAX_DET_LAG_FRAMES`) thay vì bỏ inference khi >1 (trước đây dưới tải CPU cao gây chuỗi `stale_profile`: 0/50 khung pasted); sau texture đầu tiên, thiếu `fit_3d` ngắn không nháy về mặt thật. Đo camera thật Integrated: 154/161 khung pasted, CUDA, texture ~11,4/s, seq_gap p50 4/p95 5.
- **Camera thật:** Integrated Webcam 1280×720 MJPG ~30,2–30,4 fps ổn định (không phải nguyên nhân); USB Camera 720p MJPG chỉ ~25,7 fps thật, raw mềm/blocky (Laplacian mặt ~107–134 vs 150–217) → residual mềm/không đều do cảm biến/nén USB. Index 2 là OBS Virtual Camera. Provider `auto`/`cuda` đều chọn CUDA trong tiến trình con. Đo cuối khi máy thoáng (RAM trống 11,85 GB/commit 18,27 GB, CPU 23,3%): Integrated raw 30,13 fps → swap **23,84 fps** (237/237 pasted, 0 held, texture 16,9/s, seq_gap p50 3/p95 4, nét/raw 0,926, CUDA); USB raw 17,4 fps → swap **17,24 fps** (172/172 pasted, texture 14,64/s, seq_gap p50 2/p95 2, nét/raw 1,164) — pipeline bám 99% nhịp raw, giới hạn còn lại là độ mượt/độ mềm cảm biến USB và compositor kính ~30 ms chưa đạt 30 fps.
- **Tài liệu & test:** ADR-059 (`docs/decisions.md`), tooltip *Nhanh*/*GFPGAN* cập nhật; thêm `tests/test_live_w6_quality_fixes.py`; bộ live/swap/UI liên quan xanh, Ruff 0 lỗi.

### Gắn mặt trực tiếp: sửa lag do MediaPipe tuần tự + mở rộng viewfinder + làm nét crop — 2026-12-18 (ADR-058)

- **Nguyên nhân lag (đã đo):** `RealtimeFaceSwapper.swap(crop_only=True)` chạy MediaPipe `_fit_current_crop` đồng bộ (~27 ms) trước postprocess → `model_child` p50 81,9 ms, model round-trip 86 ms, crop mới 9,66/s, seq_gap 4–6 khung, preview 20,99 FPS. **Sửa:** chạy fit trên thread `LiveGeneratedFit` song song với mask/khớp màu/sharpen/composite (A/B cùng process: 129,1→107,9 ms p50; microbench 31,3→21,1 ms); `IMAGEGUARD_LIVE_FIT_ASYNC=0` giữ đường đồng bộ để đối chứng. Đo sau: preview **28,31 FPS**, capture→preview p50 **62,1**/p95 **83,2 ms**, crop **16,98/s**, crop→pasted p50 **148,9**/p95 **182,4 ms**, `model_child` **50,0 ms**.
- **`_adapt_live_lighting` dùng LUT LAB 256 mục** thay float32 toàn ROI: 5,86→4,69 ms trên ROI 252×207, kết quả bit-identical.
- **Nguyên nhân nhòe (đã đo):** ở 1400×860, `QSplitter([660,740])` ép viewfinder còn 630×636 → ảnh 1280×720 chỉ còn **626×352**; maximize 1920×1080 cũng chỉ 871×490. **Sửa:** sizes `[1000,400]`, stretch 4:1 → 959×539 ở cửa sổ mặc định (2,35× pixel) và **1280×720 nguyên bản** khi maximize.
- **`_sharpen_live_crop` mạnh hơn** (0,48/0,22→0,72/0,30, sigma 1,05/0,85, kẹp ±18/±6): Laplacian vùng mặt/camera ở 3 khung nhìn thẳng **0,49–0,66 → 0,56–0,80**; `IMAGEGUARD_LIVE_SHARPEN=0` để tắt. Chất lượng benchmark không hồi quy (miệng 16,8→15,4%, mắt 8,3→7,1%, danh tính 0,619→0,622).
- **Tài liệu & test:** ADR-058 (`docs/decisions.md`), `docs/user-guide.md`, `docs/demo-script.md`; test mới cho overlap fit, fallback đồng bộ và kích thước viewfinder. Bộ live/swap/UI: **550 passed, 13 skipped**; Ruff 0 lỗi; `git diff --check` sạch. Chưa quay webcam thật/Meet sau sửa — giới hạn ghi rõ trong ADR-058.

### Realtime GPU (CUDA EP) + hiệu chuẩn cổng occlusion + mượt hoá compositor — 2026-12-08

- **GPU cho pipeline swap:** `.venv` chuyển sang `onnxruntime-gpu==1.26.0` (bản 1.31 đòi CUDA 13 máy không có); `_cuda_dll_dirs()` nhận thêm biến môi trường `IMAGEGUARD_CUDA_DLL_DIRS` (đã đặt cấp User trỏ `torch\lib` của venv GPU) để nạp DLL CUDA 12.6 mà không cài trùng vài GB. GUI đặt `IMAGEGUARD_SWAP_PROVIDER=auto` khi khởi động (fail-safe về CPU khi không có EP). Đo thật khung 1280×720: swap đầy đủ **~145 ms/lần trên CUDA so với ~650 ms CPU**, luồng async đạt **7,08 fps cập nhật mặt** (so với ~1,5 fps) — ghép với nền 30 fps + crossfade cho cảm giác mặt mượt hơn hẳn.
- **Hiệu chuẩn cổng occlusion (sửa lỗi chặn khung hợp lệ):** proxy occlusion đo trên mask composite có nền ~0,45 > ngưỡng tuyệt đối 0,40 nên khung hợp lệ vẫn bị từ chối (bám đúng note yếu của proxy trong docstring). Chuyển sang ngưỡng tương đối: chỉ từ chối khi occlusion nhảy vọt +0,25 so với khung liền trước; khung đầu vẫn fail-closed. Sau sửa: `gate: ok`, `swapped: True` trên khung sáng rõ.
- **Mượt hoá compositor:** crossfade 180 ms giữa hai lần swap (mặt cũ pha dần sang mặt mới thay vì bật tắt), ngoại suy mốc theo vận tốc trong hạn mức `hold_grace`, One-Euro beta 0,25 → 0,35 giảm trễ bám.
- **Composite nửa phân giải (cProfile-driven):** pha Laplacian + taper chạy trên lưới 1/2 rồi nội suy lại khi ROI ≥ 256 px — giảm ~64 ms → ~16 ms mỗi swap; đo lại **98 ms/lần, 10,2 fps cập nhật mặt** trên CUDA.
- **GFPGAN đo lại trên CUDA:** ~0,4 s/lần (op rơi về CPU) nên checkbox *Phục hồi mặt* **mặc định tắt** ở luồng live kể cả khi có GPU (trước: tự bật theo GPU) — giữ nhịp 10 fps; F5/F9 vẫn phục hồi đầy đủ.
- **Nhãn công bố deepfake (`evaluation/synth_disclosure.py`):** mọi sản phẩm trình bày rời công cụ đều mang badge đỏ "DEEPFAKE SYNTHETIC" góc trên-phải + watermark chéo mờ 12% + trường `synthetic_disclosure` trong JSON báo cáo: plate đối chứng (`render_before_after_comparison_plate`), mọi khung video tổng hợp (`synthesize_face_swap_video`), ảnh fake PNG lưu từ dialog. Idempotent (không dán chồng). **Ngoại lệ có chủ đích:** luồng virtual camera vào Meet và khung burst tự đánh giá của bộ dò KHÔNG dán nhãn (kịch bản kiểm chứng khả năng phát hiện; badge sẽ làm lệch phép đo physics). Test `tests/test_synth_disclosure.py` 4 passed; plate mẫu render offscreen xác nhận badge chỉ nằm nửa fake.
- **Kiểm chứng:** bench async 5 s trên khung thật (GPU): 36 lần swap, avg 141 ms, 7,08 fps; sau tối ưu composite: **98 ms/lần, 10,21 fps**; bộ test mở rộng (disclosure + studio + video + face-swap + realtime + compositor) **104 passed, 13 skipped**.

### Compositor live chống flash mặt thật khi quay đầu/mất mốc + virtual camera 30 fps — 2026-12-08

- **`FaceTrackerCompositor` thêm `hold_grace` (W5):** trong hạn mức grace, mốc được ngoại suy theo vận tốc EMA (px/s) để tiếp tục dán mặt khi mốc nhảy xa (quay đầu nhanh) hoặc mất dấu tạm thời, thay vì flash khung thật xen kẽ giữa chừng; hết grace mới trả khung gốc. `update()` neo mốc và nạp grace tại thời điểm swap; mốc bị cổng jump từ chối không nạp vào EMA vận tốc (tránh vận tốc ảo bốc lên). Mặc định `hold_grace=0` giữ nguyên hành vi cũ cho caller/test cũ.
- **Biên dán mềm hơn:** feather sigma mép mask nâng từ `max(1.5, eye·0.045/0.035)` lên `max(2.0, eye·0.06/0.045)` — viền cứng quanh mặt chìm vào nền thay vì lộ đường cắt.
- **Live studio:** compositor dùng `hold_grace=6`; khi compositor hold, khung đã ghép gần nhất được giữ lại (tối đa ~45 tick, tự xoá khi đổi thế hệ swap/dừng live) cho cả preview lẫn virtual camera thay vì chèn mặt thật; virtual camera nâng 15 → 30 fps cho Meet mượt hơn.
- **Kiểm chứng:** `tests/test_tracker_compositor.py` thêm 3 test (grace qua jump burst rồi mới hold, grace phủ mất mốc không cần `max_missed`, ngoại suy bám vận tốc khi mất mốc) — bộ tập trung 5 file **90 passed, 5 skipped**, `git diff --check` sạch. Đo synthetic chuỗi quay đầu nhanh + che khuất 12 khung: cấu hình cũ 5 khung raw xen kẽ giữa các khung dán (tắt/bật liên tục), cấu hình mới dán mặt 8/8 khung quay đầu và raw chỉ còn một khối cuối khi grace hết hạn.
- **Bằng chứng camera thật (máy dev, 12/2026):** harness webcam 640×480 → `AsyncRealtimeSwapper` (HyperSwap-256) → compositor: 150 khung / 12 lần swap (673 ms/lần CPU); ArcFace cos_src của mặt ghép **0,779 ± 0,030** trên 4 mẫu cách nhau 8 s (danh tính ổn định để model nhận diện dùng được); verdict ensemble (physics + DIP + CoC Xception) ổn định trên các khung ghép; kiểm tra mắt thường khung raw vs khung ghép: mặt bám đúng đầu, mép chìm vào tóc/nền, tông màu khớp ánh sáng phòng — chi tiết da còn mềm hơn thật ở 256 px (đòn bẩy sẵn có: checkbox *Phục hồi mặt (GFPGAN)*). Weight ONNX cho bản dev được hardlink từ kho weight máy cục bộ vào `models/` (thư mục này trống sau đợt dọn đĩa).
- **Giới hạn:** máy này không cài OBS nên chưa đọc lại virtual camera/Meet thật; cần một phiên Meet của user để chốt cảm nhận độ mượt/độ thật cuối cùng.

### Chất lượng ghép mặt live (XSeg + Laplacian + GFPGAN theo nhịp) & retry dò mặt khi quét cửa sổ họp — 2026-12-08 (ADR-057)

- **Live face-swap không còn "dán":** `LiveDemoStudioDialog` nay tạo `RealtimeFaceSwapper` với `use_xseg=True, use_laplacian=True` (trước đây tắt cả hai ở luồng live) — mask ngữ nghĩa XSeg ôm sát mặt thay vì khung chữ nhật, pha Laplacian khép biên mượt thay vì viền cứng. Đo trên CPU (khung 1280×720, HyperSwap-256, mặt nguồn p15): XSeg+Laplacian gần như miễn phí (mask cache sẵn, ~0,7 s/lần swap); lệch bbox mặt sau ghép chỉ **0,5–2 px**, sai khác màu LAB vùng mặt ≈ 0.
- **GFPGAN 1.4 phục hồi mặt theo nhịp:** checkbox mới *Phục hồi mặt (GFPGAN)* trên studio (mặc định bật khi có model). Trên CPU mỗi lần ~3 s nên chạy ở nhịp `restore_every=3` (lần swap đầu luôn chạy) — trung bình ~1,7 s/lần, tracker-compositor vẫn giữ hình mượt; meta ghi cờ `restored`. Ảnh chụp F5/F9 vẫn phục hồi full như cũ.
- **Dò mặt trên cửa sổ họp không bỏ sót mặt nhỏ:** `detect_faces_details` thêm `upscale_retry=True` — nếu lượt đầu (downscale về cạnh 1280) không thấy mặt, tự dò lại ở cap gấp đôi; `FrameAnalyzer` (Meeting Guard) bật sẵn. Khi khung không có mặt nào, cảnh báo mới có hướng dẫn: "ghim/phóng to ô video hoặc kiểm tra đúng cửa sổ/nguồn cuộc họp" (banner + cột Ghi chú).
- **Kiểm chứng:** `tests/test_realtime_swap.py` **23 passed** (mới: nhịp `_should_restore`, `_gfpgan_restore` fail-closed, `swap()` ghi `restored` đúng nhịp), `test_live_demo_studio.py` (mới: wiring cờ chất lượng + cache key theo restore), `test_meeting_guard.py` **18 passed** (mới: retry 2 lượt, hint khi 0 mặt); tổng 4 file **64 passed**; Ruff 0 lỗi. E2E GUI thật trên cửa sổ phát video deepfake: quét đầu chọn được mặt (Effort 0,9954, CoC 0,9594, lưu evidence PNG). Ảnh so sánh trước/sau: `data/live_swap_compare/` (0=nguồn, 1=cũ, 4=mới).

### Nguồn "Cửa sổ cuộc họp (Google Meet)" — tự dò cửa sổ Meet và chụp đúng cửa sổ đó (ADR-056)

- **Tích hợp Google Meet không cần API (`window_capture.py`):** dò cửa sổ top-level Windows (ctypes `EnumWindows`, lọc visible/không thu nhỏ/đủ lớn), tự nhận diện cửa sổ cuộc họp theo tiêu đề ("… - Google Meet", "Zoom Meeting", "Microsoft Teams") và ưu tiên cửa sổ Meet mở trong trình duyệt khi tự chọn.
- **Chụp đúng cửa sổ bằng `PrintWindow(PW_RENDERFULLCONTENT)`:** bắt được nội dung cửa sổ trình duyệt tăng tốc GPU (Chrome/Edge) — nơi `QScreen.grabWindow` cho khung đen (đo thật: mean 0,0 so với mean 246,6); khung DIB 32bpp top-down chuyển thẳng BGR.
- **Meeting Guard ba nguồn:** *Cửa sổ cuộc họp (Google Meet)* (mặc định cho Meet — chỉ chụp đúng cửa sổ đã chọn, không cần kéo ImageGuard tránh che ô video), *Màn hình cuộc họp*, *Camera trực tiếp* (OBS Virtual Camera mở song song để tự kiểm tra camera chính). Combo tự chọn sẵn cửa sổ họp + nút ↻ Làm mới; JSON/Markdown phiên ghi thêm `window_title`; cửa sổ đóng/thu nhỏ giữa phiên → báo lỗi và thử lại sau 5 giây.
- **Kiểm chứng:** `tests/test_meeting_guard.py` **15 passed** (5 test mới: matching tiêu đề, ưu tiên sắp xếp cửa sổ, phiên nguồn cửa sổ + payload/Markdown, làm mới danh sách, chặn bắt đầu khi không có cửa sổ); `test_ui_a11y_strings.py + test_live_demo_studio.py` **22 passed**; Ruff 0 lỗi trên tệp thay đổi. **Xác thực thật trên Windows:** máy đang mở `Google Meet - Google Chrome` → tự dò 8 cửa sổ, chọn đúng cửa sổ Meet, chụp khung 1938×1158 không đen (mean 246,6, std 37,2); engine thật (Effort + Physics + CoC) chấm khung đó trong 0,4 giây.

### Ứng dụng Giám sát họp trực tuyến, `FrameAnalyzer` một khung & hồ sơ ứng dụng — 2026-12-08 (ADR-055)

- **Virtual Camera engine (`evaluation/virtual_camera.py`, `pyvirtualcam`):** `VirtualCameraSender` phát khung BGR lên **OBS Virtual Camera** (letterbox, đóng sạch), `virtual_camera_available()` probe backend; thêm optional dependency `virtualcam`.
- **Gắn mặt Deepfake vào Meet trong app:** `LiveDemoStudioDialog` có checkbox **Phát lên Virtual Camera cho Meet**, nút một-chạm **Bật Deepfake Camera cho Meet** (tự bật gắn mặt + virtual camera + camera chính) và nút **Kiểm tra Deepfake bằng model** (chấm khung đang phát, hiện verdict/scores). Script `scripts/send_deepfake_camera.py` phát clip deepfake lên virtual camera cho trường hợp không mở webcam.
- **Kiểm chứng virtual camera:** đọc lại **OBS Virtual Camera** bằng OpenCV và chấm bằng engine → `suspicious_indication`, Effort **0,9943** (`data/meeting_guard_demo/vcam_selfcheck.json`); `tests/test_virtual_camera.py` + `tests/test_live_demo_studio.py` **18 passed**.

- **Meeting Guard (`MeetingGuardDialog`, `Ctrl+Shift+M`):** giám sát liên tục *màn hình cuộc họp* (`QScreen.grabWindow`) hoặc *camera trực tiếp* (webcam/USB/virtual camera), mỗi chu kỳ 3–60 giây chấm một khung bằng `deepfake_effort + deepfake_physics + deepfake_screen`; cảnh báo sớm (vàng) khi 1 khung nghi vấn, banner đỏ + âm báo khi **2/3 lần quét gần nhất** vượt ngưỡng; bảng theo giây; lưu khung nghi vấn + `meeting_guard.json` + `meeting_guard.md` dưới `data/meeting_guard/session-*`.
- **Mô phỏng Meet/WebRTC (VP9 4:2:0):** clip tráo mặt **8/8 khung suspicious** ở 300 kbps và 800 kbps (Effort mean 0,995); clip camera thật **0/8** ở 800 kbps/1500 kbps, 300 kbps có 1/8 khung nghi vấn — cơ sở cho xác nhận 2/3.
- **`FrameAnalyzer` (`forensics/video/scan.py`):** chấm một khung BGR bằng đúng pipeline `VideoDeepfakeScanner` (method validation dùng chung `_validate_specs`, physics corroboration, `FrameScanResult`), Qt-free và tái dùng method đã nạp; `open_camera_capture()` public wrapper cho UI.
- **Đối chứng tái lập (`scripts/demo_meeting_guard.py`):** ghép ảnh gốc/tráo mặt vào khung họp 1280×720, chấm bằng engine thật, in `PASS/FAIL`, xuất plate + JSON/MD + video họp mô phỏng; kết quả **PASS** (gốc `inconclusive` Effort 0,5652; tráo mặt `suspicious_indication` Effort 0,9616).
- **Hồ sơ ứng dụng (`docs/ung-dung-thuc-tien.md`):** 8 bối cảnh, bản đồ 14 chủ đề môn Xử lý ảnh → sản phẩm, quy trình trước–trong–sau cuộc họp, giới hạn/đạo đức, kịch bản demo 7 phút và Q&A; kèm [`docs/report/Huong_dan_Test_Meet_That.md`](docs/report/Huong_dan_Test_Meet_That.md) hướng dẫn test Google Meet thật bằng OBS Virtual Camera; README trỏ tới cả hai.
- **Kiểm chứng:** `tests/test_meeting_guard.py` + `tests/test_ui_a11y_strings.py` **15 passed**; thêm `test_live_demo_studio.py` **31 passed**; nhóm video/a11y liên quan **37 passed**; Ruff 0 lỗi trên tệp thay đổi; đối chứng meeting **PASS** (gốc `inconclusive`, tráo mặt `suspicious_indication`), chấm **7,0 giây** lần đầu và **1,3 giây** các lần sau.

### Nâng cấp chuyên sâu Tier-1 (Corroborated Fusion E2E, EXIF Thumbnail/DQT/C2PA & JPEG Ghost, Analyze UX & Async Swap/VRAM Eviction) — 2026-12-07 (ADR-054)

- **Corroborated Fusion End-to-End:** nối `fusion_policy: str = "any"` trong `AnalysisRequest` / `AnalysisService.analyze()`, thêm `--fusion-policy {any,corroborated}` cho CLI `analyze` và checkbox *Xác nhận chéo Keypoint* (`chk_corroborated_fusion`) trên `AnalyzeScreen` (hạ cảnh báo đơn độc của `copy_move_keypoint` về `INCONCLUSIVE` khi không có detector khác đồng thuận).
- **Pháp y Metadata nâng cao & JPEG Ghost:** mở rộng `extract_exif()` kiểm tra marker `C2PA / JUMBF` (ghi rõ giới hạn không xác thực chữ ký số), bảng lượng tử hóa `JPEG DQT` bất thường, và kiểm toán `EXIF thumbnail` đối chiếu SSIM/MSE với ảnh chính (`meta_report.py`). Bổ sung `compute_jpeg_ghost(rgb, qualities, block=16)` trong `ELA.analyze()` (bảo toàn contract ảnh phẳng).
- **AnalyzeScreen UX & Quét thư mục hàng loạt:** thêm chế độ *Rèm so sánh* trước/sau trên `ImageCanvas` (`set_overlay_split`), `ProbabilityColorbar` `[0,00 .. 1,00]` (`COLORMAP_JET`) cho `splicing_trufor`, và `BatchFolderDialog` (*Quét thư mục…*, tối đa 200 ảnh, hỗ trợ Hủy và xuất JSON/CSV nguyên tử ngoài `data_root()`).
- **Mượt hóa Face-Swap thời gian thực & Thu hồi VRAM:** hỗ trợ `async_mask=True` làm mới `BiSeNet` bất đồng bộ (với `_ensure_mask_lock()` & `close()`), cùng `unload_swap_sessions(keep=...)` giải phóng ONNX `inswapper`/`hyperswap`/`emap` khi đóng studio hoặc đổi model.
- **Dọn dẹp & kiểm chứng:** gỡ thư mục audit nháp `docs/reports/` (12 tệp), `scripts/live_audit_test.py` và 5 hằng số chết trong `ui/strings.py`; kiểm chứng `2.774 passed, 17 skipped`, `ruff check src tests scripts` 0 lỗi (`174` tệp Python / `51.353 LOC` trong `src/imageguard/`).

### Hoàn thiện Xuất JSON UI, TruFor Tiled 1:1, Video `k-of-N`, Corroborated Fusion & Đồng bộ Tài liệu (ADR-053) — 2026-12-07

- **Xuất JSON đầy đủ cho tab Phân tích & Lịch sử (`ReportService.export_json`):** Thêm `export_json()` kèm kiểm tra an toàn đường dẫn và nút xuất `.json` trực tiếp trên `AnalyzeScreen`, `HistoryScreen` và `AnalysisDetailDialog`.
- **`TruFor` lưới ô 1:1 giữ chi tiết nhỏ (`splicing_trufor.py`):** Bổ sung `compute_tile_grid()` + cửa sổ cosine chồng lấn `512×512` (`tile_stride=384, max_tiles=9`) cho ảnh vượt `512px`; giữ **0/3 FPR** trên khung `1280×720` camera thật và kéo ca cắt ghép nhỏ `140×140` Q85 từ bỏ sót (`0,1719`) lên bắt trúng (`1,0000`).
- **Tổng hợp Video `k-of-N` (`ADR-016`) & Corroborated Fusion + `fuse_masks` UI:** `VideoDeepfakeScanner._aggregate()` yêu cầu `min_suspicious_frames=2` khi video có `>= 6` khung mẫu; `fusion.combine(..., policy="corroborated")` hạ cảnh báo đơn độc từ `copy_move_keypoint`; `AnalyzeScreen` tích hợp `fuse_masks()` tạo lớp phủ Union/Intersection khi ≥ 2 bộ dò xuất mask.
- **Đồng bộ hồ sơ & kiểm chứng:** Cập nhật `docs/packaging.md`, `docs/user-guide.md`, báo cáo DOCX/PDF và Slide PPTX/PDF khớp **172 tệp / 50.450 LOC**, **`2.769 passed, 17 skipped`** (`pytest tests/`), **`ruff check src tests scripts` = 0 lỗi**.

### Hoàn thiện nối mạch SOTA, Cache SHA-256, Ổn định Qt/Swap, Bảo mật & Siết Cổng CI (ADR-052) — 2026-12-07

- **Nối mạch đồng bộ `deepfake_effort`, `deepfake_sbi`, `splicing_trufor` (R1):**
  - Mở rộng `_ONNX_DEEPFAKE_SPECS` / `_corroborate_deepfake_ml` (`analysis_service.py`), preset Camera/AI & Demo (`method_presets.py`, giữ nguyên mặc định đơn ảnh `keypoint,block,ela`), mặc định quét video (`scan.py`, `cli.py`, `live_demo_dialog.py`, `video_deepfake_demo.py`).
  - Tích hợp `deepfake_effort` (`weight_deepfake_effort = 2.0`) vào `DeepfakeEnsemble`, đồng bộ `score` khi promote (`raw_combined_score`), tránh chạy thừa `fake_frac_aligned()` khi tắt ngưỡng corroboration, và khóa `deepfake_physics` không phủ mask sang khuôn mặt `INCONCLUSIVE`.
- **Cache SHA-256 & Ổn định đa luồng Qt / Realtime Swap (R2–R3):**
  - Thêm `cached_sha256_file` theo `(path, size, mtime_ns)` dùng chung cho 5 detector ML + YuNet; loại bỏ băm đồng bộ trên luồng giao diện Qt tại `AnalyzeScreen` và `VideoDeepfakeDialog` (`_verify_pool` riêng).
  - Sửa lỗi vòng đời/treo `flush()` ở `AsyncRealtimeSwapper._loop()`; khóa đầy đủ checkbox + `btn_video` khi chạy, giữ zoom/pan khi resize `ImageCanvas`, và chờ đóng luồng sạch ở `LiveDemoStudioDialog`, `VideoDeepfakeDialog`, `AnalyzeScreen`.
- **Hiển thị `TruFor` `[0, 1]`, `per_face_scores`, Sanitize lỗi & Slide 18 (R4):**
  - Thêm `normalize=False` giữ thang xác suất `[0, 1]` cho heatmap `TruFor` (xuất heatmap cả ở `INCONCLUSIVE`); hiển thị `per_face_scores` trong `VerdictPanel` và khoanh chọn lọc từng mặt nghi vấn trên video; bọc `sanitize_exception_text(e)` ở `HistoryScreen`; đồng bộ Slide 18 (`.pptx`/`.pdf`) khớp xuất Markdown `report.md`.
- **Hiệu chuẩn Out-of-Sample, Hardening & Cổng CI bắt buộc (R5–R6):**
  - Tách out-of-sample vs in-sample Temperature Scaling (`ADR-014`), sửa ánh xạ 15 ngưỡng YAML + tính FN mask + đọc video `grab/retrieve` ở `eval_forensics_benchmark.py`, sửa ánh xạ `deepfake_screen_coc` ở `calibrate_video_deepfake.py`, đồng bộ `ingest/config.py` từ `METHOD_SPECS`.
  - Bổ sung `OPTIONAL_MODEL_SPECS` (`download_models.py`), `hyperswap_1c`/`facedancer_*` (`download_neural_swap.py`), `onnx>=1.16,<2` (`pyproject.toml`), nhánh `FROZEN` cho `paths.model_root()`, và gỡ `continue-on-error: true` khỏi `test-py313` & `package-smoke` trên `.github/workflows/ci.yml`.
  - Hardening đường dẫn/kích thước ảnh (`benchmark_calibration.py`, `modelbench.py`, `face_swap_demo.py`, `robustness.py`, `comofod.py`), khóa `RLock` cho `_MutedProcessStderr` (`ingest/camera.py`), và tối ưu `aligned_lab` / `pure_skin` / `cap.release()` ở nhánh face-swap.
- **Kiểm chứng toàn cục:** **`2.763 passed, 17 skipped`** (`pytest tests/`), **`ruff check src tests scripts` = 0 lỗi**.

### Nâng cấp chuyên sâu SOTA, Định vị Splicing TruFor, Đa khuôn mặt Effort & Xanh hóa CI — 2026-12-06 → 2026-12-07

- **Định vị cắt ghép ảnh tổng quát mức pixel `splicing_trufor` (TruFor CVPR 2023 — ADR-050):**
  - Xuất bản đơn tệp ONNX FP16 `models/splicing_trufor.onnx` (132,5 MB, SHA-256 pinned, CMX SegFormer-B2 + Noiseprint++) từ checkpoint chính thức GRIP-UNINA (`score_diff=0,0011`, `map_mean_diff=0,0012`).
  - Đo thực nghiệm: **0/24 (0,00% FPR)** trên ảnh thật đa nguồn (`max=0,5996`), **20/20 (100% TPR, Image AUC = `1,0000`)** và **Mean Pixel F1 = `0,9910`** trên cắt ghép liên ảnh kèm nén lại JPEG Q85 tại ngưỡng `fake_thresh=0,65`. Tích hợp đầy đủ registry, GUI (`AnalyzeScreen`, `VerdictPanel`), `demo_preflight.py` và `tests/test_splicing_trufor.py`.
- **Detector Deepfake tổng quát `deepfake_effort` (Effort ICML 2025 Spotlight — ADR-048, ADR-049, ADR-051):**
  - Hợp nhất phần dư SVD hạng 1 vào 96 lớp attention CLIP ViT-L/14, xuất ONNX FP16 `models/deepfake_effort_clip_l14.onnx` (606,8 MB, SHA-256 pinned; `20 ms` GPU / `516 ms` CPU).
  - Chống răng cưa `INTER_AREA` (`Video AUC = 1,0000` trên 12 clip 4:2:0, `JPEG Q60 AUC = 0,9864`, `0/39 FPR` xuyên suốt 4 benchmark), nâng cấp **đa khuôn mặt (`max_faces = 4`)** với mặt nạ giải phẫu **BiSeNet-19 + heatmap INFERNO** chỉ khoanh đúng các khuôn mặt nghi vấn.
  - Bổ sung cơ chế phủ quyết chéo cùng `deepfake_physics` trên `VideoDeepfakeScanner` (`0/5` video thật báo nhầm, `5/5` video giả bắt trúng) và `member_cache` chống chạy trùng lặp detector thành viên trong `deepfake_ensemble`.
- **Tối ưu Face-Swap Realtime GPU, Đa Execution Provider & Đồng bộ khẩu hình MAR (ADR-048, ADR-051):**
  - Nâng cấp `HyperSwap 1c-256`, tích hợp `FaceDancer HQ-256`, tối ưu `_match_local_shading` (11×) + `cv2.blendLinear` SIMD (15,5×), bổ sung `AsyncRealtimeSwapper` (16,7–19,8 FPS 720p trên RTX 3060) và `expression_sync.py` (giảm `MAR MAE` `-48,7%` CPU+GPU / `-67,7%` với LivePortrait donor neutralization).
  - Mở rộng `ort_runtime.py` & `neural_swap.py` hỗ trợ đa EP: **TensorRT FP16 (kèm engine cache)**, **CUDA (`HEURISTIC`)**, **DirectML (`DmlExecutionProvider`)**, **CoreML** và **CPU**.
- **Khung hiệu chuẩn xác suất & đánh giá Gates C/E (`benchmark_calibration.py`, `scripts/eval_forensics_benchmark.py`):**
  - Hỗ trợ Brier Score, Wilson 95% CI, Cluster Bootstrap 95% CI, Temperature Scaling ECE, Pixel F1/IoU và bộ nạp manifest chuẩn `FaceForensics++` / `DFDC` / `WildDeepfake` / `ModelForge`.
- **Xanh hóa GitHub Actions CI & Vệ sinh kho mã:**
  - Sửa toàn bộ **40 lỗi Ruff** trên 5 script SBI (`scripts/*sbi*.py`, `scripts/build_generator_benchmark.py`) và 34 cảnh báo lint cũ, đưa `python -m ruff check src tests scripts` về **0 lỗi**. Dọn tệp tạm `.tmp_gates/` và ảnh debug dư thừa.

### Guard "CFA không tin cậy" — bỏ báo nhầm ảnh màn hình nén — 2026-12-03

- **`deepfake_physics` thêm `cfa_trust_ratio` (0,90):** ảnh quay lại màn hình
  hoặc JPEG mạnh làm ratio chẵn/lẻ sắc độ giảm còn 0,46–0,84 (lọt ngưỡng 4:2:0
  0,55), khiến các cue tương quan SRM (cfa/cd/xray/bag) thành nhiễu — đo pilot
  CoC q70: có ảnh THẬT `cfa_kv_gap=0,241` bị báo nhầm, `xray` bật trên 2/8 ảnh
  thật và 0/8 ảnh giả. Dưới ngưỡng, cue SRM không được tự quyết SUSPICIOUS.
  Camera lossless (ratio ≥ 1,0) và swap lossless (1,01–1,34) không bị ảnh hưởng.
- **Đo mọi lane trên 16 ảnh CoC có nhãn:** ensemble 0/8 thật — 7/8 giả (PNG),
  0/8 — 6/8 (q70); sau guard báo nhầm thật giảm 1/8 → 0/8 cho cả physics và
  ensemble, không mất ảnh giả nào. Regression
  `tests/test_physics_cfa_trust_guard.py` (9 failed → 9 passed).
- Full suite trên cây ổn định: **2469 passed, 9 skipped**.

### Chọn generator theo mục tiêu — khớp mặt nguồn hơn — 2026-12-03

- **`imageguard.evaluation.swap_goals`** (`swap_for_identity`, preset
  `identity` = InSwapper-128 boost 2): đo trên 3 mặt nguồn × 2 camera, cos_src
  cao hơn HyperSwap-256 (mặc định cũ) ở **6/6 ca** (+0,04…+0,21; lớn nhất trên
  camera USB 0,517 → 0,729) và phủ toàn mặt rộng hơn (77–78% vs 68–77%), nền
  vẫn sạch 1–2%. HyperSwap được chọn trước đây theo self-swap SSIM (đo tái tạo,
  không đo danh tính). Mặc định `NeuralFaceSwapper` không đổi.
- Các hướng đo **bác bỏ** (ghi để không lặp): eye-detail transfer từ nguồn
  (mắt không trùng vị trí → double image), GFPGAN cho mắt (cos_src giảm
  0,718 → 0,674 do hallucinate prior), phóng embedding nguồn (cos không tăng),
  blur feather (mask crop đã phủ hàm 98%, không phải thủ phạm).
- Regression `tests/test_swap_goals.py` (5 test, gồm 1 test model thật).

### Ensemble xác nhận chéo Physics — sửa bỏ lỡ swap & ảnh đơn nén JPEG — 2026-12-03

- **`deepfake_ensemble` đọc `deepfake_physics` làm bên xác nhận** (không vào
  trung bình có trọng số, không đổi `members_available`/`weights_used` nên giữ
  nguyên contract C6 đã hiệu chuẩn FPR ≤ 5%): physics `SUSPICIOUS` → promote
  `deepfake_physics` bất kể gate CoC. Sửa lỗi ensemble ra `INCONCLUSIVE` trong
  khi GenConViT nói FAKE `0,88` và physics bắt cùng ảnh `0,97`. Đo trên swap
  neural lossless: dev0 `inconclusive → suspicious`, dev1 `no_indication →
  suspicious`; **0/40** ảnh thật nén đổi verdict. Physics chỉ nâng, không hạ.
- **Nhánh `physics_corroborated_ml_thresh`** cho ảnh đơn nén JPEG (mọi JPEG
  đều 4:2:0 nên cue CFA tắt): "physics im + GenConViT ≥ ngưỡng" promote. Mặc
  định `1.01` = TẮT; bật `0.70` bắt swap q80/q92 (GenConViT `0,75–0,82`) với
  `0/40` ảnh thật bị gắn cờ (ảnh thật đo tối đa GenConViT `0,52`). Vẫn miss
  swap q≤70 và swap USB nén — ghi trong `docs/limitations.md`.
- Hai probe cue mới ("mặt ≠ cổ", "da quá mượt") cho kết quả âm tính — engine
  tự xoá bằng shading/lab matching; ghi lại để không lặp.
- Regression `tests/test_ensemble_physics_corroborator.py` (11 test; 11 failed
  trên code cũ, 11 passed sau sửa); 62 test ensemble/screening liên quan pass.

### Deepface Full-Face & Chuyên sâu Nhận diện — đối chứng camera trực tiếp 2026-12-02

- **Engine ghép mặt NEURAL full-face** (`hyperswap_1a_256` + ArcFace w600k,
  fallback `inswapper_128_fusion`): mask **giải phẫu 68 điểm 2DFAN-4 + phân
  đoạn ngữ nghĩa BiSeNet 19 lớp + occlusion XSeg**, hòa trộn kim tự tháp
  Laplacian 4 tầng, khớp shading CIELab cục bộ, lọc mốc One-Euro chống rung
  video; sửa thứ tự kênh RGB theo spec model và bỏ lỗi bình phương mask khi
  composite. Đo cross-swap trên ảnh camera thật: `cos_src=+0,573`,
  landmark drift `6,2px (2,1%)`, SSIM khung `0,970`, mask phủ trọn mặt —
  regression `tests/test_neural_swap.py::test_neural_swap_identity_and_pose_transfer`.
- **`deepfake_physics` (method mới, SUSPICIOUS-capable):** Bayer CFA KV-SRM
  gap + Color-Difference SRM ratio trên **pixel gốc chưa warp**, dốc phổ
  2D-FFT Durall, lệch lưới sắc độ, guard 4:2:0 chống báo nhầm ảnh nén. Kiểm
  chứng độc lập ca trực: 5/5 khung webcam thật `no_indication`
  (`cfa_gap 0,009–0,017`), 5/5 ảnh neural full-face swap `suspicious`
  0,83–0,85 (`cfa_gap 0,159–0,286`) — bắt đúng swap mà GenConViT bỏ
  (0,054). Ngưỡng `calibrated:native-cfa-srm-20261202` trong
  `configs/thresholds.yaml`.
- **`deepfake_multicam` (method mới):** đối chứng chéo hai cảm biến — ArcFace
  identity cosine giữa khung dev0↔dev1 + EAR/MAR 68 điểm + sàng lọc physics/ML
  từng luồng; phát hiện deepfake một-camera bằng bất đồng bộ danh tính
  (0,677 cặp thật vs ≤0,134 khi một luồng bị ghép).
- **Camera sống đa thiết bị:** burst `--camera 0 1` engine neural — webcam
  laptop `0/6 → 6/6 khung nghi vấn (physics TB 0,827)`; kịch bản quay→ghép→quét
  video `2/10 → 10/10 (physics TB 0,819)`. Lane USB: vòng live trong ngày
  `1/4 → 4/4 khung nghi vấn (GenConViT TB 0,58 → 0,99)`; physics chấm lại trên
  PNG capture USB thật `orig 0,0×4 → swap 0,53–0,66 (2 suspicious + 2 xám, 0 FP)`;
  `scripts/verify_usb_stills_control.py` (engine neural hiện tại trên PNG USB
  lossless): face-fit cos_src +0,622, physics `0,0 → 0,975`, cross-sensor
  `cos_id 0,860 (thật) → 0,087 (ghép, suspect=right)`; vòng live dev1 ở hai
  thời điểm ca trực fail "không có mặt trong khung" (ghi nguyên văn `failures`)
  và footage mp4v re-encode bị guard 4:2:0 abstain — khuyến nghị nguồn lossless.
  Thiết bị mở ở 720p MJPG + floor khung theo **tốc độ cấp thực**
  của camera (sửa lỗi "Video quá ngắn" trên webcam thiếu sáng chỉ cấp ~3,4fps).
- **Sửa scanner video:** khung mờ ở đuôi video vẫn ghi limitation khi ngân
  sách retry = 0 (regression `test_scan_sharpness_field_and_retry_limitation`),
  index/timestamp khớp khung thật đã chọn; `demo_video_deepfake.py` mặc định
  quét cả `deepfake_physics`.
- **Kiểm toán TOÀN MẶT theo vùng (`scripts/verify_fullface_zones.py`):** đo %
  pixel đổi theo 68 mốc 2DFAN-4 trên capture live CẢ HAI camera — mọi vùng
  giải phẫu đều đổi (trán 34–40%, mày 79–91%, mắt 95–98%, mũi 74–77%, má
  58–85%, miệng 81–89%, viền hàm 68–76%; cả mặt 68–77%) trong khi ngoài mặt
  chỉ 1,1–1,2%; plate heatmap xác nhận trực quan; regression
  `tests/test_fullface_zones.py` khóa ngưỡng (mọi vùng >25%, nền <10%).
- **Tài liệu đối chứng ca trực:** `docs/deepfake-facefit-validation-2026-12-02.md`
  (toàn bộ số liệu ở trên tái hiện được bằng lệnh ghi trong file).
- **Classical Face-Swap giữ gọng kính:** `src/imageguard/evaluation/face_occlusion.py`
  dùng BiSeNet class 6 (`eye_g`) + dark-pixel mask để đặt lại khung kính của
  ảnh đích lên mặt đã ghép; GUI F5 bật `preserve_glasses=True`, lens vẫn trong
  suốt. Thiếu BiSeNet/vòng video tắt overlay thì temple vẫn có thể lộ — ghi rõ
  trong limitations; test `tests/test_face_occlusion.py`.
- **Hiệu chuẩn `aigen_cues`:** `scripts/calibrate_aigen_cues.py` +
  `docs/aigen-calibration.md` đo ROC-AUC/Youden/operating point trên hai thư
  mục ảnh thật/sinh do người dùng cung cấp, xuất JSON nhưng **không tự sửa**
  `configs/thresholds.yaml`; test offline `tests/test_aigen_calibration.py`.
- **Chống mất dấu vết trên media nén `4:2:0`:** `deepfake_physics` bổ sung
  Haar HH/DCT-8 luma-deficit trên kênh Y 4:4:4; `scan.py` thêm temporal
  shimmer + pulse-jitter (FakeCatcher) và không cho physics bị nén che cảnh
  báo classifier. Trên `dev0_recorded` mp4v: thật 0/10, HyperSwap 8/10,
  Poisson 10/10 khung nghi vấn; ảnh đơn nén mạnh vẫn là giới hạn.

### Package B + Hardening (`DeepfakeEnsemble` Domain-Gated, `DIP v2`, Multi-Face YuNet, Fast Chunked Keypoint & Dual-Camera Isolation) - 2026-11-30

- **Domain-Gated `DeepfakeEnsemble`:** Bổ sung `promotion_ml_thresh = 0.90` và `screen_clear_veto = 0.50` trong `configs/thresholds.yaml` + `deepfake_ensemble.py` (sửa lỗi chia đôi mẫu cụm ở `fusion_dev_driver.py` trong `fusion-dev-results-v2.json`), tách chính xác `promotion_blocked_by_screen_veto` và `promotion_blocked_reason` (`screen_clear_veto` vs `below_promotion_ml_thresh`) kèm giải thích tường minh trong `limitations[0]`. Trên 1.040 ảnh `dev`, `C6_domain_gated` đạt `decided TPR = 82.93%` và `decided FPR = 4.97% <= 5%`; replay một lần trên 716 ảnh `test` CoC giảm báo nhầm từ `35.3%` xuống `3.89%` (`flag_yield_fake = 87.36%`). Lưu ý: trên deepfake số thuần (`CoC <= 0.50`), `deepfake_ml` vẫn cảnh báo độc lập trong `Chế độ Camera / AI`.
- **`DIP Logistic v2` (`imageguard-dip-logistic-v2`):** Giữ tương thích ngược 100% với `v1`, bổ sung `log1p` cho đặc trưng đuôi nặng (`lbp_chi2`, `fft_hf_peak_ratio`, `spectral_rolloff`), winsorize 1%–99%, chuẩn hóa robust IQR, `--auto-l2` và hiệu chuẩn ngưỡng không-NaN theo trần `--fpr-cap` hoàn toàn bên trong train fold.
- **Multi-Face `YuNet` & Cải thiện `DeepfakeCues`:** Hỗ trợ sàng lọc tối đa `max_faces = 4` khuôn mặt lớn nhất trong `deepfake_ml` và `deepfake_screen` (mask chỉ tô các mặt ở cùng bậc verdict cao nhất); sửa biến đổi log-Hu đối xứng liên tục qua 0 ($\operatorname{sign}(I_m)\log_{10}(1 + |I_m|/10^{-12})$), cache Haar Cascade thread-safe, YuNet Tier-2.5 fallback không phụ thuộc XML Haar và nhãn `face_detector_backend: yunet_fallback` chuẩn xác.
- **Tăng tốc Copy-Move & Cô lập `Dual-Camera`:** Giới hạn `keypoint.nfeatures = 8000` kết hợp **chunked OpenCV `BFMatcher`** hỗ trợ `cancel` trong `matchers.py` (loại bỏ mất chữ số float32 của SGEMM ở norm lớn và giảm `2048 px` từ `47.60 s` xuống **`0.908 s`** — nhanh **`52.4×`**), thêm bộ lọc SVD (`LinAlgError`-safe, `|det| >= 0.04`) & hub-collapse từ `>= 3` inliers cho RANSAC affine, tối ưu chiếu 24 hệ số zigzag cho `Block-DCT` (`2.701 s` tại `2048 px`, `AnalysisService` còn `3.341 s` — **`15.3×`**), và gia cố `analyze_dual_isolated` (giữ `ERROR` nửa phải, không thoát khỏi cô lập khi `split_x` hẹp, bảo toàn `n_keypoints`/`n_verified`/`n_blocks`).
- **Service Cache, `LiveDemoStudioDialog`, `VerdictPanel`, Bảo mật & CI:** Cache cả `deepfake_cues`/`learned_dip` lẫn ONNX trong `AnalysisService` (kèm `replace(doc)`), ưu tiên chỉ số trọng yếu (`fake_prob`, `mean_sig_fake`, `n_verified`, `promoted_from_member`, `promotion_blocked_reason`, `dual_roi_side`) và tóm tắt từng thành phần + trạng thái promote/veto cho `deepfake_ensemble` trong `MethodCard` (`verdict_panel.py`), dọn tệp tạm chưa chọn khi đóng `LiveDemoStudioDialog`, bảo vệ `_on_worker_progress`/ghi đĩa đối chứng, sửa `redact_paths_in_message` tránh cắt nhầm chữ có `/` thường (`open/read/write`), mở rộng `ingest/config.py`, chặn vô điều kiện `0.0.0.0`/`::`/multicast + CGNAT + metadata (`fd00:ec2::254`, `100.100.100.200`) + kiểm boolean chặt fail-closed trong `http_pull.py`, sửa `demo_preflight.py`, bật `.[lama]` trong CI và đối chứng lại Copy-Move `v0.2` trên **CASIA-103** (`206` ảnh: `Block diffs = 0`, `Keypoint` giảm `IncO 60 → 34` và `FP 22 → 21`, `Macro IoU = 0.4623`) và **CoMoFoD-200** (`400` ảnh: `Keypoint` giữ nguyên `168/200 = 84.0%` recall, giảm `FP 88 → 74` (`-7.0 đ%`), giảm `IncO 98 → 63`, nâng `Micro IoU 0.4484 → 0.4531`) kèm kiểm chứng live dual-camera `0+1`, `NAFNet` ONNX (`PSNR = 35.16`), CLI/GUI/DB E2E và build PyInstaller `ImageGuard.exe`.

### Deepfake ROI, reference and supervised DIP — 2026-11-27

- Giới hạn OpenCV `>=4.10,<5`: wheel OpenCV 5.1 quan sát được thiếu
  `CascadeClassifier`; thêm kiểm tra cascade XML và evidence khả năng runtime.
  PyInstaller gói rõ XML và CI kiểm tra asset trong bundle.
- Fallback màu da xác minh hai vùng mắt tách biệt, cầu mũi và hình học;
  Haar/skin ưu tiên ứng viên đạt ngưỡng chất lượng đang dùng. Extractor
  tăng lên `dip_6pillar_deepfake_cues_v3`.
- Reference từ chối clipping, thay đổi tương phản quá lớn hoặc cấu trúc
  không tương ứng; tìm dịch nguyên nhỏ hai chiều trước khi đo texture.
  Không warp thêm pixel đo và không cộng score không gian.
- Thêm logistic regression NumPy trên 13 đặc trưng DIP, grouped dev CV với
  scaler fit riêng từng fold, JSON model có schema/config/hash/provenance
  và CLI huấn luyện. Không kèm trọng số huấn luyện hay accuracy thực tế.
- GUI nạp/xóa lựa chọn mô hình; CLI `analyze --deepfake-model --config`.
  Giữ quality gate, hiển thị nguồn điểm, không diễn giải sigmoid thành
  xác suất hoặc mask định vị. Kiểm tra model không đổi sau khi chọn.
- Evaluator v2 xuất đặc trưng; mô hình học chỉ được đánh giá trên test
  không trùng dev theo nguồn/ID/hash, kèm baseline cùng mẫu. AUC dùng margin
  trước sigmoid để tránh mất thứ tự khi chỉ số hiển thị bão hòa.

### Deepfake reliability — 2026-11-27

- Sửa phép đo phổ phụ thuộc diện tích ROI: dùng năng lượng top 1% bin cao tần
  chuẩn hóa theo tham chiếu nhiễu; giữ `fft_hf_conc8` làm diagnostic.
- Không cấp điểm khi thiếu mặt, ROI nhỏ/ít tương phản hoặc thiếu nền độc lập.
  Thêm `cue_flag`, `cue_unavailable`, lý do và trạng thái chưa hiệu chuẩn;
  yêu cầu ít nhất hai nhóm texture/phổ/biên để bật cờ không gian.
- Dùng metadata bố cục PNG rõ ràng thay suy đoán hai camera theo tỷ lệ ảnh;
  hỗ trợ ranh giới không ở giữa và tọa độ ROI trên ảnh gốc.
- Temporal chỉ mô tả chuyển động, không đổi điểm/verdict. Reference xuất
  cờ chênh lệch riêng, không cộng điểm; không dùng ảnh ghép làm mốc mặt.
- Thêm evaluator manifest thật/giả với coverage, cue rates, AUC, kiểm tra
  nhóm nguồn/bytes trùng giữa dev/test và lý do từ chối đo. Chưa có số đo
  độ chính xác Deepfake trên dữ liệu thật. Cập nhật hướng dẫn/báo cáo và
  kiểm thử hồi quy. Các mục ngày trước dưới đây mô tả hành vi lịch sử.

### Added

- 2026-11-24 (deepfake same-session cues): `deepfake_cues` giữ nguyên 6 trụ cột DIP nhưng hiệu chuẩn lại trụ FFT — đỉnh phổ ~8 trên ROI mặt webcam là cấu trúc mặt thật, ngưỡng bão hòa dời từ 5.5 lên `(peak_ratio - 4.0) / 14.0` để khung webcam tự nhiên không còn `freq_cue = 1`; đồng thời thêm `grid_score` từ độ tập trung năng lượng phổ (`fft_hf_conc8`) để lưới upsampling tuần hoàn ở dải peak 4–15 (GAN/Diffusion, chu kỳ 3px) vẫn được phát hiện mà mặt thật không báo giả (đối chứng thực nghiệm vòng hiệu chuẩn FFT). Giới hạn trung thực đi kèm (cohort 20 seed): lưới NN upsampling biên hài thực không tách được khỏi mặt ở dải peak 4–15 của riêng trụ FFT, và `grid_score` có thể bật trên texture tuần hoàn tự nhiên — xem `docs/limitations.md`. Bổ sung hai cue khám phá cùng phiên, cả hai chỉ nâng `NO_INDICATION` → `INCONCLUSIVE` (tối đa +0.15 điểm), không đổi contract aux: (a) mốc tham chiếu phiên `ingest/session_reference.py` + `forensics/auxiliary/face_roi_cross_compare.py` so ROI mặt 96×96 bằng residual MAE + LBP χ² + chênh đỉnh FFT; (b) burst 4–6 khung `ingest/camera_burst.py` (PNG lossless + manifest basename, từ chối path thoát thư mục) + `forensics/auxiliary/temporal_face_roi.py` đo phương sai thời gian ROI mặt. GUI: checkbox burst + xem trước deepfake trong `camera_dialog.py`, nút lưu mốc cùng phiên ở tab Analyze. Test mới: `test_face_roi_cross_compare.py`, `test_temporal_face_roi.py`, `test_camera_burst_capture.py`, `test_camera_deepfake_preview.py`, `test_session_reference.py`, `test_reference_service.py`, `test_deepfake_aux_contract.py`, `test_deepfake_webcam_cohort.py`.
- Ứng dụng desktop PySide6: phân tích copy-move (keypoint SIFT/ORB, block DCT), ELA JPEG, tín hiệu phụ (noise/tần số/metadata/EXIF), fusion verdict thận trọng.
- CLI `python -m imageguard analyze` — in `ForensicReport` JSON; lỗi I/O → `ErrorResult`, exit khác 0.
- GUI với overlay, lịch sử artifact, tab Enhance **chỉ xem** (không đưa vào fusion verdict); tên trợ năng cho control, chuỗi giao diện tập trung và phản hồi trạng thái.
- Ingest thư mục: `ingest once` / `ingest watch`, log custody JSONL; tùy chọn HTTP snapshot allowlist và `enhance_sibling` (file `.view` bên cạnh nguồn).
- NAFNet ONNX tùy chọn cho xem thử (model-forge); operator cổ điển unsharp/CLAHE/…
- Khung đánh giá: metrics R1–R5, ModelBench, runner tổng hợp; protocol chất lượng detector đóng băng; study enhancement cổ điển có seed/bootstrap.
- SynthForge / split dataset; SQLite lưu metadata phân tích, artifact store ghi file trên đĩa.
- Bộ operator xử lý ảnh cổ điển NumPy-only (`ipkit`) — demo/education, không dùng cho verdict.
- 2026-11-24: mở rộng `ipkit` thêm `color.py` (BT.601 gray, YCbCr JPEG full-range, HSV), `geometry/` (translate/scale/rotate/affine, lấy mẫu nearest/bilinear, viền 0) và `features_harris.py` (góc Harris); nạp submodule lười qua `__getattr__` để detector không kéo các module giảng dạy mới. Không đổi verdict/fusion/ngưỡng; test mới `test_ipkit_{color,geometry,harris,import_boundary}.py`.
- Script tổng hợp verdict fusion offline từ các hàng detector đã lưu (`scripts/fusion_offline_summary.py`), kèm khoảng tin cậy Wilson.
- Script benchmark phương pháp (`scripts/bench_methods.py`) và script sinh hình báo cáo (`scripts/make_report_figures.py`).
- CI GitHub Actions (`ci`): Windows, Python 3.14, `ruff check src tests scripts`, `pytest -q` với `QT_QPA_PLATFORM=offscreen`; job `test-py313` tương thích 3.13.
- Giấy phép MIT (`LICENSE`).

### Changed

- 2026-11-25 (camera privacy/provenance): dialog camera xoá capture chưa accept khi retake/cancel, kể cả worker hoàn tất sau khi dialog đã đóng; burst report thêm `temporal_manifest_sha256` để truy vết digest sidecar ảnh hưởng cue. Thêm `scripts/validate_camera_burst.py` chạy numeric-only live negative control và frozen positive control trong tempdir tự xoá; không lưu ảnh hoặc database.

- 2026-11-25 (camera burst hardening): burst webcam 4–6 khung nay đọc trong một phiên mở camera với khoảng cách danh nghĩa 0,75 giây/khung thay vì mở/đóng driver từng khung; manifest vẫn basename-only nhưng thêm cadence, sha256 primary/từng khung, offset đọc đo được và ghi atomic. Phân tích chỉ áp burst khi hash primary khớp ảnh đang mở; loader đi qua `safe_open` (giới hạn byte/pixel/magic) và từ chối symlink, kiểm tra kích thước đồng nhất và downscale working copy tối đa 640 px/cạnh để giới hạn bộ nhớ. Cue temporal/reference chỉ thay đổi điểm/verdict khi ROI được phát hiện là mặt; preview/capture camera tính deepfake diagnostics trong worker thread thay vì GUI thread. Các cue vẫn khám phá, không nhận diện danh tính và không có accuracy cohort camera thật.

- 2026-11-24 (vòng 5 — user ủy quyền quyết định cho 4 item còn treo):
  - **Orphan sweep**: `reclaim_orphan_artifacts()` chạy lúc khởi động app/CLI persist/ingest setup — thu hồi dir report-id UUID không còn row Analysis (còn sót từ crash giữa reserve-dir và DB write); fail-closed hai tầng (DB lỗi → không xóa gì; dir bị khóa → chờ lần sau), chỉ đụng con trực tiếp dạng UUID của artifacts root.
  - **Watch-mode prune**: `_handled`/`_seen_hashes` chỉ còn là cache hữu hạn — entry của file đã biến mất bị prune cuối mỗi scan; custody log (tên, sha) vẫn là nguồn chân lý nên file quay lại không bị re-analyze.
  - **Config guards**: ELA với `qualities` rỗng → INCONCLUSIVE kèm limitation "qualities rỗng" (thay vì `ValueError` trên `maximum.reduce`); `zigzag_indices` từ chối `n_coeffs` ngoài [1, B²] với thông điệp rõ — method-isolation chuyển thành verdict error.
  - **Quyết định cancel Analyze** (khác Enhance một cách có chủ đích): giữ nguyên hiển thị kết quả đã persist + trạng thái hủy — ghi rõ trong `docs/ui-design.md` để thôi bị coi là lỗi chưa xử lý.
- 2026-11-24 (testing docs): cập nhật `docs/testing-strategy.md` độ phủ đo lại trên CI commit `c034a92` — **1701 passed, 3 skipped** (3.14 + 3.13), coverage giữ **94%** (10347 statements / 651 missed), ghi chú khác biệt 2 skip symlink giữa máy dev và runner.
- 2026-11-24 (demo ipkit): chương 2 demo bổ sung 7 hàng trưng bày màu và hình học — YCbCr (Y, Cb|Cr), HSV (H, S|V) qua `color.py`, và dịch/phóng 1,5×/xoay 17° qua `geometry/`; kiểm bằng `test_demo_chapter_c2_color_geometry_rows` (giữ bề rộng montage 324 px, ảnh nhỏ 48×64 vẫn chạy đúng).
- 2026-11-24 (packaging): thêm mục "Trạng thái bằng chứng 2026-11-24" trong `docs/packaging.md` — build stock exe từ `main @ f06d76e` **PASS** (preflight RAM free 8,19 GiB ≥ 4 GiB, PyInstaller 6.22.3, ~105 s; lần 2026-11-21 BLOCKED chỉ do RAM); startup smoke DB tạo sau 1,1 s, exe alive ≥ 20 s với fixture, journey offscreen PASS + UI smoke pytest-qt 145 passed; `configs/thresholds.yaml` SHA-256 không đổi. Native GUI journey cửa sổ thật trên exe **PASS** cùng ngày (UIA automation, user cấp quyền): banner verdict "Có dấu hiệu nghi vấn" + persist 1 báo cáo/3 method rows; overlay/lịch sử/Tăng cường vẫn presenter chạy tay; không claim packaged-ready.
- 2026-11-21: cập nhật ma trận đã chạy thử trong `docs/demo-script.md` (smoke GUI 4 s offscreen đã có receipt cục bộ, lưu ngày 2026-11-21) và thêm mục "Trạng thái bằng chứng 2026-11-21" trong `docs/packaging.md` (journey offscreen PASS trên `main @ 5ec332e`, UI smoke pytest-qt offscreen PASS/exit 0; build exe mới BLOCKED do RAM < 4 GiB — chưa claim packaged-ready). Không đổi mã nguồn, ngưỡng hay schema.
- Đồng bộ README và hướng dẫn runtime với layout code và giới hạn đo CASIA đã sàng lọc; README có mục lục trỏ tới các tài liệu chuyên đề.
- CI: job Python 3.13 không chặn merge (`continue-on-error`).
- Vector hóa một số toán tử `ipkit` (threshold thích ứng, morphology).
- Thay tham chiếu kế hoạch nội bộ trong comment/docstring bằng mô tả hành vi.
- Test `ipkit`: bỏ assert thời gian wall-clock để kết quả ổn định.

### Fixed

- 2026-11-24 (vòng 4 — rà soát độc lập 3 mảng: forensics, storage/services, UI/ingest; mỗi lỗi có repro):
  - `core/preprocess.py` & `block/pipeline.py`: kẹp cạnh ảnh làm việc ≥1px sau downscale (old: ảnh tỉ lệ cực đoan 3×4000/1×4000 làm `cv2.resize` nhận cạnh 0 → crash detector thay vì né khéo).
  - `auxiliary/freq_view.py`: ảnh rộng 1px làm gradient rỗng → `score=NaN` lọt report (giờ `blockiness=0.0`, không NaN).
  - `auxiliary/noise_map.py` & `auxiliary/noise_local.py`: clamp `noise.median_k` lẻ trong [3,5] cho `medianBlur` float32 như `deepfake_cues` (old: config ≥7 làm detector raise).
  - `services/history_service.py`: dọn file artifact TRƯỚC khi xóa row DB — file bị khóa (AV/viewer) không còn để lại row đã mất trong khi file mồ côi ở đĩa; retry được.
  - `storage/repository.py`: `get_or_create` bắt `IntegrityError` (race sha256 giữa app và CLI/ingest), rollback và trả về row người thắng thay vì bỏ cả lần persist; `_assert_relative` từ chối `rel_path=""`.
  - `services/report_service.py`: guard export chặn cả vùng `data_root()` ngoài artifacts root (old: có thể ghi đè backup/SQLite đã đóng trong `data\`).
  - `services/evaluation_service.py`: ghi row DB trước khi ghi file report eval (old: lỗi DB bỏ lại file `eval-*` mồ côi).
  - `storage/models.py`: default `created_at` thống nhất naive-UTC (old: default aware bị SQLite hút tzinfo Silent).
  - `services/analysis_service.py`: limitation persist-fail không còn lộ raw exception/host path; riêng `_PersistRecoveryError` giữ message an toàn (UUID + stage) cho truy vết recovery.
  - `ui/workers.py`: `AnalysisWorker.run` bắt `BaseException` và báo `failed` trước khi re-raise `KeyboardInterrupt`/`SystemExit` (old: GUI khóa vĩnh viễn, nút Cancel chết).
  - `ui/screens/history.py`: `refresh()` xóa selection cũ trước khi refill (old: sau delete, dòng được chọn có thể trỏ sang bản ghi khác).
  - `ingest/http_pull.py`: stream không Content-Length phải kết thúc EOI `\xff\xd9` — từ chối JPEG chunked cụt như `connection_error` (bổ sung cho vòng 3).
  - `ingest/custody.py`: một dòng JSONL = một lệnh write + fsync (old: hai write, crash giữa hai lệnh làm rách custody log).
  - `ingest/commands.py`: dispose engine dùng `getattr` — factory kiểm thử không phải `sessionmaker` không còn làm `AttributeError` che return code.
  - Regression: `tests/test_extreme_shape_regressions.py` (4), `tests/test_storage_partial_failures.py` (7), `tests/test_ui_worker_regressions.py` (3), `tests/test_ingest_regressions.py` (4), `test_analysis_persist_recovery.py` +1 redaction, siết lại assertion recovery trong cleanup test.
- 2026-11-22 (vòng 3):
  - `ingest/http_pull.py`: kiểm tra `response.length > 0` sau khi EOF trong `_stream_jpeg` để từ chối/retry (`connection_error`) các phản hồi `Content-Length` bị cắt cụt thay vì lưu file JPEG dở dang.
  - `ui/screens/analyze.py` & `forensics/localize/heatmap.py`: xóa `lbl_err` cũ khi áp dụng overlay hợp lệ trong `_apply_overlay`, bảo vệ kiểm tra kích thước/kênh/dtype (`heatmap` & `pairs_image`) khỏi `ValueError` chưa bắt, và từ chối mảng complex/không phải số trong `normalize_map`/`_to_2d`.
  - `forensics/keypoint/viz.py`: ủy quyền `overlay_mask` sang `forensics/localize/heatmap.py` để hỗ trợ an toàn ảnh xám 2D, `(H, W, 1)`, BGRA 4 kênh và tự resize mask lệch kích thước.
  - `evaluation/robustness.py`: dùng `tempfile.NamedTemporaryFile` trong `run_battery` để tên distortion chứa `:`, `/`, `\` không gây `OSError` trên Windows.
- 2026-11-22 (vòng 2):
  - `storage/db.py`: dựng URL SQLite bằng `sqlalchemy.engine.URL.create(...)` (tránh lỗi path chứa `#`/`%`), giải quyết động `data_root()` khi `db_path=None`, giải phóng `Engine` trong nhánh lỗi WAL/schema (`eng.dispose()`) và gắn `weakref.finalize` tránh khóa file Windows; `cli.py` & `ingest/commands.py` đóng `Engine` trong khối `finally`.
  - Runtime đóng gói (`FROZEN=True`): giải quyết động `config_path()` / `data_root()` trong `core/config.py`, `storage/artifacts.py`, `ingest/camera.py`, `ui/widgets/camera_dialog.py`, `ui/widgets/sample_dialog.py`, và `cli.py`.
  - `forensics/localize/heatmap.py` & `services/analysis_service.py`: xử lý an toàn mảng rỗng, không phải `uint8`, `bool`, `NaN`/`Inf`, `(H, W, 1)`, BGRA và kênh `0` trong `render_heatmap`/`overlay_heatmap`/`overlay_mask` và khi xuất artifact `*_heat.png`.
  - `forensics/auxiliary/splicing.py`: trả `mask=None` thay vì mask toàn 0 khi `ela_hot_px == 0` hoặc `overlap_px == 0`.
  - `ui/widgets/image_canvas.py` & `ui/screens/` (`analyze.py`, `enhance.py`, `history.py`): bỏ qua cuộn chuột ngang (`angleDelta().y() == 0`) thay vì zoom nhầm; hỗ trợ BGRA, `(H, W, 1)`, `bool`, `float` có `NaN`/`Inf`, ảnh rỗng và từ chối `complex`/`object` trong `ndarray_to_qpixmap`/`heat_to_qpixmap`; chuẩn hóa kiểm tra kích thước mask/ảnh chi tiết lịch sử.
  - `ipkit/_util.py` & `ipkit/edges.py`: `apply_per_channel` bảo toàn dtype đầu ra (như `float32`) và xử lý trục kênh rỗng; sửa annotation kiểu trả về `tuple[np.ndarray, np.ndarray]` cho `sobel`/`prewitt`.
  - `evaluation/blind_kernel.py`: chỉ nhân 255 cho ảnh float trong `[0, 1]`, tránh làm sai ảnh `uint8` tối (`max == 1`).
  - `ingest/http_pull.py`: đọc phản hồi qua `response.read1` thay vì `response.fp.read1` để giải mã đúng `Transfer-Encoding: chunked` và kết thúc đúng `Content-Length` trên kết nối `Connection: keep-alive`.
  - Đường dẫn Unicode / `cp1252` trên Windows: thay `cv2.imread`/`cv2.imwrite` bằng `Path` bytes + `cv2.imdecode`/`cv2.imencode` trong `evaluation/robustness.py`, `evaluation/synthforge.py`, `scripts/ipkit_demo.py`, và `scripts/make_report_figures.py`; thêm kiểm tra tên file rỗng/`"."` và in UTF-8 an toàn trong `scripts/ipkit_demo.py`.
- 2026-11-22: `heatmap.py`: lọc `NaN`/`Inf` và giá trị âm trong `normalize_map` trước khi chia `max` để tránh tạo bản đồ nhiệt lỗi.
- 2026-11-22: `enhance_ops.py`: bảo toàn trục kênh cuối cho ảnh `H×W×1` trong `_super_res_ibp` (tránh lỗi broadcast khi `GaussianBlur`/`resize` ép 3D xuống 2D), kiểm tra `dtype == uint8` nhất quán ở nhánh xám 2D của `cam_calibrate`/`freq_sharpen` và kẹp `tile` theo kích thước ảnh nhỏ.
- Forensics: abstain block khi texture không đủ; cancel cooperative; splicing cue thiếu → inconclusive.
- Evaluation: loại trừ ground truth không dùng được; tách study theo scene gốc; enhancement không ghi đè tập nguồn.
- CLI eval: bắt buộc ít nhất một phương thức; từ chối phương thức lạ hoặc trùng, không in traceback.
- Enhancement: xác minh digest ảnh cha trước khi ghi file `.view` dẫn xuất.
- UI: đồng bộ canvas/overlay; xóa overlay stale; export enhance đặt tên đủ file; argv/drag-drop không giữ progress cũ; nhãn overlay được bản địa hóa và báo enhancement bị hủy.
- UI: cột lịch sử co theo nội dung, tiêu đề được bản địa hóa; tên trợ năng của checkbox phương pháp không trùng nhau và đường dẫn có khoảng trắng được che.
- `ipkit`: yêu cầu phần tử cấu trúc nhị phân; script hình báo cáo không ghi PNG vượt giới hạn kích thước.
- Runtime/PyInstaller: đường dẫn resource standalone; báo lỗi build rõ hơn.

### Documentation

- 2026-11-22 (vòng 3): đồng bộ số liệu kiểm thử mới nhất (**1627 passed, 5 skipped**, `0` warnings, độ phủ **94%** trên `9979` statements) trong `docs/testing-strategy.md`.
- 2026-11-22 (vòng 2): cập nhật số liệu kiểm thử mới nhất (**1623 passed, 5 skipped**, 0 warnings, độ phủ **94%** trên `9944` statements) trong `docs/testing-strategy.md`.
- 2026-11-22: bổ sung `deepfake_cues` vào danh sách enum `MethodName` và bảng evidence trong `docs/forensic-report-schema.md`, thêm tóm tắt `deepfake_cues` vào `docs/algorithms.md`, và ghi nhận số liệu độ phủ kiểm thử (92%, 1598 passed) trong `docs/testing-strategy.md`.
- Ghi nhận study enhancement N=24 (cổ điển); NAFNet arm NOT_RUN trên cohort dễ (`docs/enhancement-study.md`).
- Tài liệu ingest HTTP, frozen comparison studies, giới hạn đo trên README; làm rõ file ingest bị hoãn và các trường báo cáo dễ biến động.
- Thêm `CONTRIBUTING.md`, `SECURITY.md`, mẫu GitHub issue/PR, `docs/limitations.md`.
- Thêm kịch bản demo trực tiếp kèm Q&A cho giảng viên, dàn ý slide trình bày và bảng thuật ngữ ánh xạ tới code.
- Thêm `docs/troubleshooting.md` cho Windows và bản tóm tắt tiếng Anh (`docs/README.en.md`).
- Thêm bản đồ chủ đề môn học (`docs/course-coverage.md`), hợp đồng JSON `ForensicReport` (`docs/forensic-report-schema.md`) và tài liệu hiệu năng (`docs/performance.md`) kèm runtime đo được.
- Thêm phân tích fusion offline trên artifact đã lưu (`docs/fusion-offline-analysis.md`).
- Thêm bản nháp báo cáo capstone chương 1–7 và abstract, cùng hình sinh tái lập được (`docs/report/`).
- Tách bằng chứng CASIA chính thức khỏi hình khám phá trong so sánh; nêu số block chính xác trên ảnh đã chỉnh.
- Hiệu đính tài liệu thuật toán/bảo mật theo code; sửa lệnh không khả chuyển và đường dẫn máy host trong tài liệu và test.
- Căn số liệu ModelForge/CoMoFoD theo artifact tái lập; cập nhật README và hướng dẫn theo code và giới hạn đã đo.

### Tests

- 2026-11-22 (vòng 3): mở rộng `tests/test_adversarial_fixes_and_coverage.py` kiểm thử từ chối/retry phản hồi HTTP `Content-Length` bị cắt cụt, xóa lỗi cũ & chặn mảng heatmap/pairs không hợp lệ trong `AnalyzeScreen._apply_overlay`, `keypoint.viz.overlay_mask` đa kênh/resize, và tên distortion có ký tự đặc biệt Windows trong `robustness.run_battery` (**1627 passed, 5 skipped**, `0` warnings).
- 2026-11-22 (vòng 2): bổ sung `tests/test_pixel_and_ui_canvas_fixes.py`, `tests/test_adversarial_fixes_and_coverage.py`, và `tests/test_low_coverage_modules.py` (bao phủ hợp đồng điểm ảnh/kênh, `ImageCanvas` wheel ngang & drag-drop `QPointF`, `splicing` zero-ELA, dynamic frozen paths, dọn `Engine` SQLite, HTTP chunked/keep-alive/SSRF, đường dẫn Unicode/`cp1252`, và các module ít phủ như `nafnet_arm`, `blind_kernel`, `modelforge`, `enhance_study`, `derive`, `folder`, `http_pull`, `cli`); đóng kết nối `sqlite3` trong `test_cli_end_to_end_flow.py` và `test_ingest_folder.py` để đạt `0` warnings.
- 2026-11-22: bổ sung kiểm thử mức điểm ảnh (`tests/test_pixel_overlays.py`: overlay/heatmap math, copy-move downscale/coverage safeguard, ELA tampered patch), custody & determinism khôi phục (`tests/test_restoration_custody.py`), hợp đồng kênh/độ sâu bit của `safe_open` (`tests/test_safe_open_channel_contract.py`), hợp đồng JSON subprocess CLI `analyze --no-persist` (`tests/test_cli_analyze_subprocess.py`), drift lock `MethodName` trong `tests/test_report_schema_doc.py`, edge cases camera/EXIF/ImageCanvas/EnhanceScreen (`tests/test_camera_and_canvas_edges.py`), và phủ `__main__`, `ingest watch`, `nafnet`, `haar_feature`, sanitization `heatmap` (`tests/test_remaining_coverage_edges.py`).
- End-to-end CLI: analyze, ingest và eval.
- End-to-end UI: analyze, export và history.
- Hợp đồng help/exit code của CLI; eval thiếu phương thức, phương thức lạ và trùng.
- Biên threshold loader và metric đánh giá; drift test cho tài liệu schema `ForensicReport`.
- Phủ thêm service/core chưa test: ingest, custody log, artifact store, eval runner, ModelBench, runtime paths, stats/settings screens.
- GUI: robustness với input rỗng/dài/thù địch, tên trợ năng/che đường dẫn, bảng lịch sử, polish vòng 2.
- `ipkit`: validation và biên morphology/noise/threshold.
- Script: smoke test benchmark, validation sinh hình báo cáo, tổng hợp fusion offline, build script.
