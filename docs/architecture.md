# Kiến trúc ImageGuard Forensics

## Layer diagram

```
┌─────────────────────────────────────────────┐
│ UI (PySide6 Qt Widgets) — Phase 7           │
│  QGraphicsView viewer · worker bridge       │
├─────────────────────────────────────────────┤
│ Services — Phase 6                          │
│  AnalysisService · HistoryService           │
│  EvaluationService · ReportService          │
│  (report Markdown export)                   │
├─────────────────────────────────────────────┤
│ Forensics engine (Qt-free, headless)        │
│  keypoint/ block/ auxiliary/ (ela, noise)   │
│  localize/ mask fusion · heatmap            │
│  fusion.py combine() — luật verdict         │
├─────────────────────────────────────────────┤
│ Core domain                                 │
│  models · enums · errors · limits · config  │
│  io (safe_open) · metadata · preprocess     │
├─────────────────────────────────────────────┤
│ Enhancement (Qt-free derive / NAFNet view)  │
│ Ingest (folder scan · custody log)          │
│ Evaluation — synthforge · metrics · studies │
│ Persistence — SQLite + artifact store       │
└─────────────────────────────────────────────┘
```

## Nguyên tắc bất biến

1. **Engine Qt-free** — `src/imageguard/core/`, `forensics/`, `evaluation/`, `enhancement/`, `ingest/` không import PySide6. Test headless bằng pytest.
2. **GUI thread sở hữu widget** — worker chỉ trả `ForensicReport`/`ErrorResult` qua signal; không chạm widget.
3. **Ngưỡng tập trung** — ngưỡng thuật toán chính nằm trong `configs/thresholds.yaml` với `source` giải thích nguồn; một số hằng tiền xử lý/hiển thị vẫn nằm trong code.
4. **Không overclaim** — Verdict 5 trạng thái; ELA/EXIF/noise/freq/splicing là exploratory (AUX); report có disclaimer, mỗi `score` đi kèm `score_definition`.
5. **Đường dẫn tương đối** — artifact/history lưu relative path + basename; tuyệt đối không lưu absolute path.

## Data flow (phân tích một ảnh)

```
file → safe_open (path→size→magic→caps→decode→exif_transpose) → ImageDocument
     → method.analyze(doc, cfg, cancel) (mỗi method tự preprocess)
     → AlgorithmResult[] → fusion.combine() → ForensicReport
     → data/artifacts/{report_id}/ + SQLite
```

Folder ingest lives outside `forensics/` and `core/`; it scans for finished
still images, then calls the headless `AnalysisService` and appends custody
events without changing the analysis or verdict pipeline.

## Folder tree (theo `git ls-files src/imageguard`)

```
src/imageguard/
  __init__.py  __main__.py  cli.py
  core/        io.py metadata.py preprocess.py models.py errors.py
               limits.py config.py enums.py paths.py
  forensics/   base.py registry.py fusion.py
               keypoint/   detectors.py matchers.py pipeline.py …
               block/      dct_blocks.py pipeline.py voting.py …
               auxiliary/  ela.py noise_map.py noise_local.py freq_view.py
                           splicing.py deepfake_cues.py aigen_cues.py
                           learned_deepfake.py meta_report.py
               ml/         face_detect.py ort_runtime.py
                           deepfake_effort.py deepfake_sbi.py sbi_crop.py
                           deepfake_physics.py deepfake_genconvit.py
                           deepfake_screen_coc.py deepfake_ensemble.py
                           splicing_trufor.py multi_camera_forensics.py
                           liveportrait/engine.py
               video/      scan.py (quét khung + cache thành viên ensemble + temporal 4:2:0)
               localize/   fusion_masks.py heatmap.py
  enhancement/ derive.py nafnet.py
  ingest/      folder.py commands.py config.py custody.py http_pull.py camera.py
  ipkit/       intensity.py histogram.py spatial.py color.py
               geometry/   sampling.py transforms.py
               frequency.py morphology.py morph_algos.py edges.py threshold.py
               segmentation.py noise.py features_basic.py features_hog.py
               features_harris.py features_projection.py classifiers.py _util.py
  services/    analysis_service.py history_service.py
               evaluation_service.py report_service.py
  storage/     db.py artifacts.py repository.py models.py
  evaluation/  synthforge.py metrics.py runner.py comofod.py datasets.py
               robustness.py modelforge.py modelbench.py
               benchmark_calibration.py neural_swap.py realtime_swap.py
               expression_sync.py swap_goals.py face_swap_demo.py
               video_deepfake_demo.py tracker_compositor.py
               deepfake_metrics.py sbi_synthesis.py …
  ui/          app.py main_window.py workers.py strings.py method_presets.py a11y.py
               screens/  analyze.py enhance.py history.py stats.py settings.py
               widgets/  image_canvas.py verdict_panel.py colorbar.py
                         batch_folder_dialog.py camera_dialog.py
                         video_deepfake_dialog.py live_demo_dialog.py
                         meeting_guard_dialog.py
configs/thresholds.yaml
tests/
docs/      xem README.md — chỉ mục đầy đủ
data/      (runtime, gitignored; artifacts/ nằm trong data/)
```
