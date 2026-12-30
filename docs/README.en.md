# ImageGuard Forensics

[![CI on main](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml) · [Python ≥ 3.13](../pyproject.toml) · [MIT](../LICENSE) · [Third-party model terms](third-party-models.md)

**Find repeated regions in a photo, inspect possible splices and locate video frames or faces that deserve a closer look.**

[Tiếng Việt](../README.md) · [Quick start](#quick-start) · [Technical overview](#technical-overview) · [Visual examples](#visual-examples) · [Architecture](#system-architecture) · [Evaluation](#evaluation-and-limits) · [Troubleshooting](#troubleshooting)

ImageGuard Forensics is a desktop application for reviewing digital images, video files, camera captures and shared meeting tabs. Start with a single image even if you have no reference original. Inspect matching point pairs, switch between masks and heatmaps, or use the command line to retrieve the underlying evidence as JSON.

![The analysis window shows an overlay on a street photograph, method selection and a result panel on the right](report/figures/v2/fig_10_gui_analyze_current.png)

> [!IMPORTANT]
> A highlighted region is a lead for inspection. Repeating architecture, recompression, poor lighting and small face crops can all affect the result. A score alone cannot establish authenticity, intent or identity.

This guide uses English explanations alongside the Vietnamese labels shown in the application. The screenshots come from the project. Most linked research notes and detailed guides are in Vietnamese.

## Choose a workflow

| Question | Start here | Evidence to inspect |
| --- | --- | --- |
| Was part of this picture copied elsewhere in the same image? | [Copy-move analysis](#copy-move-analysis) | Matched regions, geometry and naturally repeated patterns |
| Does one area have a different compression history? | [JPEG error level analysis](#technical-overview) | Recompression differences, high-contrast edges and export history |
| Where might an object have been inserted? | [Splice localization](#splice-localization) | Pixel predictions, confidence and boundary alignment |
| Which part of a clip should I review? | [Video screening](#video-screening) | Timestamps, neighboring frames and available methods |
| Do two cameras show the same expression? | [Dual-camera comparison](#dual-camera-comparison) | Capture order, viewing angle, face visibility and timing |
| Which meeting frame triggered an alert? | [Meeting Guard](#meeting-guard) | Shared source, time, bounding box and supporting observations |
| Can I process a directory of incoming images? | [Folder ingestion](ingest.md) | Intake events and individual image reports |

## Quick start

### Install on Windows

Use Git, PowerShell and Python 3.13. The [package manifest](../pyproject.toml) specifies Python 3.13 or later. If you already have a checkout, open PowerShell in the directory containing `pyproject.toml` and skip the first two lines.

```powershell
git clone https://github.com/JasonTM17/ImageGuard-Forensics.git
Set-Location ImageGuard-Forensics
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[dev,lama]"
& $py -m imageguard
```

In **Phân tích** (Analysis), open a JPEG, select Keypoint, Block and ELA, and run the analysis. Switch overlays to see which method produced each region. You can reopen the application with [run_app.bat](../run_app.bat).

### Run a first analysis without model weights

Close the GUI to continue in the same PowerShell session. This example uses a PNG already in the repository. It reads the entire JSON response before parsing it and leaves the analysis out of the saved history.

```powershell
$image = ".\docs\report\figures\chuyen_sau\03_so_khop_diem_va_khoi.png"
$raw = & $py -m imageguard analyze $image --methods keypoint,block --no-persist
$exitCode = $LASTEXITCODE
if ($exitCode -ne 0) { throw "Analysis failed ($exitCode) $raw" }
$report = ($raw -join [Environment]::NewLine) | ConvertFrom-Json
$report | Select-Object image_name, image_width, image_height, overall_verdict
$report.methods | Format-Table method, verdict, score, has_mask
$report.methods | Select-Object method, score_definition | Format-List
$report.limitations
```

The input is a **1,990 × 640 comparison sheet**. It repeats the same scene in four panels. Those repetitions are useful for testing the interface and can produce genuine feature matches across panels. Use individual files with aligned reference masks to measure localization accuracy.

### Add optional models and datasets

The `lama` extra installs ONNX Runtime. Model weights live separately in `models/`. Review the [model terms](third-party-models.md) before downloading. The commands below include the optional Effort, TruFor and SBI weights and then verify file sizes and SHA-256 digests.

```powershell
& $py scripts\download_models.py --include-optional
& $py scripts\download_models.py --include-optional --verify-only
```

Use `--only` to select individual models as described by the [download script](../scripts/download_models.py). Check each method's availability before interpreting a result. The [research data package](../scripts/download_research_data.py) is separate and unnecessary for the first example.

## Technical overview

**Detection** asks whether the evidence meets a method's decision criteria. **Localization** asks where to look. A detector can produce an image-level score even when the evidence does not support a precise pixel boundary.

The desktop interface uses **PySide6**. The GUI and CLI share [AnalysisService](../src/imageguard/services/analysis_service.py) for still images. The [forensics engine](../src/imageguard/forensics/) uses NumPy and OpenCV and can run without opening a Qt window. Optional neural detectors use ONNX Runtime.

| Method | Measurement | Output to review |
| --- | --- | --- |
| SIFT or ORB with affine RANSAC | Number of geometrically consistent matches | Matched points and a mask covering both sides |
| Overlapping DCT blocks | Fraction of image pixels inside the accepted mask | Repeated displacement vectors, votes and mask |
| JPEG error level analysis (ELA) | 99th percentile of the amplified difference map | Spatial distribution of recompression differences |
| TruFor | Image-level detection score and pixel-level estimates | Anomaly map and confidence in the same region |
| Face screening | Signals from individual face regions and selected classifiers | Bounding boxes, crop quality, per-method evidence and timestamps |

The numerical examples below use the [default thresholds](../configs/thresholds.yaml). A different configuration can change both the evidence and the verdict.

<details>
<summary><strong>1. From input bytes to mask coordinates</strong></summary>

[Image loading](../src/imageguard/core/io.py) checks file size, format signature and declared dimensions before fully decoding the image. The default limits are **100 MiB** and **80 million pixels**. The application computes SHA-256 over the original bytes and applies EXIF orientation to the decoded image.

The digest identifies the input file's contents. The dimensions after orientation define where the viewer places the mask. A detector that works on a smaller copy maps its mask back to those dimensions.

For example, a detail 8 pixels wide on a 3,072-pixel edge occupies about 2 pixels after that edge is reduced to 768 pixels. Enlarging the resulting mask cannot restore lost detail. Return to the original resolution when investigating a small edit.

</details>

<details>
<summary><strong>2. Copy-move detection with keypoints and geometric verification</strong></summary>

The [Keypoint pipeline](../src/imageguard/forensics/keypoint/pipeline.py) detects distinctive locations in a grayscale image and describes their neighborhoods. SIFT is the default. ORB is also available through configuration. Candidate matches come from the same image.

1. The [matcher](../src/imageguard/forensics/keypoint/matchers.py) excludes the query point itself and compares the two closest remaining candidates. The first candidate must satisfy `d₁ < 0.8 × d₂` under the default ratio test. A spatial filter rejects points that are too close together.
2. [Geometric verification](../src/imageguard/forensics/keypoint/geo_verify.py) uses RANSAC to fit an affine transformation. It can then group remaining matches by displacement and check additional regions separately.
3. The score counts matches consistent with the fitted geometry. Given enough features, 0–3 verified pairs yield `no_indication`, 4–9 yield `inconclusive`, and 10 or more initially meet the suspicion threshold.

**Two safeguards matter.** Fewer than 50 keypoints can leave too little texture for a conclusion. If the mask covers more than half the image, Keypoint returns `inconclusive` because repeating windows or tiles can generate many matches. The mask covers both regions and cannot establish which one was copied first.

</details>

<details>
<summary><strong>3. Copy-move detection with DCT blocks and displacement voting</strong></summary>

The [Block pipeline](../src/imageguard/forensics/block/pipeline.py) uses a working image with a maximum edge of 768 pixels by default. The [feature extractor](../src/imageguard/forensics/block/dct_blocks.py) slides a 16 × 16 window in one-pixel steps, rejects nearly uniform blocks and keeps 24 quantized discrete cosine transform coefficients in zigzag order. This emphasizes lower spatial frequencies.

[Displacement voting](../src/imageguard/forensics/block/voting.py) looks for similar blocks whose positions differ consistently. A match from (40, 60) to (120, 90) has displacement (80, 30). Many nearby pairs supporting the same shift are stronger evidence of a translated region than a single similar block.

A displacement needs at least 8 votes under the default settings. The score is **the number of masked pixels divided by the total pixel count**. A nonempty mask below 1% yields an inconclusive result. At 1% or above, Block flags the region. Rotation, scaling and reflection can disrupt the match. An image with no usable textured blocks provides insufficient evidence.

</details>

<details>
<summary><strong>4. Distinguishing compression artifacts, splicing and facial cues</strong></summary>

- [ELA](../src/imageguard/forensics/auxiliary/ela.py) recompresses a JPEG at quality settings 75, 85, 90 and 95, amplifies the differences and combines the maps. Text edges and high-contrast objects can also light up. ELA provides supporting evidence and cannot issue a suspicious verdict by itself.
- [TruFor](../src/imageguard/forensics/ml/splicing_trufor.py) combines color information with noise traces. Compare an anomalous region with the confidence map at the same location. Its image-level score and the percentage of highlighted pixels measure different things.
- [Face analysis](../src/imageguard/forensics/ml/deepfake_physics.py) examines signals such as color interpolation, residual noise and differences in frequency content. YuNet locates faces for the methods that use it. [Meeting verification](../src/imageguard/forensics/video/meeting.py) compares overlapping regions so a change in detection order does not associate one person's evidence with another face.
- The [video scanner](../src/imageguard/forensics/video/scan.py) distributes sampling targets across the clip when the frame count is known. It can search a bounded set of nearby frames for a sharper candidate. Use the actual reported timestamp when reviewing footage. A short edit may fall between samples.

</details>

<details>
<summary><strong>5. Combining evidence and reproducing a decision</strong></summary>

[Fusion](../src/imageguard/forensics/fusion.py) operates on method verdicts. A match count, a fraction of masked pixels and a recompression statistic have different units. Their arithmetic mean would have no useful interpretation.

Suppose Keypoint has 12 verified pairs, enough texture and a mask below 50% coverage. Block has usable features but finds no corresponding region. With those two usable results, `any` retains the Keypoint alert. Under `corroborated`, this isolated Keypoint result becomes `inconclusive` at the report level. Both method results remain available. The second policy specifically addresses isolated Keypoint alerts rather than requiring a majority vote across all detectors.

Fusion excludes `not_applicable` results and records method errors as warnings. If no usable result remains, the overall verdict is `inconclusive`. Keep the input digest, report ID, thresholds hash, command line, fusion policy and model versions together when documenting a run.

</details>

## Reading a report

Check the exit code before interpreting a verdict. The `analyze` command emits one JSON object across multiple lines. Keep stderr separate. An unexpected process failure or empty output requires investigation.

```mermaid
flowchart TD
    A["Run analyze"] --> B{"Exit code"}
    B -->|2| C["Check arguments and stderr"]
    B -->|1| D["Read code, message and detail"]
    B -->|0| E["Read overall_verdict and limitations"]
    E --> F{"Was the method applicable?"}
    F -->|No| G["Check format, quality and weights"]
    F -->|Yes| H["Inspect score, region and evidence"]
```

| JSON value | Interpretation | Next step |
| --- | --- | --- |
| `suspicious_indication` | The evidence meets the applicable alert criteria | Inspect the highlighted region or timestamp |
| `no_indication` | The checks performed found no qualifying signal | Record which methods and inputs were covered |
| `inconclusive` | The evidence is insufficient or conflicting | Seek a better source or an independent measurement |
| `not_applicable` | A method could not evaluate this input | Check its prerequisites, such as JPEG input for ELA |
| `error` | A method failed to complete | Inspect the error before relying on the overall report |

### Worked example

One run of the [first analysis](#run-a-first-analysis-without-model-weights) produced the following values on the bundled comparison sheet. These illustrate the units. They are not fixed test targets or accuracy estimates.

| Method in JSON | Verdict | Score | What the score means |
| --- | --- | ---: | --- |
| `copy_move_keypoint` | `suspicious_indication` | 2,597 | Geometrically verified matches across the sheet |
| `copy_move_block` | `suspicious_indication` | 0.363 | The accepted mask covers about 36.3% of the sheet |
| `exif_audit` | `inconclusive` | `null` | The default metadata audit has no numeric score here |

**36.3% describes area.** It does not express the probability that the picture was edited. Check `score_definition` for each method. Preserve `null` as an absent measurement.

To see the difference between a successful command and an applicable method, run ELA on the same PNG. The command can succeed while ELA returns `not_applicable` and the overall report remains `inconclusive`.

```powershell
$rawEla = & $py -m imageguard analyze $image --methods ela --no-persist
if ($LASTEXITCODE -ne 0) { throw "Could not analyze the input" }
$ela = ($rawEla -join [Environment]::NewLine) | ConvertFrom-Json
$ela.methods | Where-Object method -eq "ela" | Format-List verdict, limitations
$ela.overall_verdict
```

For a JPEG compression study, start with the JPEG you received. Converting a PNG to JPEG introduces a new compression step of your own.

## Visual examples

### Copy-move analysis

![Four panels show the original, the pasted region, the keypoint mask and the block mask](report/figures/chuyen_sau/03_so_khop_diem_va_khoi.png)

1. Compare the first two panels. The green outline in the second marks the pasted region.
2. Read the red masks in the last two panels separately. Keypoint looks for local features that move together. Block looks for similar frequency patterns with the same displacement.
3. Look for a plausible source and destination. In a building facade, several identical windows may already have been present at capture time.
4. If only Keypoint raises an alert, inspect the pair visualization and check the fusion policy before citing the overall result.

See the [Keypoint study](algorithms/02-keypoint.md), [Block study](algorithms/03-block.md) and [method comparison](algorithms/comparison.md).

### Splice localization

![Original scene, composite with a circular object, TruFor localization and reference overlay](report/figures/chuyen_sau/05_dinh_vi_cat_ghep_trufor.png)

The circular object appears in the second panel. The third shows TruFor's highlighted region. In the last panel, compare the red prediction with the green reference boundary. Look for both spillover beyond the outline and missed pixels inside it.

With the required weights and permission to use the model, replace the sample path with the individual image you want to inspect.

```powershell
& $py -m imageguard analyze ".\image-to-review.jpg" --methods splicing_trufor --no-persist
```

### Video screening

Choose a clip you have permission to analyze. This example limits the sample count for a first review. Check the [video guide](video-deepfake-scan.md) for calibration and method availability.

```powershell
& $py -m imageguard video ".\clip.mp4" --methods deepfake_effort,deepfake_physics,deepfake_screen --max-frames 48
```

![Two webcam recordings at one second, with a face box and the corresponding alert row on the edited version](report/figures/chuyen_sau/02_doi_chieu_video_deepfake.png)

In this example, seek to **1.0 seconds** and compare the frames immediately before and after it. Check motion, lighting and focus. The CLI emits a `VideoScanReport` and leaves still-image history unchanged. Use `suspicious_timestamps_s` to find review points.

### Facial signal maps

![Original webcam image, edited face and a CFA/SRM signal map over the face](report/figures/chuyen_sau/04_ban_do_dau_hieu_cfa_srm.png)

Compare the same facial region across all three panels. Brighter areas in the last panel show stronger local signals. Color filter array (CFA) traces and spatial rich model (SRM) noise residuals can also change with lighting, compression or camera processing. Check the source footage and neighboring frames before attributing a difference to manipulation.

## Cameras and meetings

### Dual-camera comparison

Open **Phân tích** (Analysis) and press `Ctrl+Shift+D`. After connecting a USB camera, select **Dò thiết bị** (Scan devices). Use `F8` to start or stop the preview. Choose two distinct physical cameras pointed at the same consenting participant.

- **Quét Deepfake 2 camera** (Scan two cameras) captures one pair. The primary camera appears on the left. Check pose, timing and face visibility before comparing eye or mouth opening.
- **Quét liên tục 2 camera** (Continuous scan) processes new frame pairs. Choose **Dừng quét** (Stop scanning) or press `Esc` to release the devices before switching sources.

Retain the layout metadata for side-by-side captures. The two images can have different widths, so splitting a composite down the middle can crop the wrong region. See [camera acquisition](camera-dialog.md).

### Meeting Guard

Only monitor meetings with permission. Clear **Lưu khung nghi vấn** (Save suspicious frames) if you do not need to retain images. Logs and scores may still be stored.

1. Open Meet in Chrome or Edge. In ImageGuard, press `Ctrl+Shift+M`, choose **Tab Meet chạy nền** (Background Meet tab) and select **Bắt đầu giám sát** (Start monitoring).
2. On the sharing page, select **Chọn tab Meet** (Choose Meet tab), select the intended tab and click **Chia sẻ** (Share). Confirm the frame counter advances.
3. Keep both tabs open. Use **Xem kết quả** (View results) to inspect an alert and **Xem trực tiếp** (Live view) to return to the feed.
4. Stop sharing before navigating the shared tab elsewhere. The receiver cannot verify that tab's URL. If frames stop arriving, the application waits for the shared source.

![Meeting Guard with a preview, source controls, detector choices and a timestamped alert table](assets/meeting_guard_ui.png)

Read the time and status in the bottom table. Match the marked face to the source selected on the right. Several crops from the same frame still represent one observation.

```mermaid
sequenceDiagram
    participant T as Shared tab
    participant R as TabReceiver
    participant M as Meeting Guard
    participant V as Face verification
    T->>R: Send image over 127.0.0.1
    M->>R: Request a fresh frame
    alt A new frame is available
        R-->>M: Image
        M->>V: Compare face regions when applicable
        V-->>M: Findings and limitations
    else No new frame
        M->>M: Wait for the tab
    end
```

The [sharing page](../src/imageguard/ui/widgets/meeting_tab_page.py), [local receiver](../src/imageguard/ui/widgets/meeting_tab.py) and [monitoring dialog](../src/imageguard/ui/widgets/meeting_guard_dialog.py) handle different parts of this workflow. Selecting the entire screen instead of a tab changes what can be captured. See the [Meet and OBS walkthrough](report/Huong_dan_Test_Meet_That.md).

### Virtual camera output

When live compositing is enabled, the local preview helps the operator adjust position. The virtual camera must send an eligible composite or a waiting screen when tracking is lost.

```mermaid
flowchart TD
    A["Render result"] --> B{"Valid new composite?"}
    B -->|Yes| C["Use the new composite"]
    B -->|No| D{"Eligible cached frame?"}
    D -->|Yes| E["Reuse the exact cached composite"]
    D -->|No| F["Show waiting screen"]
    C --> G{"Still within deadline?"}
    E --> G
    G -->|No| F
    G -->|Yes| H["Send to virtual camera"]
```

The [live dialog](../src/imageguard/ui/widgets/live_demo_dialog.py) checks the source generation, frame age and rendering state. The maximum hold is **250 ms**. A frame reused after 180 ms has at most 70 ms left. The [publisher](../src/imageguard/evaluation/virtual_camera.py) checks the deadline before sending. Refreshing the driver does not reset the clock. The receiving application may introduce additional display latency.

## System architecture

The unit of analysis changes with the source. A still image produces one report per run. A video produces sampled observations indexed by time. A meeting session receives new frames as the source provides them.

```mermaid
flowchart TB
    GUI["PySide6 GUI"] --> I["Still image analysis"]
    CLI["Command line"] --> I
    D["Folder ingestion"] --> I
    GUI --> V["Video scanner"]
    CLI --> V
    GUI --> M["Meeting Guard"]
    I --> R["ForensicReport"]
    R -->|When saved| S[("SQLite and evidence files")]
    V --> T["Review timestamps"]
    M --> F["Frame alerts"]
```

### Component boundaries

```mermaid
flowchart TD
    A["Qt widgets and workers"] --> S["AnalysisService"]
    B["CLI analyze"] --> S
    C["Folder intake and event log"] --> S
    S --> O["Core input checks and configuration"]
    S --> D["Forensic methods"]
    D --> F["Verdict fusion"]
    F --> R["ForensicReport"]
    R -->|Index| DB[("SQLite")]
    R -->|Files| FS["ArtifactStore"]
    R -->|Export| X["JSON or Markdown"]
```

| Responsibility | Source | Design constraint |
| --- | --- | --- |
| Interface and workers | [UI](../src/imageguard/ui/) | The GUI thread owns widgets. Workers report progress and results without modifying widgets directly. |
| Input and configuration | [Core](../src/imageguard/core/) · [Thresholds](../configs/thresholds.yaml) | Enforce input limits and preserve the orientation used for localization. |
| Command line and folder intake | [CLI](../src/imageguard/cli.py) · [Ingest](../src/imageguard/ingest/) | Keep intake events separate from detector results. |
| Orchestration | [AnalysisService](../src/imageguard/services/analysis_service.py) | Bind the input, chosen methods, thresholds and fusion policy to a run. |
| Detection and fusion | [Registry](../src/imageguard/forensics/registry.py) · [Fusion](../src/imageguard/forensics/fusion.py) | Keep individual measurements available after making the overall decision. |
| History and export | [HistoryService](../src/imageguard/services/history_service.py) · [ReportService](../src/imageguard/services/report_service.py) | Query saved runs separately from rendering a human-readable report. |
| Enhancement and evaluation | [Enhancement](../src/imageguard/enhancement/) · [Evaluation](../src/imageguard/evaluation/) | Keep viewing derivatives, reference labels and benchmark metrics separate from the input evidence. |

### Lifecycle of one image

```mermaid
sequenceDiagram
    participant U as GUI or CLI
    participant S as AnalysisService
    participant C as Core
    participant D as Detector
    participant F as Fusion
    participant P as Storage
    U->>S: AnalysisRequest
    S->>C: safe_open
    alt Invalid input
        C-->>S: Input error
        S-->>U: ErrorResult
    else Image opened
        C-->>S: ImageDocument
        loop Selected methods
            S->>D: Image and configuration
            D-->>S: AlgorithmResult
        end
        S->>F: Results and policy
        F-->>S: Verdict, signals and warnings
        opt Persistence enabled
            S->>P: Store report and evidence
        end
        S-->>U: ForensicReport
    end
```

A rejected input, a failed method and a storage failure have different consequences. A rejected input has no analysis report. A method failure can leave other valid results. A report printed to the console can still carry a storage warning. Check `limitations` and confirm the files exist before relying on the saved history.

### Save and verify a report

Continue in the PowerShell session from the [quick start](#quick-start). This step **writes to local history**. The command requests cross-checking of isolated Keypoint alerts.

```powershell
$rawSaved = & $py -m imageguard analyze $image --methods keypoint,block --fusion-policy corroborated
if ($LASTEXITCODE -ne 0) { throw "Analysis failed" }
$saved = ($rawSaved -join [Environment]::NewLine) | ConvertFrom-Json
$saved | Select-Object report_id, image_sha256, thresholds_hash, overall_verdict, limitations
$folder = Join-Path ".\data\artifacts" $saved.report_id
$jsonPath = Join-Path $folder "report.json"
if (!(Test-Path -LiteralPath $jsonPath)) { throw "Inspect limitations and data folder permissions" }
$disk = Get-Content -LiteralPath $jsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($disk.report_id -ne $saved.report_id) { throw "Unexpected report ID" }
if ($disk.image_sha256 -ne (Get-FileHash -LiteralPath $image -Algorithm SHA256).Hash) {
    throw "The input file differs from the one recorded in the report"
}
Get-ChildItem -LiteralPath $folder | Select-Object Name, Length
```

Use `report_id` to find a particular run and `image_sha256` to compare runs on the same bytes. Two saved analyses of one file can share an image record while keeping separate evidence directories.

```mermaid
flowchart LR
    I["Image by SHA-256"] --> A["Run A"]
    I --> B["Run B"]
    A --> X["Directory A"]
    B --> Y["Directory B"]
    X --> J["report.json"]
    X --> P["Masks, heatmaps and pairs when available"]
```

| Output | What it tells you |
| --- | --- |
| `report.json` | Tool version, input identity, configuration hash, verdicts and limitations |
| `copy_move_keypoint_pairs.png` | Which points were paired across the image |
| `copy_move_keypoint_mask.png` and `copy_move_block_mask.png` | Whether the methods highlighted the same regions |
| Files ending in `_heat.png` | Where the response was strongest relative to edges and texture |
| `report.md` | Human-readable report created when Markdown export is requested |

A method can return `has_mask=true` in memory even when `--no-persist` prevents writing the PNG. Keep original files separate from denoised or sharpened viewing copies. Review filenames, metadata and identifiable faces before sharing any report.

### SQLite relationships

The [storage models](../src/imageguard/storage/models.py) define the full schema. This diagram shows the fields needed to navigate the saved history.

```mermaid
erDiagram
    image_assets ||--o{ analyses : has
    analyses ||--o{ method_results : records
    analyses ||--o{ artifacts : references
    image_assets {
        int id PK
        string sha256 UK
        string file_name
        int width
        int height
    }
    analyses {
        string id PK
        int image_id FK
        datetime created_at
        string overall_verdict
        string config_hash
    }
    method_results {
        int id PK
        string analysis_id FK
        string method
        string verdict
        float score
    }
    artifacts {
        int id PK
        string analysis_id FK
        string kind
        string method
        string rel_path
    }
```

When running from source, `data/imageguard.db` is relative to the working directory. The PyInstaller build uses a data directory beside the executable. The database indexes reports and relative paths. [ArtifactStore](../src/imageguard/storage/artifacts.py) manages the underlying files. If history exists but export fails, check the matching `report.json` before assuming the analysis was lost.

For read-only queries and recovery details, see the [database guide](database.md), [JSON contract](forensic-report-schema.md) and [architecture notes](architecture.md).

## Evaluation and limits

The [CASIA evidence summary](casia-formal-evidence-summary.md) describes a screened cohort of **103 original and edited image pairs**. The table counts images each method flagged as suspicious.

| Method | Edited images flagged | Original images flagged |
| --- | ---: | ---: |
| Keypoint | 94 / 103 | 22 / 103 |
| Block, baseline area threshold 0.01 | 37 / 103 | 0 / 103 |

Keypoint flagged more edited images and also raised more alerts on originals. Block raised no alerts on the originals in this sample, but it left 66 edited images unflagged. An unflagged result can include `inconclusive`. Zero observed false alerts here does not imply a zero false-positive rate on other datasets.

These figures describe individual copy-move methods on this cohort. They do not measure the combined GUI verdict, deepfake detection accuracy or performance in live meetings. Review the [dataset strategy](dataset-strategy.md), [evaluation methodology](evaluation-methodology.md), [failure cases](failure-cases.md) and [limitations](limitations.md) before citing results.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| PowerShell cannot invoke `$py` | Return to the repository root and set `$py = ".\.venv\Scripts\python.exe"` again. |
| The GUI will not open | Run `& $py scripts\verify_env.py --check` and consult the [Windows guide](troubleshooting.md). |
| A neural detector is unavailable | Run the download script with `--verify-only` and the same model selection used for installation. |
| The camera is black or busy | Stop the F8 preview, close any application holding the device and scan again. |
| The tab counter stops increasing | Check sharing permissions and the selected tab. A gap in capture provides no evidence about the meeting. |
| A report is missing from history | Check `--no-persist`, storage warnings and the working directory used at launch. |
| Two runs disagree | Compare input bytes, method selection, fusion policy, configuration hash, model versions and method limitations. |

## Testing and development

Use an isolated checkout without personal captures or existing history. After installing the development dependencies, run the following checks from the repository root.

```powershell
& $py -m pip install scikit-learn==1.8.0
$env:QT_QPA_PLATFORM = "offscreen"
$env:IMAGEGUARD_TEST_SHM_SOAK = "1"
& $py -m ruff check src tests scripts
& $py -m pytest -q -rs
```

The [CI workflow](../.github/workflows/ci.yml) runs the suite on Windows with Python 3.13 and 3.14 and on Ubuntu with Python 3.13. A separate Windows job builds the PyInstaller package, checks Haar Cascade data and verifies startup. The optional shared-memory test launches 50 child processes in sequence. Scikit-learn supplies independent reference metrics for the evaluation tests.

Check the `SKIPPED` entries for missing weights, labeled datasets, physical cameras or platform-specific APIs. An offscreen test cannot verify live camera quality, OBS latency or browser permissions. See the [testing guide](testing-strategy.md) and [workflow runs](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml).

## Project resources

- **Using the application** — [First analysis](first-analysis.md) · [User guide](user-guide.md) · [Documentation index](README.md)
- **Presenting the project** — [Report PDF](report/Bao_cao_cuoi_ky_ImageGuard_Forensics.pdf) · [Slides](report/Slide_Bao_cao_ImageGuard_Forensics.pptx) · [Demo script](demo-script.md) · [Defense questions](report/Cau_hoi_Phan_bien_va_Tra_loi_ImageGuard.md)
- **Contributing** — [Contribution guide](../CONTRIBUTING.md) · [Security policy](../SECURITY.md) · [Packaging](packaging.md)

The project code uses the [MIT license](../LICENSE). Review the separate [model terms](third-party-models.md) and dataset permissions before using or redistributing third-party material.
