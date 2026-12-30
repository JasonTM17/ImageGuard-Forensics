# ImageGuard Forensics

[Tiếng Việt](../README.md) · [Documentation index](README.md) · [Architecture](architecture.md) · [CI runs](https://github.com/JasonTM17/ImageGuard-Forensics/actions/workflows/ci.yml)

ImageGuard is a Python and PySide6 desktop application for reviewing possible image manipulation. It can locate repeated regions in a still image, flag sampled video frames for review, compare camera inputs and monitor a shared meeting tab.

![Image analysis view with a highlighted region and method controls](report/figures/v2/fig_10_gui_analyze_current.png)

A highlighted region is a lead for further inspection. Repeated textures, compression and capture quality can affect the result. A clean scan cannot establish authenticity, and a suspicious result cannot establish intent or identity.

## First run on Windows

Install Git and Python 3.13. Run the following commands in PowerShell. If you already have a checkout, start in the directory containing [pyproject.toml](../pyproject.toml) and skip the first two lines.

```powershell
git clone https://github.com/JasonTM17/ImageGuard-Forensics.git
Set-Location ImageGuard-Forensics
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[dev,lama]"
& $py -m imageguard
```

Close the GUI to continue in the same shell. The next example uses a tracked PNG and requires no downloaded model weights.

```powershell
$image = ".\docs\report\figures\chuyen_sau\03_so_khop_diem_va_khoi.png"
$raw = & $py -m imageguard analyze $image --methods keypoint,block --no-persist
if ($LASTEXITCODE -ne 0) { throw "Analysis failed. Check the file and arguments." }
$report = ($raw -join [Environment]::NewLine) | ConvertFrom-Json
$report.overall_verdict
$report.methods | Format-Table method, verdict, score, has_mask
```

![Original, edited image, keypoint mask and block mask](report/figures/chuyen_sau/03_so_khop_diem_va_khoi.png)

The command analyzes **the entire four-panel illustration**. The same scene appears several times, so matches across panels are expected. Use individual source files and aligned reference masks for evaluation.

## Interpret the report

- **Check the exit code first.** For `analyze`, 0 means a report was produced, 1 indicates an error payload and 2 indicates a command or configuration problem. Read stdout as one multi-line JSON object.
- **Review each method.** Keypoint reports a count of geometrically verified matches. Block reports the fraction of image area covered by its mask. Check `score_definition` before comparing values. The EXIF audit is added by default.
- **Read limitations alongside the verdict.** `suspicious_indication` calls for inspection. `no_indication` is scoped to the checks performed. `inconclusive` means the evidence is insufficient. Individual methods can also return `not_applicable` or `error`.
- **Preserve the run context.** Without `--no-persist`, a successful save creates a history entry and files under `data/artifacts/<report_id>/`. Record the command, input hash, thresholds and model versions. See the [JSON contract](forensic-report-schema.md) and [SQLite diagram](database.md).

## Select a workflow

| Goal | Entry point | What to verify |
| --- | --- | --- |
| Locate repeated regions | [Keypoint and Block](algorithms/comparison.md) | Compare the source and destination areas against naturally repeating patterns. |
| Inspect video | [Video scanner](video-deepfake-scan.md) | Review neighboring frames around `suspicious_timestamps_s`. Sampling can miss short events. |
| Compare camera captures | [Camera guide](camera-dialog.md) | Confirm device order, capture timing and face visibility. |
| Monitor a meeting | [Meeting workflow](architecture.md#giám-sát-tab) | Get consent, share only the intended tab and stop sharing before navigating away. |
| Review benchmark results | [CASIA evidence](casia-formal-evidence-summary.md) | Check the cohort, thresholds and reference masks before comparing methods. |

The `lama` extra installs ONNX Runtime. Model files are separate. Review [third-party terms](third-party-models.md) before using the [model downloader](../scripts/download_models.py). The repository's [MIT license](../LICENSE) covers project code and does not grant rights to third-party datasets or weights.

## Evidence and development

On the documented 103 CASIA pairs, Keypoint flagged 94 edited images and 22 originals. Block at the baseline threshold flagged 37 edited images and no originals. These observations concern individual methods on that cohort. They do not measure the overall GUI verdict, video detection or live meeting performance.

Start with the [architecture diagrams](architecture.md), [test guide](testing-strategy.md) and [contribution guide](../CONTRIBUTING.md). The detailed technical guides are in Vietnamese.
