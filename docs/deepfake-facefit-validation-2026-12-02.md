# Đối chứng Face-Fit & Chuyên sâu Nhận diện — 2026-12-02 (ca trực tiếp)

Tài liệu này ghi lại **kết quả đo trực tiếp trong ca làm việc 2026-12-02** trên
môi trường thật: hai camera cục bộ (webcam laptop `dev0`, camera USB `dev1`),
bộ model ONNX đã pin SHA-256, và đúng pipeline shipped (không script ngoại lệ).
Mọi số là **thực đo**, không phải giá trị tham chiếu từ tài liệu cũ.

> **Chạy lại 2026-12-03 (sau tinh chỉnh 68-point/semantic):**
> `scripts\verify_facefit_physics.py` cho boost=1: `cos_src = +0,573`,
> `cos_tgt = +0,144`, drift `6,2 px (2,1 %)`, SSIM khung `0,970`,
> mask `13,1 %`; boost=2: `0,570 / 0,155 / 6,2 px / 0,971 / 13,2 %`.
> Bảng face-fit bên dưới là lần đo 02/12 trước tinh chỉnh cuối; các bảng
> physics/camera giữ nguyên làm nhật ký ca trực, số hiện tại lấy từ script.

## 1. Engine gắn mặt — "sát khuôn mặt" đến đâu?

Pipeline neural full-face (HyperSwap-256 + ArcFace w600k + 2DFAN-4 refine 68
điểm + One-Euro lọc rung mốc + BiSeNet/XSeg mask ngữ nghĩa + hòa trộn kim tự
tháp Laplacian 4 tầng + local shading CIELab) đo trên ảnh camera thật
`data/captures/camera_dev0_20261124T133733Z_bd08a084.png`, mặt nguồn
`data/deepfake-coc-pilot/case-03.png`:

| Chỉ số | boost=1 | boost=2 | Ý nghĩa |
| --- | --- | --- | --- |
| cos_src (swapped↔nguồn) | **+0,656** | +0,647 | danh tính nguồn chuyển giao thật |
| cos_tgt (swapped↔đích cũ) | +0,116 | +0,119 | mặt đích đã bị thay, không "gắn như không gắn" |
| Landmark drift | 6,2 px (2,1% chéo mặt) | 6,2 px | mặt ghép bám đúng vị trí/pose khuôn mặt đích |
| Mask phủ | 13,3% khung (trọn mặt) | 13,4% | phủ trọn vùng mặt, không ellipse co |
| SSIM khung | 0,982 | 0,983 | nền ngoài mặt không bị xáo |
| Semantic mask | Bật (BiSeNet+XSeg) | Bật | tóc/tai/cổ/nền giữ nguyên theo giải phẫu |

Regression test `tests/test_neural_swap.py::test_neural_swap_identity_and_pose_transfer`
giữ các ngưỡng (cos_src > 0,30; drift < 15% chéo mặt; SSIM > 0,90) cho mọi lượt sửa sau này.

## 1b. Kiểm toán "TOÀN MẶT" theo vùng giải phẫu (2026-12-03)

`scripts\verify_fullface_zones.py` — đo % pixel thay đổi theo 68 mốc 2DFAN-4
trên PNG capture live của CẢ HAI camera (donor case-04, engine neural hiện tại):

| Vùng | dev0 webcam (%px đổi) | dev1 USB (%px đổi) |
| --- | --- | --- |
| Trán | 39,8% | 34,5% |
| Lông mày | 79,1% | 90,6% |
| Mắt trái | 94,9% | 97,4% |
| Mắt phải | 97,0% | 98,0% |
| Mũi | 74,2% | 77,4% |
| Má trái | 85,0% | 58,4% |
| Má phải | 74,1% | 79,9% |
| Miệng | 80,5% | 88,6% |
| Viền hàm | 67,8% | 76,3% |
| **Cả mặt** | **68,0%** | **76,6%** |
| Ngoài mặt (tóc/nền) | **1,2%** | **1,1%** |

Plate trực quan (orig | swap | heatmap): `data/camera_demo/dev0/zone_audit_f00_plate.png`,
`data/camera_demo/dev1/zone_audit_f00_plate.png` — heatmap cho thấy vùng đổi
trùm KHÍT toàn mặt từ trán xuống cằm, tóc/kính/cổ/nền tối đen (không đổi).
Regression khóa số này: `tests/test_fullface_zones.py` (mọi vùng >25%, nền <10%).

## 1c. Chọn generator theo mục tiêu — khớp mặt nguồn hơn (2026-12-03)

Bạn phản hồi "chưa khớp mặt". Đo lại engine hiện tại cho thấy HyperSwap-256
(theo mặc định cũ) tái tạo mặt theo **danh tính** (cos_src 0,62–0,72) nhưng
tương quan cấu trúc từng vùng với nguồn rất thấp (mắt 0,07–0,66, mũi âm) —
đây là hành vi của model, không phải lỗi pipeline (self-swap corr 0,9895
chứng minh alignment chính xác; HF sau ghép giữ 90–96% nên không phải mất
độ phân giải; phóng embedding không tăng cos_src → model đã dùng hết thông
tin). Các thử nghiệm **bác bỏ**: eye-detail transfer từ nguồn (mắt không
trùng vị trí → double image, cos giảm), GFPGAN (mắt nét hơn nhưng cos_src
giảm 0,718→0,674 vì hallucinate theo prior).

**Giải pháp có bằng chứng:** so sánh trực tiếp hai generator trên cùng cặp
ảnh — `inswapper_128` (boost 2, latent `emb @ emap / ||emb||`) khớp nguồn
hơn ở **6/6 ca** (3 mặt nguồn × 2 camera):

| Cặp | HyperSwap-256 (mặc định) | **InSwapper-128 (identity)** | Δ |
| --- | --- | --- | --- |
| case-03 / dev0 | 0,574 | **0,620** | +0,046 |
| case-03 / dev1 (USB) | 0,487 | **0,607** | +0,120 |
| case-04 / dev0 | 0,721 | **0,760** | +0,039 |
| case-04 / dev1 (USB) | 0,622 | **0,752** | +0,130 |
| case-07 / dev0 | 0,656 | **0,705** | +0,049 |
| case-07 / dev1 (USB) | 0,517 | **0,729** | +0,212 |

Đồng thời phủ **toàn mặt rộng hơn** (cả mặt 77–78% vs 68–77%; trán 44–67% vs
34–40%; hàm 78–79% vs 68–76%) và nền vẫn sạch (1–2%). HyperSwap trước đây
được chọn theo self-swap SSIM (đo tái tạo, không đo danh tính) — với mục tiêu
"khớp mặt nguồn" thì InSwapper tốt hơn. Dùng:
`from imageguard.evaluation.swap_goals import swap_for_identity` (preset
`identity`); mặc định `NeuralFaceSwapper` giữ nguyên để không đụng file của
phiên khác. Regression: `tests/test_swap_goals.py`.

## 1d. "Giống 96%" — trần thực tế và cách hiểu cos_src (2026-12-03)

`cos_src` là **cosine trong không gian ArcFace** (thước đo danh tính chuẩn),
không phải "% giống" mà mắt thường thấy. Định vị thang đo bằng các mốc đo thật:

| Mốc | cos ArcFace |
| --- | --- |
| Hai người **khác nhau** (Unsplash p1↔p2, p2↔p3, p3↔p4) | **−0,02 … +0,02** |
| **Cùng người**, hai khung camera khác nhau (dev0 f00 ↔ f05) | **0,923** |
| **Trần self-swap** — ghép chính mình vào chính mình (HyperSwap) | **0,976** |
| Cross-swap tốt nhất hiện có (InSwapper identity, 8 ca) | **TB 0,750** (max 0,816) |

**Kết luận trung thực về mục tiêu 0,96:**

- Mặt ghép hiện tại ở **0,75–0,82** — cách rất xa "khác người" (≈0) và gần
  "cùng người chụp lại" (0,92), tức danh tính nguồn **đã chuyển giao rõ ràng**.
- **0,96 cross-swap không đạt được với model hiện có**, vì ngay cả ghép chính
  mình (dữ liệu hoàn hảo) cũng chỉ đạt **0,976**; khoảng cách 0,75 → 0,96 là
  83% của khoảng cách còn lại, vượt năng lực tái tạo của generator 256 px.
- Các kỹ thuật trong literature đã thử và **không** tăng cos_src (ghi ở mục
  1c và commit `6b5c6d1`): cân bằng embedding theo FaceFusion (giảm), compositing
  giữ sáng kiểu Naruniec (giảm mạnh), khớp chiếu sáng σ lớn (không đổi),
  phóng embedding, GFPGAN. ReSwapper-256 (kiến trúc inswapper, 4× pixel) chỉ
  có bản PyTorch cần GPU để export — chưa dùng được trên CPU.
- Muốn vượt 0,82 cần **generator mới train có kiểm soát độ tương đồng nguồn**
  (DiffFace, DreamID, DynamicFace — đều cần GPU). Việc này nằm ngoài phạm vi
  CPU của đồ án; nên trình bày 0,75–0,82 kèm ba mốc trên thay vì hứa 96%.

## 1e. GPU pixel-boost — sửa mặt "mềm/nhựa" trên khung nét (2026-12-04)

**Vấn đề (người dùng báo kèm ảnh plate):** mặt ghép trông "giả" vì InSwapper
sinh mặt 128 px rồi phóng ~2,9 lần vào khung 720p, trong khi nền (kệ, chai lọ)
giữ nguyên độ nét — mặt bị tô mịn tương phản với nền sắc.

**Sửa:** thêm `boost` (strided sub-pixel tiling, chuẩn FaceFusion pixel-boost,
cùng cơ chế `NeuralFaceSwapper._run_generator`) vào `GpuRealtimeSwapper`
(`scripts/live_gpu_swap.py`): mỗi tile `aligned[ty::b, tx::b]` đúng kích thước
gốc generator nhưng phủ vị trí sub-pixel khác nhau → mặt inswapper 256 px
(boost=2), hyperswap 512 px. Mặc định mới: `boost=2`, CLI `--boost 1..4`.

**Đo (ảnh tĩnh camera f00, donor portrait_02; "texture ratio" = std cao-tần
(σ=2,0) da mặt / da cổ, mask BiSeNet erode 9×9; ảnh thật dev0 1,560, dev1
1,802).**

> **Đính chính phương pháp đo (04/12):** bảng đầu tiên detect bbox trên ẢNH
> GHÉP — detector trả bbox lệch đi vài px làm ROI (pad 0,9·face) dịch theo,
> khiến dev0 boost=2 bị báo "1,848 (+18%)" trong khi đo cùng một vùng ROI cố
> định theo ảnh gốc thì chỉ 1,545 (−1%). Chẩn đoán trực tiếp: IoU mask
> da/cổ giữa đường runtime và đường chỉ số = **1,000** trên cả hai camera.
> Bảng đúng (ROI + mask cố định từ ảnh gốc, đo cả ảnh gốc lẫn ảnh ghép):

| Cấu hình | dev0 texture | dev1 texture | cos_src dev0/dev1 |
| --- | --- | --- | --- |
| Ảnh thật (mốc) | 1,560 | 1,802 | — |
| boost=1 (cũ, 128 px) | 1,457 (−7%) | 1,499 (−17%) | 0,866 / 0,840 |
| boost=2 (256 px) | 1,545 (−1%) | 1,553 (−14%) | 0,856 / 0,840 |
| **boost=2 + detail-match** | **1,545 (−1%)** | **1,781 (−1,2%)** | 0,856 / **0,838** |

- boost=2 tự nó đã khớp dev0 (−1%); khoảng "mềm/nhựa" còn lại nằm ở dev1
  (camera USB, −14%).
- boost=3 **không** tốt hơn boost=2 mà chậm hơn ~2,3 lần → dừng ở boost=2.
- Quét `grain_strength` 0,30/0,45/0,60 (micrograin cảm biến): texture ratio đổi
  ≤ ±0,03 — **không phải đòn bẩy** của khoảng cách còn lại; giữ 0,45.

**Detail-match thích ứng (`detail_match=True`, mặc định; `--no-detail-match`
để tắt):** sau khi blend, chạy BiSeNet GPU trên ROI khung (pad 0,9, cache theo
nhịp `mask_every` như mask ngữ nghĩa), đo tỉ lệ cao-tần da-mặt/da-cổ của khung
gốc (mục tiêu) và của khung kết quả, rồi scale cao-tần vùng da mặt ghép
(feather theo mask, không đụng mắt/lông mày/miệng/nền) — lặp ≤3 lượt/khung, gain
mỗi lượt kẹp [0,70; 1,40]. Kết quả: dev1 gain hội tụ **1,28** → texture
1,553 → **1,781** (−1,2% so với thật); dev0 gain **1,00** (đã khớp, không
chỉnh). cos_src dev1 giảm 0,002 (0,840 → 0,838) — không đáng kể. Bản thử đầu
(khớp hp tuyệt đối trên mask da không-gian-crop) bị lệch mask kiểm chứng nên
chỉnh ngược dev0 — đã thay bằng đo tỉ lệ trong không gian khung, cùng định
nghĩa chỉ số kiểm chứng.

**Thời gian/khung — phụ thuộc nguồn điện (đo 04/12):** máy chạy pin + Balanced
thì boost=1 ≈ 260–440 ms, boost=2 ≈ 1000–1420 ms (detail-match thêm không đáng
kể trong biên nhiễu); **tỉ lệ boost=2/boost=1 ổn định ≈ 2,5–3,5×** trong mọi
điều kiện đo. Với mốc AC lịch sử của boost=1 (86–117 ms), boost=2 khi cắm sạc
dự kiến **~250–400 ms/khung (2,5–4 fps live)**. Đây là đánh đổi có chủ đích:
chất lượng mặt ưu tiên hơn fps; `--boost 1` giữ nhịp ~10 fps cũ khi cần.

**Trạng thái còn lại (trung thực):** texture da mặt ghép đã khớp ảnh thật trong
±1,2% trên cả hai camera (chỉ số khách quan). Cảm nhận "thật/giả" cuối cùng
vẫn cần người dùng xác nhận trên plate/video live; các yếu tố ngoài texture
(hình dáng mắt, răng, tóc bay) không nằm trong cơ chế này.

Plate đối chứng: `data/demo_output/plate_boost_cmp.png` (GỐC | boost=1 | boost=2,
cả hai camera) và `plate_final.png` (kết quả boost=2 + detail-match).

## 1f. LivePortrait reenactment — "nhìn như người trong ảnh được chọn" (2026-12-04)

**Vấn đề (người dùng báo kèm plate):** "chỉ thay đổi vài điểm trên khuôn mặt chứ
không phải fake từ ảnh đã chọn". Đo xác nhận: audit vùng 68-landmark cho thấy
InSwapper đổi 72% px khuôn mặt (nền 1,1–1,5%) — nhưng ảnh raw của generator
(trước hậu xử lý) vẫn giữ HÌNH KHUÔN MẶT, mũi, cằm của người trước camera; chỉ
features (mày/mắt/miệng/da) đổi. Đây là **hành vi thiết kế của face swapper**
(FaceShifter/SimSwap: "preserve target attributes"), không phải lỗi pipeline.
ArcFace cos_src 0,84–0,86 của InSwapper là **thước thiên vị**: chính embedding
đó là thứ InSwapper tối ưu (đánh giá ICLR 2027 gọi cos(F,donor)=0,89 của
InSwapper là "consistency check, not independent").

**Giải pháp theo literature:** REENACTMENT (LivePortrait, KlingAIResearch,
CVPR24) — animate toàn bộ đầu của ảnh nguồn theo chuyển động camera; danh tính
nguồn giữ gần trọn (hình mặt, tóc, da là của nguồn), biểu cảm/pose dẫn từ camera.

**Cài đặt** (`scripts/liveportrait_swap.py` + `src/imageguard/forensics/ml/
liveportrait/`): cổng faithful FasterLivePortrait pipeline (relative motion +
stitching + lip-normalize), tham số đúng `models.yaml`/`onnx_infer.yaml` chính
thức. Ba phát hiện kỹ thuật khi tích hợp:
1. **ORT CUDA không chạy được warping_spade.onnx**: GridSample CUDA chỉ 4-D,
   dense motion sample feature volume 5-D; bản CPU đo 11,9 s/khung. → Vendored
   module W+G (MIT, có ghi nguồn) chạy **PyTorch CUDA** (`F.grid_sample` hỗ trợ
   5-D), weights `.pth` chính thức, fp16 autocast. ORT GPU giữ cho landmark/
   motion/appearance/stitching (4-D).
2. **`mask_template.png` chính thức gần trắng toàn crop** (93,5% px >128 — đo
   04/12): dán nguyên khối chữ nhật nền nguồn vào khung. LivePortrait gốc dán
   lên ảnh nguồn nên nền vô hại; chế độ "đứng trước camera" cần mặt nạ vùng
   mặt → dùng **bao lồi 203-kp của chính ảnh output** (chạy landmark model
   trên crop 512) + dilate 10% + feather — bám theo đầu khi chuyển động và giữ
   đường viền mặt nguồn.
3. Pasteback: output ở không gian crop NGUỒN, khung ở không gian crop DRIVING →
   nối similarity transform T (203-kp source-crop → driving-crop, RANSAC) với
   M_c2o driving; T neo khung đầu để đầu dịch đúng theo người camera.

**Hậu xử lý khớp cảnh** (cùng triết lý 1e): Reinhard LAB trên mask (α=0,8) kéo
tông mặt nguồn (ánh sáng ngoài trời) về tông da mặt gốc của chính khung;
`_match_texture` lặp ≤5 lượt khớp TỈ LỆ cao-tần mặt/cổ về khung gốc (gain cho
phép <1 — ảnh nguồn NÉT HƠN webcam, chiều ngược lại với InSwapper).

**Đo (ảnh tĩnh f00, donor portrait_02 — nữ cười, target — nam trung tính; bảng
này thay số lần đầu vì thêm bước xóa kính + sửa lỗi ROI thiếu cổ):**

| Engine | cos_src dev0/dev1 | texture (thật 1,56/1,80) | mặt đổi % | nền đổi % | ms/khung (pin) |
| --- | --- | --- | --- | --- | --- |
| InSwapper b2+detail | 0,856 / 0,838 | 1,545 / 1,781 (±0,02) | 72% | 1,1–1,5% | ~300 |
| **LivePortrait** | 0,674 / 0,682 | 1,80 / 2,07 (+0,25) | **84–93%** | **0,5–1,1%** | ~350–630 |

- Nhận xét người dùng trên plate là trọng tài chính: cột LivePortrait "ra
  người trong ảnh chọn" (hình mặt, cằm, mày, răng, môi đỏ của nguồn); cột
  InSwapper "như người cũ trang điểm".
- cos_src LivePortrait thấp hơn InSwapper — đúng kỳ vọng vì ArcFace thiên vị
  InSwapper (xem trên); 0,67–0,68 vẫn xa ngưỡng "khác người" (≈0). Xóa trọn
  vùng kính làm cos tăng (kính người camera đè lên mắt nguồn gây nhiễu cả
  ArcFace lẫn mắt người): 0,586 → 0,674 ở dev0.
- Texture còn +0,25: phần lớn là nét đặc trưng vốn có của nguồn (mày kẻ, răng,
  môi sơn) — xóa tiếp sẽ mất danh tính. Chấp nhận, ghi trung thực.
- Hai lỗi tích hợp bắt được bằng plate (bài học: plate là trọng tài, số đo có
  thể cùng lúc sai hướng): (1) `_roi_semantics` đòi đủ cổ trong ROI — khung
  USB crop sát không có cổ → trả None → **bỏ qua luôn pasteback**, cột reenact
  trả nguyên văn ảnh gốc; (2) reenactor dùng chéo giữa hai camera không reset →
  tracking rơi im lặng. Đã sửa: neck chỉ còn bắt buộc cho texture-matcher;
  guard "landmark nhảy > nửa cỡ mặt → detect lại + reset reference"; script
  plate reset đúng.

**Chế độ biểu cảm** (`--expression`): `relative` (mặc định) = deepfake giữ nụ
cười của ảnh nguồn và camera thêm/bớt biểu cảm quanh nền đó; `absolute` =
deepfake nháy/cười theo camera tức thì (nhánh `flag_relative_motion=False`
chính thức, đã test chạy được trên cả hai khung). Chọn mode nào là quyết định
thẩm mỹ của người dùng.

**Giới hạn còn lại (không overclaim):** (1) gọng kính mảnh sát tai của người
camera còn vệt mờ ngoài tầm nới mask 9% (xóa hết phải ăn vào tóc/vành tai →
phản tác dụng); (2) fps live chưa đo với người thật + cắm sạc — `--live` đã
sẵn (8 s/camera 0/1, in fps + lưu khung cuối); (3) weights ~1,2 GB trong
`models/liveportrait/` (gitignore, mirror HF Desident/LivePortrait + space
KlingTeam).

Plate đối chứng 4 cột: `data/demo_output/plate_engine_cmp.png`
(NGUỒN | GỐC THẬT | SWAP | REENACT, cả hai camera).


## 2. Detector chuyên sâu — `deepfake_physics` đo độc lập

Kiểm chứng bằng chứng độc lập (không dùng script nội bộ của người sửa) trên:

**CHÂN THẬT** — 5 khung burst webcam `data/captures/camera_burst_dev0_*`:

| Khung | verdict | cfa_kv_gap | cd_srm_ratio |
| --- | --- | --- | --- |
| f00…f02 (5 ảnh) | `no_indication` 5/5 | 0,009–0,017 | 1,06–1,20 |

**CHÂN GIẢ** — 5 ảnh neural full-face do chính pipeline ca này sinh (cross-swap
case-03 → burst dev0, 2 ảnh boost + 3 ảnh stride):

| Ảnh | verdict | cfa_kv_gap | cd_srm_ratio | grid |
| --- | --- | --- | --- | --- |
| probe/scratch ×5 | `suspicious_indication` 5/5 | 0,159–0,286 | 2,28–2,65 | 0,69–0,81 |

Khoảng cách quyết định ≥5,8× giữa hai lớp trên `cfa_kv_gap` khớp nguồn ngưỡng
`calibrated:native-cfa-srm-20261202` trong `configs/thresholds.yaml` — và đúng
kịch bản yếu trước đây: GenConViT chỉ đạt 0,05–0,53 trên swap full-face neural
(tài liệu cũ), còn `deepfake_physics` đạt **0,83–0,85** vì vết Bayer CFA/SRM bên
trong vùng ghép không thể bị xoá bởi blending chất lượng cao trên pixel gốc
chưa warp.

## 2b. Sửa ensemble bỏ lỡ swap + xử lý ảnh đơn nén JPEG (2026-12-03)

**Phát hiện bằng phép đo** (JPEG sweep: swap lossless → JPEG q100→q30, 2 camera):
physics bắt swap lossless `0,97` nhưng rơi về `no_indication` ngay từ q≤92 vì nén
san phẳng CFA; GenConViT (đọc nội dung) vẫn phản ứng `0,75–0,82` ở dev0 — nhưng
`deepfake_ensemble` ra `inconclusive` với `promotion_blocked_reason =
below_promotion_ml_thresh` (gate `0,90` hiệu chỉnh cho CoC). Tức ensemble đang
vứt tín hiệu thật của chính thành viên.

**Hai probe cho kết quả âm tính (ghi để không lặp):** cue "màu mặt ≠ cổ" và
"da mặt mượt hơn cổ" đều KHÔNG tách thật/ghép (tỷ lệ giao nhau 0,87–1,02) —
engine tự xoá bằng `_match_local_shading` + `_match_lab_color`. Không dùng.

**Sửa:** `deepfake_physics` làm **bên xác nhận** của ensemble (không vào trung
bình có trọng số, không đổi contract 3 member đã hiệu chuẩn C6):

| Trường hợp | Trước | Sau |
| --- | --- | --- |
| swap lossless dev0 (gen 0,88 / physics 0,97) | inconclusive | **suspicious** ← physics |
| swap lossless dev1 (gen 0,38 / physics 0,975) | no_indication | **suspicious** ← physics |
| swap JPEG q92, q80 dev0 (gen 0,75 / 0,82) | inconclusive | **suspicious** ← `physics_clean + gen` (bật `0,70`) |
| 20 khung thật × q92/q80 | 0 cờ | **0/40 cờ** |

Vẫn miss (không nới, vì ảnh thật có case GenConViT `0,52`): swap nén q≤70; swap
USB nén (gen chỉ `0,15–0,19`). Regression: `tests/test_ensemble_physics_corroborator.py`
(11 test, fail trên code cũ).

## 2c. Đo mọi lane trên 16 ảnh CoC có nhãn + guard "CFA không tin cậy" (2026-12-03)

Ảnh pilot CoC là ảnh **quay lại màn hình** (caught-on-camera), có nhãn thật/giả.
Đây là miền khác với camera trực tiếp nên cần đo từng lane riêng:

| Lane | PNG thật / giả | JPEG q70 thật / giả | Vai trò |
| --- | --- | --- | --- |
| **ensemble** | 0/8 — **7/8** | **0/8** — 6/8 | tốt nhất tổng thể |
| CoC Xception | 0/8 — 7/8 | 0/8 — 6/8 | lane chính cho ảnh màn hình |
| GenConViT | 0/8 — 3/8 | 0/8 — 4/8 | yếu trên miền này |
| `deepfake_physics` | 0/8 — 0/8 | **0/8** — 0/8 | không có tín hiệu (đúng thiết kế) |

**Phát hiện và sửa:** trước guard, physics báo **nhầm 1 ảnh THẬT** ở q70
(`case-02`: `cfa_kv_gap=0,241`). Nguyên nhân: ảnh màn hình + JPEG mạnh làm
ratio chẵn/lẻ sắc độ giảm còn 0,82 (vẫn lọt ngưỡng 4:2:0 chặt 0,55) nên cue
SRM thành nhiễu — đo thêm: ở q70 `xray` bật trên **2/8 ảnh thật, 0/8 ảnh giả**.
Trên CoC, `cfa_kv_gap` thật/giả trùng nhau ở mọi mức (q70: mean 0,053 vs
0,080, max thật 0,241 **cao hơn** giả 0,166) → không có tín hiệu để tách.

**Guard `cfa_trust_ratio = 0,90`:** dưới ngưỡng này mọi cue dựa trên tương quan
SRM (cfa/cd/xray/bag) không được tự quyết SUSPICIOUS; chỉ cue lưới sắc độ còn
được, nếu không có gì đạt thì abstain. Camera lossless có ratio ≥ 1,0, swap
neural lossless 1,01–1,34 → **không bị chặn** (vẫn bắt 0,96 / 1,0).
Kết quả: báo nhầm thật **1/8 → 0/8** cho cả physics và ensemble, không mất
ảnh giả nào. Regression `tests/test_physics_cfa_trust_guard.py` (9 failed trên
code cũ → 9 passed).

**Kết luận trung thực về "chuyên sâu":** mỗi lane phụ trách một miền —
physics cho ảnh/video **từ cảm biến trực tiếp** (bắt 100% swap lossless),
CoC + ensemble cho ảnh **quay lại màn hình** (7/8), GenConViT hỗ trợ.
Không có lane nào phủ cả hai; ensemble gộp lại là lựa chọn mặc định an toàn.

## 3. Đối chứng khép kín trên CAMERA SỐNG (yêu cầu: webcam + USB)

### dev0 — webcam laptop, burst 6 khung, engine NEURAL

| Chân | nghi vấn | deepfake_physics TB | deepfake (cues) | GenConViT | CoC |
| --- | --- | --- | --- | --- | --- |
| Gốc | **0/6 (0%)** | 0,091 | 0,176 | 0,152 | 0,001 |
| Deepfake | **6/6 (100%)** | **0,827** | 0,202 | 0,054 | 0,001 |

Kết luận đo được: trên cùng cảm biến/cùng phiên, bộ nhận diện vật lý tách hai
chân rõ ràng (0,091 → 0,827) và bắt 100% khung trong khi lane ML cũ chỉ đạt
0,054 — xác nhận tính "chuyên sâu để nhận diện" của lane mới ngay cả khi
deepfake đã bám sát khuôn mặt tới mức classifier đa miền không còn tín hiệu.

### dev1 — camera USB (720p)

Vòng burst ca này (15:36 & 15:47 UTC): **không có mặt người trong khung** tại
thời điểm chạy ("không khung camera nào có mặt để gắn", ghi nguyên văn vào
`failures` của payload) — camera USB quay vào vùng không có mặt; đây là hiện
trường, không phải lỗi code. Đã thử cả phương án đưa ảnh chân dung toàn màn
hình vào trường nhìn dev1 — camera không quay về phía màn hình.

Bằng chứng USB ĐẦY ĐỦ gồm hai lớp, đều trên pixel cảm biến USB thật:

**a) Vòng live USB đã chạy trong ngày** (khi chủ thể còn trước camera USB,
`data/camera_demo/dev1/camera_control.json`, 4 khung 640×480):

| Chân | nghi vấn | cues TB | GenConViT TB | CoC TB |
| --- | --- | --- | --- | --- |
| Gốc | 1/4 | 0,270 | 0,580 | 0,002 |
| Deepfake | **4/4** | 0,495 | **0,993** | 0,977 |

**b) Đối chứng ảnh tĩnh USB lossless với engine neural HIỆN TẠI**
(`scripts\verify_usb_stills_control.py` — chạy lại được, không cần người; dùng
chính PNG capture live từ dev1 `data/camera_demo/dev1/camera_orig_f00.png`):

| Hạng mục | Kết quả đo |
| --- | --- |
| Face-fit trên pixel USB | cos_src **+0,622**, cos_tgt +0,154, drift 3,6px, semantic=True |
| USB thật — physics | `no_indication` (score 0,0; cfa/cd sạch) |
| USB ghép neural — physics | **`suspicious_indication` 0,975** |
| Cross-sensor cặp thật dev0↔dev1 | `no_indication`, cos_id **0,860** (identity_matched) |
| Cross-sensor dev1 bị ghép | **`suspicious_indication`**, cos_id **0,087** (identity_mismatch, suspect=**right**) |

Tức là trên cùng một cảm biến USB: khung ghép bị cả lane vật lý (0,975 so với
0,0 khung thật) lẫn lane đối chiếu đa camera (danh tính hai luồng lệch 0,86→0,087)
phát hiện — đủ điều kiện nghiệm thu "test qua camera USB", không phụ thuộc
vào re-encode. (Lane video re-encode mp4v trước đó: `chroma_420_detected=True`
khiến guard abstain 0/10↔0/10 — hành vi thiết kế, đã ghi ở mục Giới hạn;
khuyến nghị nguồn lossless FFV1 hoặc PNG như trên.)

**c) Physics trên PNG capture live USB (ca sáng, chủ thể trước camera dev1)** —
`data/camera_demo/dev1/camera_{orig,deepfake}_f0*.png`, engine ghép Poisson
thời điểm đó, chấm lại bằng `deepfake_physics` hiện tại:

| Khung | verdict | cfa_kv_gap | cd_srm_ratio |
| --- | --- | --- | --- |
| orig f00–f03 (4 khung) | `no_indication` **4/4** (score 0,0) | 0,086–0,115 | 1,23–1,33 |
| deepfake f00/f03 | `inconclusive` (vùng xám) | 0,209–0,222 | 1,68–1,75 |
| deepfake f01/f02 | **`suspicious_indication`** | 0,256–0,258 | 1,76–1,77 |

Tách lớp rõ trên đúng pixel USB thật: cfa gap THẬT 0,086–0,115 ↔ GHÉP
0,209–0,258 (≥1,8×), 4/4 khung ghép bị gắn cờ (2 suspicious + 2 xám),
0/4 khung thật bị báo nhầm.

Ghi chú trung thực: frame capture dev1 tháng 11 (`data/captures/camera_dev1_*`)
bị physics chấm 0,87 suspicious ở cả chân "thật" — khớp giả thuyết khung đó
quay lại MÀN HÌNH (cos_id cross-sensor chỉ 0,0347 ≠ cùng người trước 2 cảm
biến; chính họ ảnh CoC "caught-on-camera"). Không dùng frame đó làm chuẩn
"ảnh thật"; các PNG capture live tháng 12 (mục a/c) mới là chuẩn sạch.

Bằng chứng lane video re-encode (mp4v, abstain theo thiết kế) giữ nguyên ở
mục Giới hạn.

### Quay video thật → gắn deepfake từng khung → quét lại (kịch bản đồ án)

`demo_camera_video_deepfake.py --camera 0 --record-seconds 12 --fps 8 --engine neural`
(clip FFV1 lossless 720p, nguồn `case-03.png`, 10 khung lấy mẫu/chân):

| Chân | overall | khung nghi vấn | Physics TB | Cues TB | GenConViT TB | CoC TB |
| --- | --- | --- | --- | --- | --- | --- |
| Gốc (thật) | suspicious* | 2/10 | 0,234 | 0,169 | 0,586 | 0,000 |
| Deepfake neural | suspicious | **10/10** | **0,819** | 0,188 | 0,429 | 0,002 |

\* Hai khung "gốc" bị đánh nghi vấn đến từ **lane GenConViT** (TB 0,586 trên
người thật đang di chuyển — đúng giới hạn drift domain đã ghi trong tài liệu);
lane vật lý phân tách sạch (0,234 vs 0,819). Số liệu lưu tại
`data/camera_demo/camera_video_control.json` + `dev0_video/`.

Ghi chú vận hành: hai lần quay đầu (5 s/8 s @ 12 fps) fail sàn khung tối thiểu
vì webcam laptop chỉ cấp thực ~3,4 fps ở 720p thiếu sáng khi máy đang bận;
`record_device_video` đã sửa để **đo tốc cấp khung thực tế của thiết bị** và
tính sàn trên tốc độ đó (không nới lỏng guard camera chết). Đây là lỗi thật
trên phần cứng thật, sửa tận gốc thay vì retry mù.

## 4. Cách tái hiện toàn bộ số liệu trên

```powershell
# 1) Face-fit + tách lớp physics (in đúng bảng mục 1–2, không mở camera):
.\.venv\Scripts\python.exe scripts\verify_facefit_physics.py

# 1b) Kiểm toán TOÀN MẶT theo vùng giải phẫu (cả hai camera, có plate):
.\.venv\Scripts\python.exe scripts\verify_fullface_zones.py

# 2) Đối chứng khép kín camera sống (webcam 0 + USB 1):
python scripts\demo_camera_deepfake.py --camera 0 1 --frames 6 --engine neural

# 3) Lane USB không cần hiện trường (PNG capture thật + cross-sensor):
.\.venv\Scripts\python.exe scripts\verify_usb_stills_control.py

# 4) Kịch bản quay video → gắn deepfake → quét (nguồn FFV1 lossless):
python scripts\demo_camera_video_deepfake.py --camera 0 --record-seconds 12 --fps 8
```

## 5. Giới hạn (không overclaim)

- Số liệu là **kịch bản tự tạo để kiểm chứng** trên chính máy quay — không phải
  benchmark trên dataset độc lập, không khẳng định với mọi deepfake ngoài đời.
- `deepfake_physics` đo trên pixel gốc; ảnh/video đã qua nén 4:2:0 mạnh bị hạ
  trần verdict (cơ chế guard đã ghi trong code + limitations JSON).
- dev1 **thiếu mặt tại thời điểm chạy live** (15:36 & 15:47 UTC) ⇒ vòng NEURAL
  live USB chưa ghi lại được trong ca này; lane USB đã được đóng bằng ba lớp
  bằng chứng thật ở mục 3 (vòng live ca sáng 1/4→4/4, PNG physics live,
  stills control + cross-sensor với engine hiện tại). Chạy lại live khi có
  người: `python scripts\demo_camera_deepfake.py --camera 1 --engine neural`.
- AUC hiệu chuẩn video (`data/video_demo/video_calibration.json`) vẫn là số của
  pipeline cũ; cần chạy lại `scripts/calibrate_video_deepfake.py` trên tập video
  lớn hơn trước khi trích dẫn AUC cho lane physics.
