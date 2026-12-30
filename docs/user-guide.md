# Hướng dẫn sử dụng — ImageGuard Forensics

[Cài đặt](../README.md#chạy-thử) · [Thực hành với ảnh mẫu](first-analysis.md) · [Khắc phục sự cố](troubleshooting.md)

## Chạy app

**Khuyến nghị (source):**

```powershell
.\run_app.bat
# hoặc
.\.venv\Scripts\python.exe -m imageguard        # GUI mặc định
.\.venv\Scripts\python.exe -m imageguard gui    # tường minh
```

**Bản đóng gói (`dist/ImageGuard/ImageGuard.exe`):** bản build
PyInstaller 6.22.3 + Python 3.13.12 đã được verify 2026-11-16 — mở GUI,
nạp ảnh và chạy trọn luồng phân tích với verdict đúng. Chi tiết QA trong
[`docs/packaging.md`](packaging.md). Nếu gặp lỗi import `QtWidgets` trên
máy khác, quay lại cách chạy từ source ở trên.

Mốc QA của bản đóng gói là bằng chứng cho bản được kiểm tra tại thời điểm đó.
Các sửa lỗi mới cần bản build và QA tương ứng; khi chưa có receipt cho bản
mới, dùng source hiện tại thay vì mặc định executable cũ đã chứa các sửa lỗi này.

## Phân tích qua CLI (báo cáo JSON)

Ví dụ dưới dùng bảng ghép minh họa trong repo. Chạy tại thư mục gốc và thay `$anh` bằng tệp riêng khi phân tích một trường hợp thực tế.

```powershell
$anh = ".\docs\report\figures\chuyen_sau\03_so_khop_diem_va_khoi.png"
.\.venv\Scripts\python.exe -m imageguard analyze $anh --methods keypoint,block --fusion-policy any --no-persist
```

Mã thoát 0 cho biết lệnh tạo được báo cáo, kể cả khi có dấu hiệu nghi vấn. Mã 1 đi kèm đối tượng lỗi, ví dụ đường dẫn không tồn tại. Mã 2 thường chỉ ra tham số hoặc cấu hình không hợp lệ. Xem [cách xử lý JSON nhiều dòng](first-analysis.md) và [quy tắc so sánh hai lần chạy](forensic-report-schema.md#ổn-định-giữa-các-lần-chạy).

Nếu đã huấn luyện mô hình DIP theo [giao thức Deepfake](deepfake-evaluation.md),
thêm `--methods deepfake --deepfake-model <model.json> --config <thresholds.yaml>`.
Model phải khớp bộ trích đặc trưng và cấu hình đã dùng khi fit. Không có model
đi kèm repo; tùy chọn này không tải model từ Internet.

## Quy trình phân tích

1. **Mở ảnh hoặc Chụp từ Camera…** — kéo-thả vào canvas, dùng nút "Mở ảnh…", hoặc nút **"Chụp từ Camera…"** (`CameraCaptureDialog`) để thu khung hình thô từ Webcam máy tính (`index 0`), Camera USB ngoài (`index 1..5`), hoặc Camera IP/IoT (`HTTP Snapshot URL`). Định dạng ảnh mở: JPEG,
   PNG, BMP, TIFF, WebP (≤100MB, ≤80MP, cạnh ≥64px — ảnh quá lớn/corrupt
   báo lỗi thân thiện, không crash).
2. **Xem preview + metadata** — kích thước, định dạng, dung lượng, EXIF.
   Preview và phân tích dùng chung giới hạn đọc ảnh.
   Nếu app đọc được ảnh có nội dung khác preview, app dừng trước khi chạy
   detector và không lưu lượt đó. Mở lại ảnh rồi phân tích.
3. **Chọn phương pháp.** Rê chuột lên một ô chọn để đọc công dụng. Mở tab
   **Cài đặt** và bấm **Lưu lựa chọn** để đặt phương pháp bật sẵn khi mở ứng dụng.
   - *Tìm vùng sao chép theo điểm mốc* dùng SIFT/ORB để tìm vùng nhân đôi trong cùng ảnh.
   - *Tìm vùng sao chép theo khối* đối chiếu các khối ảnh bằng DCT.
   - *ELA / EXIF / JPEG Ghost*: *ELA* quét nén đa chất lượng (tự tách thêm tín hiệu *JPEG Ghost* khi có khác biệt chất lượng cục bộ) — chỉ áp dụng với JPEG; *EXIF Audit* kiểm tra cả bất thường bảng lượng tử `DQT`, sai lệch ảnh thu nhỏ `EXIF thumbnail` và marker `C2PA/JUMBF` (chú thích rõ giới hạn không xác thực chữ ký số).
   - *Tùy chọn xác nhận chéo & Công cụ trực quan (Tab Phân tích)*:
     - **Kiểm tra chéo vùng sao chép** (`--fusion-policy corroborated`) đối chiếu cảnh báo từ phép dò theo điểm mốc với các phương pháp khác.
     - **Rèm so sánh**: thanh kéo `0..100%` chia đôi ảnh gốc và lớp phủ overlay để đối chiếu biên vùng chỉnh sửa.
     - **Colorbar TruFor**: tự hiển thị thang màu `COLORMAP_JET [0,00 .. 1,00]` khi xem heatmap xác suất của `splicing_trufor`.
     - **Quét thư mục…**: mở hộp thoại quét hàng loạt tối đa 200 ảnh trong thư mục, hỗ trợ hủy giữa chừng và xuất bảng tổng hợp `JSON`/`CSV`.
   - *So nhiễu giữa các vùng*, *Kiểm tra kết cấu ảnh*, *Tìm dấu hiệu cắt ghép* và *Kiểm tra viền và chi tiết khuôn mặt* cung cấp tín hiệu bổ trợ (`AUX_METHODS`).
   - *Dò giả mạo khuôn mặt bằng AI* (GenConViT, `deepfake_ml`, tùy chọn, cần tải model theo
     `docs/third-party-models.md`): classifier học sâu chấm crop khuôn mặt, có thể
     trả *Có dấu hiệu đáng ngờ* khi điểm vượt ngưỡng. Ảnh không có mặt → không áp dụng.
     Chỉ dùng phi thương mại (licence weights CC BY-NC 4.0).
   - *Tìm dấu vết hòa trộn khuôn mặt* (`deepfake_sbi`, tùy chọn) dùng bộ dò do đồ án
     train trên ảnh thật theo Self-Blended Images (CVPR 2022) -
     `scripts/train_sbi_detector.py`.
     Cần YuNet + 2DFAN-4; thiếu model hoặc thiếu mặt → *Không áp dụng*. Chọn
     tick để chạy; chỉ dùng phi thương mại (train trên CelebA-HQ).
   - *Dò giả mạo trên hình nén* (Effort, `deepfake_effort`,
     tự bật khi ảnh/video có mặt và đã cài `models/deepfake_effort_clip_l14.onnx`):
     detector ICML 2025 Spotlight chuyên trị video nén 4:2:0 và ảnh nén mạng xã hội
     (JPEG Q85/Q75/Q60), tự sinh mặt nạ khoanh vùng giải phẫu BiSeNet-19 và bản đồ
     nhiệt INFERNO (chỉ dùng nghiên cứu/học thuật phi thương mại — xem `docs/third-party-models.md`).
 Mặc định tab Phân tích chạy Copy-Move keypoint + Block DCT + ELA. Mở ảnh đơn có khuôn mặt (YuNet) tự bật Physics CFA/SRM, GenConViT, CoC Xception, Effort CLIP ViT-L/14 (nếu có model) và ensemble. Khi chụp từ Camera hoặc bấm *Chế độ Camera / AI*, hệ thống bật thêm TruFor (`splicing_trufor`), Deepfake SBI (`deepfake_sbi`), nhiễu cục bộ, phổ, splicing cues, và các detector deepfake đó — Copy-Move, TruFor và deepfake ML đều có thể trả *Có dấu hiệu nghi vấn*.
4. **Phân tích** — thanh progress theo stage; nút "Hủy" dừng mềm giữa
   stages (cooperative cancel).
5. **Đọc kết quả** —
   - Banner verdict 3 trạng thái chính: *Có dấu hiệu nghi vấn* (cam),
     *Không thấy dấu hiệu* (xám), *Không đủ bằng chứng* (vàng trung tính).
   - Cards từng method: verdict + thời gian chạy (ms) + score + định nghĩa score + chỉ số evidence + limitations.
   - **Công cụ hỗ trợ thuyết trình & kiểm thử ngay trên GUI:**
     - Bấm **Chọn ảnh mẫu…** rồi chọn một hình xem trước. Ứng dụng mở ảnh và bật nhóm phương pháp phù hợp với mẫu.
     - *Tạo kịch bản ảnh mẫu…*: sinh nhanh **6 kịch bản** tổng hợp (`Copy-Move`, `Splicing`, `Deepfake / AI`, `Ảnh đối chứng sạch`, `Copy-Move trên ảnh thật`, `Face-Swap đối chứng`) và tự động chọn nhóm method phù hợp.
     - Các nút chọn nhanh gồm *Dùng thiết lập đã lưu*, *Chế độ Camera / AI* và *Tất cả*. Nút *Đưa sang Tăng cường / Siêu phân giải →* chuyển ảnh gốc sang tab Tăng cường.
   - Dropdown overlay: mask đỏ / heatmap trên ảnh gốc (`TruFor` giữ thang xác suất `[0, 1]`), plus mặt nạ hợp nhất **`Union` / `Intersection`** (`fuse_masks`) tự tạo khi ≥ 2 bộ dò cùng xuất mask (zoom: lăn chuột, pan: kéo).
   - Kết quả là *dấu hiệu*, không phải kết luận; câu lưu ý nằm trong báo cáo xuất ra.
   - **Xuất Markdown & JSON:** sau khi có báo cáo, nút *Xuất báo cáo (Markdown)* lưu file `.md` (`ReportService.export_markdown`) và nút *Xuất báo cáo (JSON)…* lưu `report.json` sạch (`ReportService.export_json`): disclaimer, metadata ảnh, hash ngưỡng, bảng từng method — không xác suất “ảnh giả”.
6. **Lịch sử** dùng để tìm lại các lượt phân tích ảnh đã lưu. Nhập một phần tên
   ảnh, chọn kết quả hoặc khoảng thời gian rồi bấm **Tìm**. Chọn một dòng để
   **Xem chi tiết**, xuất báo cáo hoặc xóa lượt đã lưu cùng tệp bằng chứng đi kèm.
7. **Thống kê** tổng hợp số lượt và tỷ lệ từng nhóm kết quả trong khoảng đang xem.
   Bấm **Xem lượt** ở một nhóm để mở đúng danh sách trong **Lịch sử**. Dùng luồng
   này để xem lại các lượt có dấu hiệu hoặc cần thêm bằng chứng.

Nếu lưu lịch sử/artifact thất bại, kết quả tính toán vẫn được trả về kèm
cảnh báo trong limitations, nhưng lượt lưu chưa hoàn tất được thu hồi.
Nếu cảnh báo ghi cleanup không hoàn tất hoặc cần `recovery`, giữ mã báo cáo
được nêu để kiểm tra và phục hồi trước khi tin vào lịch sử hay bản xuất còn sót.

Nhánh Deepfake/AI chỉ bật chế độ hai camera khi ảnh PNG có khai báo bố cục
thu nhận hợp lệ; ảnh panorama hoặc webcam góc rộng vẫn là ảnh đơn. Ranh giới
camera được lưu đúng kể cả khi hai ảnh có chiều rộng khác nhau. ROI đủ kích
thước, tương phản và nền đối chiếu được ưu tiên. Khi thiếu mặt hoặc thiếu
điều kiện đo, phương pháp hiện *Không đủ bằng chứng*, lý do và không cấp
điểm. Các số đo vùng trung tâm không có mặt chỉ phục vụ minh họa.
GenConViT và CoC bỏ qua ảnh ghép hai camera, kể cả khi được chọn qua preset.
Dùng *Kiểm tra viền và chi tiết khuôn mặt* cho tín hiệu hai camera hoặc phân tích từng
ảnh riêng nếu cần chạy các model ONNX.

Với ảnh tải lên, bật *Kiểm tra viền và chi tiết khuôn mặt* hoặc chọn *Chế độ Camera / AI*.
Khi bật **Tự thêm phương pháp kiểm tra khuôn mặt** trong Cài đặt, ứng dụng
có thể tự chọn thêm bộ dò vùng mặt khi mở ảnh. Nút *Dùng thiết lập đã lưu* áp dụng
các phương pháp bạn đã chọn trong Cài đặt. Nhóm mặc định ban đầu của ứng dụng và
CLI gồm hai phép dò sao chép và kiểm tra nén JPEG. Dòng `Deepfake:` dưới kết quả tổng
cho biết đã sàng lọc, chỉ có kết quả một phần hay chưa sàng lọc. Khi một
detector đang bật trong ensemble không có điểm, dòng này không báo đã sàng
lọc đầy đủ, ngay cả khi ensemble đủ thành viên để ra verdict. Nếu chọn cả
model riêng lẫn ensemble, kết quả ONNX được dùng lại trong cùng lần phân tích.
Điểm chỉ số trên thang 0–1 không phải xác suất ảnh giả. `NO_INDICATION` cũng
không chứng minh ảnh thật. Muốn đo chất lượng trên dữ liệu có nhãn, dùng
[hướng dẫn đánh giá Deepfake](deepfake-evaluation.md).

Để dùng mô hình đã học, bấm *Chọn mô hình vùng mặt…* trong nhóm Phương pháp và
chọn tệp JSON đã huấn luyện. Chọn hợp lệ sẽ bật *Kiểm tra viền và chi tiết khuôn mặt*
và xóa kết quả cũ để tránh lẫn mô hình. File không hợp lệ giữ lựa chọn trước và
báo lý do. *Dùng bộ dò vùng mặt có sẵn* khôi phục bộ dò ban đầu. Khi chạy, GUI khóa
việc đổi model; nếu file bị sửa sau khi chọn, cần chọn lại. Card kết quả ghi
rõ nhánh learned, chỉ số chưa hiệu chuẩn và nhắc nếu ảnh thuộc dữ liệu dev.
Ảnh không đủ điều kiện vẫn không có score; heatmap không phải mask của
classifier. Mô hình chỉ áp dụng ở tab Phân tích, chưa thay nhánh preview
camera hoặc hỗ trợ ảnh ghép hai camera.

Trong hộp thoại camera, webcam mặc định chụp 5 khung. Ảnh xem trước và khung
vừa chụp hiện các trụ cột khám phá trên khung gốc. Điểm đứng yên hiện khi bước
phân tích burst định vị được vùng mặt. Bấm *Dùng khung này để phân tích* để đưa
PNG sang tab Phân tích. Ô *Chụp 5 khung trong vài giây* chỉ dùng cho một webcam
hoặc một camera USB. Trên tab Phân tích, *Lưu khung này làm mốc cùng phiên* chuẩn hoá khung
hiện tại thành PNG lossless dưới `data/session_ref/`, không copy EXIF/GPS. Mốc
có hiệu lực 8 giờ và chỉ được dùng khi sha256 còn khớp sidecar; sidecar chỉ
giữ hash nguồn/hash bản chuẩn hoá và lifetime, không lưu basename hay đường dẫn
nguồn. Mốc hết hạn hoặc bị sửa sẽ không tham gia phân tích. Mốc và burst không cộng vào điểm không gian. Burst chỉ mô tả mức chuyển động;
mặt đứng yên không làm tăng nghi vấn Deepfake. Mốc có thể tạo cờ chênh lệch
riêng, chỉ dùng ảnh đơn; ảnh ghép hai camera không được lưu làm mốc mặt.
Công cụ không nhận diện danh tính và không kết luận ảnh giả.

## Tab Tăng cường (xem, không phân tích)

Tab "Tăng cường" có sáu operator cổ điển — *Unsharp mask*, *CLAHE*,
*Non-local means*, *Siêu phân giải cổ điển (Bicubic + IBP)* (`super_res`),
*Hiệu chuẩn Cảm biến & Khớp màu Camera* (`cam_calibrate`: cân bằng ánh sáng cục bộ /
khớp histogram song song 2 camera) và *Khử nhiễu & Làm nét Miền tần số (FFT)* (`freq_sharpen`:
lọc trung vị kết hợp khuếch đại cao tần Butterworth trên kênh độ chói) — và lựa chọn tùy chọn
*NAFNet (AI)* để xem thử hiệu ứng
trên ảnh (hỗ trợ cả mở file và nút *"Chụp từ Camera…"*). Tab này **không phân
tích**, không gọi `AnalysisService`, không ghi lịch sử hay database, và
không kết luận điều gì về ảnh. Khi dùng ảnh từ camera, luôn chạy phân tích
Deepfake/Forensics trên khung hình gốc từ cảm biến trước khi dùng *Siêu phân giải*
cho mục đích quan sát.

- **NAFNet (AI)**: không có tham số chỉnh trong tab; chọn nó sẽ hiện banner
  cảnh báo AI riêng. Extra tùy chọn trong `pyproject.toml` tên **`lama`**
  (dùng chung cho mọi suy luận ONNX model-forge, gồm NAFNet) — cài bằng
  `pip install -e ".[lama]"` để kéo **onnxruntime**; không bắt buộc cho
  copy-move/ELA. Cung cấp riêng file
  `models/deblurring_nafnet_2025may.onnx` — với bản exe đóng gói thì đặt
  thư mục `models/` cạnh `ImageGuard.exe` (và build bằng `.[dev,lama]`,
  xem [`docs/packaging.md`](packaging.md)). Ứng dụng kiểm tra kích thước
  91.736.251 byte và SHA-256
  `07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587`
  trước khi nạp; thiếu/sai weight sẽ báo lỗi. Chạy CPU, xử lý trên canvas
  có cạnh tối thiểu 512px và cạnh dài tối đa 1024px, rồi trả bản xem về
  kích thước ban đầu. Đây không phải model phát hiện giả mạo.
- **Thanh trộn**: 0 = ảnh gốc, 100 = ảnh tăng cường. Thanh chỉ đổi hiển thị
  (pixmap), không ghi pixel và không chạy lại operator.
- **Xuất**: chọn đích PNG, hệ thống ghi thêm một file `.json` kế bên
  (cùng tên) ghi `parent_sha256`, `derived_sha256`, `method`, `params`,
  `model_sha256` (null với operator cổ điển, hash weight với NAFNet) và
  `created_utc`. Hộp thoại thành công hiển thị cả PNG và JSON. File gốc không bao giờ bị ghi đè;
  đích trùng file gốc bị từ chối, đích đã tồn tại phải xác nhận ghi đè.
- Nếu ghi JSON thất bại sau khi ghi PNG, ứng dụng phục hồi PNG trước đó
  hoặc xóa PNG vừa tạo nếu trước đó chưa có. Nếu phục hồi thất bại hoặc
  phát hiện file đích đã bị thay đổi, lỗi `recovery required` chỉ rõ bản
  sao `.enhance-*.bak` và SHA-256 cũ (nếu có). Giữ bản sao này, ngừng ghi
  vào cùng đích và đối chiếu hash trước khi phục hồi thủ công; cặp xuất
  đang lỗi chưa đủ điều kiện sử dụng. Đừng phân tích bản xem như ảnh gốc.
  Các lượt xuất trong cùng tiến trình được tuần tự hóa. Các tiến trình
  khác phải chọn đích riêng. Cơ chế này xử lý lỗi ghi thông thường;
  không bảo đảm phục hồi khi tiến trình bị dừng hoặc máy mất điện giữa hai lần ghi.
- Tab này không khôi phục dấu vết camera và không phục hồi ảnh về trạng
  thái gốc.

## Đọc verdict đúng cách

- *Có dấu hiệu nghi vấn* ≠ "ảnh giả" — nghĩa là ≥1 detector tìm thấy
  bằng chứng copy-move có cấu trúc; nên kiểm tra mask/overlay thủ công.
- *Không thấy dấu hiệu* ≠ "ảnh thật" — method có thể miss (resize mạnh,
  vùng nhỏ, texture kém).
- *Không đủ bằng chứng* = method không kết luận được (ít texture, lỗi
  một phần, tín hiệu mâu thuẫn) — đây là câu trả lời hợp lệ, không phải lỗi.

## Evaluation qua CLI

```bash
python -m imageguard eval --dataset synth --root data/synth_eval \
    --split dev --methods keypoint,block
```

Tên method không có trong registry (ví dụ gõ nhầm) in một dòng lỗi ra stderr và thoát mã `2` — không in traceback.

Report JSON/CSV vào `reports/` kèm experiment_id, seed, config hash.

## Ingest ảnh từ thư mục

Quét một lần hoặc theo dõi liên tục một thư mục ảnh tĩnh:

```bash
python -m imageguard ingest once <dir>
python -m imageguard ingest watch <dir>
```

Thêm `--config <file>` sau `<dir>` để dùng cấu hình riêng. Cấu hình và log
mặc định nằm trong `data/`, thư mục đã được gitignore. `enhance_sibling` mặc
định tắt. Khi bật, ingest ghi thêm `<tên>.view.png` để xem, không phân tích
file đó và không đổi file gốc.

Mỗi lần quét in một dòng tổng kết đúng dạng:

```text
ingest once: analyzed=1 errors=0 skipped_duplicate=0 deferred=2
```

`max_pending` (khóa cấp cao nhất trong file YAML của ingest, số nguyên dương,
mặc định `1`) giới hạn số file **mỗi lần quét** gửi vào phân tích. File vượt
hạn mức bị **deferred**: vẫn nằm trên đĩa và có dòng custody `deferred`, nhưng
**chưa được phân tích, chưa được decode hay kiểm tra hợp lệ** — mới chỉ qua
kiểm tra magic bytes và độ ổn định của file. Vì vậy `errors=0` cùng
`deferred>0` **không** có nghĩa mọi file trong thư mục đều hợp lệ: một file
hỏng nằm trong nhóm deferred chỉ làm tăng `errors` khi lần quét sau thực sự
gửi nó đi phân tích. `deferred` chỉ đếm số file **mới** bị đánh dấu trong lần
quét đó; file đã bị đánh dấu từ lần trước không được đếm lại dù vẫn đang chờ.

Để xử lý phần còn lại, chạy lại `ingest once <dir>` (file từng bị deferred
được xếp trước ở lần quét kế tiếp) hoặc tăng `max_pending` trong file cấu hình
ingest; `ingest watch` lặp lại hạn mức đó ở mỗi lần quét.

## Kiểm chứng camera thật

`PYTHONPATH=src python scripts/validate_camera_burst.py --device 0` chạy một live negative control và một frozen positive control trong thư mục tạm tự xoá. Output chỉ là JSON số/digest, không lưu ảnh hoặc database; kết quả dùng để kiểm tra pipeline, không phải accuracy cohort.

## Gắn mặt Deepfake vào Meet (Virtual Camera)

Mở **Phòng trình diễn trực tiếp** (`Ctrl+Shift+D`) → chọn **Khuôn mặt nguồn** →
tick **Gắn Deepfake trực tiếp lên khung Camera** + **Phát lên Virtual Camera cho
Meet** → bấm **Bật Deepfake Camera cho Meet**. Trong Google Meet/Zoom, chọn camera
**OBS Virtual Camera**.

- Trên Windows, ô **Camera chính** dùng danh sách DirectShow khi có
  `cv2-enumerate-cameras`. Khi đã cài driver OBS, danh sách có thể gồm
  **Integrated Webcam**, **USB Camera** và **OBS Virtual Camera**.
  Để **xem đầu vào OBS**, bật Virtual Camera trong ứng dụng OBS, chọn
  **OBS Virtual Camera** trong Studio rồi bấm **F8**. Nếu Studio đang
  phát, chọn đầu vào này trước để nhả thiết bị rồi mới bật phát trong OBS.
  Studio chặn việc phát ngược vào cùng camera ảo. **Camera phụ** dành
  cho phép đối chiếu giữa hai camera vật lý.
- Để đổi giữa camera laptop và USB, chọn đúng tên ở ô camera chính của Studio
  (bản cũ ghi **Thiết bị Camera**). Số thứ tự có thể đổi sau khi rút cáp.
  Giữ Meet ở **OBS Virtual Camera**.
  Khi đang xem, Studio nhả thiết bị cũ rồi mở lựa chọn cuối. Hình có thể ngắt
  trong lúc chuyển. Bấm **Hủy chuyển camera** hoặc F8 để hủy khi đang chờ.
  Khi đang dừng, việc chọn tên chỉ đổi thiết bị, cần bấm mở camera để bắt đầu.
  Nếu mới cắm USB hoặc tên thiết bị thay đổi, dừng camera, bấm **Dò thiết bị**
  rồi chọn lại đúng tên. Tránh chọn đầu ra OBS làm đầu vào của Studio.
- Để thử cục bộ, chỉ bật **Gắn Deepfake trực tiếp lên khung Camera** và giữ
  **Phát lên Virtual Camera cho Meet** tắt. Nếu có tệp `web_portrait_vn_01.png`
  trong `data/demo_output/sources/`, danh sách hiển thị **Nam Việt Nam · Ảnh AI (VN 01)**.
  Bộ ảnh AI hư cấu gồm VN 01, VN 02, VN 03, VN 04, KR 01 và JP 01 nếu đủ tệp.
  Các ảnh trong thư mục con `legacy/` không hiện trong danh sách.
  Dùng **Chọn ảnh nguồn…** để mở lại một ảnh cũ khi cần so sánh.
  Ảnh nguồn rõ hai mắt, không kính và chụp thẳng giúp hạn chế chồng gọng kính.
- Lần đầu bật gắn mặt, ảnh camera vẫn chạy trong lúc ứng dụng chuẩn bị mô hình.
  Khi chuẩn bị xong, ứng dụng lấy khung webcam mới để bắt đầu ghép. Bạn có thể
  tắt gắn mặt hoặc đóng phòng trình diễn ngay trong lúc chờ.
- Khi chọn **CUDA bắt buộc**, tiến trình trực tiếp dùng CUDA Graphs cho
  HyperSwap 1C nếu có hỗ trợ. Lần mở đầu có thể lâu hơn. Nếu phát lại trên
  GPU thất bại, Studio tạo phiên CUDA thông thường. Khi CUDA không còn
  dùng được, Studio báo lỗi. Có thể đặt `IMAGEGUARD_LIVE_CUDA_GRAPH=0`
  cho lần khởi chạy tiếp theo để so sánh. Các lựa chọn Auto và TensorRT
  không dùng tối ưu này.
- **Dừng Camera** xóa ngay ảnh xem trước và thông tin của khung cuối.
  Ô xem trước hiện **Camera đã tắt.** sau khi thiết bị được nhả.
- Nếu Studio báo **Camera trả ảnh đen**, hãy kiểm tra nắp che và ánh sáng.
  Studio bỏ qua các khung đen khi đếm FPS và dò mặt. Khi mất tín hiệu kéo dài,
  OBS hiện bảng chờ và nút **Kiểm tra Deepfake bằng model** tạm khóa.
  Giữ camera đang mở. Studio tự nhận lại hình khi có tín hiệu và chỉ gửi
  ảnh ghép sau khi đã căn lại khuôn mặt.
- Khi đối chiếu hai camera, một lần tối thoáng qua sẽ ẩn kết quả đối chiếu.
  Ứng dụng có thể dùng lại phần mặt đã sinh nếu hình trở lại trong chưa đầy
  150 ms và có dưới ba khung đen liên tiếp trên thiết bị đó.
- FPS trong phòng trình diễn tính theo khung camera mới đã xử lý. Luồng OBS tiếp
  tục phát khi thu nhỏ cửa sổ. Khi chưa ghép được mặt vào khung hiện tại, preview
  vẫn hiển thị camera trực tiếp và OBS hiển thị khung chờ. Nếu detector chỉ trễ
  tạm thời ≤250ms, OBS giữ nguyên khung đã ghép gần nhất thay vì chớp bảng chờ;
  khi guard (kính/hồ sơ/khung) buộc dừng lâu hơn, OBS trở về bảng chờ. Preview
  cập nhật theo từng khung đã xử lý bất kể cửa sổ Live có đang giữ focus hay không
  (mặc định không throttle để tránh giật; chỉ bật lại bằng
  `IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS` > 0). Khi chỉ xem mặt ghép tại Studio,
  ảnh xem trước tính theo tỷ lệ hiển thị của màn hình. Ví dụ ở mức 125%,
  vùng xem rộng 1056 điểm có thể hiển thị đủ 1280 điểm ảnh của webcam.
  Khi phát camera ảo và máy
  chịu tải nặng, ảnh xem trước có thể thu về 640×360. OBS vẫn nhận 1280×720.
- Khi bạn đưa ngón tay qua môi, Studio bám theo từng ngón và lấy hình tay
  từ khung camera hiện tại. Khi ngón di chuyển nhanh và bộ bám mất dấu,
  Studio kiểm tra lại hình chóp ngón trên hai khung. Nếu có nhiều vị trí
  giống nhau hoặc hình quá mờ, Studio dựa vào các khớp còn bám được.
  Khi thấy rõ cả hai mép đầu ngón, Studio thu gọn vùng phủ để tránh lộ
  viền môi cũ. Chuyển động nhanh trong ánh sáng yếu vẫn có thể nhòe
  ngay từ camera.
- Khi tay che ít nhất 35% hộp mặt, mô hình tạm dừng và tự chạy lại sau tối
  đa 0,8 giây.
- Luồng ghép nhanh theo dõi mí mắt, hướng nhìn và khẩu hình giữa các lần sinh
  mặt. Khi quan sát được góc quay rõ, ứng dụng dùng lưới mặt có chiều sâu để
  căn ảnh ghép. Khi bộ dò 3D đang hoạt động, Studio chờ lần khớp thành công
  đầu tiên sau khi đổi nguồn. Nếu kết quả mới thiếu lưới, chiều sâu hoặc
  dữ liệu khớp trên mặt sinh, Studio tiếp tục căn mặt đã khớp theo chuyển
  động hiện tại. Theo mặc định, khi chưa nhận lại kết quả hợp lệ sau
  250 ms tính từ lần tạo mặt đang dùng, Studio tạm dừng ghép. Khi tay
  che mặt, ứng dụng có thể dùng ảnh đó lâu hơn, tối đa một giây.
  Với v1, khi hai bộ dò đồng ý về vị trí mắt và mũi, Studio dùng
  thời điểm thu hình để ổn định vị trí mốc, có tính đến góc và khoảng
  cách giữa hai mắt. Khi bạn nghiêng đầu hoặc tiến gần camera,
  vùng cắt đi theo tư thế mới. Sau khi ghép thành công, Studio
  bỏ qua lưới đến muộn của khung cũ hơn. Lưới của chính khung
  vừa ghép vẫn có thể cập nhật vị trí mắt và môi.
  Khi bạn quay nhanh, v1 kiểm tra
  xem các điểm trên lưới có bị đảo thứ tự hoặc giãn quá mức hay
  không. Studio điều chỉnh chuyển động quanh vùng lỗi trước khi
  lấy màu từ ảnh ghép. Trong lúc chờ lưới mới, Studio giới hạn
  độ co giãn chặt hơn ở vùng đang ước lượng chuyển động. Khi có
  lưới của khung hiện tại, mí mắt và môi lại bám theo các mốc
  vừa đo. Hình vẫn có thể nhòe nếu camera thu thiếu
  sáng hoặc góc mặt thay đổi nhiều trong lúc chờ ảnh mới.
  V2 bỏ qua lần sinh mặt
  khi thiếu tư thế 3D hoặc tư thế không khớp với khung hiện tại.
  Với đường căn năm mốc, nếu lần ước lượng góc quay đầu tiên thất bại,
  Studio thử khớp lại năm mốc với mô hình 3D. Nếu vẫn thiếu tư thế
  hợp lệ, Studio bỏ qua lần tạo mặt đó. Giới hạn lệch mũi để tránh
  cắt mất một bên mặt vẫn áp dụng cho đường căn năm mốc.
  Khi quay ngang và lưới mặt đến trễ, Studio kiểm tra lại
  vị trí hai mắt, mũi và hai khóe miệng trên ảnh ghép. Nếu các mốc còn khớp,
  Studio phục hồi nhẹ chi tiết mắt và viền môi. Khi nghiêng sâu, mức phục
  hồi giảm dần ở mắt phía khuất và viền môi để tránh viền đậm. Studio bỏ
  qua phần bị che và không chỉnh màu răng dựa trên lưới cũ.
- Khi chọn ghép mắt sau kính trong, Studio giữ gọng thật và theo dõi
  từng mí riêng. Khi bạn nhắm hoặc mở lại một mắt, Studio giới hạn
  mức kéo ngược chiều giữa hai mí để tránh kéo dài tròng mắt ra ngoài
  vùng ghép. Khi bạn nhắm mắt, Studio dùng đường sáng tối của mí
  trên khung camera hiện tại và màu da của mặt ghép để che tròng mắt
  còn sót. Nếu mắt vẫn hé ở cả lúc tạo ảnh và lúc hiển thị, Studio
  giảm độ phủ của mí khi tròng ghép cũng đang hé. Khi mắt khép hẳn,
  Studio che lại tròng cũ. Với mắt nhỏ trên hình, Studio giảm phần tròng cũ sớm hơn
  khi mí khép và che cả viền dưới của mắt cũ. Nếu mắt ghép vẫn mở to,
  Studio mở rộng thêm về phía má để giảm vệt tối dưới mí, giữ nguyên
  phần gọng che mắt. Khi bạn mở mắt lại, nếu lưới vẫn ép mắt hẹp và
  ảnh sinh còn thấy tròng, Studio căn lại tròng của mắt ghép theo
  hai khóe và mí hiện tại. Khi mắt mở và cả hai lưới đều thấy rõ
  tâm tròng, Studio kiểm tra lại vị trí từng tròng trước khi lấy màu.
  Studio dịch nhẹ cả vùng đồng tử để tránh kéo dãn, giữ gọng thật
  và tăng tương phản cục bộ ở phần mắt có độ sáng vừa phải. Khi
  thiếu lưới mới hoặc ảnh sinh còn nhắm kín, mắt ghép có thể mở trễ.
- Để giảm hạt nhấp nháy khi ánh sáng yếu, Studio hạn chế lấy chi tiết
  từ camera ở vùng má nhiều nhiễu. HyperSwap lọc hạt sáng và hạt màu
  trên vùng phẳng, giữ nét ở đường viền rõ. Studio dùng toàn bộ vùng mặt
  có độ che phủ cao để cân màu, tránh đổi tông khi vùng cắt xê dịch nhẹ.
  Bộ lọc xử lý từng khung riêng và giữ nguyên nền cùng ảnh camera gốc.
- Khung xem trước chiếm phần lớn chiều ngang để giữ độ nét gần 720p (khoảng
  960 × 540 ở cửa sổ mặc định 1400 × 860; đủ 1280 × 720 khi phóng to). Kéo vách
  ngăn giữa hai cột nếu cần xem rộng hơn cột đối chứng. Bước làm nét crop ghép
  và dò lưới trên ảnh sinh đã được tối ưu để giảm độ trễ; xem các biến
  `IMAGEGUARD_LIVE_SHARPEN` / `IMAGEGUARD_LIVE_FIT_ASYNC` trong
  [demo-script.md](demo-script.md).
- Khi bật camera, đưa khuôn mặt cần ghép vào tiền cảnh. Ứng dụng bám khuôn mặt
  đó trong lượt xem và hiện ảnh camera gốc khi mất dấu. Khi ghép toàn mặt
  trên Studio V1 và V2, ứng dụng so vị trí nét mày trên ảnh sinh với từng cung mày
  hiện tại để giảm rung. Bạn vẫn có thể nhướng riêng một bên. Nếu vùng đo bị
  cắt ở mép hoặc mất dấu, ứng dụng bỏ lần đo cũ của bên đó. Bước này chỉ
  chỉnh vị trí lấy mẫu, không trộn ảnh cũ vào mắt hay chân mày.
- **Giữ gọng kính thật từ camera** nằm cạnh **Chống lệch khi quay nhanh**.
  Mặc định tắt: Studio ghép toàn bộ khuôn mặt kể cả kính từ ảnh sinh để danh
  tính nguồn rõ hơn (trên webcam thật với VN 01, `cos_src` 0.51–0.67 thay vì
  0.39–0.42 khi che tròng kính), còn trán/tóc phía trên chân mày vẫn giữ từ
  camera. Bật ô này để giữ viền gọng thật từ camera và ghép mắt sinh vào trong
  tròng (giảm trôi gọng khi quay đầu nhưng danh tính nguồn nhạt hơn). Studio v1
  và v2 nhớ lựa chọn cho lần mở sau; mặc định tắt khi chưa chọn. Đặt
  `IMAGEGUARD_LIVE_SWAP_EYES=1` để bật hoặc `=0` để tắt cho riêng một phiên.
  Khi đổi chế độ, Studio bỏ ảnh ghép cũ và chờ khung mới. Khi bật giữ gọng và
  có vật che tròng, Studio ưu tiên giữ phần bị che từ camera.
  Năm chấm vàng và khung xanh thuộc lớp chẩn đoán, có thể tắt khi xem.
- Chọn **Giữ biểu cảm & biên mượt (FaceDancer-256)** và bật **Nhanh** để dùng
  FaceDancer với lưới MediaPipe khi đã cài SDK và model. MediaPipe chạy trên
  luồng dò mặt. Lưới điều chỉnh cục bộ mắt, môi và viền mặt giữa các lần sinh.
  Khi có lưới webcam khớp với khung dùng để sinh mặt, app đo lại mốc trên
  crop FaceDancer rồi căn mắt, mũi và môi vào lưới webcam. App gộp bước căn này
  với biến đổi theo chuyển động để lấy mẫu ảnh mặt ghép một lần.
  Khi quay nghiêng, app vẫn căn vùng mũi và môi nếu chỉ một phần viền mặt bị
  lệch xa. Khi vị trí mới cách quá xa vị trí đã xác nhận, ứng dụng chờ căn lại
  để tránh dán mặt nhầm chỗ.
  Khi thiếu SDK/model hoặc mất dấu lưới, app dùng YuNet và optical flow.
  Xem [thiết lập và nguồn model](third-party-models.md#mediapipe-cho-facedancer-live).
- ImageGuard gửi OBS trên luồng riêng và chỉ giữ khung chờ mới nhất. FPS trong
  Meet có thể gồm khung lặp. Muốn đo độ mượt đầu nhận, đếm khung có nội dung mới
  và khoảng cách giữa các lần cập nhật.
- Nút **Kiểm tra Deepfake bằng model** đọc tối đa 3 khung khác nhau từ **OBS
  Virtual Camera** (đúng khung Meet nhận) rồi chấm mặt chính bằng
  `deepfake_effort` (quyết định) + `deepfake_physics` (tham khảo trên 4:2:0),
  tổng hợp median điểm và bỏ phiếu đa số khung; nhãn ghi rõ `(khung OBS · k/n
  khung)` kèm verdict từng model, còn nếu không đọc lại được sẽ fallback khung
  gửi trước OBS và ghi `(trước OBS)` để bạn không nhầm với khung thực tế Meet
  nhận. Di chuột vào nhãn để xem chi tiết nguồn/model/khung hợp lệ; đặt
  `IMAGEGUARD_VCAM_CHECK_FRAMES=1..5` trước khi mở ứng dụng để đổi số khung.
  Việc đọc lại OBS và chạy model được tách sang tiến trình con ngắn hạn (tự
  thoát sau khi trả kết quả; timeout mặc định tự tăng theo số khung, 45 s cho
  1 khung + 8 s mỗi khung thêm, có thể đặt `IMAGEGUARD_VCAM_CHECK_TIMEOUT_S`)
  để không giữ RAM/CUDA trong lúc live; không chọn OBS Virtual Camera làm
  camera nguồn khi phát lên chính nó. Điểm Effort tổng hợp là trung vị các
  khung hợp lệ và verdict luôn khớp ngưỡng của điểm đó (bỏ qua khung lỗi/không
  áp dụng); ảnh mặt nhỏ được dò lại với `upscale_retry` để không báo nhầm
  "không thấy mặt rõ".
- Nếu chưa cài backend: `.\.venv\Scripts\pip install -e ".[virtualcam]"` và kiểm tra
  bằng `python scripts\send_deepfake_camera.py --probe`.
- Phát clip có sẵn (không cần webcam): `python scripts\send_deepfake_camera.py`.
- Meet đang giữ **Integrated Webcam**? Đổi Meet sang **OBS Virtual Camera** trước,
  rồi mới bật camera trực tiếp trong app.

- **Google Meet chọn đúng OBS Virtual Camera:** nếu Meet (hoặc đầu nhận) vẫn thấy **mặt thật**
  kèm nhãn 1080p trong khi cửa sổ Live báo đang phát OBS 1280×720 / có HUD `Swap EP: CUDA`,
  hãy kiểm tra camera trong Meet — chọn đúng **OBS Virtual Camera**, không chọn
  **Integrated Webcam** hay camera ảo điện thoại (`A05s… Windows Virtual Camera`). App chỉ gửi
  khung đã ghép hoặc bảng chờ lên OBS, không gửi raw; sửa lỗi này cần thao tác đổi camera trong
  Meet.
- **Giữ khung khi guard ngắn:** khi detector/mesh hoặc kính tạm thời mất dấu ≤250 ms, OBS giữ
  khung đã ghép gần nhất (không chớp bảng chờ và không lộ raw); quá 250 ms vẫn fail-closed về
  bảng chờ. Scheduler ưu tiên mesh exact cùng khung để căn 3D thay vì warp 2D stale.

- **Đọc tốc độ trong Studio.** Mỗi giây, **Thu** đếm khung camera hợp lệ.
  **Ghép mới** chỉ đếm ảnh ghép được chấp nhận trên khung camera mới,
  bỏ qua lần dựng lại cùng khung, ảnh giữ và bảng chờ. Khung đã thu có
  thể bị bỏ qua nếu bộ xử lý đang bận. Số này đo tại Studio, trước khi
  gửi OBS. Độ trễ cạnh chữ CUDA chỉ tính bước sinh ảnh.
- Khi đang ghép, Studio đợi cùng một trạng thái căn mặt kéo dài 0,75 giây
  mới hiện thông báo. Dòng cập nhật có nền xám. Hướng dẫn quay về camera
  hoặc để lộ rõ mặt chỉ hiện vàng khi tình trạng kéo dài. Khi hình ghép trở
  lại, Studio đợi nhịp ghép ổn định rồi xóa thông báo. Lỗi GPU và mất
  tín hiệu camera luôn báo ngay. Mốc 0,75 giây chỉ áp dụng cho thông báo,
  không kéo dài thời gian giữ hình trên OBS.

### Thử căn mặt 3D bằng video cục bộ

Khi chọn CUDA hoặc Auto, Studio dành tối đa 45 giây cho lần nạp
trước HyperSwap. Trên máy đang bận, webcam có thể đã chạy trong khi
mô hình vẫn đang nạp. Đây là thời hạn khởi động. Nếu đã hiện CUDA
mà hình vẫn giật, hãy xem số khung ghép mới và độ trễ ở phần đo bên dưới.

Ứng dụng mặc định dùng `v1`. Chế độ thử nghiệm `v2` dùng lưới mặt và tư thế
đầu từ MediaPipe để căn vùng ảnh đưa vào HyperSwap. Bản này chưa dựng lưới
3DMM dày trên GPU và chưa bảo đảm 30 khung hình/giây.

Với tư thế 3D hợp lệ, `v2` giữ nguyên chi tiết mắt trên ảnh do mô hình
tạo ra. Studio căn mí và hướng nhìn trên lưới rồi lấy màu mắt một lần
theo khung đang hiển thị. Nhờ vậy, một lần nhắm mắt ít ảnh hưởng đến
các khung sau. Nếu chính ảnh do mô hình tạo ra đã nhắm kín hoặc mất
mốc, mắt vẫn có thể mở trễ. Khi thử với kính trong, hãy so cả lúc
nhắm và ngay sau khi mở mắt. Giữ chế độ ghép mắt và giữ gọng thật.

Studio mặc định dò lưới và tư thế lần lượt. Khi thử V2 với ba CUDA
Graph đã sẵn sàng, đặt `IMAGEGUARD_LIVE_PARALLEL_MESH=1` trước khi
mở Studio để so sánh hai bộ dò chạy cùng lúc. Đặt lại `0` để trở về
mặc định. Cách này giảm số lượt quá hạn trong video quay đầu thử
nghiệm, nhưng làm giảm số khung ghép mỗi giây trên video có kính.
Nếu đổi camera, mô hình hoặc chế độ ghép giữa lúc dò, Studio sẽ đợi
kết quả của phiên mới.

Để thử chạy song song riêng trên các khung đã trễ, dùng
`$env:IMAGEGUARD_LIVE_PARALLEL_MESH = "deadline"` trong cửa sổ
PowerShell mở Studio. Ở V2, khi đủ ba CUDA Graph, Studio đọc tuổi khung
ngay trước khi dò lưới. Nếu tuổi khung lớn hơn 90 ms và nhỏ hơn 180 ms,
Studio có thể dò lưới và ước lượng tư thế đồng thời trên cùng ảnh.
Các khung khác chạy tuần tự. Giới hạn tuổi đầu vào mô hình vẫn là
180 ms. Khi so sánh, xem số **Ghép mới** và các lần giữ hình.
Đặt giá trị về `"0"` trước lần mở sau để dùng cách chạy tuần tự.

Trước khi bật webcam, hãy thử đoạn nói và quay đầu trên máy có CUDA. Mở
PowerShell tại thư mục dự án. [Bộ đo](../tools/benchmark.py) dùng ảnh và video
đã có trong `data/live_benchmark_inputs`, không mở webcam hay phát lên OBS.

```powershell
$env:PYTHONPATH = "src"
$env:IMAGEGUARD_LIVE_3D_PIPELINE = "v2"
$out = Join-Path $env:TEMP ("imageguard-v2-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe tools\benchmark.py --case speech-turn --provider cuda --quality-every 12 --output $out
```

Trong `$out\baseline.json`, kiểm tra `problem` bằng `null` rồi xem
`pasted_unique_fps` để biết số khung ghép mới mỗi giây.

Trong `stage_ms`, `generated_fit` đo thời gian dò mốc trên ảnh sinh,
`fit_wait` đo phần chờ còn lại, `organ_sync` đo bước chỉnh biểu cảm
trước khi dán và `surface_fit` đo thời gian căn bề mặt. Một số bước
chạy song song. Dùng `model_round_trip` để xem tổng thời gian một lần
gọi mô hình. `crop_gap_frames` cho biết ảnh dùng để tạo mặt cũ hơn
khung đang ghép bao nhiêu khung hình.

Để kiểm tra từng vùng mặt với VN 01 và video có kính, chạy lệnh sau khi có
ảnh mẫu và video đã xác minh trên máy. Mỗi lần đo dùng thư mục mới.

```powershell
$out = Join-Path $env:TEMP ("imageguard-fit-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -B scripts\verify_3d_realtime_fit.py --replay v2 --provider cuda --case glasses --donor vn01 --out-dir $out
```

Mở `$out\baseline_v2.json`. Mục `sampled` đếm mẫu đã hiển thị, `matched` đếm
các cặp mà bộ đo tìm đúng mặt ở cả hai ảnh. `folded_pixels` đếm điểm đảo
chiều trên bản đồ biến dạng trong vùng đủ độ che phủ. `null` nghĩa là thiếu
dữ liệu. Hướng nhìn ước tính theo vị trí mống mắt trong mí, chưa được hiệu
chuẩn bằng thiết bị đo mắt. Lệnh chạy ngoại tuyến và chỉ lưu số liệu.
Khi so sánh hai phiên bản, dùng cùng mẫu, cùng video và truyền thư mục
`src` tương ứng cho `--runtime-src`. Chuyển cờ `v1` trên mã mới vẫn chạy mã mới.

Muốn thử trong
Studio trên máy NVIDIA đã cài CUDA, chạy `.\Chay_Live_Demo_CUDA.bat` ở cùng cửa sổ
rồi nhấn `Ctrl+Shift+D`. Launcher này mặc định bật **Pipeline: 3D Toàn Mặt (v2)**
(`IMAGEGUARD_LIVE_3D_PIPELINE=v2`, render close-up 1:1 sắc nét, ánh sáng SH 3D,
vi hạt cảm biến và chi tiết mắt nguồn; có thể đổi ngay **v1 ↔ v2** trên thanh điều khiển
trong Studio và lưu lại lựa chọn). Hộp thoại **Chụp từ Camera…** cũng hỗ trợ xem trước
HD 30 FPS không chặn giao diện và hiển thị nét HiDPI theo tỷ lệ màn hình.
Chọn **CUDA bắt buộc (fail-closed)**, HyperSwap,
**Nhanh**, tắt phục hồi và tắt camera ảo để xem tại máy. Cách này báo lỗi
nếu CUDA không khởi tạo được. Lựa chọn GPU quyết định nơi chạy mô hình.
Biến `IMAGEGUARD_LIVE_3D_PIPELINE` quyết định cách căn mặt. Ở `v2`, nếu máy có đủ
weights ONNX cục bộ `scrfd_2.5g_bnkps.onnx`, `1k3d68.onnx` và `2d106det.onnx` trong
`models/` (hoặc thư mục `IMAGEGUARD_3DMM_MODEL_DIR`), CLI và Studio dùng pose/anchors
ONNX kết hợp lưới dày MediaPipe; thiếu weights sẽ tự về MediaPipe. Đặt
`IMAGEGUARD_LIVE_ONNX_TRACKER=0` để tắt nhánh ONNX trong Studio.

Khi chọn CUDA bắt buộc và V2, Studio có thể dùng CUDA Graph để giảm thời gian
chạy ba model theo dõi trên cùng khung. Cần bật I/O Binding (mặc định).
Nếu không tạo được đồ thị cho một model, Studio thử phiên thông thường theo
lựa chọn GPU. Nếu lỗi xảy ra khi chạy đồ thị, Studio giữ kết quả của lưới
hiện tại nếu hợp lệ, đóng nhóm phiên và thử lại một lần với các phiên
thông thường ở khung sau. Khi bạn đổi giữa CPU và CUDA, bộ dò kiểm tra
lại cả ba model và bỏ kết quả đang tính bằng lựa chọn cũ. Đặt
`IMAGEGUARD_LIVE_CUDA_GRAPH=0` cho lần mở tiếp theo nếu cần đối chiếu
với chế độ thông thường. Tùy chọn này cũng tắt đồ thị của bộ sinh ảnh.

Để thử tăng tốc riêng bước dò lại khuôn mặt, đặt
`$env:IMAGEGUARD_LIVE_YUNET_CUDA = "1"` trước khi mở Studio. Tùy chọn này
mặc định tắt, dùng cho V2 ở chế độ Nhanh với CUDA bắt buộc, ba đồ thị
theo dõi, ảnh 1280×720 và cạnh dò 640. Lần đầu mở camera có thể lâu hơn
do khởi tạo thêm một đồ thị. OpenCV vẫn chọn mặt ban đầu và dò lại trên
cùng khung khi có nhiều mặt, kết quả không chắc chắn hoặc CUDA gặp lỗi.
Muốn đối chiếu tốc độ, đặt biến trên thành `"0"` rồi mở lại Studio.
Tùy chọn này không thay đổi bộ kiểm tra Deepfake.

Khi thiếu TensorRT EP
hoặc thư viện `nvinfer`, Studio khóa mục **TensorRT FP16 (chưa khả dụng)**.
Nếu thư viện mất sau khi mở cửa sổ, thao tác chọn TensorRT sẽ giữ nguyên
mô hình đang chạy. Cấu hình bắt buộc qua biến môi trường vẫn báo lỗi nếu
không khởi tạo được. Để về mặc định, đặt `$env:IMAGEGUARD_LIVE_3D_PIPELINE = "v1"`
và mở lại ứng dụng. Các biến trên chỉ áp dụng trong phiên PowerShell này.

Khi cửa sổ Studio đang hiển thị, hình xem trước giữ đúng tỷ lệ và kích
thước theo vùng hiển thị, kể cả khi bật camera ảo và tải GPU thay đổi.
Việc đổi kích thước cửa sổ chỉ ảnh hưởng đến hình xem trước. Độ phân giải
gửi đến camera ảo vẫn theo cấu hình phát.

Khi chọn TensorRT, Studio hiển thị thời gian chờ tối ưu mô hình. Cache được
tách theo nội dung mô hình, kiến trúc GPU, phiên bản ONNX Runtime và TensorRT.
Lần đầu sau khi thay một trong các thành phần này có thể cần biên dịch lại.
Nếu đã chọn bắt buộc CUDA hoặc TensorRT và bộ xử lý đó gặp lỗi khi chạy,
ONNX Runtime sẽ báo lỗi cho Studio thay vì tự tạo lại phiên bằng bộ xử lý
khác rồi chạy lại khung hình. Một số phép tính trong mô hình vẫn có thể
được giao cho CUDA hoặc CPU ngay khi khởi tạo phiên TensorRT. Chế độ
Tự động giữ nguyên cách chọn bộ xử lý.

Trong v2, khi thời gian xử lý trung bình có trọng số của mô hình ở mức
22 ms trở xuống, Studio có thể ghép trực tiếp ảnh vừa tạo với đúng khung
camera và lưới 3D tương ứng. Nếu kết quả đến muộn, Studio dùng cơ chế
bù chuyển động. Mốc 22 ms là điều kiện chọn cách ghép.

Nếu camera vẫn đọc đều nhưng mặt ghép cập nhật chậm, xem số khung ghép
riêng biệt và độ trễ từ lúc thu đến khi hiển thị. CPU còn phải dò mặt,
căn lưới và hòa trộn ảnh ngay cả khi model chạy trên CUDA. Tốc độ camera
không cho biết số khung mặt ghép thực sự đã hiển thị.

Khi mặt đứng yên, Studio giảm dao động nhỏ của lưới trước khi căn mắt,
mũi và miệng. Khi ba cặp điểm ở mí trên và mí dưới cùng tiến sát nhau,
Studio cập nhật ngay độ khép bên mắt đó dù từng mí dịch dưới một điểm
ảnh. Mắt còn lại vẫn được lọc độc lập. Phản sáng mạnh trên kính có thể
khiến Studio đọc nhầm mắt đang hé thành mắt nhắm. Các điểm dịch chuyển
rõ khi nói hoặc quay đầu được cập nhật ngay. Khi mất mặt, Studio bỏ
lịch sử lọc. Ở cự ly gần,
ngưỡng chuyển sang dựng cận mặt và ngưỡng quay về kích thước gốc khác
nhau để tránh thay đổi độ nét liên tục khi viền mặt nạ dao động nhẹ.

Chỉ dùng `--pipeline v2` với [trình phát trực tiếp](../scripts/send_live_deepfake_camera.py)
khi đã sẵn sàng mở webcam và phát hình lên OBS Virtual Camera. Khi `--face` là thư mục
nhiều ảnh cùng người, có thể truyền `--donor-view-synth builtin` (hoặc `liveportrait4d`,
`module:callable`, hay biến `IMAGEGUARD_DONOR_VIEW_SYNTH`) để `DonorLatentBank` tổng hợp
5 góc nhìn. Kiểu `builtin` dùng LivePortrait 4D ONNX khi có đủ weights; thiếu weights/lỗi
từng góc sẽ fallback an toàn theo góc kèm metadata `yaw_views_synthesized=False` và
`yaw_synthesis_failures`, đồng thời không ghi cache kết quả dở dang. Thiếu tùy chọn này
bank chỉ dùng embedding trung bình các ảnh nguồn.

Khi chạy CLI, `--provider` mặc định là `auto` (ưu tiên GPU nếu có); pipeline v2 giữ
khung 3D đầy đủ gần nhất trong 0,25 s tính từ lúc worker xử lý xong và không hạ xuống
composite 5 điểm khi trễ. Đổi pipeline v1↔v2 trong Studio lúc Live đang chạy có hiệu
lực ngay mà không cần khởi động lại.

## Giám sát họp trực tuyến (Meeting Guard)

Mở tab **Phân tích** → **Giám sát họp trực tuyến (Deepfake)…** (`Ctrl+Shift+M`).
Chọn nguồn **Màn hình cuộc họp** (chụp cửa sổ Zoom/Meet/Teams) hoặc **Camera trực
tiếp** (webcam/USB/virtual camera), chọn đúng màn hình/camera, đặt chu kỳ quét
3–60 giây rồi bấm **Bắt đầu giám sát**.

- Mỗi chu kỳ chấm một khung bằng `deepfake_effort + deepfake_physics +
  deepfake_screen`; cảnh báo sớm (vàng) khi 1 khung nghi vấn, banner đỏ + âm báo khi
  2/3 lần quét gần nhất vượt ngưỡng; bảng ghi từng lần quét.
- Khi dừng, bằng chứng nằm trong `data/meeting_guard/session-*/` gồm
  `meeting_guard.json`, `meeting_guard.md` và ảnh khung trong `frames/`.
- Nếu ứng dụng họp đang giữ webcam, dùng nguồn **Màn hình cuộc họp** hoặc camera
  USB/virtual camera. Cửa sổ giám sát luôn nổi trên cùng và tự che vùng của nó
  trên ảnh đem chấm.
- Kết quả chỉ là **dấu hiệu cần xác minh**, không khẳng định người trong cuộc họp
  là AI. Quy trình xử lý khi có cảnh báo và kịch bản demo:
  [`ung-dung-thuc-tien.md`](ung-dung-thuc-tien.md).
