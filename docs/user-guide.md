# Hướng dẫn sử dụng — ImageGuard Forensics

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

```powershell
.\.venv\Scripts\python.exe -m imageguard analyze <file> `
  [--methods keypoint,block,ela] [--fusion-policy any|corroborated] [--no-persist]
```

Lệnh in ra stdout cùng cấu trúc JSON mà ứng dụng lưu khi phân tích (báo cáo dấu hiệu).
Exit 1 là `ErrorResult` đầu vào (ví dụ file không đọc được); exit 2 là lỗi
tham số/cấu hình/model. Các mã này không phải verdict forensics trên ảnh.
Giữa hai lần chạy trên cùng file, chỉ `report_id`, `created_at` và
`methods[].duration_ms` có thể thay đổi; các trường forensic còn lại giữ nguyên khi cùng
byte file, cùng `--methods`, cùng bản build và cùng ngưỡng.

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

- Lần đầu bật gắn mặt, ảnh camera vẫn chạy trong lúc ứng dụng chuẩn bị mô hình.
  Khi chuẩn bị xong, ứng dụng lấy khung webcam mới để bắt đầu ghép. Bạn có thể
  tắt gắn mặt hoặc đóng phòng trình diễn ngay trong lúc chờ.
- **Dừng Camera** xóa ngay ảnh xem trước và thông tin của khung cuối.
  Ô xem trước hiện **Camera đã tắt.** sau khi thiết bị được nhả.
- FPS trong phòng trình diễn tính theo khung camera mới đã xử lý. Luồng OBS tiếp
  tục phát khi thu nhỏ cửa sổ. Khi chưa ghép được mặt vào khung hiện tại, preview
  vẫn hiển thị camera trực tiếp và OBS hiển thị khung chờ. Nếu detector chỉ trễ
  tạm thời ≤250ms, OBS giữ nguyên khung đã ghép gần nhất thay vì chớp bảng chờ;
  khi guard (kính/hồ sơ/khung) buộc dừng lâu hơn, OBS trở về bảng chờ. Preview
  cập nhật theo từng khung đã xử lý bất kể cửa sổ Live có đang giữ focus hay không
  (mặc định không throttle để tránh giật; chỉ bật lại bằng
  `IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS` > 0). Dưới tải nặng, preview có thể thu về
  ~640×360 nhưng OBS/Meet vẫn nhận khung đầy đủ 1280×720.
- Tay chỉ che một phần nhỏ khuôn mặt không làm dừng sinh texture; chỉ khi tay che
  ≥35% hộp mặt model mới tạm dừng và tự chạy lại sau tối đa 0,8 giây.
- Luồng ghép nhanh theo dõi mí mắt, hướng nhìn và khẩu hình giữa các lần sinh
  mặt. Khi quan sát được góc quay rõ, ứng dụng dùng lưới mặt có chiều sâu để
  căn ảnh ghép. Nếu tạm mất lưới trong một khung, ứng dụng dùng vị trí vừa xác
  nhận để giữ độ bám. Vùng má vừa lộ ra có thể giữ thêm chi tiết từ camera
  cho đến lần sinh ảnh tiếp theo.
- Khung xem trước chiếm phần lớn chiều ngang để giữ độ nét gần 720p (khoảng
  960 × 540 ở cửa sổ mặc định 1400 × 860; đủ 1280 × 720 khi phóng to). Kéo vách
  ngăn giữa hai cột nếu cần xem rộng hơn cột đối chứng. Bước làm nét crop ghép
  và dò lưới trên ảnh sinh đã được tối ưu để giảm độ trễ; xem các biến
  `IMAGEGUARD_LIVE_SHARPEN` / `IMAGEGUARD_LIVE_FIT_ASYNC` trong
  [demo-script.md](demo-script.md).
- Khi bật camera, đưa khuôn mặt cần ghép vào tiền cảnh. Ứng dụng bám khuôn mặt
  đó trong lượt xem và hiện ảnh camera gốc khi mất dấu. Lông mày giữ theo cử
  động thật của người trước camera.
- Khi chớp mắt, đổi hướng nhìn hoặc mở miệng rộng, luồng ghép ưu tiên mốc của cùng
  khung hình. Vùng mắt và khoang miệng có thể dùng chi tiết từ camera để tránh
  hiện hai mí, hai tròng mắt hoặc răng từ khung trước.
- Chọn **Giữ biểu cảm & biên mượt (FaceDancer-256)** và bật **Nhanh** để dùng
  FaceDancer với lưới MediaPipe khi đã cài SDK và model. MediaPipe chạy trên
  luồng dò mặt. Lưới điều chỉnh cục bộ mắt, môi và viền mặt giữa các lần sinh.
  Khi có lưới webcam khớp với khung dùng để sinh mặt, app đo lại mốc trên
  crop FaceDancer rồi căn mắt, mũi và môi vào lưới webcam. App gộp bước căn này
  với biến đổi theo chuyển động để lấy mẫu ảnh mặt ghép một lần.
  Khi lưới thuộc đúng khung hiện tại, phần bên trong miệng mở rộng lấy chi tiết
  răng và lưỡi từ webcam. Nếu độ mở miệng lệch rõ so với crop FaceDancer, app
  lấy cả viền môi từ webcam để giữ khẩu hình khi mở hoặc khép miệng. Khi quay
  nghiêng, app vẫn căn vùng mũi và môi nếu chỉ một phần viền mặt bị lệch xa.
  App bổ sung chi tiết độ sáng ở phần má nằm sâu trong vùng da từ đúng khung
  camera để giảm cảm giác nhòe. FaceDancer giữ gọng và
  vùng nhìn qua tròng kính trong từ webcam khi nhận diện được kính. Luồng trực
  tiếp tránh mang phản sáng từ khung sinh mặt cũ.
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
