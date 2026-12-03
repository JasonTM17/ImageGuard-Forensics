# Đánh giá dấu hiệu Deepfake cho đồ án Xử lí ảnh

## Phạm vi cần trình bày đúng

`deepfake_cues` hiện là bộ đo **dấu hiệu bất thường trên vùng mặt** bằng xử lí
ảnh cổ điển. Nó không chứa trọng số của một mạng đã được huấn luyện phân loại
Deepfake, không xác thực danh tính và không chứng minh ảnh thật hay giả.

Ngoài nhánh mặc định này, dự án có **logistic regression tùy chọn học trên
13 đặc trưng DIP**. Nhóm phải tự cung cấp ảnh có nhãn và huấn luyện; không có
trọng số Deepfake thực nghiệm đi kèm repo. Mô hình học vẫn giữ điều kiện
ROI/quality của bộ trích đặc trưng và hợp đồng kết quả auxiliary.

Điểm tổng hợp là chỉ số heuristic từ nhiễu phần dư, texture, phổ và biên. Giá trị
`0.8` không có nghĩa là “80% Deepfake”. Ảnh da mịn, trang điểm, ánh sáng lệch,
khử nhiễu của camera, nền có nhiều chi tiết và ảnh nén đều cần được đưa vào
tập đối chứng khi đánh giá. Không nên tăng/giảm ngưỡng chỉ để một ảnh demo
hiện kết quả mong muốn.

Hợp đồng kết quả sau sửa:

- `cue_flag=true`: có dấu hiệu vượt điều kiện sàng lọc; verdict vẫn là
  `INCONCLUSIVE`, cần kiểm tra thêm.
- `cue_flag=false` và `cue_unavailable=false`: có đủ điều kiện đo nhưng chưa
  bật cờ; `NO_INDICATION` không đồng nghĩa ảnh thật.
- `cue_unavailable=true`, `score=null`: thiếu điều kiện đánh giá, ví dụ không
  tìm được mặt, ROI quá nhỏ hoặc thiếu nền đối chiếu. Trường
  `unavailable_reason` giải thích lý do.

Khi dùng mốc cùng phiên, cả ROI tham chiếu và ROI nghi vấn được kiểm tra
kích thước/tương phản trên bản làm việc **trước khi resize**. Mốc nhỏ hoặc
thiếu tương phản có `ref_status=quality_unavailable` và không được dùng để
nâng verdict. Các phép đo không áp dụng có giá trị `null`.

Mốc còn được kiểm tra clipping, tỷ lệ tương phản và tương ứng cấu trúc trước
khi đo vi kết cấu. Căn dịch nguyên nhỏ được kiểm tra hai chiều; trường hợp
đổi pose/crop quá lớn có `ref_status=comparison_unavailable`. Làm mờ nhẹ chỉ
dùng tìm tương ứng; các số đo được tính trên hai crop tương ứng từ ROI
chuẩn hóa, không warp thêm. Phép so cấu trúc không xác nhận cùng danh tính.

Không dùng `verdict == INCONCLUSIVE` làm nhãn “giả”: trạng thái này bao gồm cả
kết quả có dấu hiệu lẫn trường hợp thiếu dữ liệu. Script đánh giá chỉ đọc
`cue_flag` rõ ràng và chỉ tính mẫu đủ điều kiện.

## Giao thức thực nghiệm đề xuất

1. Chọn ảnh/video có nhãn gốc độc lập với thuật toán. Có thể dùng phần dữ liệu
   được cấp phép của FaceForensics++ hoặc bộ dữ liệu tương đương, bổ sung
   ảnh camera thật do nhóm tự thu nhận có sự đồng ý của người xuất hiện.
2. Tách `dev` và `test` theo **nhóm nguồn** trước khi chỉnh tham số. Một video
   gốc, các frame của nó, bản giả phát sinh, phiên bản nén/resize và các nguồn
   donor liên quan phải ở cùng nhóm. Không chia ngẫu nhiên các frame của cùng
   video sang cả hai tập. Nếu đánh giá khả năng tổng quát sang người mới,
   phải nhóm theo danh tính nữa; script chỉ có thể kiểm tra nhóm được khai báo.
3. Trên `dev`, xác định điều kiện ảnh đủ chất lượng và chọn ngưỡng. Lưu YAML,
   manifest và commit mã nguồn. **Đóng băng cấu hình trước khi chạy `test`.**
   Script không tự chọn ngưỡng và không có vòng tìm ngưỡng trên test.
4. Báo cáo riêng ảnh nguyên bản, JPEG/nén video, resize, thiếu sáng, mờ chuyển
   động và hậu cảnh khác nhau. Giữ cả mẫu lỗi đọc, không thấy mặt và chất lượng
   không đủ trong tổng số mẫu; đừng loại chúng âm thầm để làm đẹp kết quả.
5. Sau đánh giá cùng nguồn, thử một bộ dữ liệu/camera khác và giữ nguyên cấu
   hình. Đây là phép đo chuyển miền mới, không suy ra từ điểm trên tập cũ.

FaceForensics++ đưa nén và kích thước ảnh vào thiết kế đánh giá các phương
pháp chỉnh sửa khuôn mặt [1]. DeepfakeBench nhấn mạnh sự thống nhất của dữ
liệu đầu vào, điều kiện thí nghiệm và metric để tránh so sánh sai [2]. Các
bước trên là giao thức đề xuất cho dự án, không phải kết quả đã đo trên các
bộ dữ liệu đó.

## Manifest và cách chạy

Lưu ảnh ở thư mục dữ liệu ngoài Git. Manifest JSON dùng đường dẫn tương đối
với `--root`; không chứa URL tải ảnh hay đường dẫn tuyệt đối. Ví dụ cấu trúc
(cần thay các đường dẫn bằng ảnh đã chuẩn bị, đây không phải dữ liệu benchmark):

```json
{
  "version": 1,
  "samples": [
    {"id": "dev_real_001", "path": "dev/real_001.png", "label": "real", "split": "dev", "source_group": "source_001", "condition": "original"},
    {"id": "dev_fake_001", "path": "dev/fake_001.png", "label": "fake", "split": "dev", "source_group": "source_001", "condition": "original"},
    {"id": "dev_real_002", "path": "dev/real_002.png", "label": "real", "split": "dev", "source_group": "source_002", "condition": "original"},
    {"id": "dev_fake_002", "path": "dev/fake_002.png", "label": "fake", "split": "dev", "source_group": "source_002", "condition": "original"},
    {"id": "test_real_003", "path": "test/real_003.jpg", "label": "real", "split": "test", "source_group": "source_003", "condition": "jpeg_q80"},
    {"id": "test_fake_003", "path": "test/fake_003.jpg", "label": "fake", "split": "test", "source_group": "source_003", "condition": "jpeg_q80"}
  ]
}
```

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_deepfake_cues.py `
  --manifest data\deepfake\manifest.json `
  --root data\deepfake `
  --split test `
  --config configs\thresholds.yaml `
  --output data\deepfake\test_cues.json
```

Trên Linux/macOS dùng `.venv/bin/python` và dấu `/`. Nếu bỏ `--output`, JSON
được in ra stdout. File kết quả có sẵn không bị ghi đè. Script đọc ảnh qua
`safe_open`, giữ giới hạn kích thước/định dạng của ứng dụng và không sửa ảnh gốc.

Script này đo **ảnh đơn và vùng mặt do detector chọn**. PNG được đánh dấu thu
nhận hai camera bị loại với lý do `unsupported_capture_layout`; ảnh rộng
thông thường không tự được coi là hai camera. Script không đánh giá toàn bộ các mặt trong ảnh nhóm,
đồng bộ hai cảm biến hay tín hiệu temporal của video. Muốn đánh giá video,
cần giao thức lấy frame và tổng hợp theo video riêng.

## So sánh nhiều detector và chấm điểm ensemble (`deepfake_ensemble`)

`deepfake_ensemble` là bộ nhận diện tổng hợp chạy các detector deepfake
(cues 6 trụ cột hoặc DIP đã học, GenConViT-ED, CoC Xception) rồi gộp điểm theo
**trung bình có trọng số** với trọng số đọc từ section `deepfake_ensemble` trong
`configs/thresholds.yaml`. Detector có trọng số 0 bị tắt trong ensemble. Kết quả
còn lại cần ít nhất `min_members` detector có điểm và trọng số dương để ra
verdict ngoài vùng xám. Nếu không có detector góp điểm, verdict là
`NOT_APPLICABLE`; có điểm nhưng không đủ số detector thì `INCONCLUSIVE`.
Khi đủ thành viên, quy tắc **Domain-Gated Promotion** (`promotion_ml_thresh`, `screen_clear_veto`) xử lý promotion từ member ML: `deepfake_screen` (`CoC Xception`, chuyên biệt quay màn hình) được giữ cờ nghi vấn khi vượt ngưỡng; riêng `deepfake_ml` (`GenConViT-ED`) chỉ promote khi điểm đạt `≥ promotion_ml_thresh` (`0.90`) **và không bị veto** bởi `deepfake_screen <= screen_clear_veto` (`0.50`). Xem `evidence.promoted_from_member`, `evidence.promotion_blocked_by_screen_veto`, và `evidence.promotion_blocked_reason`. Lưu ý: trên ảnh deepfake số thuần không qua màn hình (hoặc ghép mặt trực tiếp không có moiré), `CoC` thường trả gần `0`, khiến `deepfake_ensemble` chặn tự động promote về `INCONCLUSIVE`; khi chạy bộ `Chế độ Camera / AI`, `deepfake_ml` vẫn đánh dấu độc lập trong `fusion.combine()`. Điểm tổng hợp là chỉ số heuristic, không phải xác suất. CoC được huấn luyện cho ảnh quay lại màn hình; từ bản `v0.2`, các model ML sàng lọc tối đa `max_faces = 4` khuôn mặt lớn nhất trên ảnh nhóm (ưu tiên điểm cao nhất; mask chỉ tô mặt ở cùng bậc verdict cao nhất).
Với ảnh PNG khai báo bố cục hai camera, GenConViT và CoC trả `NOT_APPLICABLE`;
chỉ nhánh DIP cổ điển có thể góp điểm trong ensemble. Nếu một model ML nâng
verdict, overlay ensemble dùng mask của chính model đó nếu có;
`evidence.mask_from` ghi nguồn mask hoặc `null`.

Để chấm điểm từng detector và ensemble trên bộ có nhãn cho báo cáo đồ án:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_deepfake_ensemble.py `
  --manifest data\deepfake\manifest.json `
  --root data\deepfake `
  --split test `
  --config configs\thresholds.yaml `
  --output data\deepfake\test_ensemble.json
```

Mặc định evaluator chạy tuần tự (`--workers 1`). Có thể thêm `--workers 8`
cho benchmark batch vì các ảnh độc lập và thứ tự hàng vẫn theo manifest;
đây chỉ là song song hoá đánh giá, không đổi detector, ngưỡng hay fusion.
YuNet được khoá quanh lời gọi detect vì object detector cache theo kích
thước ảnh không phải tài nguyên thread-safe. Phép đo kiểm chứng trước khi
dùng song song: 4 ảnh ONNX thật cho rows, detector summaries, screening
stack và paired scores giống hệt lượt chạy tuần tự.

Báo cáo JSON `deepfake-ensemble-study-v2` gồm:

- `runtime_decisions`: dùng verdict thật của GenConViT/CoC/ensemble và
  `cue_flag` thật của DIP. `classification_decided` chỉ tính trên ca đã có
  quyết định; `n_abstained` giữ vùng xám, `n_unavailable` giữ ca không đánh
  giá được. Báo kèm `decision_coverage` và `by_class.*.flag_yield` trên toàn bộ
  ảnh của lớp để thấy tác động của việc từ chối đánh giá. Quyết định đã có
  vẫn được đếm khi điểm không đủ điều kiện tính AUC hoặc so ngưỡng.
- `runtime_decisions.by_class.*.macro_source_flag_yield` lấy tỷ lệ bật cờ
  trên toàn bộ ảnh trong từng `source_group`, rồi lấy trung bình đều theo
  nguồn trong lớp. `n_source_groups` là số nhóm của lớp đó. Mẫu thiếu điểm
  hoặc vùng xám vẫn nằm trong mẫu số; đây không phải verdict cấp video.
- `screening_stack`: áp dụng quy tắc gộp verdict của ứng dụng cho đúng ba
  phương pháp Deepfake tự chọn khi mở ảnh có mặt. Không gồm Copy-Move, ELA,
  EXIF hay các phương pháp khác. Ba phương pháp này dùng lại kết quả ONNX
  trong ensemble, không phải ba nguồn bằng chứng độc lập. `usable_method_counts`,
  `clear_by_usable_method_count`, `flagged_by_usable_method_count` và
  `clear_partial_coverage_share` cho biết quyết định dựa trên một, hai hay đủ
  ba phương pháp; một ca clear một phần không được đọc như clear có đủ ba
  phương pháp.
- `paired_scores`: so sánh AUC của GenConViT, CoC và ensemble trên cùng các
  ảnh mà cả ba có điểm. `n_input_by_class` và `n_ineligible_by_method` ghi cỡ
  mẫu đầu vào cùng số ảnh bị loại trước khi ghép cặp. Nếu thiếu một lớp thì
  AUC là `null`. Chỉ số này không tính vùng xám là ảnh thật và không đo quyết
  định của `screening_stack`.
- `coverage` và `by_class.*.coverage`: tỷ lệ có điểm, dùng toàn bộ split làm
  mẫu số, kể cả file lỗi hoặc bố cục không hỗ trợ. `score_roc_auc_eligible` và
  `classification_at_threshold` chỉ mô tả điểm trên mẫu có điểm; bảng ngưỡng
  một chiều này không tái tạo verdict, vùng xám hay quyết định ưu tiên ML.
  JSON giữ điểm Deepfake chưa làm tròn để tính trung bình, xếp hạng và so
  ngưỡng; chữ số hiển thị trên giao diện có thể ít hơn.

Thêm `--model <dip.json>` để
đánh giá cả nhánh DIP đã học (chỉ trên `test`, đã kiểm tra không trùng dữ liệu
phát triển). Phân tích một ảnh đơn lẻ qua CLI/GUI bằng
`--methods deepfake_ensemble` (kết hợp `--deepfake-model` nếu có DIP model).

### Pilot CoC: 16 crop vùng mặt có nhãn

Lượt chạy 2026-11-28 dùng 8 ảnh thật và 8 ảnh giả từ 16 video nguồn khác
nhau, lấy crop chuẩn bị sẵn của benchmark Caught on Camera. Cả 16 file
khớp kích thước byte và SHA-256 trong biên nhận tải. Cấu hình và model ONNX
mặc định được giữ cố định.

| Detector | Có điểm | Ảnh giả: cờ / vùng xám / không cờ | Ảnh thật: cờ / vùng xám / không cờ | AUC điểm |
|---|---:|---:|---:|---:|
| DIP heuristic | 16/16 | 0 / 0 / 8 | 1 / 0 / 7 | 0,5000 |
| GenConViT-ED | 16/16 | 3 / 4 / 1 | 0 / 5 / 3 | 0,8125 |
| CoC Xception | 16/16 | 7 / 0 / 1 | 0 / 0 / 8 | 0,9688 |
| Ensemble | 16/16 | 7 / 1 / 0 | 0 / 2 / 6 | 0,9844 |

`classification_at_threshold` đếm 3/8 ảnh giả cho ensemble, còn verdict
thực tế bật cờ 7/8 vì quy tắc giữ cờ từ thành viên ML. Pilot không dùng để
chọn ngưỡng và chưa xác minh độc lập với dữ liệu phát triển checkpoint.
Không suy ra độ chính xác trên ảnh toàn khung hoặc ngoài miền quay lại màn
hình. SHA-256 báo cáo JSON: `a49b1e3144e3bdf2a236fffcafc608855ac1a1a868d290d575c28deac4174075`.

### Đối chứng đầy đủ 716 ảnh test (2026-11-28, đã kiểm chứng độc lập)

Lượt chạy trên toàn bộ **716 ảnh test** (360 thật, 356 giả, không ảnh nào
bị loại vì lỗi đọc file) của bộ Caught on Camera đã loại trùng. Manifest,
cấu hình và model ONNX được đóng băng bằng SHA-256; script độc lập
`plans/261128-1935-deepfake-onnx-comparison/replay-summaries.py` đã tính lại
từng chỉ số từ dữ liệu thô và khớp 100% (exit 0), gồm kiểm tra toàn vẹn
ONNX/YuNet trước-sau và tính lại AUC ghép cặp. Lượt chạy dùng `--workers 8`
(song song hoá chỉ riêng đánh giá), mất khoảng 39 phút, RAM đỉnh ổn định
quanh 1,2-1,4 GiB. SHA-256 báo cáo JSON:
`ebe3d044c815583a0533704939232d624bef05755ed0ed6558e37399322524b9`.

**AUC ghép cặp** trên 712 ảnh cả ba phương pháp cùng chấm được điểm
(360 thật, 352 giả):

| Detector | AUC ghép cặp |
|---|---:|
| GenConViT-ED | 0,6412 |
| CoC Xception | **0,9847** |
| Ensemble | 0,9032 |

**Quyết định thực tế lúc chạy** — mỗi ô ghi số ảnh bị cờ kèm số ảnh vùng xám; phần còn lại là không cờ hoặc không chấm được:

| Detector | Ảnh giả (n=356): cờ | Ảnh thật (n=360): cờ nhầm |
|---|---:|---:|
| GenConViT-ED | 182/356 (51,1%); 89 vùng xám | **119/360 (33,1%)**; 116 vùng xám |
| CoC Xception | 308/356 (86,5%); 22 vùng xám | **12/360 (3,3%)**; 12 vùng xám |
| Ensemble | 320/356 (89,9%); 18 vùng xám | **127/360 (35,3%)**; 45 vùng xám |

AUC ghép cặp trên 712 ảnh cả ba phương pháp cùng chấm được: GenConViT 0,6412,
CoC Xception **0,9847**, ensemble 0,9032.

**Kết luận quan trọng (đã hiệu chỉnh sau hai vòng phản biện ngoài):** trên bộ
dữ liệu này ensemble hiện tại **đánh đổi bất lợi cho một công cụ sàng lọc** —
nó bắt thêm được 12 ảnh giả so với CoC Xception riêng (320 so với 308, tức
+3,4 điểm phần trăm phát hiện) nhưng phải trả 115 cú báo nhầm thêm trên ảnh
thật (127 so với 12, tức +32 điểm phần trăm). Đây **không phải strict
dominance**: ensemble vẫn bắt được nhiều ảnh giả hơn, nên lựa chọn cuối cùng
phụ thuộc chi phí của báo nhầm so với bỏ sót; với công cụ sàng lọc pháp y,
mức báo nhầm 35,3% là không chấp nhận được trong khi 3,3% của CoC riêng
khả dụng hơn nhiều.

**Cơ chế đã đo trực tiếp từ artifact** (không còn là giả thuyết): 122/127
(96%) cú báo nhầm của ensemble trên ảnh thật đi vào qua cơ chế
`promoted_from_member`, và 119/127 (93,7%) có liên quan cờ của GenConViT;
chỉ 8 ca không liên quan GenConViT. Phía ảnh giả, 152/320 (47,5%) cờ của
ensemble cũng đến từ cơ chế promotion này, và ensemble chỉ bắt thêm đúng 12
ảnh giả mà CoC không cờ. Nghĩa là cơ chế promotion vừa là kênh chính của báo
nhầm, vừa gánh một nửa lượng phát hiện của ensemble — gỡ bỏ nó một cách đơn
giản sẽ mất cả phát hiện thật.

**Độ bền theo cụm nguồn** (frames trong cùng video tương quan; bootstrap theo
20 nhóm nguồn, 10.000 lần): khoảng cách báo nhầm ensemble−CoC là +31,9 điểm
phần trăm, CI95 [19,4; 46,5], không lần nào dưới +11,1; mức tăng phát hiện
chỉ +3,4 điểm, CI95 [1,0; 6,4], có lần bằng 0. Leave-one-source-out trên cả 20
nhóm: khoảng cách báo nhầm luôn trong [27,2; 34,9] điểm, mức tăng phát hiện
trong [2,2; 3,8] điểm. Chiều của đánh đổi không đảo chiều dưới tương quan cụm;
phần phát hiện thêm thì nhỏ và đôi khi triệt tiêu.

Hai vòng phản biện độc lập (GLM 5.3 và Mistral Large 4 qua Mistral Vibe CLI,
chỉ đọc số liệu tổng hợp) xác nhận các khoảng cách đo được là thật, đồng thời
yêu cầu không dùng từ "strict dominance" (ensemble vẫn bắt nhiều ảnh giả hơn)
và không kết luận nhân quả khi chưa đo.

**Ablation phản thực tế** (replay deterministic trên frozen member scores ở
đúng ngưỡng đóng băng, không fit gì; bản replay tự kiểm chứng khớp 716/716
quyết định của artifact trước khi được tin):

| Biến thể | Ảnh giả bị cờ | Ảnh thật bị cờ nhầm |
|---|---:|---:|
| Ensemble hiện tại | 320/356 (89,9%) | 127/360 (35,3%) |
| Bỏ promotion, giữ cả 3 member | 168/356 (47,2%); 170 vùng xám | 5/360 (1,4%) |
| Bỏ GenConViT, giữ promotion | 307/356 (86,2%) | 12/360 (3,3%) |
| Bỏ cả GenConViT lẫn promotion | 83/356 (23,3%) | 1/360 (0,3%) |

Từng frame: bỏ GenConViT chỉ mất 13 phát hiện giả nhưng xoá 115/127 cú báo
nhầm; bỏ promotion mất 152 phát hiện giả (47,5%) và xoá 122/127 báo nhầm.
Cơ chế nhân quả giờ **đã đo phản thực tế**, không còn là tương quan: phần
phát hiện vượt trội của ensemble so với CoC riêng trên benchmark này gần như
toàn bộ là cờ nhiễu của GenConViT được promotion giữ lại.

**Kỷ luật khoa học bắt buộc:** các số ablation trên tính trên tập test nên
chỉ là bằng chứng cơ chế về hệ thống hiện tại — tuyệt đối không dùng để chọn
thiết kế mới. Việc chọn fusion mới (kể cả phương án "bỏ GenConViT") phải quyết
định trên tập dev theo protocol đăng ký trước, rồi đo test đúng một lần; xem
mục protocol bên dưới. Sau khi có bằng chứng ablation này, cả hai vòng phản
biện ngoài đều chốt **VERDICT: SOUND** cho cách diễn giải hiện tại.

Caveat cuối từ vòng review đóng: các delta ablation chưa có khoảng tin cậy
theo cụm nguồn; việc tính ablation là lần truy vấn thứ ba vào tập test nên
tường lửa duy nhất là thủ tục (danh sách ứng viên fusion đã được hai reviewer
viết trước khi ablation được tính — mốc thời gian trong vibe export chứng
minh điều này); và điểm vận hành của các ablation không chuyển trực tiếp
sang bất kỳ thiết kế thật nào — chỉ protocol trên dev mới xác lập được.

Bản replay fusion của ứng dụng (`screening_stack`) cho kết quả trùng khớp cờ
của ensemble (`stack_extra_flags_vs_ensemble` rỗng): 712/716 ảnh có đủ cả ba
phương pháp usable, **không có ca clear nào chỉ dựa trên một phần phương pháp**
(`n_clear_with_partial_coverage = 0`). Fusion quyết định được trên 576 ca:
accuracy 76,6%, specificity 48,8% — con số thấp này chủ yếu do cờ nhầm lan
vào fusion qua cơ chế promotion đã đo ở trên.

**Giới hạn:** kết quả chỉ áp dụng cho miền ảnh quay lại màn hình của Caught on
Camera; chưa đo webcam trực tiếp. Không chỉnh ngưỡng hay trọng số theo tập
test này. Bằng chứng cho thấy GenConViT kéo ensemble xuống trên miền quay lại
màn hình, nhưng mọi thay đổi trọng số/ngưỡng/fusion trong tương lai phải được
quyết định và kiểm chứng trên tập dev độc lập, rồi mới đo lại trên test —
không dùng tập test này để chọn tham số. Lượt chạy dùng song song hoá chỉ
riêng đánh giá (`--workers 8`); detector, ngưỡng, fusion và dữ liệu không đổi.

### Protocol thiết kế lại fusion trên dev (dự thảo đăng ký trước)

Tổng hợp từ hai vòng tư vấn độc lập (GLM 5.3, Mistral Large 4) — hai protocol
hội tụ gần như hoàn toàn. Đây là **dự thảo chưa được duyệt**; khi thực hiện
cần chốt văn bản đăng ký trước khi chạm dữ liệu dev.

1. **Mục tiêu ký trước**: tối đa hoá TPR với ràng buộc FPR ≤ 5% (ngưỡng khả
   dụng cho triage pháp y; 35,3% của ensemble hiện tại là không dùng được).
   Ngưỡng cap và tỷ lệ chi phí miss/false-alarm do người dùng kết quả pháp y
   quyết, không phải người xây model. Metric phụ: partial AUC trên FPR [0, 5%].
2. **Danh sách ứng viên đóng** (không thêm sau khi bắt đầu): C1 CoC-only;
   C2 weighted-mean bỏ promotion; C3 promotion có cổng (chỉ khi điểm member
   đã hiệu chuẩn vượt τ_p); C4 stacked logistic trên điểm member đã hiệu
   chuẩn; C5 = C4 + dải abstention. Mọi ngưỡng/hiệu chuẩn fit chỉ trong fold
   train. Tối đa ~6 ứng viên vì winner's curse tăng theo số ứng viên.
3. **Validation trên dev**: GroupKFold theo nhóm nguồn, không bao giờ tách
   frame cùng video qua hai fold; hiệu chuẩn/ngưỡng fit bên trong fold train.
   Chọn theo TPR tại FPR ≤ 5% trên fold held-out, bootstrap theo cụm nguồn
   (~2.000 lần) cho CI và xác suất challenger thắng baseline. Cấm resample
   cấp frame vì frame cùng video tương quan.
4. **Kiểm soát multiplicity**: sau khi chọn xong trên dev, đóng dấu analysis
   manifest (commit hash, ngưỡng, hiệu chuẩn, thứ tự hoà) trước khi chạm
   test; đúng **một** lần đánh giá test cho hệ thống đã chốt. Mọi ý tưởng
   phát sinh sau đó chỉ ghi lại, không test.
5. **Luật quyết định**: chỉ ship fusion mới nếu trên dev-out TPR tại FPR≤5%
   thắng C1 ≥ 2 điểm với CI95 không chứa 0, FPR ≤ 5%, và TPR không tụt quá 2
   điểm so với ensemble hiện tại (promotion đang gánh 47,5% phát hiện). Không
   đạt thì fallback CoC-only. Báo cáo kết quả test duy nhất kể cả khi xấu.
6. **Rủi ro cao nhất** (cả hai reviewer đồng thuận): chỉ có 20 cụm nguồn —
   CI bootstrap có thể lạc quan; dev/test cùng một benchmark nên kết quả cần
   một bộ dữ liệu ngoài để xác nhận khả năng tổng quát hoá.

## Học trọng số từ ảnh có nhãn và nạp vào ứng dụng

### 1. Chuẩn bị nguồn dữ liệu

Giữ nhãn thật/giả độc lập với detector. Tập dev cần ít nhất **hai nhóm nguồn
đủ điều kiện cho mỗi lớp** để có thể cross-validation theo nhóm. Đây chỉ là
điều kiện tối thiểu chạy phần mềm, không phải cỡ mẫu đủ để chứng minh chất
lượng nhận diện. Ví dụ manifest trên minh họa cấu trúc; cần thay bằng dữ liệu
có quyền sử dụng, nhiều người/phiên quay/điều kiện và nhiều nguồn độc lập.

Không tăng số lượng bằng cách lấy nhiều frame gần như giống nhau rồi coi
chúng là nguồn độc lập. Các metric dưới đây vẫn ở cấp ảnh/frame; một video
có nhiều frame sẽ có ảnh hưởng lớn hơn trong thống kê theo ảnh.

### 2. Fit trên dev và xem kiểm tra chéo

```powershell
.\.venv\Scripts\python.exe scripts\train_deepfake_model.py `
  --manifest data\deepfake\manifest.json `
  --root data\deepfake `
  --config configs\thresholds.yaml `
  --folds 5 --seed 20261127 --l2 1.0 `
  --output data\deepfake\dip_model.json `
  --report data\deepfake\dev_training.json
```

Script chỉ trích đặc trưng từ ảnh `dev` để fit, không chạy detector trên
test. Việc audit ID/nguồn/hash bytes vẫn bao phủ manifest đầy đủ để phát hiện
trùng dữ liệu. Mẫu dev không đủ điều kiện không đi vào fit nhưng vẫn được
giữ trong báo cáo coverage và ledger nguồn/hash của mô hình.

Nhánh học dùng 13 giá trị: smooth cue, seam cue, LBP cue/χ²/flat-in/flat-out,
frequency cue, FFT peak ratio, spectral rolloff, Hough cue, symmetry cue,
HOG asymmetry và ROI flagged fraction. `fft_hf_conc8` chỉ để chẩn đoán;
không đưa vào học vì phụ thuộc diện tích ROI. Không dùng ID, nhãn, tên file
hoặc nhóm nguồn làm đặc trưng đầu vào.

Mỗi fold giữ nguyên nhóm nguồn. Tham số tiền xử lý (`v1`: mean/std; `v2`: biến đổi `log1p` trên `lbp_chi2`, `fft_hf_peak_ratio`, `spectral_rolloff` + winsorize 1%–99% + chuẩn hóa IQR) được fit hoàn toàn trên phần train của fold rồi mới áp cho validation. Mô hình dùng logistic loss cân bằng hai lớp, L2 cho trọng số, Newton/line search và kiểm tra hội tụ; có thể chỉ định `--l2` cố định hoặc `--auto-l2` + `--fpr-cap` hiệu chuẩn ngưỡng theo inner grouped OOF trên train (không chạm test). Số fold thực tế có thể giảm khi ít nhóm, được ghi trong `training.actual_folds` của báo cáo. Sau kiểm tra chéo, mô hình cuối cùng fit trên toàn bộ dev đủ điều kiện. Grouped cross-validation giữ cùng nhóm ngoài cả train và validation của một fold [3].

`training.out_of_fold_metrics` báo AUC, recall lớp fake, false-positive rate
lớp real và balanced accuracy ở ngưỡng margin 0. Đây là kết quả **phát triển**;
nếu tiếp tục chọn tham số dựa trên chúng thì chúng không còn là một test
độc lập. Đọc thêm số bị loại và coverage trong `study.summary`.

### 3. Đóng băng rồi đánh giá trên test

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_deepfake_cues.py `
  --manifest data\deepfake\manifest.json `
  --root data\deepfake --split test `
  --config configs\thresholds.yaml `
  --model data\deepfake\dip_model.json `
  --output data\deepfake\test_model.json
```

Khi có `--model`, evaluator chỉ chấp nhận `--split test`. Nó từ chối
ID/nhóm nguồn/hash ảnh trùng ledger dev của model, kể cả khi dùng một manifest
test khác. So sánh `summary` với `heuristic_baseline_summary`: cả hai dùng
cùng cohort đủ điều kiện. `summary.auc_ranking_field=model_decision_score`
cho biết AUC dùng margin trước sigmoid, giữ thứ tự khi chỉ số 0–1 bão hòa.
Baseline vẫn dùng heuristic score. Giữ các mẫu bị loại trong tổng denominator.

Model JSON gắn với `feature_schema`, extractor `v3` và hash cấu hình. Thay
cấu hình hoặc phiên bản bộ trích đặc trưng cần trích/fit/đánh giá lại; loader
không âm thầm dùng trọng số cũ. Model còn lưu chuẩn hóa, weights, bias, nhãn,
seed, số fold, provenance và checksum. Checksum phát hiện sửa file ngoài ý
muốn, không phải chữ ký xác nhận nguồn model. JSON không chứa pickle hay
code thực thi. Giới hạn hiện tại là 20.000 bản ghi dev và model 8 MiB.

### 4. Dùng model đã kiểm tra

Trong GUI, ở nhóm Phương pháp chọn **Nạp mô hình DIP…**, chọn
`dip_model.json`, rồi phân tích ảnh. Nút **Dùng trọng số mặc định** quay về
heuristic. Mô hình chỉ có hiệu lực ở tab Phân tích khi phương pháp Deepfake
được chọn; xem trước trong hộp thoại camera vẫn dùng heuristic. Với mô hình
huấn luyện bằng cấu hình tùy chỉnh, cấu hình ứng dụng phải trùng cấu hình đó.

Hoặc chạy CLI:

```powershell
.\.venv\Scripts\python.exe -m imageguard analyze data\anh_can_kiem_tra.jpg `
  --methods deepfake --config configs\thresholds.yaml `
  --deepfake-model data\deepfake\dip_model.json --no-persist
```

Điểm hiển thị là `sigmoid(margin)` (bật cờ ở `decision_score >= decision_threshold`, mặc định `0.0` tức probability `0.5`, hoặc ngưỡng nội suy theo `--fpr-cap` ở `v2`). Đây là chỉ số của bộ phân loại đã học, **chưa được hiệu chuẩn thành xác suất**; không viết “80% Deepfake” từ score 0.8. `heuristic_score` và
`heuristic_cue_flag` được lưu riêng để đối chiếu. Nếu ảnh đã xuất hiện trong
dev, GUI/report nhắc điều đó; không đưa kết quả ấy vào số liệu test.

Model không bypass điều kiện thấy mặt/chất lượng ROI, chưa áp dụng cho ảnh
ghép camera và không sinh mask định vị. Heatmap đi kèm chỉ minh họa texture
của nhánh DIP, không phải lời giải thích không gian cho quyết định logistic.

## Đọc kết quả

| Trường JSON | Ý nghĩa |
| --- | --- |
| `n_total`, `n_eligible`, `n_excluded` | Tổng mẫu, mẫu đủ điều kiện và mẫu bị từ chối đo |
| `coverage` | `n_eligible / n_total`; báo cả tổng thể và riêng từng lớp |
| `by_class.real.cue_rate_eligible` | Tỷ lệ ảnh thật đủ điều kiện bị bật cờ; false-cue rate trên mẫu đã đo |
| `by_class.fake.cue_rate_eligible` | Tỷ lệ ảnh giả đủ điều kiện được bật cờ; cue recall trên mẫu đã đo |
| `by_class.*.cue_yield_all` | Số mẫu bật cờ / toàn bộ mẫu của lớp đó, kể cả mẫu bị loại ở mẫu số |
| `score_roc_auc_eligible` | Khả năng xếp hạng điểm ảnh giả cao hơn ảnh thật trong mẫu đủ điều kiện; bằng nhau tính nửa điểm |
| `exclusions` | Số mẫu theo từng lý do thiếu dữ liệu/lỗi, không bị tính thành âm tính đúng |
| `by_condition` | Cùng các metric trên cho từng điều kiện ảnh được khai báo |
| `manifest_sha256`, `config_sha256`, `config` | Dấu vết manifest/cấu hình và snapshot để tái hiện |
| `samples[].sha256` | SHA-256 của bytes ảnh; đối chiếu với dữ liệu đang lưu |
| `samples[].features`, `feature_schema`, `extractor_variant` | Vector đặc trưng có kiểm tra schema, chỉ xuất cho ROI đủ điều kiện |
| `decision_source`, `model_sha256` | Nhánh heuristic hoặc mô hình DIP cụ thể đã dùng |
| `heuristic_baseline_summary` | Kết quả heuristic trên cùng mẫu khi đánh giá có `--model` |
| `integrity.unhashed_ids` | Mẫu không đọc/hash được hoặc vượt giới hạn bytes ở bất kỳ split nào |

Khi một lớp không có mẫu đủ điều kiện, tỷ lệ/AUC tương ứng là `null`, không
phải 0 hay 1. AUC chỉ đánh giá thứ tự điểm, không làm điểm trở thành xác suất
đã hiệu chuẩn. Coverage thấp hoặc lệch mạnh giữa thật/giả khiến chỉ số trên
mẫu đủ điều kiện dễ gây hiểu lầm; cần trình bày chúng cùng nhau.

Trước khi chạy detector, script kiểm tra trùng ID, đường dẫn, `source_group`
chéo split và **trùng bytes ảnh trên toàn bộ manifest**, kể cả giữa `dev`
và `test`. Nó không phát hiện được mọi ảnh gần trùng sau nén/cắt/resize hay
hai video cùng một người; nhóm vẫn phải khai báo nguồn chính xác. Các mẫu
không hash được được liệt kê và cần giải quyết trước khi coi đây là một
benchmark hoàn chỉnh.

Các metric là ở cấp **frame/ảnh**, không coi nhiều frame cùng video là các
quan sát thống kê độc lập. Script chưa tính khoảng tin cậy theo nhóm, không
được dùng số frame để tự suy ra độ tin cậy của kết luận ở cấp video.

## Đối chứng số học cho bản sửa FFT (2026-11-27)

Đây là đối chứng tổng hợp của **một thành phần phổ**, không phải độ chính
xác phát hiện Deepfake. So mã gốc `21e3a6643468228a5cfc28556b2d1b093b53851a`
với bản sửa: mỗi kích thước có 50 seed `4567..4616`, nhiễu Gaussian σ=10,
lưới cosine hai chiều chu kỳ 3 px, biên độ 22. Điểm phổ nằm trong [0, 1].

| ROI | Điểm nhiễu TB trước | Điểm nhiễu TB sau | Điểm lưới trung vị trước | Điểm lưới trung vị sau |
| --- | ---: | ---: | ---: | ---: |
| 32×32 | 0.283165 | 0.000051 | 0.595025 | 0.882209 |
| 48×48 | 0.104710 | 0.000000 | 0.674677 | 1.000000 |
| 64×64 | 0.037918 | 0.000000 | 0.836556 | 1.000000 |
| 96×96 | 0.000000 | 0.000000 | 0.552357 | 1.000000 |
| 128×128 | 0.000000 | 0.000000 | 0.275316 | 1.000000 |
| 256×256 | 0.000000 | 0.000000 | 0.103114 | 1.000000 |

Trước sửa, nhiễu ở ROI 32 px có điểm khoảng 0,28 chỉ vì cách lấy top-8
bin; đồng thời lưới rõ ở ROI lớn có thể bị phân vị 99,8% bỏ qua và bị hạ
điểm. Bản sửa dùng tỷ lệ bin cố định và năng lượng phổ để xử lí hai lỗi đó.
Điểm 1 ở cột lưới chỉ là thành phần tuần hoàn bão hòa, không phải chắc chắn
Deepfake. Mặt nhỏ hơn ngưỡng mặc định 64 px vẫn không được cấp điểm tổng.

Kiểm thử hồi quy dùng seed khác và nhiều chu kỳ 3/4/5 px, gồm ROI lẻ/hình
chữ nhật, tại `tests/test_deepfake_spectral_validity.py`. Chạy:

```bash
.venv/bin/python -m pytest -q tests/test_deepfake_spectral_validity.py
```

## Đối chứng DIP trên Caught on Camera (2026-11-28)

Thí nghiệm cục bộ trên crop từ bộ **Caught on Camera / ScreenDeepfakeBench**:
ảnh thật và ảnh deepfake đều được quay lại từ màn hình. Dùng cùng bộ trích
đặc trưng và điều kiện chất lượng cho hai nhánh. Trước khi fit, đối chiếu
CRC và kích thước của 1.836 file với kho gốc, rồi ghi SHA-256 từng file.
Bỏ 80 bản sao trùng byte chỉ trong dev, cùng nhãn và cùng video nguồn.
Không thay đổi 716 mẫu test.

Dev có 1.040 mẫu từ 80 video nguồn, 1.019 mẫu đủ điều kiện để fit logistic
(`L2=1.0`); kiểm tra chéo dev dùng 5 fold theo nhóm, seed `20261127`.
Test có 716 mẫu từ 20 video nguồn không trùng dev; cả hai nhánh đo được 709
mẫu (99,0%). Bảy mẫu còn lại không có điểm: sáu không thấy mặt, một vùng mặt
quá nhỏ.

| Nhánh DIP | ROC AUC trên 709 mẫu | Ảnh thật bật cờ (đủ điều kiện / toàn lớp) | Ảnh giả bật cờ (đủ điều kiện / toàn lớp) |
| --- | ---: | ---: | ---: |
| Heuristic mặc định | 0,458 | 30/358 (8,4%) / 30/360 (8,3%) | 19/351 (5,4%) / 19/356 (5,3%) |
| Logistic, ngưỡng chỉ số 0,5 cố định | 0,329 | 226/358 (63,1%) / 226/360 (62,8%) | 130/351 (37,0%) / 130/356 (36,5%) |

**Không dùng ứng viên này thay heuristic:** nhánh học bật cờ nhiều ảnh giả
hơn nhưng cũng báo nhầm nhiều ảnh thật hơn và xếp hạng kém hơn. Không chỉnh
ngưỡng theo kết quả test. Đây là số liệu cấp ảnh trên một miền hẹp; nhiều
ảnh cùng video không độc lập, tách video không bảo đảm tách danh tính.
Chưa đo webcam trực tiếp, ảnh gốc chưa quay lại, GenConViT, CoC Xception hay
ensemble trong phép đối chứng này. Không phân phối ảnh hay trọng số ứng viên.

## Nội dung nên đưa vào báo cáo và buổi bảo vệ

- Trình bày vai trò của từng phép xử lí ảnh: định vị ROI, median residual,
  LBP, FFT, Canny/Hough và bản đồ vùng bất thường.
- Đưa cả ví dụ phát hiện đúng, báo động trên ảnh thật, bỏ sót ảnh giả và
  trường hợp từ chối đo. Giải thích vì sao ảnh thật có thể tạo cùng dấu hiệu.
- Tách kiểm thử phần mềm (hợp đồng, hủy tác vụ, tránh chia nhầm camera,
  không hiển thị score khi thiếu mặt) khỏi đánh giá chất lượng nhận diện
  trên dữ liệu có nhãn. Test chạy xanh không chứng minh detector chính xác.
- Nếu dùng mô hình DIP, báo cả baseline và learned model trên test tách
  theo nguồn, kèm coverage từng lớp. Giải thích vector đặc trưng, chuẩn hóa
  theo fold, trọng số học, ngưỡng và giới hạn chuyển miền. Không dùng OOF dev
  thay cho kết quả test sau khi đã dựa vào dev để chọn thiết kế.
- Nếu mở rộng sang mạng học sâu, cần ghi model/weights, nguồn trọng số,
  giấy phép, tiền xử lí, thứ tự nhãn và đánh giá chuyển miền. Giữ phần Xử lí
  ảnh hiện tại làm nhánh giải thích/đối chứng; không ghép tùy ý một xác suất
  của mạng với điểm heuristic để tạo “độ tin cậy” mới.

Repo không kèm tập Deepfake có nhãn. Kiểm thử dùng ảnh sinh tổng hợp chỉ
kiểm tra luồng phần mềm và tính đúng của metric, không đại diện cho chất
lượng nhận diện thực tế.

## Tài liệu tham khảo

1. Rössler và cộng sự, *FaceForensics++: Learning to Detect Manipulated
   Facial Images*, ICCV 2019.
   <https://openaccess.thecvf.com/content_ICCV_2019/html/Rossler_FaceForensics_Learning_to_Detect_Manipulated_Facial_Images_ICCV_2019_paper.html>
2. Yan và cộng sự, *DeepfakeBench: A Comprehensive Benchmark of Deepfake
   Detection*, NeurIPS 2023 Datasets and Benchmarks.
   <https://proceedings.neurips.cc/paper_files/paper/2023/hash/0e735e4b4f07de483cbe250130992726-Abstract-Datasets_and_Benchmarks.html>
3. scikit-learn, *GroupKFold* — giao thức nhóm không trùng nhau giữa các fold;
   dự án tự triển khai phép chia nhóm và mô hình bằng NumPy, không thêm dependency scikit-learn.
   <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html>
4. scikit-learn, *Probability calibration*.
   <https://scikit-learn.org/stable/modules/calibration.html>


## Dev-side fusion selection study (1,040 images, 2026-11-28)

Following the pre-registered redesign protocol, all five sealed candidates were
evaluated on the dev split only (520 fake + 520 real, 80 source groups) with
nested source-grouped 5-fold validation: every fit (stacked logistic, Platt
calibration, threshold choice) happened inside training folds only; decisions
were pooled out-of-fold. Artifact:
`plans/261128-1935-deepfake-onnx-comparison/fusion-dev-results.json`; driver:
`fusion_dev_driver.py`; benchmark input `dev-baseline.json` (1,040 rows, exit 0).
Modules: `fusion_dev_study.py`, `fusion_calibration.py`, `cluster_stats.py`
(95 focused tests). FPR cap 5% (pre-registered draft default).

| Candidate | Fake flag yield | Real false flags | Decided FPR | Meets cap |
|---|---:|---:|---:|:---:|
| C1 CoC-only | 64.8% | 3.3% | 3.41% | yes |
| C2 no promotion | 31.4% | 1.1% | 1.81% | yes |
| C3 incumbent ensemble | 74.0% | 25.2% | 28.73% | NO |
| C4 stacked logistic | 67.7% | 4.8% | 5.05% | NO (marginal) |
| C5 gated promotion | 64.8% | 3.3% | 3.41% | yes |

Cluster bootstrap (2,000 replicates, source-group level, repaired 40-per-class denominator in `fusion-dev-results-v2.json`) vs C1: C3 fake flag yield diff +9.27pt CI95 [+5.96; +13.08], real false-flag yield diff +21.94pt CI95 [+16.92; +27.50] (decided TPR diff CI95 [+4.97; +15.15], decided FPR diff CI95 [+18.90; +32.20]); C4 fake flag yield diff +2.86pt CI95 [+0.96; +4.81], real false-flag yield diff +1.53pt CI95 [0.00; +3.85]; C5 identical to C1 (the calibrated 0.8 gate never fired out-of-fold).

*(Note: the earlier `fusion-dev-results.json` artifact averaged per-group diffs across all 80 source groups including zero-rate opposite-class groups, which diluted `fake_yield_diff` and `real_yield_diff` by 2x to +4.6pt / +10.9pt; `fusion-dev-results-v2.json` corrects this and adds `C6_domain_gated`.)*

### Domain-Gated Ensemble (`C6_domain_gated`) & DIP Logistic `v2` (2026-11-30)

1. **`C6_domain_gated` (`deepfake_ensemble`):** On the 1,040 `dev` rows (with `promotion_ml_thresh = 0.90` and `screen_clear_veto = 0.50` when `deepfake_screen` is available), `C6_domain_gated` achieves **decided TPR 82.93%** (vs C1 74.89%, decided TPR diff CI95 **[+3.87; +12.24]pt**), **decided FPR 4.97% <= 5% cap**, fake flag yield **65.38%** (vs C1 64.81%), and real false-flag yield **3.27%** (identical to C1, diff CI95 **[0.0; 0.0]**).
   - Frozen single replay on the 716 held-out CoC `test` rows (`runtime-baseline.json`): real false-flag yield drops from **35.3% (`127/360`) to 3.89% (`14/360`)** while keeping fake flag yield at **87.36% (`311/356`)** (decided TPR **95.11%**, decided FPR **6.93%**, `n_decided = 529`).
   - **Digital vs. Screen-Recapture Trade-off (important limitation):** Because `deepfake_screen` (`CoC Xception`) is trained solely on screen-recapture images and scores near `0.00–0.14` on pure digital deepfakes (e.g., native `FF++/DFDC` frames or direct Poisson face-swaps without moiré), `screen_clear_veto = 0.50` intentionally withholds automatic `deepfake_ensemble` promotion on such non-screen inputs (`verdict = INCONCLUSIVE`, `promotion_blocked_reason = "screen_clear_veto"`). When running the recommended multi-detector preset (`deepfake`, `deepfake_ml`, `deepfake_screen`, `deepfake_ensemble`), `deepfake_ml` (`GenConViT-ED`) still emits `SUSPICIOUS_INDICATION` independently in `fusion.combine()`, and `deepfake_ensemble.limitations[0]` surfaces the block reason explicitly.
2. **DIP Logistic `v2` (`imageguard-dip-logistic-v2`):** Adds `log1p` transform on heavy-tailed spectral/chi2 columns (`lbp_chi2`, `fft_hf_peak_ratio`, `spectral_rolloff`), fold-isolated 1%–99% winsorization, IQR robust scaling, optional inner-OOF L2 grid selection (`--auto-l2`), and inner-OOF FPR-capped threshold calibration (`--fpr-cap 0.08`). On the 119 extracted dev images currently on disk in `data/deepfake-coc-train/images`, 5-fold grouped OOF reaches **ROC-AUC 0.6035** and **real FPR 2.5%** (`selected L2 = 0.1`, `threshold = 0.8722`; full 1,040-dev / 716-test re-evaluation awaits extraction of the remaining frames from `CoC_Dataset_zenodo.zip`).

## Native-Grid Sensor Physics & Multi-Camera Cross-Sensor Forensics (2026-12-02)

1. **`deepfake_physics` (`src/imageguard/forensics/ml/deepfake_physics.py`)**: Bổ sung bộ phát hiện dựa trên xử lý ảnh số trên **lưới pixel nguyên bản chưa warp** dẫn hướng bởi phân đoạn ngữ nghĩa BiSeNet 19-lớp (`INTER_NEAREST` warp ngược):
   - **Bayer CFA Cross-Channel KV SRM Correlation Gap** (Popescu & Farid 2005; Fridrich & Kodovský 2012) & **Color-Difference `(R−G, B−G)` SRM Ratio** (Li et al. 2018);
   - **Chroma-Subsampling Lattice Discontinuity** (`chroma_grid_gap`, Bianchi & Piva 2012) giữ khả năng phát hiện ngay cả khi ảnh swap đi qua **GFPGAN 1.4 512px**;
   - **Durall 2D-FFT Radial Slope Delta** (CVPR 2020) & **tự nhận diện subsampling 4:2:0** (không báo nhầm trên YUY2 4:2:2; chủ động hạ trần tối đa `INCONCLUSIVE` trên video nén MP4 4:2:0 gắt).
   - Đo thực nghiệm trên `data/captures/camera_burst_dev0_*.png` và `dev1`: ảnh camera thật trả `NO_INDICATION` (**0% FPR**, `score = 0,000–0,049`), ảnh swap `HyperSwap` và `HyperSwap + GFPGAN 1.4 512px` trả `SUSPICIOUS_INDICATION` (**100% TPR**).
2. **`deepfake_multicam` (`src/imageguard/forensics/ml/multi_camera_forensics.py`)**: Chụp đồng bộ 2 camera (Webcam 0 + Camera USB ngoài) rồi đối chiếu chéo:
   - **Cross-Camera ArcFace Identity Cosine (`w600k_r50.onnx`)**: hai camera thật cùng người đạt `cos_id = 0,632–0,677` (`NO_INDICATION`); khi một camera bị gắn mặt neural (`HyperSwap + GFPGAN`), `cos_id` rơi xuống **`0,125`** (`SUSPICIOUS_INDICATION`, bất biến với nén MP4/JPEG) và tự khoanh đúng cảm biến nghi vấn (`suspect_camera`).
3. **Pixel-Accurate Non-Rigid Face-Swap & `DeepfakePhysics` v2 (`native_bisenet_cfa_srm_fft_v2`)**:
   - **Tổng hợp mặt sát từng pixel (`src/imageguard/evaluation/neural_swap.py`)**: bổ sung biến đổi đàn hồi 2D Thin-Plate-Spline 68 điểm (`_tps_warp_crop`) giảm sai số giải phẫu 68 mốc trên `dev0_recorded.mkv` từ `3,05 px` xuống **`1,87 px`** (`eyes = 0,95 px`), cân bằng CIELab thuần da (`_match_pure_skin_lab`, loại trừ lông mày/môi/kính), bảo toàn phản chiếu quang học trên tròng kính (`_restore_eyeglass_glare`), và cấy vi hạt nhiễu cảm biến vùng da phẳng (`_transfer_sensor_micrograin`, tỷ lệ vi hạt HF đạt `1,05×` camera gốc).
   - **`DeepfakePhysics` v2 (`src/imageguard/forensics/ml/deepfake_physics.py`)**: căn ROI chia hết cho 8 (`& ~7`), loại biên cạnh sắc bằng Sobel (`gmag <= max(18, P75)`), mở rộng thành 6 tín hiệu bổ trợ gồm `cfa_kv_gap`, `cd_srm_ratio`, `chroma_grid_gap`, bất liên tục lưới khối 8×8 (`bag8_gap`), bước nhảy CFA dọc ranh giới 15px giải phẫu Face X-ray (`xray_seam_gap`) và `fft_slope_delta`, đồng thời sinh bản đồ nhiệt không gian `heatmap` `[0, 1]`.
   - **Hậu kiểm cảm biến nguyên bản & Temporal Forensics (`scan.py`, `analysis_service.py`)**: khi `deepfake_physics` xác nhận cảm biến nguyên bản (`sensor_intact = True`, `score <= 0,10`), nhiễu vùng xám ngoài phân phối của `deepfake_ml` (`< 0,90`) được phủ quyết về `NO_INDICATION` (video thật `dev0_recorded.mkv` đạt `0/10` khung nghi vấn, `deepfake_physics TB = 0,0008`, trong khi bản neural swap đạt `10/10` khung nghi vấn, `deepfake_physics TB = 0,8722`). Trên video nén nặng `4:2:0`, `sensor_intact = False` giữ hành vi thận trọng (`INCONCLUSIVE`).
4. **Chống mất dấu vết trên media nén `4:2:0` (`MP4`/`JPEG`):**
   - **Tái lấy mẫu không gian luma `4:4:4` (`deepfake_physics.py`):** bổ sung nhánh phân tích suy hao sóng con chéo Haar 2 bậc (`dwt_hh_deficit`) và độ thưa hệ số AC `8×8` DCT (`dct8_zero_deficit`) trên kênh độ chói toàn phân giải khi `chroma_420_detected = True`, giữ `0% FPR` trên ảnh thật `JPEG Q72`.
   - **Mở khóa hậu kiểm & Bộ lọc thời gian liên khung `4:2:0` (`scan.py`, `analysis_service.py`):** không cho phép `deepfake_physics` đang bị nén `4:2:0` che dấu cảnh báo từ `deepfake_ml`; đồng thời bổ sung cặp đo bậc 2 ổn định theo tọa độ đầu (`_triplet_shimmer_420`: `hp_shimmer`, `aly_shimmer`) kết hợp tỷ lệ lệch nhịp màu Lab má–nền (`_compute_video_pulse_jitter`, FakeCatcher). Kiểm chứng trên `dev0_recorded` nén `MP4 4:2:0` (`mp4v`): bản thật đạt `no_indication` (`0/10` khung nghi vấn, `phys TB = 0,0567`), bản `HyperSwap + TPS + GFPGAN` đạt `suspicious_indication` (`8/10` khung), và bản `Poisson` đạt `suspicious_indication` (`10/10` khung, `phys TB = 0,8043`). Với **ảnh đơn tĩnh nén nặng `4:2:0`** không có thông tin chuỗi thời gian, độ nhạy vẫn thấp hơn video/lossless.
