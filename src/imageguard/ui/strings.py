"""Mọi text UI tập trung tại đây — tiếng Việt, bị test_integrity_strings quét.

Nguyên tắc wording: nói "dấu hiệu", không nói "kết luận"; KHÔNG dùng màu
đỏ/xanh tuyệt đối cho verdict (đỏ = phán có tội, xanh = minh oan — cả hai
đều overclaim cho công cụ phân tích tự động).
"""

APP_TITLE = "ImageGuard Forensics"
PROJECT_TOPIC = (
    "Xây dựng hệ thống phát hiện và định vị dấu hiệu giả mạo ảnh số kết hợp "
    "xử lý ảnh cổ điển và sàng lọc đa camera"
)
PROJECT_TEAM = (
    "Nhóm thực hiện gồm Nguyễn Tiến Sơn, Trần Thị Ngọc Quyên và Trương Gia Kiệt"
)

ENHANCE_AI_BANNER = (
    "Dạng xem này dùng mô hình AI; một số chi tiết có thể do mô hình tạo ra. "
    "Đây không phải bằng chứng; phân tích dấu hiệu vẫn dựa trên file gốc."
)

VERDICT_LABEL = {
    "suspicious_indication": "Có dấu hiệu nghi vấn",
    "no_indication": "Không thấy dấu hiệu",
    "inconclusive": "Không đủ bằng chứng",
    "not_applicable": "Không áp dụng",
    "error": "Lỗi",
}

VERDICT_COLOR = {  # trung tính có chủ đích — không đỏ/xanh phán quyết
    "suspicious_indication": "#d97706",  # cam
    "no_indication": "#6b7280",  # xám
    "inconclusive": "#b7791f",  # vàng đất trung tính
    "not_applicable": "#9ca3af",
    "error": "#7c3aed",
}

METHOD_LABEL = {
    "copy_move_keypoint": "Tìm vùng sao chép theo điểm mốc",
    "copy_move_block": "Tìm vùng sao chép theo khối",
    "ela": "Kiểm tra dấu nén JPEG",
    "exif_audit": "Kiểm tra metadata EXIF",
    "noise_inconsistency": "So nhiễu giữa các vùng",
    "noise_local": "Tìm vùng nhiễu bất thường",
    "frequency_analysis": "Kiểm tra kết cấu ảnh",
    "splicing_cues": "Tìm dấu hiệu cắt ghép",
    "splicing_trufor": "Khoanh vùng cắt ghép bằng AI",
    "deepfake_cues": "Kiểm tra viền và chi tiết khuôn mặt",
    "deepfake_ml": "Dò giả mạo khuôn mặt bằng AI",
    "deepfake_screen_coc": "Dò giả mạo qua màn hình",
    "deepfake_physics": "Kiểm tra dấu vết camera",
    "deepfake_multicam": "Đối chiếu hai camera",
    "deepfake_ensemble": "Dò giả mạo tổng hợp",
    "deepfake_sbi": "Tìm dấu vết hòa trộn khuôn mặt",
    "deepfake_effort": "Dò giả mạo trên hình nén",
    "aigen_cues": "Tìm dấu hiệu ảnh do AI tạo",
    "deepfake": "Dấu hiệu Deepfake / AI",
}

METHOD_HELP_GROUPS = {
    "Kiểm tra ảnh": {
        "copy_move_keypoint": "So các điểm nổi bật để tìm vùng lặp trong cùng ảnh.",
        "copy_move_block": "So các ô ảnh nhỏ để tìm những mảng bị sao chép.",
        "ela": "Nén lại ảnh JPEG để tìm vùng có mức thay đổi khác thường.",
        "noise_inconsistency": "So độ nhiễu giữa các vùng để tìm chỗ khác biệt.",
        "noise_local": "Khoanh vùng nhỏ có độ nhiễu lệch với vùng xung quanh.",
        "frequency_analysis": "Hiện biểu đồ chi tiết ảnh và đo dấu vết nén theo khối.",
        "splicing_cues": "Đối chiếu độ nhiễu và dấu nén để tìm dấu hiệu cắt ghép.",
        "splicing_trufor": "Dùng AI để khoanh vùng có dấu hiệu bị chỉnh sửa hoặc cắt ghép.",
    },
    "Khuôn mặt, camera và ảnh AI": {
        "deepfake_cues": "Tìm dấu hiệu ghép mặt ở đường viền và kết cấu quanh mặt.",
        "deepfake_physics": "Kiểm tra dấu vết cảm biến quanh mặt để tìm dấu hiệu ghép sửa.",
        "deepfake_ml": "Dùng mô hình AI để tìm dấu hiệu giả mạo trong vùng khuôn mặt.",
        "deepfake_screen_coc": "Tìm dấu hiệu giả mạo khuôn mặt trong ảnh do camera chụp lại từ màn hình.",
        "deepfake_multicam": "So khuôn mặt và dấu vết hình ảnh giữa hai camera.",
        "deepfake_ensemble": "Gộp kết quả từ nhiều bộ dò để đánh giá dấu hiệu giả mạo.",
        "deepfake_sbi": "Tìm dấu hiệu khi một khuôn mặt được ghép và hòa vào ảnh.",
        "deepfake_effort": "Tìm dấu hiệu giả mạo khuôn mặt trong ảnh hoặc khung video đã nén.",
        "aigen_cues": "Xem kết cấu và độ nhiễu để tìm dấu hiệu ảnh do AI tạo.",
    },
}

METHOD_HELP = {
    method: description
    for group in METHOD_HELP_GROUPS.values()
    for method, description in group.items()
}

ENHANCE_OP_SUPER_RES = "Siêu phân giải cổ điển (Bicubic + IBP)"
ENHANCE_OP_CAM_CALIBRATE = "Hiệu chuẩn Cảm biến & Khớp màu Camera"
ENHANCE_OP_FREQ_SHARPEN = "Khử nhiễu & Làm nét Miền tần số (FFT)"
CAMERA_BTN_OPEN = "Chụp từ Camera…"
CAMERA_DIALOG_TITLE = "Thu nhận khung hình từ Camera"
CAMERA_SOURCE_WEBCAM = "Webcam máy tính (Thiết bị 0)"
CAMERA_SOURCE_USB = "Camera USB ngoài (Thiết bị 1..5)"
CAMERA_SOURCE_DUAL = "Chụp song song cả 2 Camera (Webcam 0 + Camera ngoài IoT/USB)"
CAMERA_SOURCE_IOT = "Camera IP / IoT ngoài (HTTP Snapshot URL)"
CAMERA_FORENSIC_RULE_NOTE = (
    "Nguyên tắc xử lý ảnh: Luôn đưa khung hình gốc từ cảm biến vào nhánh "
    "Phân tích (Forensics / Deepfake) trước; nhánh Khôi phục / Siêu phân giải "
    "chỉ dùng để hỗ trợ quan sát."
)
CAMERA_BTN_PROBE = "Quét cổng Camera"
A11Y_CAMERA_OPEN = "Chụp khung hình trực tiếp từ webcam hoặc camera ngoài"

BTN_DEMO_SAMPLE = "Tạo kịch bản ảnh mẫu…"
BTN_OPEN_SAMPLE = "Chọn ảnh mẫu…"
SAMPLE_GALLERY_TITLE = "Chọn ảnh mẫu"
SAMPLE_GALLERY_HINT = "Chọn một ảnh để mở cùng các phương pháp phù hợp."
SAMPLE_GALLERY_FAILED = "Không mở được ảnh mẫu. Hãy thử lại."
SAMPLE_GALLERY_LABELS = {
    "clean": "Ảnh đối chứng",
    "copymove": "Ảnh có vùng sao chép",
    "splicing": "Ảnh có vùng cắt ghép",
    "jpeg": "Ảnh JPEG có dấu nén khác nhau",
    "deepfake": "Khuôn mặt mô phỏng",
}
DEMO_DIALOG_TITLE = "Bộ tạo kịch bản kiểm thử Forensics & Deepfake"
A11Y_DEMO_SAMPLE = "Tạo ảnh mẫu tổng hợp để kiểm chứng phát hiện thao túng"
DEMO_FACESWAP_RADIO = "5. Gắn Deepfake khuôn mặt (Face-Swap trên ảnh thật / Webcam)"
DEMO_FACESWAP_DESC = (
    "Ghép khuôn mặt nguồn vào ảnh đích (Webcam/USB/ảnh chân dung) qua 5 mốc YuNet, "
    "khớp màu Lab và Poisson Seamless Cloning để kiểm thử phát hiện Deepfake trực tiếp."
)
DEMO_FACESWAP_TARGET_LBL = "Ảnh đích (Webcam/ảnh gốc):"
DEMO_FACESWAP_SOURCE_LBL = "Ảnh mặt nguồn (Deepfake):"
DEMO_FACESWAP_BLEND_LBL = "Kiểu ghép mặt:"
DEMO_FACESWAP_BTN_BROWSE = "Chọn ảnh nguồn…"
DEMO_FACESWAP_ERR_EMPTY = "Vui lòng chọn đầy đủ cả tệp ảnh đích và ảnh mặt nguồn."

BTN_PRESET_DEFAULT = "Dùng thiết lập đã lưu"
BTN_PRESET_CAMERA = "Chế độ Camera / AI"
BTN_PRESET_ALL = "Tất cả"
BTN_DEEPFAKE_MODEL = "Chọn mô hình vùng mặt…"
BTN_DEEPFAKE_MODEL_CLEAR = "Dùng bộ dò vùng mặt có sẵn"
HELP_DEEPFAKE_MODEL = "Chọn tệp mô hình cho mục kiểm tra viền và chi tiết khuôn mặt."
HELP_DEEPFAKE_MODEL_CLEAR = "Khôi phục cách kiểm tra ban đầu sau khi đã chọn mô hình riêng."
DEEPFAKE_MODEL_DEFAULT = "Đang dùng thiết lập có sẵn để kiểm tra vùng mặt."
DEEPFAKE_MODEL_SELECTED = (
    "Đã nạp {name} cho mục "
    f"{METHOD_LABEL['deepfake_cues']}."
)
DEEPFAKE_MODEL_LOAD_ERROR = "Không dùng được mô hình: {reason}"
DEEPFAKE_MODEL_APPLIED = (
    "Đang dùng trọng số học từ dữ liệu dev; chỉ số 0–1 chưa hiệu chuẩn xác suất."
)
DEEPFAKE_MODEL_UNAVAILABLE = (
    "Đã chọn mô hình học từ dữ liệu nhưng khung này chưa đủ điều kiện áp dụng."
)
DEEPFAKE_MODEL_TRAINING_OVERLAP = (
    "Ảnh này có trong dữ liệu phát triển; không dùng để báo cáo kết quả test."
)
DEEPFAKE_AUTO_YUNET = "Deepfake tự động: YuNet chưa sẵn sàng."
DEEPFAKE_AUTO_FAILED = "Deepfake tự động: lỗi định vị khuôn mặt."
DEEPFAKE_AUTO_NO_FACE = "Deepfake tự động: chưa định vị được khuôn mặt."
DEEPFAKE_AUTO_DUAL = (
    "Ảnh ghép hai camera: GenConViT và CoC chỉ phân tích từng ảnh riêng."
)
DEEPFAKE_AUTO_ENABLED = (
    "Đã tự bật thêm phương pháp kiểm tra khuôn mặt sau khi mở ảnh."
)
ANALYZE_REUSED_INFERENCE = "dùng lại kết quả"
BTN_SEND_TO_ENHANCE = "Đưa sang Tăng cường / Siêu phân giải →"

BTN_OPEN = "Mở ảnh…"
BTN_RUN = "Phân tích"
BTN_CANCEL = "Hủy"
BTN_CLOSE = "Đóng"
BTN_DELETE = "Xóa"
BTN_REOPEN = "Xem chi tiết"
TAB_ANALYZE = "Phân tích"
TAB_ENHANCE = "Tăng cường"
TAB_HISTORY = "Lịch sử"
TAB_SETTINGS = "Cài đặt"

FMT_HINT = "Định dạng hỗ trợ: JPEG, PNG, BMP, TIFF, WebP"
CONFIRM_DELETE = "Xóa phân tích này khỏi lịch sử (kèm artifacts)?"
EMPTY_HISTORY = "Chưa có phân tích nào."

TAB_STATS = "Thống kê"

LBL_METHODS = "Phương pháp:"
LBL_ENHANCE_METHODS = "Phương pháp tăng cường:"
LBL_PARAMS_GROUP = "Tham số"

BTN_ENHANCE_RUN = "Tăng cường"
BTN_EXPORT_REPORT = "Xuất báo cáo (Markdown)"
BTN_EXPORT_JSON = "Xuất báo cáo (JSON)…"
BTN_EXPORT_REPORT_SHORT = "Xuất báo cáo"
BTN_EXPORT_JSON_SHORT = "Xuất JSON"
A11Y_EXPORT_JSON = "Xuất báo cáo phân tích sang tệp JSON"
BTN_EXPORT_ENHANCED = "Xuất ảnh tăng cường (PNG)"
BTN_REFRESH = "Làm mới"

OVERLAY_NONE = "Không dùng lớp phủ"
FMT_OVERLAY_SKIP_DIMS = (
    "Overlay bỏ qua: kích thước {kind} {dims} không khớp kích thước ảnh {shape}"
)
OVERLAY_MASK_FMT = "Lớp phủ vùng — {label}"
OVERLAY_HEATMAP_FMT = "Bản đồ nhiệt — {label}"
OVERLAY_PAIRS_FMT = "Cặp điểm nối — {label}"
OVERLAY_FUSED_UNION = "Mặt nạ hợp nhất (Union — mọi bộ dò)"
OVERLAY_FUSED_INTERSECT = "Mặt nạ đồng thuận (Intersection — trùng khớp)"
LBL_OVERLAY_SPLIT = "Rèm so sánh (Gốc ↔ Lớp phủ):"
CHK_CORROBORATED_FUSION = "Kiểm tra chéo vùng sao chép"
HELP_CORROBORATED_FUSION = (
    "Đối chiếu dấu hiệu từ phép dò theo điểm mốc với phương pháp khác để giảm báo nhầm."
)
BTN_BATCH_FOLDER = "Quét thư mục…"
A11Y_BATCH_FOLDER = "Mở hộp thoại quét hàng loạt thư mục ảnh"

STATUS_ENHANCE_CANCELLED = "Đã hủy tăng cường."
STATUS_ANALYZE_CANCELLING = "Đang dừng phân tích…"
STATUS_ANALYZE_CANCELLED = "Đã hủy phân tích."
STATUS_CLOSING_JOBS = "Đang dừng tác vụ trước khi đóng…"

HIST_COL_TIME = "Thời gian"
HIST_COL_IMAGE = "Ảnh"
HIST_COL_VERDICT = "Kết quả"
HIST_COL_METHODS = "Số phương pháp"
HIST_COL_ID = "ID"
HISTORY_SEARCH_HINT = "Tìm theo tên ảnh"
HISTORY_SEARCH = "Tìm"
HISTORY_ALL_RESULTS = "Mọi kết quả"
HISTORY_CLEAR_FILTERS = "Xóa bộ lọc"
HISTORY_NO_MATCH = "Chưa có lượt khớp bộ lọc. Hãy thử tên ảnh khác hoặc xóa bộ lọc."
HISTORY_PAGE_PREVIOUS = "Trang trước"
HISTORY_PAGE_NEXT = "Trang sau"
HISTORY_PAGE_RANGE = "Đang xem lượt {first}–{last}"
HISTORY_PERIOD_CHOICES = (("Toàn bộ thời gian", None), ("7 ngày qua", 7), ("30 ngày qua", 30))
HISTORY_PERIOD_NAME = "Khoảng thời gian phân tích"
HISTORY_VERDICT_FILTER = "Lọc theo kết quả phân tích"
HISTORY_GO_ANALYZE = "Mở tab Phân tích"

STATS_COL_VERDICT = "Kết quả"
STATS_COL_COUNT = "Số lượt"
STATS_COL_SHARE = "Tỷ lệ số lượt"
STATS_COL_HISTORY = "Lịch sử"
STATS_OPEN_RECORDS = "Xem lượt"
A11Y_STATS_OPEN_RECORDS = "Xem các lượt có kết quả {result}"
FMT_STATS_SUMMARY = "{n} lượt phân tích ảnh đã lưu"

VERDICT_SIGNALS_PREFIX = "Dấu hiệu: "

LBL_BLEND_ORIGIN = "Gốc"
LBL_BLEND_ENHANCED = "Tăng cường"
FMT_BLEND_VALUE = "{value} %"

CANVAS_PLACEHOLDER = "Kéo thả ảnh vào đây hoặc bấm 'Mở ảnh…' để bắt đầu"

MSG_HISTORY_NO_SELECTION = "Chọn một dòng trong bảng lịch sử trước."
MSG_BUSY_CANNOT_OPEN = "Đang xử lý — chưa thể mở ảnh khác."

ERR_SELECT_METHOD = "Vui lòng chọn ít nhất một phương pháp phân tích."
ERR_SOURCE_CHANGED_REOPEN = (
    "File ảnh đã thay đổi kể từ khi mở — mở lại ảnh để phân tích."
)

SETTINGS_ANALYSIS_OPTIONS = "Tùy chọn bổ sung"
SETTINGS_DEFAULTS_INTRO = "Chọn các phương pháp bật sẵn khi mở ứng dụng rồi lưu lựa chọn."
SETTINGS_AUTO_FACE = "Tự thêm phương pháp kiểm tra khuôn mặt"
SETTINGS_AUTO_FACE_HELP = "Bật thêm phương pháp phù hợp khi ảnh có khuôn mặt hoặc có hai góc camera."
SETTINGS_SAVE = "Lưu lựa chọn"
SETTINGS_RESET = "Khôi phục thiết lập ban đầu"
SETTINGS_SAVED = "Đã lưu lựa chọn cho tab Phân tích."
SETTINGS_RESET_READY = "Đã chọn thiết lập ban đầu. Bấm Lưu lựa chọn để áp dụng."
SETTINGS_NO_METHODS = "Chọn ít nhất một phương pháp để lưu."
SETTINGS_SAVE_FAILED = "Chưa lưu được lựa chọn. Hãy thử lại."

HIST_ARTIFACT_PLACEHOLDER = "Chọn artifact…"
ARTIFACT_KIND_LABEL = {
    "mask": "Lớp phủ vùng",
    "heatmap": "Bản đồ nhiệt",
    "pairs": "Cặp điểm nối",
}
FMT_HIST_DETAIL_SUMMARY = "{n} phương pháp · {ms} ms · cấu hình `{cfg}`"
MSG_EXPORT_OVERWRITE_IMAGE = "Ảnh đích đã tồn tại:\n{name}\nGhi đè?"
MSG_EXPORT_OVERWRITE_SIDECAR = (
    "Tệp siêu dữ liệu đi kèm đã tồn tại:\n{name}\nBạn có muốn ghi đè không?"
)
MSG_EXPORT_OVERWRITE_BOTH = (
    "Ảnh và tệp siêu dữ liệu đã tồn tại:\n{name}\n{sidecar}\nGhi đè?"
)
EMPTY_STATS = "Chưa có lượt phân tích ảnh đã lưu trong khoảng đang xem."

# --- Accessible names (screen readers) ---
A11Y_CANVAS = "Khung xem ảnh"
A11Y_CANVAS_DESC = (
    "Thu phóng bằng con lăn hoặc phím +/−; mũi tên để di chuyển; "
    "Home đặt lại khung nhìn; kéo để di chuyển; thả file ảnh để mở."
)

A11Y_ANALYZE_OPEN = "Mở ảnh để phân tích"
A11Y_ANALYZE_RUN = "Chạy phân tích dấu hiệu"
A11Y_ANALYZE_CANCEL = "Hủy phân tích đang chạy"
A11Y_ANALYZE_PROGRESS = "Tiến độ phân tích"
A11Y_ANALYZE_OVERLAY = "Chọn lớp phủ xem trên ảnh"
A11Y_ANALYZE_EXPORT = "Xuất báo cáo phân tích Markdown"
A11Y_ANALYZE_METHODS = "Chọn phương pháp phân tích"
FMT_A11Y_ANALYZE_METHOD = "{group} — {label}"

MSG_EXCEPTION_PATH_REDACTED = "Thao tác thất bại (chi tiết đường dẫn đã được ẩn)."
A11Y_ANALYZE_CARDS = "Danh sách kết quả theo phương pháp"

A11Y_ENHANCE_OPEN = "Mở ảnh để tăng cường"
A11Y_ENHANCE_OPERATOR = "Chọn toán tử tăng cường"
A11Y_ENHANCE_RUN = "Chạy tăng cường ảnh"
A11Y_ENHANCE_CANCEL = "Hủy tăng cường đang chạy"
A11Y_ENHANCE_PROGRESS = "Tiến độ tăng cường"
A11Y_ENHANCE_BLEND = "Trộn ảnh gốc và ảnh tăng cường"
A11Y_ENHANCE_BLEND_VALUE = "Mức trộn hiện tại"
A11Y_ENHANCE_EXPORT = "Xuất ảnh tăng cường PNG"
A11Y_ENHANCE_PARAMS = "Tham số toán tử tăng cường"

A11Y_HISTORY_TABLE = "Bảng lịch sử phân tích"
A11Y_HISTORY_REOPEN = "Mở lại phân tích đã chọn"
A11Y_HISTORY_EXPORT = "Xuất báo cáo phân tích đã chọn"
A11Y_HISTORY_DELETE = "Xóa phân tích đã chọn"
A11Y_HISTORY_STATUS = "Trạng thái thao tác lịch sử"

A11Y_STATS_TABLE = "Bảng thống kê theo dấu hiệu"
FMT_A11Y_METHOD_CARD = "Kết quả chi tiết phương pháp {title}"
A11Y_HIST_DETAIL_ARTIFACT = "Chọn artifact xem lại"
A11Y_STATS_REFRESH = "Làm mới thống kê phiên"

A11Y_SETTINGS_GUIDE = "Giải thích các phương pháp phân tích"

A11Y_VERDICT_BANNER = "Tóm tắt dấu hiệu tổng thể"

A11Y_MAIN_TABS = "Điều hướng chức năng chính"

DEEPFAKE_PREVIEW_TITLE = "Dấu hiệu khám phá trên khung gốc"
DEEPFAKE_PREVIEW_DISCLAIMER = (
    "Đây là tín hiệu xử lí ảnh trên khung hình gốc, chưa có bộ phân loại Deepfake "
    "được huấn luyện. Kết quả không phải kết luận ảnh giả "
    "và không nhận diện danh tính."
)
DEEPFAKE_PREVIEW_SCORE = (
    "Điểm dấu hiệu: {score:.3f}/1 (chưa hiệu chuẩn; không phải xác suất thật/giả)."
)
DEEPFAKE_PREVIEW_NO_FRAMES = "Không có khung hình để phân tích; hãy chụp lại burst."
DEEPFAKE_CUE_FLAG_ON = "Cờ dấu hiệu không gian: bật; cần đối chiếu thêm."
DEEPFAKE_CUE_FLAG_OFF = "Cờ dấu hiệu không gian: chưa bật; không chứng minh ảnh thật."
DEEPFAKE_CUE_UNAVAILABLE = "Chưa đủ điều kiện đo dấu hiệu vùng mặt."
DEEPFAKE_REFERENCE_STATUS = {
    "difference": "Mốc phiên: có chênh lệch kết cấu cần đối chiếu thêm.",
    "no_difference_flag": "Mốc phiên: chênh lệch kết cấu dưới ngưỡng tham chiếu.",
    "same_frame": "Mốc phiên trùng khung đang phân tích; chưa có so sánh độc lập.",
    "face_unavailable": "Mốc phiên: chưa tìm được vùng mặt ở cả hai khung.",
    "quality_unavailable": (
        "Mốc phiên: vùng mặt thiếu chất lượng để đối chiếu "
        "(kích thước, tương phản hoặc phơi sáng)."
    ),
    "comparison_unavailable": (
        "Mốc phiên: cấu trúc hai vùng mặt chưa khớp để so sánh texture; "
        "hãy chụp cùng góc và khoảng cách."
    ),
    "unavailable": "Mốc phiên chưa áp dụng vì phân tích vùng mặt không khả dụng.",
    "unsupported_capture_layout": "Mốc phiên chưa hỗ trợ so sánh ảnh ghép hai camera.",
}
CAMERA_BTN_ACCEPT_FRAME = "Dùng khung này để phân tích"
CAMERA_BTN_RETAKE = "Chụp lại"
ANALYZE_BTN_SET_REFERENCE = "Lưu khung này làm mốc cùng phiên"
ANALYZE_BTN_CLEAR_REFERENCE = "Xóa mốc cùng phiên"
ANALYZE_REFERENCE_READY = (
    "Đã có mốc cùng phiên trong 8 giờ. Lần phân tích sau sẽ so residual, LBP "
    "và FFT trong vùng mặt. Không nhận diện danh tính."
)
ANALYZE_REFERENCE_MISSING = "Chưa có mốc cùng phiên."
ANALYZE_REFERENCE_DUAL_UNSUPPORTED = (
    "Ảnh ghép hai camera chưa hỗ trợ mốc cùng phiên. "
    "Hãy chụp riêng từ một camera để dùng chức năng đối chiếu mốc."
)
ANALYZE_CAMERA_NEXT_STEP = (
    "Khung camera này không phải kết luận deepfake. "
    "Lưu nó làm mốc cùng phiên, rồi phân tích một khung nghi vấn khác."
)
CAMERA_BURST_CHECK = "Chụp 5 khung trong vài giây để xem mặt có đứng yên"
CAMERA_BURST_HINT = (
    "Độ tĩnh chỉ mô tả các khung đã chụp, không cộng vào điểm Deepfake. "
    "Người thật cũng có thể đứng yên; chuyển động cũng không chứng minh ảnh thật."
)
CAMERA_DUAL_HINT = (
    "Phát hiện thêm một camera. Có thể chụp song song để so hai cảm biến. "
    "Một webcam vẫn phân tích được."
)
CAMERA_SINGLE_LIMIT = "Một camera: sáu trụ cột trên khung gốc, không so chéo cảm biến."
DEEPFAKE_PREVIEW_LIVE_TEXTURE = (
    "Tín hiệu làm mịn và biến đổi vi kết cấu ở vùng mặt đều thấp."
)
DEEPFAKE_VERDICT_SCREEN = "Không phải kết luận deepfake."

CAMERA_BTN_LIVE_START = "Bật xem trực tiếp"
CAMERA_BTN_LIVE_STOP = "Dừng xem trực tiếp"
CAMERA_LIVE_IDLE = "Chế độ xem trực tiếp đã tắt."
CAMERA_LIVE_RUNNING = "Đang phát xem trực tiếp từ camera ({fps:.1f} FPS)…"

BTN_LIVE_DEMO = "Trình diễn trực tiếp (Camera, Deepfake)…"
A11Y_LIVE_DEMO = "Mở phòng trình diễn trực tiếp Camera và gắn mặt Deepfake"
LIVE_DEMO_TITLE = "Phòng trình diễn trực tiếp — Camera USB & Đối chứng Deepfake"
LIVE_DEMO_REPORT_SUMMARY = "Ảnh gốc · {original}\nẢnh ghép thử nghiệm · {comparison}"
LIVE_DEMO_PACK_FAILED = "Chưa lưu được báo cáo. Bạn vẫn có thể xem và lưu ảnh đối chiếu."
LIVE_DEMO_START = "Bật Camera trực tiếp"
LIVE_DEMO_STOP = "Dừng Camera"
LIVE_DEMO_PREVIEW_STOPPING = "Đang tắt camera…"
LIVE_DEMO_PREVIEW_STOPPED = "Camera đã tắt."
LIVE_DEMO_SWAP_CHK = "Gắn Deepfake trực tiếp lên khung Camera"
LIVE_DEMO_HUD_CHK = "Hiện 5 mốc YuNet && chẩn đoán sáng"
LIVE_DEMO_COMPARE_BTN = "Chụp && Đối chứng Khép kín: Ảnh gốc so với Gắn Deepfake"
LIVE_DEMO_DUAL_BTN = "Chụp đối chứng 2 Camera (Webcam + USB)"
LIVE_DEMO_CROSS_CAM_BTN = "Đối chứng Tráo mặt 2 Camera (ArcFace)"
LIVE_DEMO_OPEN_ORIG = "Mở ảnh gốc vào Phân tích"
LIVE_DEMO_OPEN_FAKE = "Mở ảnh Deepfake vào Phân tích"
LIVE_DEMO_SAVE_PLATE = "Lưu ảnh ghép đối chứng (.png)"
LIVE_DEMO_DISCLAIMER = (
    "Quy trình trình diễn khép kín: chụp ảnh gốc trực tiếp từ cảm biến camera, "
    "kiểm chứng sạch rồi tổng hợp ghép mặt Deepfake trên chính khung hình đó để đối "
    "chiếu phản ứng của mô hình. Kết quả mang tính sàng lọc dấu hiệu kỹ thuật, "
    "không khẳng định danh tính hay kết luận pháp lý."
)
DEMO_LIVE_COPYMOVE_RADIO = (
    "6. Sao chép vùng tự động trên ảnh thật / Camera USB (Live Copy-Move)"
)
DEMO_LIVE_COPYMOVE_DESC = (
    "Tự động chọn vùng giàu chi tiết trên ảnh đang mở (hoặc ảnh chụp Camera USB) "
    "để nhân bản dịch vị trí, phục vụ kiểm chứng trực tiếp SIFT Keypoint và Block-DCT."
)
LIVE_DEMO_SCREEN_BTN = "Kiểm chứng Quay màn hình qua USB (CoC + FFT)"
LIVE_DEMO_COPYMOVE_BTN = "Chụp && Tạo Copy-Move trên ảnh thật"

# --- Đối chứng Burst N khung trên đa Camera (gắn deepfake từng khung rồi dò lại) ---
LIVE_DEMO_BURST_BTN = "Đối chứng Burst đa Camera (N khung)"
A11Y_LIVE_DEMO_BURST = (
    "Chụp burst N khung từ mọi camera đang mở, gắn mặt Deepfake từng khung rồi dò lại"
)
LIVE_DEMO_BURST_FRAMES_LBL = "Số khung/camera"
LIVE_DEMO_BURST_RUNNING = "Đang chạy đối chứng burst trên: {devices}…"
LIVE_DEMO_BURST_NO_CAMERA = "Không camera nào mở được để chạy burst."
LIVE_DEMO_BURST_DONE_FMT = "Burst xong {ok}/{n} camera · evidence: {evidence}"
LIVE_DEMO_BURST_LEG_FMT = (
    "dev {idx}: gốc {a}/{na} ({pa}) vs deepfake {b}/{nb} ({pb}) khung nghi vấn"
)
LIVE_DEMO_BURST_STATUS_FMT = "Burst đối chứng: {legs}"

# --- Giám sát họp trực tuyến (Meeting Guard) ---
BTN_MEETING_GUARD = "Giám sát họp trực tuyến (Deepfake)…"
A11Y_MEETING_GUARD = (
    "Mở giám sát họp trực tuyến: chụp cửa sổ, màn hình hoặc camera định kỳ và "
    "cảnh báo dấu hiệu Deepfake"
)
MEETING_GUARD_TITLE = "Giám sát họp trực tuyến — cảnh báo dấu hiệu Deepfake"
MEETING_GUARD_START = "Bắt đầu giám sát"
MEETING_GUARD_STOP = "Dừng giám sát"
MEETING_GUARD_SOURCE = "Nguồn"
MEETING_GUARD_SOURCE_SCREEN = "Màn hình cuộc họp"
MEETING_GUARD_SOURCE_WINDOW = "Cửa sổ cuộc họp (Google Meet)"
MEETING_GUARD_SOURCE_CAMERA = "Camera trực tiếp"
MEETING_GUARD_SCREEN = "Màn hình"
MEETING_GUARD_WINDOW = "Cửa sổ"
MEETING_GUARD_CAMERA = "Camera"
MEETING_GUARD_WINDOW_REFRESH = "↻ Làm mới"
MEETING_GUARD_WINDOW_TAG = "  · họp trực tuyến"
MEETING_GUARD_WINDOW_HINT = (
    "Tự dò cửa sổ Google Meet/Zoom/Teams theo tiêu đề và chọn sẵn cửa sổ họp. "
    "Vào họp xong bấm ↻ Làm mới. Chỉ chụp đúng cửa sổ đã chọn nên ImageGuard "
    "không che ô video và không dính nội dung màn hình khác."
)
MEETING_GUARD_ERR_NO_WINDOW = (
    "Không tìm thấy cửa sổ cuộc họp — mở Google Meet trong trình duyệt rồi bấm "
    "↻ Làm mới, hoặc chọn nguồn Màn hình cuộc họp."
)
MEETING_GUARD_INTERVAL = "Chu kỳ quét (giây)"
MEETING_GUARD_METHODS = "Bộ dò"
MEETING_GUARD_SAVE = "Lưu khung nghi vấn"
MEETING_GUARD_BEEP = "Âm báo khi có cảnh báo"
MEETING_GUARD_OPEN_FOLDER = "Mở thư mục bằng chứng"
MEETING_GUARD_COL_INDEX = "#"
MEETING_GUARD_COL_TIME = "Giây"
MEETING_GUARD_COL_VERDICT = "Kết luận"
MEETING_GUARD_COL_SCORE = "Điểm"
MEETING_GUARD_COL_NOTE = "Ghi chú"
MEETING_GUARD_IDLE = (
    "Chưa giám sát. Chọn cửa sổ, màn hình hoặc camera rồi bấm Bắt đầu giám sát."
)
MEETING_GUARD_RUNNING = "Đang giám sát — lần quét đầu tiên đang chạy…"
MEETING_GUARD_SCANNING = "Đang chấm khung hình…"
MEETING_GUARD_ALERT_FMT = (
    "CẢNH BÁO: dấu hiệu Deepfake được xác nhận — {n} lần cảnh báo. "
    "Xác minh người tham gia qua kênh khác trước khi làm theo yêu cầu."
)
MEETING_GUARD_EARLY_FMT = (
    "Có dấu hiệu nghi vấn ({n}/3 lần quét gần nhất) — cần thêm một lần quét "
    "để xác nhận."
)
MEETING_GUARD_INCONCLUSIVE = "Không đủ bằng chứng ở lần quét gần nhất — không kết luận."
MEETING_GUARD_CLEAN = "Không thấy dấu hiệu ở lần quét gần nhất."
MEETING_GUARD_NO_FACE = (
    "Không thấy khuôn mặt ở lần quét gần nhất — ghim/phóng to ô video hoặc "
    "kiểm tra đúng cửa sổ cuộc họp rồi quét lại."
)
MEETING_GUARD_LIMITS = (
    "Chỉ sàng lọc dấu hiệu kỹ thuật; không khẳng định người trong cuộc họp là AI. "
    "Chỉ chụp khi đang bật giám sát; dữ liệu lưu cục bộ."
)
MEETING_GUARD_CAMERA_HINT = (
    "Nếu ứng dụng họp đang giữ webcam, chọn camera USB ngoài hoặc dùng nguồn "
    "Cửa sổ/Màn hình cuộc họp. Camera ảo (OBS Virtual Camera) thường mở được "
    "song song để tự kiểm tra luồng camera chính."
)
MEETING_GUARD_STATUS_FMT = "Đang giám sát · {n} lần quét · {a} cảnh báo"
MEETING_GUARD_DONE_FMT = "Đã dừng · {n} lần quét · {a} cảnh báo · bằng chứng: {folder}"
MEETING_GUARD_ERR_NO_METHOD = "Chọn ít nhất một bộ dò."
MEETING_GUARD_ERR_CAPTURE = "Không chụp được nguồn — thử lại sau 5 giây."
MEETING_GUARD_ERR_CAMERA_FMT = (
    "Không mở được camera [{idx}]. Kiểm tra kết nối hoặc chọn camera khác."
)
MEETING_GUARD_ERR_ANALYZER = "Không khởi tạo được bộ dò: {reason}"
MEETING_GUARD_NO_SESSION = "Chưa có phiên giám sát để mở."
A11Y_MEETING_GUARD_TABLE = "Bảng cảnh báo theo lần quét nguồn"
A11Y_MEETING_GUARD_BANNER = "Trạng thái cảnh báo giám sát họp"
A11Y_MEETING_GUARD_START = "Bắt đầu giám sát cửa sổ, màn hình hoặc camera cuộc họp"
A11Y_MEETING_GUARD_STOP = "Dừng giám sát cửa sổ, màn hình hoặc camera cuộc họp"
A11Y_MEETING_GUARD_SOURCE = "Chọn nguồn giám sát: cửa sổ, màn hình hoặc camera"
A11Y_MEETING_GUARD_SCREEN = "Chọn màn hình cần giám sát"
A11Y_MEETING_GUARD_WINDOW = "Chọn cửa sổ cuộc họp (Google Meet, Zoom, Teams) cần giám sát"
A11Y_MEETING_GUARD_WINDOW_REFRESH = "Làm mới danh sách cửa sổ cuộc họp"
A11Y_MEETING_GUARD_CAMERA = "Chọn camera cần giám sát"
A11Y_MEETING_GUARD_INTERVAL = "Chu kỳ quét tính bằng giây"
A11Y_MEETING_GUARD_METHODS = "Chọn bộ dò Deepfake trên ảnh cửa sổ, màn hình hoặc camera"

# --- Quét Deepfake trên file Video (bắt từng khung + cảnh báo dấu hiệu) ---
BTN_VIDEO_SCAN = "Quét video Deepfake…"
A11Y_VIDEO_SCAN = "Mở hộp thoại quét deepfake từng khung trên file video"
VIDEO_DIALOG_TITLE = "Quét Deepfake trên Video — từng khung"
VIDEO_BTN_OPEN = "Chọn video…"
VIDEO_BTN_RUN = "Quét video"
VIDEO_LBL_MAX_FRAMES = "Số khung lấy mẫu"
VIDEO_LBL_METHODS = "Bộ dò"
VIDEO_COL_FRAME = "Khung"
VIDEO_COL_TIME = "Thời điểm (s)"
VIDEO_COL_FACES = "Mặt"
VIDEO_COL_VERDICT = "Kết luận khung"
VIDEO_COL_SCORES = "Điểm theo bộ dò"
VIDEO_COL_WARNING = "Cảnh báo dấu hiệu"
VIDEO_EXPORT_JSON = "Xuất báo cáo (JSON)"
VIDEO_SUMMARY_FMT = "{susp}/{n} khung có dấu hiệu ({pct}) — {verdict}"
VIDEO_STATUS_DONE = "Quét xong {n} khung trong {ms}s"
VIDEO_SELECT_FILE_FIRST = "Chưa chọn file video."
VIDEO_MODEL_MISSING = (
    "Chưa cài model ({spec}) — cài theo docs/third-party-models.md để bật lại."
)
VIDEO_BTN_CONTROL = "Đối chứng khép kín (gốc vs Deepfake)…"
A11Y_VIDEO_CONTROL = (
    "Chạy đối chứng khép kín trên video: quét bản gốc, gắn mặt deepfake, quét lại"
)
VIDEO_CONTROL_PICK_FACE = "Chọn ảnh chân dung làm mặt nguồn gắn Deepfake…"
VIDEO_CONTROL_FACE_MISSING = (
    "Chưa tìm thấy ảnh mặt nguồn mặc định — chọn ảnh chân dung qua {btn}."
)
VIDEO_CONTROL_DONE_FMT = (
    "Đối chứng: gốc {a}/{na} ({pa}) vs deepfake {b}/{nb} ({pb}) khung nghi vấn."
)
VIDEO_CONTROL_EVIDENCE_FMT = "Bằng chứng: {md} · {plate}"
