# Thu nhận ảnh từ camera & Trình diễn trực tiếp Camera USB

Trong tab Phân tích hoặc Tăng cường, chọn **Chụp từ Camera…** (`Ctrl+Shift+C`), chọn nguồn rồi dùng **Bật xem trực tiếp**, **Xem thử thiết bị** hoặc **Chụp khung hình**. Nút dò cổng gợi ý index camera USB đang mở được kèm tên thiết bị thân thiện từ `QMediaDevices` (ví dụ `[0] Integrated Webcam`, `[1] USB Camera`), đồng thời `probe_camera_details()` đo tuần tự độ sáng và độ nét từng cổng qua backend `CAP_DSHOW`.

Khi bật **Xem trực tiếp (`btn_live`)**, hộp thoại hiển thị luồng khung hình thời gian thực kèm khung mặt và 5 mốc landmark `YuNet`, chỉ số `FPS / Luma / Độ nét Laplacian` và cảnh báo tự động khi phơi sáng bão hòa ($\ge 5\%$), quá tối hoặc mờ tiêu cự (`detect_exposure_warning()`). Hệ thống tự động dừng và nhả `VideoCapture` ngay khi đổi thiết bị, bấm dò cổng, xem thử, chụp ảnh hoặc đóng hộp thoại nhằm tránh xung đột băng thông USB 2.0.

Khi đang dò, xem thử hoặc chụp, các nút thao tác và lựa chọn nguồn được khóa đến khi hoàn tất. Hộp thoại tiếp tục phản hồi. **Hủy** đóng hộp thoại ngay. Lệnh đọc thiết bị hoặc mạng đang thực hiện có thể hoàn tất sau đó, và kết quả của lượt đã hủy được bỏ qua. Nếu người dùng chọn chụp lại hoặc hủy trước khi chấp nhận, dialog xoá file chụp chưa dùng và burst sidecar do chính thao tác đó tạo; file đã chấp nhận được giữ để phân tích. Nếu worker hoàn tất sau khi hủy, dialog cũng cố gắng xoá artifact của lượt chưa chấp nhận đó.

Ngoài ra, nút **Trình diễn trực tiếp (Camera & Deepfake)…** (`Ctrl+Shift+D`) trên tab Phân tích mở **Phòng trình diễn trực tiếp (`LiveDemoStudioDialog`)**, tích hợp xem trực tiếp `F8`, đối chứng khép kín Face-Swap `F5`, kiểm chứng quay lại màn hình qua USB `F6`, tạo & phát hiện Copy-Move trực tiếp `F7` và chụp đối chứng 2 Camera (Webcam + USB).

Lỗi thiết bị, ảnh xem trước hỏng hoặc lỗi chẩn đoán được hiển thị trong hộp thoại. Người dùng có thể đổi nguồn và thử lại sau khi thao tác kết thúc. Ảnh xem thử nằm trong thư mục tạm được dọn sau thao tác.

Luồng giao diện chụp lại lựa chọn nguồn khi bấm nút. Worker thực hiện I/O và chẩn đoán preview bằng QRunnable. Signal chuyển dữ liệu về luồng Qt để tạo QPixmap, cập nhật widget hoặc trả ảnh cho AnalyzeScreen và EnhanceScreen. Mỗi hộp thoại xử lý một thao tác tại một thời điểm.
