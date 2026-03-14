🛡️ AI Face Privacy Protection (Hệ Thống Làm Mờ Khuôn Mặt Tự Động)

📖 Giới thiệu (Introduction)

Dự án này là một ứng dụng Desktop (GUI) được viết bằng Python, ứng dụng mô hình học sâu YOLOv8 để tự động phát hiện và làm mờ khuôn mặt trong video hoặc hàng loạt hình ảnh.

Ứng dụng được thiết kế nhằm mục đích bảo vệ quyền riêng tư và ẩn danh đối tượng trong lĩnh vực truyền thông, báo chí hoặc giám sát an ninh.

(Ghi chú cho Toàn: Bạn hãy chụp 1 bức ảnh giao diện chương trình đang chạy và chèn link ảnh vào dòng dưới đây)

[Chèn ảnh GIF hoặc Ảnh chụp màn hình giao diện ứng dụng tại đây]

✨ Tính năng nổi bật (Key Features)

🧠 Nhận diện chính xác: Sử dụng mô hình yolov8n-face tùy chỉnh, có khả năng nhận diện khuôn mặt ở nhiều góc độ (thẳng, nghiêng, thiếu sáng).

⚡ Real-time Preview: Tích hợp luồng xem trước thời gian thực. Người dùng có thể xem trực tiếp quá trình AI nhận diện và làm mờ từng khung hình mà không cần chờ đợi.

🎛️ Tùy chỉnh linh hoạt: Giao diện cho phép tinh chỉnh Bán kính mờ (Sigma) và Vùng đệm (Padding) để bao phủ hoàn toàn khuôn mặt và các chi tiết lân cận (tóc, tai).

🎵 Giữ nguyên âm thanh gốc: Sử dụng MoviePy để trích xuất và đồng bộ lại luồng âm thanh (audio) vào video kết quả sau khi đã xử lý hình ảnh.

🚀 Kiến trúc đa luồng (Multi-threading): Tách biệt luồng xử lý AI (Backend) và luồng giao diện (UI), giúp ứng dụng hoạt động mượt mà, không bị "đóng băng" khi xử lý video dung lượng lớn.

🛠️ Công nghệ & Thư viện (Tech Stack)

Ngôn ngữ: Python 3

AI & Computer Vision: ultralytics (YOLOv8), opencv-python (cv2), Pillow (PIL)

Xử lý Đa phương tiện: moviepy, numpy

Giao diện người dùng: tkinter

⚙️ Hướng dẫn cài đặt (Installation)

Bước 1: Clone kho lưu trữ này về máy tính của bạn

git clone [https://github.com/Toan92004/AI-Face-Blur.git](https://github.com/Toan92004/AI-Face-Blur.git)
cd AI-Face-Blur

Bước 2: Cài đặt các thư viện yêu cầu
Bạn nên sử dụng môi trường ảo (Virtual Environment) để cài đặt:

pip install ultralytics opencv-python Pillow moviepy numpy torch torchvision

Bước 3: Chuẩn bị mô hình (Trọng số)
Đảm bảo rằng file mô hình trọng số yolov8n-face-lindevs.pt đã được đặt ở thư mục gốc của dự án (cùng cấp với file code chính).

Bước 4: Khởi chạy ứng dụng

python main.py

🚀 Hướng dẫn sử dụng (Usage)

Nhấn nút "Chọn Video" (hoặc "Chọn Folder Ảnh") để tải dữ liệu đầu vào.

Điều chỉnh thanh trượt Độ mờ (Sigma) và Vùng đệm (Padding) theo nhu cầu che giấu.

Chọn Tốc độ (FPS) mong muốn cho video kết quả.

Nhấn "▶ BẮT ĐẦU XỬ LÝ". Quá trình nhận diện sẽ hiển thị trực tiếp trên màn hình xem trước (Preview).

Khi hoàn tất, nhấn "▼ LƯU VIDEO" để xuất file thành dạng .mp4.

📈 Hướng phát triển tương lai (Future Work)

Áp dụng kỹ thuật Pipelining (ghi trực tiếp xuống ổ cứng) thay vì lưu Cache trên RAM để xử lý video 4K dài.

Chuyển đổi mô hình YOLO sang định dạng ONNX hoặc TensorRT để tăng tốc độ suy luận (Inference Speed).

Xây dựng bản đồ nhiệt (Heatmap) thống kê thời lượng xuất hiện của các khuôn mặt.
