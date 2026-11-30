# Quy tắc phát triển dự án HandGestureAssistant

Tài liệu này định nghĩa các quy tắc cốt lõi áp dụng cho toàn bộ quá trình phát triển dự án **HandGestureAssistant**.

## 1. Ngôn ngữ
- Luôn giao tiếp, giải thích, viết comment code và tạo tài liệu hoàn toàn bằng **tiếng Việt**.

## 2. Môi trường chạy thực tế & Hiệu năng
- **Hệ điều hành**: Windows 11
- **CPU**: Intel Core 5 210H
- **GPU**: NVIDIA RTX 3050 6GB
- **RAM**: 16GB
- **Môi trường Python**: Sử dụng môi trường ảo `.venv`
- **Ưu tiên kỹ thuật**: Luôn ưu tiên tối ưu tốc độ khung hình (**30–60 FPS**) và tiết kiệm dung lượng ổ cứng.

## 3. Kiến trúc thư mục chuẩn
Tuân thủ nghiêm ngặt cấu trúc thư mục sau:
```text
HandGestureAssistant/
├── config/
│   └── settings.json            # Lưu tham số cấu hình, tuyệt đối không hardcode
├── data/
│   ├── gesture_samples.csv      # Dữ liệu mẫu cử chỉ tay
│   └── logs/
│       └── action_history.csv   # Lịch sử thực thi hành động
├── models/
│   └── hand_landmarker.task     # Mô hình MediaPipe HandLandmarker (float16, ~7.8MB)
├── src/
│   ├── core/
│   │   ├── hand_detector.py     # Nhận diện bàn tay và trích xuất landmarks
│   │   ├── gesture_math.py      # Tính toán hình học, khoảng cách, góc và phân loại cử chỉ
│   │   └── custom_gesture.py    # Thu thập mẫu và phân loại cử chỉ cá nhân hóa (numpy k-NN)
│   ├── controllers/
│   │   ├── audio_ctrl.py        # Điều khiển âm lượng hệ thống
│   │   ├── mouse_ctrl.py        # Điều khiển chuột (di chuyển, click, cuộn)
│   │   └── media_ctrl.py        # Điều khiển đa phương tiện (Play/Pause, Next, Prev)
│   └── utils/
│       ├── logger.py            # Ghi log sự kiện và lịch sử hành động
│       ├── visualizer.py        # Hiển thị giao diện HUD, FPS, trạng thái lên khung hình
│       └── window_tray.py       # Quản lý System Tray và cửa sổ nổi Mini PiP (Win32 API)
├── main.py                      # Điểm khởi chạy chính của ứng dụng
├── ROADMAP.md                   # Lộ trình phát triển dự án
└── GEMINI.md                    # Quy tắc phát triển dự án
```

## 4. Tiêu chuẩn mã nguồn (Coding Standards)
- **Type Hints**: Mọi hàm, phương thức và biến quan trọng đều phải khai báo kiểu dữ liệu chuẩn (`typing`).
- **Docstring**: Viết đầy đủ docstring bằng tiếng Việt cho tất cả các module, class và hàm (mô tả chức năng, tham số đầu vào `Args`, giá trị trả về `Returns`).
- **Không Hardcode**: Mọi hằng số cấu hình (ngưỡng khoảng cách, thời gian trễ, độ nhạy, camera ID, FPS,...) phải được đọc từ `config/settings.json`.
- **Cơ chế Cooldown**: Tích hợp cơ chế chống lặp lệnh (Cooldown / Debounce) cho các hành động rời rạc (click, chuyển bài, bật/tắt tiếng,...) để tránh kích hoạt liên tục ngoài ý muốn.
