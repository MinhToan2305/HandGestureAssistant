# Lộ Trình Phát Triển (ROADMAP) - HandGestureAssistant

Tài liệu theo dõi tiến độ phát triển dự án **HandGestureAssistant** tối ưu cho Windows 11 (Intel Core 5 210H, RTX 3050 6GB, RAM 16GB).

---

## Giai Đoạn 1: Khởi Tạo Kiến Trúc & Cấu Hình Cơ Bản
- [x] Thiết lập quy tắc dự án (`GEMINI.md`).
- [x] Khởi tạo cây thư mục chuẩn (`config/`, `data/`, `src/core/`, `src/controllers/`, `src/utils/`).
- [x] Thiết kế file cấu hình tập trung `config/settings.json` (không hardcode).
- [x] Thiết lập môi trường ảo `.venv` và cài đặt các thư viện gọn nhẹ (`opencv-python`, `mediapipe`, `pycaw`, `pyautogui`).

## Giai Đoạn 2: Xây Dựng Lõi Nhận Diện & Toán Học Cử Chỉ (`src/core/`)
- [x] Hoàn thiện `hand_detector.py`: Chuyển sang MediaPipe Tasks `HandLandmarker` (mô hình float16 nhẹ tại `models/hand_landmarker.task`, chế độ VIDEO có tracking) do mediapipe 1.2.3 không còn `mp.solutions`.
- [x] Hoàn thiện `gesture_math.py`: Tính khoảng cách Euclidean, góc khớp ngón tay, trạng thái đóng/mở của 5 ngón tay.

## Giai Đoạn 3: Xây Dựng Bộ Điều Khiển Tích Hợp Cooldown (`src/controllers/`)
- [x] `mouse_ctrl.py`: Di chuyển chuột mượt (Exponential Moving Average) và click chuột có Cooldown.
- [x] `audio_ctrl.py`: Điều chỉnh âm lượng hệ thống Windows theo khoảng cách ngón cái - ngón trỏ.
- [x] `media_ctrl.py`: Phím tắt Play/Pause, Next/Previous bài hát với Cooldown chống lặp lệnh.

## Giai Đoạn 4: Tiện Ích Hiển Thị & Ghi Log Tiết Kiệm Dung Lượng (`src/utils/`)
- [x] `logger.py`: Ghi lịch sử hành động vào `data/logs/action_history.csv` có giới hạn số dòng (`max_log_rows`) để bảo vệ ổ cứng.
- [x] `visualizer.py`: Vẽ khung xương bàn tay, hiển thị FPS thực tế và trạng thái lệnh trên màn hình.

## Giai Đoạn 5: Tích Hợp & Tối Ưu Hóa (`main.py`)
- [x] Kết nối luồng Camera -> Detector -> Gesture Math -> Controllers -> Visualizer.
- [x] Kiểm thử hiệu năng thực tế (đảm bảo 30-60 FPS) và tinh chỉnh thông số trong `config/settings.json`.

---

## Giai Đoạn 6: Chống Bấm Nhầm (Auto-Sleep) & Chạy Ngầm Hệ Thống (`src/utils/window_tray.py`)
- [x] Cơ chế `Auto-Sleep & Wake Gesture`: Tự khóa điều khiển khi vắng tay hoặc nghỉ lâu để chống bấm nhầm và hạ tải CPU; đánh thức bằng cử chỉ giữ yên có chủ đích.
- [x] Khay hệ thống Windows 11 (`System Tray` qua Win32 API thuần, không tốn thêm thư viện ngoài): Ẩn/hiện nhanh cửa sổ, đổi chế độ, khóa/mở khóa, tạm dừng và thoát.
- [x] Chế độ cửa sổ nổi `Mini PiP` (`Always-on-Top`): Thu gọn khung camera ở góc màn hình hoặc ẩn hoàn toàn xuống khay hệ thống.

## Giai Đoạn 7: Phối Hợp Hai Bàn Tay (`Two-Handed Modifier & Zoom`)
- [x] Mở rộng điều phối 2 tay: Tay phụ đóng vai trò cụm phím bổ trợ (`Modifier`) cho phép click, cuộn, chỉnh âm lượng tức thời mà không cần chờ chuyển chế độ.
- [ ] Thao tác `Pinch-to-Zoom` bằng 2 tay (`Ctrl + Scroll` / `Ctrl + +/-`) mượt mà có Cooldown.

## Giai Đoạn 8: Tự Học Cử Chỉ Cá Nhân Hóa (`src/core/custom_gesture.py`)
- [ ] Chế độ thu thập mẫu cử chỉ trực tiếp trước camera và lưu chuẩn hóa bất biến vị trí/kích thước vào `data/gesture_samples.csv`.
- [ ] Bộ phân loại cử chỉ nhẹ thuần `numpy` (k-NN có trọng số khoảng cách, suy luận `< 0.1 ms`) tích hợp gán lệnh động trong `config/settings.json`.