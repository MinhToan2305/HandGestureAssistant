"""Module nhận diện bàn tay và trích xuất điểm mốc (landmarks) thời gian thực.

Sử dụng MediaPipe Tasks `HandLandmarker` (mediapipe >= 0.10.x / 1.x) với mô hình
`hand_landmarker.task` (float16, bản nhẹ) ở chế độ `VIDEO`: chạy đồng bộ trong vòng
lặp chính và tận dụng cơ chế tracking giữa các khung hình để bỏ qua bước phát hiện
lòng bàn tay khi đã bám được tay, giúp đạt 30-60 FPS.

Lưu ý: API Tasks không còn tham số `model_complexity`; file mô hình float16 được
phát hành chính là bản nhẹ tương đương. Mọi thông số đọc từ `config/settings.json`.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# Thư mục gốc dự án (HandGestureAssistant/)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class HandLandmarkIndex:
    """Bảng hằng số ánh xạ tên khớp sang chỉ số điểm mốc (0 - 20) của MediaPipe Hands."""

    WRIST: int = 0
    THUMB_CMC: int = 1
    THUMB_MCP: int = 2
    THUMB_IP: int = 3
    THUMB_TIP: int = 4
    INDEX_FINGER_MCP: int = 5
    INDEX_FINGER_PIP: int = 6
    INDEX_FINGER_DIP: int = 7
    INDEX_FINGER_TIP: int = 8
    MIDDLE_FINGER_MCP: int = 9
    MIDDLE_FINGER_PIP: int = 10
    MIDDLE_FINGER_DIP: int = 11
    MIDDLE_FINGER_TIP: int = 12
    RING_FINGER_MCP: int = 13
    RING_FINGER_PIP: int = 14
    RING_FINGER_DIP: int = 15
    RING_FINGER_TIP: int = 16
    PINKY_MCP: int = 17
    PINKY_PIP: int = 18
    PINKY_DIP: int = 19
    PINKY_TIP: int = 20

    FINGERTIP_IDS: Tuple[int, int, int, int, int] = (4, 8, 12, 16, 20)
    FINGER_PIP_IDS: Tuple[int, int, int, int, int] = (3, 6, 10, 14, 18)
    FINGER_MCP_IDS: Tuple[int, int, int, int, int] = (2, 5, 9, 13, 17)


# Các cặp kết nối khung xương bàn tay, lấy trực tiếp từ MediaPipe Tasks
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = tuple(
    (c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
)


@dataclass(frozen=True)
class Point3D:
    """Tọa độ một điểm mốc bàn tay đã quy đổi sang pixel và chuẩn hóa.

    Attributes:
        id: Chỉ số điểm mốc từ 0 đến 20.
        x: Tọa độ ngang tính theo pixel trên khung hình.
        y: Tọa độ dọc tính theo pixel trên khung hình.
        z: Độ sâu tương đối so với cổ tay (giá trị gốc từ MediaPipe).
        norm_x: Tọa độ ngang chuẩn hóa trong khoảng [0.0, 1.0].
        norm_y: Tọa độ dọc chuẩn hóa trong khoảng [0.0, 1.0].
    """

    id: int
    x: int
    y: int
    z: float
    norm_x: float
    norm_y: float


@dataclass
class HandData:
    """Dữ liệu một bàn tay được phát hiện trong khung hình.

    Attributes:
        landmarks: Danh sách 21 đối tượng `Point3D`.
        lm_list: Danh sách rút gọn `[(id, x, y), ...]` dùng cho `gesture_math.py`.
        bbox: Khung giới hạn `(x_min, y_min, x_max, y_max)` tính bằng pixel.
        center: Tâm bàn tay `(cx, cy)` tính bằng pixel.
        handedness: Nhãn bàn tay (`"Left"` hoặc `"Right"`).
        score: Độ tin cậy phân loại bàn tay trong khoảng `[0.0, 1.0]`.
    """

    landmarks: List[Point3D]
    lm_list: List[Tuple[int, int, int]]
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    handedness: str
    score: float


class HandDetector:
    """Bộ nhận diện bàn tay thời gian thực dựa trên MediaPipe Tasks `HandLandmarker`."""

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        detector_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Khởi tạo bộ nhận diện bàn tay từ cấu hình hệ thống.

        Args:
            config_path: Đường dẫn tới `config/settings.json`. `None` = đường dẫn chuẩn dự án.
            detector_config: Từ điển mục `hand_detector` truyền trực tiếp (ưu tiên hơn file).

        Raises:
            FileNotFoundError: Không tìm thấy file cấu hình hoặc file mô hình `.task`.
            KeyError: Thiếu khóa cấu hình bắt buộc trong mục `hand_detector`.
            ValueError: Giá trị `delegate` không hợp lệ.
        """
        if detector_config is None:
            detector_config = self._load_settings(config_path)["hand_detector"]

        model_path = Path(detector_config["model_path"])
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy file mô hình HandLandmarker tại: {model_path}"
            )

        self.model_path: Path = model_path
        self.max_num_hands: int = int(detector_config["max_num_hands"])
        self.min_detection_confidence: float = float(detector_config["min_detection_confidence"])
        self.min_presence_confidence: float = float(detector_config["min_presence_confidence"])
        self.min_tracking_confidence: float = float(detector_config["min_tracking_confidence"])
        self.running_mode_name: str = str(detector_config.get("running_mode", "VIDEO")).upper()
        delegate_name: str = str(detector_config["delegate"]).upper()

        delegate_map: Dict[str, BaseOptions.Delegate] = {
            "CPU": BaseOptions.Delegate.CPU,
            "GPU": BaseOptions.Delegate.GPU,
        }
        if delegate_name not in delegate_map:
            raise ValueError(f"Giá trị 'delegate' không hợp lệ: {delegate_name} (chỉ CPU/GPU).")

        mode_map: Dict[str, vision.RunningMode] = {
            "VIDEO": vision.RunningMode.VIDEO,
            "LIVE_STREAM": vision.RunningMode.LIVE_STREAM,
        }
        if self.running_mode_name not in mode_map:
            raise ValueError(
                f"Giá trị 'running_mode' không hợp lệ: {self.running_mode_name} (chỉ VIDEO/LIVE_STREAM)."
            )

        # Khóa đồng bộ và trạng thái nhận diện (dùng cho chế độ LIVE_STREAM bất đồng bộ)
        self._lock = threading.Lock()
        self._start_time: float = time.perf_counter()
        self._last_timestamp_ms: int = -1
        self._last_hands_data: List[HandData] = []
        self._last_detect_ms: float = 0.0
        self._result_version: int = 0
        self._inflight: bool = False
        self._submit_time: float = 0.0
        self._live_frame_size: Tuple[int, int] = (640, 480)

        options_kwargs: Dict[str, Any] = {
            "base_options": BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=delegate_map[delegate_name],
            ),
            "running_mode": mode_map[self.running_mode_name],
            "num_hands": self.max_num_hands,
            "min_hand_detection_confidence": self.min_detection_confidence,
            "min_hand_presence_confidence": self.min_presence_confidence,
            "min_tracking_confidence": self.min_tracking_confidence,
        }
        if self.running_mode_name == "LIVE_STREAM":
            options_kwargs["result_callback"] = self._on_live_result

        options = vision.HandLandmarkerOptions(**options_kwargs)
        self._landmarker: Optional[vision.HandLandmarker] = vision.HandLandmarker.create_from_options(
            options
        )

    @staticmethod
    def _load_settings(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Đọc nội dung cấu hình từ file JSON.

        Args:
            config_path: Đường dẫn tùy chọn tới `settings.json`.

        Returns:
            Từ điển chứa toàn bộ cấu hình ứng dụng.

        Raises:
            FileNotFoundError: Khi file cấu hình không tồn tại.
        """
        resolved = (
            PROJECT_ROOT / "config" / "settings.json"
            if config_path is None
            else Path(config_path).resolve()
        )
        if not resolved.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình tại: {resolved}")
        with resolved.open("r", encoding="utf-8") as file:
            data: Dict[str, Any] = json.load(file)
        return data

    def _next_timestamp_ms(self) -> int:
        """Sinh timestamp (ms) tăng nghiêm ngặt cho chế độ VIDEO.

        Returns:
            Timestamp tính từ lúc khởi tạo detector, luôn lớn hơn lần gọi trước.
        """
        ts = int((time.perf_counter() - self._start_time) * 1000)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    @property
    def last_detect_ms(self) -> float:
        """Thời gian suy luận MediaPipe gần nhất (mili giây)."""
        with self._lock:
            return self._last_detect_ms

    @property
    def result_version(self) -> int:
        """Số phiên bản kết quả nhận diện (tăng mỗi khi MediaPipe trả về khung mới)."""
        with self._lock:
            return self._result_version

    @staticmethod
    def _parse_result(result: Any, frame_width: int, frame_height: int) -> List[HandData]:
        """Chuyển đổi kết quả thô của MediaPipe thành danh sách `HandData`.

        Args:
            result: Đối tượng `HandLandmarkerResult` từ MediaPipe.
            frame_width: Chiều rộng khung hình (pixel).
            frame_height: Chiều cao khung hình (pixel).

        Returns:
            Danh sách `HandData` tương ứng với các bàn tay nhận diện được.
        """
        hands_data: List[HandData] = []
        for hand_idx, hand_lms in enumerate(result.hand_landmarks):
            handedness_label = "Right"
            confidence_score = 1.0
            if hand_idx < len(result.handedness) and result.handedness[hand_idx]:
                category = result.handedness[hand_idx][0]
                handedness_label = str(category.category_name)
                confidence_score = float(category.score)

            landmarks_3d: List[Point3D] = []
            lm_list: List[Tuple[int, int, int]] = []
            for lm_id, lm in enumerate(hand_lms):
                # Quy đổi sang pixel và kẹp trong phạm vi khung hình
                px = max(0, min(int(lm.x * frame_width), frame_width - 1))
                py = max(0, min(int(lm.y * frame_height), frame_height - 1))
                landmarks_3d.append(
                    Point3D(id=lm_id, x=px, y=py, z=float(lm.z), norm_x=float(lm.x), norm_y=float(lm.y))
                )
                lm_list.append((lm_id, px, py))

            xs = [p[1] for p in lm_list]
            ys = [p[2] for p in lm_list]
            x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
            hands_data.append(
                HandData(
                    landmarks=landmarks_3d,
                    lm_list=lm_list,
                    bbox=(x_min, y_min, x_max, y_max),
                    center=((x_min + x_max) // 2, (y_min + y_max) // 2),
                    handedness=handedness_label,
                    score=confidence_score,
                )
            )
        return hands_data

    def _on_live_result(self, result: Any, output_image: Any, timestamp_ms: int) -> None:
        """Hàm callback nhận kết quả bất đồng bộ ở chế độ `LIVE_STREAM`.

        Args:
            result: Kết quả nhận diện bàn tay từ MediaPipe.
            output_image: Ảnh đầu ra từ MediaPipe (không dùng).
            timestamp_ms: Dấu thời gian của khung hình tương ứng.
        """
        now = time.perf_counter()
        with self._lock:
            frame_w, frame_h = self._live_frame_size
            self._last_detect_ms = (now - self._submit_time) * 1000.0
            self._last_hands_data = self._parse_result(result, frame_w, frame_h)
            self._result_version += 1
            self._inflight = False

    def find_hands(self, frame_bgr: np.ndarray, draw_landmarks: bool = False) -> List[HandData]:
        """Phát hiện bàn tay và trích xuất 21 điểm mốc từ khung hình BGR.

        - Chế độ `VIDEO`: suy luận đồng bộ trực tiếp trong luồng gọi.
        - Chế độ `LIVE_STREAM`: đẩy khung hình bất đồng bộ nếu bộ suy luận đang rảnh
          và trả về kết quả mới nhất ngay lập tức, tránh chặn vòng lặp hiển thị.

        Args:
            frame_bgr: Khung hình BGR từ OpenCV.
            draw_landmarks: Nếu `True`, vẽ khung xương tối giản trực tiếp lên `frame_bgr`
                (mặc định `False`, ưu tiên dùng `visualizer.py`).

        Returns:
            Danh sách `HandData` cho từng bàn tay; `[]` nếu không có tay.

        Raises:
            RuntimeError: Nếu detector đã bị đóng.
        """
        if self._landmarker is None:
            raise RuntimeError("HandDetector đã được đóng, không thể tiếp tục nhận diện.")
        if frame_bgr is None or frame_bgr.size == 0:
            with self._lock:
                self._last_hands_data = []
            return []

        frame_height, frame_width = frame_bgr.shape[:2]

        if self.running_mode_name == "LIVE_STREAM":
            should_submit = False
            with self._lock:
                if not self._inflight:
                    self._inflight = True
                    self._submit_time = time.perf_counter()
                    self._live_frame_size = (frame_width, frame_height)
                    should_submit = True
            if should_submit:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                self._landmarker.detect_async(mp_image, self._next_timestamp_ms())
            with self._lock:
                hands_data = list(self._last_hands_data)
            if draw_landmarks:
                for hand in hands_data:
                    self._draw_skeleton(frame_bgr, hand.lm_list)
            return hands_data

        t0 = time.perf_counter()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        hands_data = self._parse_result(result, frame_width, frame_height)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        if draw_landmarks:
            for hand in hands_data:
                self._draw_skeleton(frame_bgr, hand.lm_list)

        with self._lock:
            self._last_detect_ms = detect_ms
            self._last_hands_data = hands_data
            self._result_version += 1
        return hands_data

    @staticmethod
    def _draw_skeleton(frame_bgr: np.ndarray, lm_list: List[Tuple[int, int, int]]) -> None:
        """Vẽ khung xương bàn tay tối giản (dùng khi debug nhanh).

        Args:
            frame_bgr: Khung hình BGR cần vẽ lên (bị sửa trực tiếp).
            lm_list: Danh sách `[(id, x, y), ...]` của 21 điểm mốc.
        """
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame_bgr, lm_list[start][1:], lm_list[end][1:], (255, 255, 255), 2)
        for _, x, y in lm_list:
            cv2.circle(frame_bgr, (x, y), 3, (0, 255, 0), cv2.FILLED)

    def get_positions(
        self, hand_no: int = 0
    ) -> Tuple[List[Tuple[int, int, int]], Optional[Tuple[int, int, int, int]]]:
        """Lấy `lm_list` và khung bao của một bàn tay từ lần nhận diện gần nhất.

        Args:
            hand_no: Chỉ số bàn tay (mặc định `0`).

        Returns:
            Tuple `(lm_list, bbox)`; `([], None)` nếu không có bàn tay tương ứng.
        """
        if 0 <= hand_no < len(self._last_hands_data):
            hand = self._last_hands_data[hand_no]
            return hand.lm_list, hand.bbox
        return [], None

    def get_primary_hand(self) -> Optional[HandData]:
        """Trả về bàn tay đầu tiên ở khung hình gần nhất.

        Returns:
            `HandData` nếu có tay, ngược lại `None`.
        """
        return self._last_hands_data[0] if self._last_hands_data else None

    def close(self) -> None:
        """Giải phóng tài nguyên `HandLandmarker`."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandDetector:
        """Hỗ trợ dùng với câu lệnh `with`."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Tự động giải phóng tài nguyên khi thoát khối `with`."""
        self.close()
