"""Module hiển thị trực quan (Visualizer) cho HandGestureAssistant.

Cung cấp lớp `Visualizer` và cấu trúc `HUDStatus` để vẽ khung xương bàn tay
(21 điểm mốc), khung bao, vùng điều khiển hoạt động, thanh âm lượng, chỉ báo
chụm ngón (pinch), FPS thực tế (làm mượt EMA) và bảng HUD trạng thái lệnh.

Toàn bộ màu sắc, cỡ chữ, cờ bật/tắt thành phần hiển thị và hệ số làm mượt FPS
đều được đọc từ `config/settings.json`. Tối ưu bằng thao tác vẽ tại chỗ (in-place)
và trộn bán trong suốt theo vùng ROI nhỏ để đảm bảo tốc độ 30–60 FPS.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.hand_detector import HandData

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

ColorBGR = Tuple[int, int, int]
LandmarkList = Sequence[Tuple[int, int, int]]

# 21 cạnh kết nối khung xương bàn tay theo chuẩn MediaPipe Hands
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Ngón cái
    (0, 5), (5, 6), (6, 7), (7, 8),        # Ngón trỏ
    (5, 9), (9, 10), (10, 11), (11, 12),   # Ngón giữa
    (9, 13), (13, 14), (14, 15), (15, 16), # Ngón áp út
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Ngón út & lòng bàn tay
)

# Chỉ số 5 đầu ngón tay để vẽ nổi bật
FINGERTIP_IDS: Tuple[int, int, int, int, int] = (4, 8, 12, 16, 20)
THUMB_TIP_ID: int = 4
INDEX_TIP_ID: int = 8

# Bảng màu dự phòng nếu thiếu khóa màu trong cấu hình
DEFAULT_COLORS_BGR: Dict[str, ColorBGR] = {
    "primary": (0, 255, 128),
    "secondary": (255, 191, 0),
    "warning": (0, 165, 255),
    "danger": (0, 0, 255),
    "text": (255, 255, 255),
    "hud_bg": (30, 30, 30),
}


@dataclass
class HUDStatus:
    """Thông tin trạng thái lệnh và hệ thống để hiển thị lên bảng HUD.

    Attributes:
        mode: Chế độ điều khiển hiện tại (`MOUSE`, `AUDIO`, `MEDIA`,...).
        gesture: Tên cử chỉ tay đang nhận diện (ví dụ `POINTING`, `OPEN_PALM`).
        last_action: Tên lệnh vừa thực thi gần nhất (ví dụ `LEFT_CLICK`, `PLAY_PAUSE`).
        action_status: Trạng thái của lệnh (`SUCCESS`, `BLOCKED`, `COOLDOWN`, `IDLE`).
        paused: Ứng dụng có đang tạm dừng nhận diện/điều khiển hay không.
        hands_count: Số bàn tay phát hiện được trong khung hình hiện tại.
        max_hands: Số bàn tay tối đa theo cấu hình.
        detect_ms: Thời gian suy luận nhận diện bàn tay ở khung hiện tại (mili giây).
        volume_pct: Phần trăm âm lượng hiện tại (`0-100`), `None` nếu không hiển thị.
        is_muted: Hệ thống có đang tắt tiếng hay không.
        extra_note: Ghi chú ngắn bổ sung (chỉ dùng ASCII).
    """

    mode: str = "MOUSE"
    gesture: str = "NONE"
    last_action: str = "NONE"
    action_status: str = "IDLE"
    paused: bool = False
    hands_count: int = 0
    max_hands: int = 2
    detect_ms: Optional[float] = None
    volume_pct: Optional[int] = None
    is_muted: bool = False
    extra_note: str = ""


class Visualizer:
    """Bộ vẽ giao diện trực quan (khung xương, FPS, HUD trạng thái lệnh) trên khung hình OpenCV.

    Toàn bộ tham số hiển thị được đọc từ mục `visualizer` (và `controllers.mouse.frame_margin_px`)
    trong `config/settings.json`.
    """

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Khởi tạo `Visualizer` từ cấu hình hệ thống.

        Args:
            config_path: Đường dẫn tới `settings.json`. `None` sẽ dùng đường dẫn
                mặc định `config/settings.json` của dự án.
            settings: Từ điển cấu hình toàn ứng dụng truyền trực tiếp (ưu tiên
                hơn việc đọc file nếu được cung cấp).

        Raises:
            FileNotFoundError: Nếu không tìm thấy file cấu hình.
            KeyError: Nếu thiếu mục `visualizer` trong `settings.json`.
        """
        cfg = settings if settings is not None else self._load_settings(config_path)
        vis_cfg: Dict[str, Any] = cfg["visualizer"]
        mouse_cfg: Dict[str, Any] = cfg.get("controllers", {}).get("mouse", {})

        self.show_fps: bool = bool(vis_cfg.get("show_fps", True))
        self.fps_smoothing_alpha: float = max(
            0.01, min(1.0, float(vis_cfg.get("fps_smoothing_alpha", 0.1)))
        )
        self.show_landmarks: bool = bool(vis_cfg.get("show_landmarks", True))
        self.show_bounding_box: bool = bool(vis_cfg.get("show_bounding_box", True))
        self.show_active_zone: bool = bool(vis_cfg.get("show_active_zone", True))
        self.show_hud_panel: bool = bool(vis_cfg.get("show_hud_panel", True))

        self.font_scale: float = float(vis_cfg.get("font_scale", 0.65))
        self.font_thickness: int = max(1, int(vis_cfg.get("font_thickness", 2)))
        self.frame_margin_px: int = max(0, int(mouse_cfg.get("frame_margin_px", 90)))
        self.margin_left_px: int = max(0, int(mouse_cfg.get("margin_left_px", self.frame_margin_px)))
        self.margin_right_px: int = max(0, int(mouse_cfg.get("margin_right_px", self.frame_margin_px)))
        self.margin_top_px: int = max(0, int(mouse_cfg.get("margin_top_px", self.frame_margin_px)))
        self.margin_bottom_px: int = max(0, int(mouse_cfg.get("margin_bottom_px", self.frame_margin_px)))
        self.cursor_landmark_id: int = int(
            cfg.get("gesture_bindings", {}).get("mouse", {}).get("cursor_landmark_id", 9)
        )

        raw_colors: Dict[str, Sequence[int]] = vis_cfg.get("colors_bgr", {})
        self.colors: Dict[str, ColorBGR] = dict(DEFAULT_COLORS_BGR)
        for key, value in raw_colors.items():
            if len(value) == 3:
                self.colors[key] = (int(value[0]), int(value[1]), int(value[2]))

        # Trạng thái bộ đo FPS thực tế (EMA)
        self._prev_time: Optional[float] = None
        self._fps: float = 0.0

    @staticmethod
    def _load_settings(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Đọc file cấu hình JSON của dự án.

        Args:
            config_path: Đường dẫn tùy chọn tới `settings.json`.

        Returns:
            Từ điển cấu hình toàn ứng dụng.

        Raises:
            FileNotFoundError: Khi không tìm thấy file cấu hình.
        """
        if config_path is None:
            resolved = PROJECT_ROOT / "config" / "settings.json"
        else:
            resolved = Path(config_path).resolve()

        if not resolved.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình tại: {resolved}")

        with resolved.open("r", encoding="utf-8") as file:
            data: Dict[str, Any] = json.load(file)
        return data

    # ------------------------------------------------------------------
    # Đo và làm mượt FPS thực tế
    # ------------------------------------------------------------------
    @property
    def current_fps(self) -> float:
        """Trả về giá trị FPS đã làm mượt hiện tại."""
        return self._fps

    def update_fps(self, now: Optional[float] = None) -> float:
        """Cập nhật và trả về FPS thực tế đã làm mượt bằng bộ lọc EMA.

        Args:
            now: Dấu thời gian từ `time.perf_counter()` (tùy chọn, hữu ích khi kiểm thử).

        Returns:
            Giá trị FPS thực tế đã làm mượt.
        """
        current_time = time.perf_counter() if now is None else float(now)
        if self._prev_time is None:
            self._prev_time = current_time
            return self._fps

        dt = max(current_time - self._prev_time, 1e-6)
        self._prev_time = current_time
        inst_fps = 1.0 / dt

        if self._fps == 0.0:
            self._fps = inst_fps
        else:
            alpha = self.fps_smoothing_alpha
            self._fps = alpha * inst_fps + (1.0 - alpha) * self._fps
        return self._fps

    def reset_fps(self) -> None:
        """Đặt lại trạng thái bộ đếm FPS (ví dụ khi bỏ tạm dừng ứng dụng)."""
        self._prev_time = None
        self._fps = 0.0

    # ------------------------------------------------------------------
    # Tiện ích vẽ cơ bản (tối ưu ROI để giữ 30-60 FPS)
    # ------------------------------------------------------------------
    def _draw_translucent_rect(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: ColorBGR,
        alpha: float = 0.6,
    ) -> None:
        """Vẽ hình chữ nhật bán trong suốt chỉ trên vùng ROI để tiết kiệm CPU/RAM.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            x1: Tọa độ X góc trên trái.
            y1: Tọa độ Y góc trên trái.
            x2: Tọa độ X góc dưới phải.
            y2: Tọa độ Y góc dưới phải.
            color: Màu nền BGR.
            alpha: Độ đục của nền trong `[0.0, 1.0]`.
        """
        h, w = frame.shape[:2]
        rx1, ry1 = max(0, x1), max(0, y1)
        rx2, ry2 = min(w, x2), min(h, y2)
        if rx2 <= rx1 or ry2 <= ry1:
            return

        roi = frame[ry1:ry2, rx1:rx2]
        overlay = np.empty_like(roi)
        overlay[:] = color
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def _draw_panel(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        width: int,
        lines: Sequence[Tuple[str, ColorBGR]],
        alpha: float = 0.65,
    ) -> int:
        """Vẽ một bảng HUD gồm nhiều dòng chữ trên nền bán trong suốt.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            x: Tọa độ X góc trên trái của bảng.
            y: Tọa độ Y góc trên trái của bảng.
            width: Chiều rộng bảng (pixel).
            lines: Danh sách các cặp `(nội_dung_ASCII, màu_BGR)`.
            alpha: Độ đục của nền bảng.

        Returns:
            Chiều cao thực tế (pixel) của bảng vừa vẽ.
        """
        if not lines:
            return 0

        line_h = max(18, int(round(26 * self.font_scale / 0.65)))
        panel_h = line_h * len(lines) + 14

        self._draw_translucent_rect(
            frame, x, y, x + width, y + panel_h, self.colors["hud_bg"], alpha=alpha
        )
        cv2.rectangle(frame, (x, y), (x + width, y + panel_h), self.colors["primary"], 1)

        for idx, (text, color) in enumerate(lines):
            cv2.putText(
                frame,
                text,
                (x + 10, y + line_h * (idx + 1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                color,
                self.font_thickness,
                cv2.LINE_AA,
            )
        return panel_h

    def _get_fps_color(self, fps: float) -> ColorBGR:
        """Chọn màu hiển thị FPS theo mức hiệu năng đạt được."""
        if fps >= 30.0:
            return self.colors["primary"]
        if fps >= 20.0:
            return self.colors["warning"]
        return self.colors["danger"]

    def _get_status_color(self, status: str) -> ColorBGR:
        """Chọn màu hiển thị theo trạng thái thực thi lệnh."""
        upper = status.upper()
        if upper in ("SUCCESS", "ACTIVE", "OK"):
            return self.colors["primary"]
        if upper in ("COOLDOWN", "BLOCKED", "PAUSED", "WARNING"):
            return self.colors["warning"]
        if upper in ("ERROR", "FAIL"):
            return self.colors["danger"]
        return self.colors["text"]

    # ------------------------------------------------------------------
    # Các thành phần vẽ chuyên biệt
    # ------------------------------------------------------------------
    def draw_hand_skeleton(
        self,
        frame: np.ndarray,
        lm_list: LandmarkList,
        handedness: str = "Right",
    ) -> np.ndarray:
        """Vẽ khung xương 21 điểm mốc và làm nổi bật 5 đầu ngón tay.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            lm_list: Danh sách `[(id, x, y), ...]` gồm 21 điểm mốc.
            handedness: Nhãn bàn tay (`"Right"` hoặc `"Left"`) để chọn màu điểm khớp.

        Returns:
            Khung hình BGR sau khi vẽ.
        """
        if not self.show_landmarks or len(lm_list) < 21:
            return frame

        joint_color = (
            self.colors["primary"] if handedness == "Right" else self.colors["secondary"]
        )
        tip_color = self.colors["warning"] if handedness == "Right" else self.colors["primary"]
        bone_color = self.colors["text"]

        # Vẽ 21 đoạn xương kết nối
        for start_idx, end_idx in HAND_CONNECTIONS:
            pt1 = (lm_list[start_idx][1], lm_list[start_idx][2])
            pt2 = (lm_list[end_idx][1], lm_list[end_idx][2])
            cv2.line(frame, pt1, pt2, bone_color, 2, cv2.LINE_AA)

        # Vẽ các điểm khớp và làm nổi bật 5 đầu ngón tay
        for lm_id, x, y in lm_list:
            if lm_id in FINGERTIP_IDS:
                cv2.circle(frame, (x, y), 6, tip_color, cv2.FILLED, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 6, bone_color, 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), 4, joint_color, cv2.FILLED, cv2.LINE_AA)

        return frame

    def draw_bounding_box(
        self,
        frame: np.ndarray,
        hand: HandData,
        gesture: str = "",
    ) -> np.ndarray:
        """Vẽ khung bao quanh bàn tay kèm nhãn bàn tay, độ tin cậy và tên cử chỉ.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            hand: Đối tượng `HandData` chứa `bbox`, `handedness`, `score`.
            gesture: Tên cử chỉ hiện tại (tùy chọn).

        Returns:
            Khung hình BGR sau khi vẽ.
        """
        if not self.show_bounding_box:
            return frame

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = hand.bbox
        pad = 12
        bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
        bx2, by2 = min(w - 1, x2 + pad), min(h - 1, y2 + pad)

        box_color = (
            self.colors["primary"] if hand.handedness == "Right" else self.colors["secondary"]
        )
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)

        label = f"{hand.handedness} ({hand.score:.2f})"
        if gesture:
            label = f"{label}: {gesture}"

        text_scale = max(0.45, self.font_scale * 0.8)
        text_y = by1 - 8 if by1 > 24 else min(h - 8, by2 + 20)
        cv2.putText(
            frame,
            label,
            (bx1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            box_color,
            max(1, self.font_thickness - 1),
            cv2.LINE_AA,
        )
        return frame

    def draw_pinch_indicator(
        self,
        frame: np.ndarray,
        lm_list: LandmarkList,
        is_pinch: bool,
        distance_px: float,
    ) -> np.ndarray:
        """Vẽ đường nối và khoảng cách giữa đầu ngón cái và ngón trỏ khi thao tác pinch/volume.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            lm_list: Danh sách `[(id, x, y), ...]` gồm 21 điểm mốc.
            is_pinch: `True` nếu đang ở trạng thái chụm ngón.
            distance_px: Khoảng cách giữa hai đầu ngón tay (pixel).

        Returns:
            Khung hình BGR sau khi vẽ.
        """
        if len(lm_list) < 21:
            return frame

        p1 = (lm_list[THUMB_TIP_ID][1], lm_list[THUMB_TIP_ID][2])
        p2 = (lm_list[INDEX_TIP_ID][1], lm_list[INDEX_TIP_ID][2])
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)

        color = self.colors["danger"] if is_pinch else self.colors["secondary"]
        cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
        cv2.circle(frame, mid, 6 if is_pinch else 4, color, cv2.FILLED, cv2.LINE_AA)

        label = f"{distance_px:.0f}px" + (" [PINCH]" if is_pinch else "")
        cv2.putText(
            frame,
            label,
            (mid[0] + 8, mid[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, self.font_scale * 0.75),
            color,
            max(1, self.font_thickness - 1),
            cv2.LINE_AA,
        )
        return frame

    def draw_active_zone(
        self,
        frame: np.ndarray,
        margin_px: Optional[int] = None,
    ) -> np.ndarray:
        """Vẽ khung vùng thao tác chuột (active zone) theo lề `frame_margin_px`.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            margin_px: Lề khung hình tùy chọn (pixel); `None` sẽ lấy từ cấu hình.

        Returns:
            Khung hình BGR sau khi vẽ.
        """
        if not self.show_active_zone:
            return frame

        if margin_px is not None:
            m = max(0, int(margin_px))
            m_left = m_right = m_top = m_bottom = m
        else:
            m_left = self.margin_left_px
            m_right = self.margin_right_px
            m_top = self.margin_top_px
            m_bottom = self.margin_bottom_px

        h, w = frame.shape[:2]
        if (m_left + m_right) >= w or (m_top + m_bottom) >= h:
            return frame

        x1, y1, x2, y2 = m_left, m_top, w - m_right, h - m_bottom
        color = self.colors["secondary"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        # Vẽ 4 góc nhấn nhẹ để dễ quan sát giới hạn vùng điều khiển
        corner = min(18, max(8, (x2 - x1) // 16))
        thick = 2
        cv2.line(frame, (x1, y1), (x1 + corner, y1), color, thick)
        cv2.line(frame, (x1, y1), (x1, y1 + corner), color, thick)
        cv2.line(frame, (x2, y1), (x2 - corner, y1), color, thick)
        cv2.line(frame, (x2, y1), (x2, y1 + corner), color, thick)
        cv2.line(frame, (x1, y2), (x1 + corner, y2), color, thick)
        cv2.line(frame, (x1, y2), (x1, y2 - corner), color, thick)
        cv2.line(frame, (x2, y2), (x2 - corner, y2), color, thick)
        cv2.line(frame, (x2, y2), (x2, y2 - corner), color, thick)

        return frame

    def draw_volume_bar(
        self,
        frame: np.ndarray,
        volume_pct: int,
        is_muted: bool = False,
    ) -> np.ndarray:
        """Vẽ thanh mức âm lượng dọc ở cạnh phải khung hình.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            volume_pct: Phần trăm âm lượng trong `[0, 100]`.
            is_muted: `True` nếu hệ thống đang tắt tiếng.

        Returns:
            Khung hình BGR sau khi vẽ.
        """
        clamped = max(0, min(100, int(volume_pct)))
        h, w = frame.shape[:2]
        bar_w = 22
        bar_h = min(200, max(80, h // 2))
        x2 = w - 20
        x1 = x2 - bar_w
        y1 = max(20, (h - bar_h) // 2)
        y2 = y1 + bar_h

        self._draw_translucent_rect(
            frame, x1 - 6, y1 - 24, x2 + 6, y2 + 28, self.colors["hud_bg"], alpha=0.6
        )

        fill_color = self.colors["danger"] if is_muted else self.colors["primary"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.colors["text"], 1)

        fill_h = int(round((clamped / 100.0) * (bar_h - 2)))
        if fill_h > 0:
            cv2.rectangle(frame, (x1 + 1, y2 - 1 - fill_h), (x2 - 1, y2 - 1), fill_color, cv2.FILLED)

        label = "MUTE" if is_muted else f"{clamped}%"
        cv2.putText(
            frame,
            "VOL",
            (x1 - 4, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            self.colors["text"],
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            label,
            (x1 - 8, y2 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            fill_color,
            1,
            cv2.LINE_AA,
        )
        return frame

    def draw_hud(
        self,
        frame: np.ndarray,
        status: HUDStatus,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Vẽ bảng HUD hiển thị FPS thực tế, chế độ, cử chỉ và trạng thái lệnh.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            status: Đối tượng `HUDStatus` chứa trạng thái ứng dụng và lệnh.
            fps: Giá trị FPS cần hiển thị; nếu `None` sẽ dùng `self.current_fps`.

        Returns:
            Khung hình BGR sau khi vẽ.
        """
        if not self.show_hud_panel:
            return frame

        display_fps = self._fps if fps is None else float(fps)
        lines: List[Tuple[str, ColorBGR]] = []

        if self.show_fps:
            fps_text = f"FPS: {display_fps:5.1f}"
            if status.detect_ms is not None:
                fps_text = f"{fps_text} | {status.detect_ms:4.1f}ms"
            lines.append((fps_text, self._get_fps_color(display_fps)))

        state_label = "PAUSED" if status.paused else f"ACTIVE ({status.hands_count}/{status.max_hands})"
        state_color = self.colors["warning"] if status.paused else self.colors["text"]
        lines.append((f"Mode: {status.mode.upper()} | {state_label}", state_color))
        lines.append((f"Gesture: {status.gesture or 'NONE'}", self.colors["secondary"]))
        lines.append(
            (
                f"Action: {status.last_action or 'NONE'} [{status.action_status.upper()}]",
                self._get_status_color(status.action_status),
            )
        )
        if status.extra_note:
            lines.append((status.extra_note, self.colors["text"]))

        panel_w = min(frame.shape[1] - 16, max(280, int(310 * self.font_scale / 0.65)))
        self._draw_panel(frame, 8, 8, panel_w, lines)
        return frame

    # ------------------------------------------------------------------
    # Hàm kết xuất tổng hợp cho vòng lặp chính
    # ------------------------------------------------------------------
    def render(
        self,
        frame: np.ndarray,
        hands: Sequence[HandData],
        status: HUDStatus,
        gestures_by_hand: Optional[Sequence[str]] = None,
        pinch_info: Optional[Tuple[bool, float]] = None,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Vẽ trọn bộ giao diện trực quan lên khung hình theo thứ tự lớp chuẩn.

        Thứ tự vẽ: vùng thao tác hoạt động -> khung xương & khung bao các bàn tay ->
        chỉ báo pinch (nếu có) -> thanh âm lượng (nếu có) -> bảng HUD.

        Args:
            frame: Khung hình BGR (bị sửa trực tiếp).
            hands: Danh sách `HandData` phát hiện được trong khung hình.
            status: Thông tin trạng thái hệ thống và lệnh cho bảng HUD.
            gestures_by_hand: Danh sách tên cử chỉ tương ứng với từng tay trong `hands`.
            pinch_info: Tuple `(đang_pinch, khoảng_cách_px)` cho bàn tay chính (tùy chọn).
            fps: Giá trị FPS hiển thị; `None` sẽ dùng FPS nội bộ từ `update_fps()`.

        Returns:
            Khung hình BGR đã được vẽ hoàn chỉnh.
        """
        if status.mode.upper().startswith("MOUSE") and not status.paused:
            self.draw_active_zone(frame)

        if not status.paused:
            for idx, hand in enumerate(hands):
                self.draw_hand_skeleton(frame, hand.lm_list, handedness=hand.handedness)
                hand_gesture = (
                    gestures_by_hand[idx]
                    if gestures_by_hand is not None and idx < len(gestures_by_hand)
                    else ""
                )
                self.draw_bounding_box(frame, hand, gesture=hand_gesture)

            if pinch_info is not None and hands:
                self.draw_pinch_indicator(frame, hands[0].lm_list, pinch_info[0], pinch_info[1])
            if status.mode.upper().startswith("MOUSE") and hands and len(hands[0].lm_list) > self.cursor_landmark_id:
                _, ax, ay = hands[0].lm_list[self.cursor_landmark_id]
                # Điểm tâm điều khiển chuột (khi điểm này chạm khung active zone là chuột đã tới mép/góc màn hình)
                cv2.circle(frame, (ax, ay), 7, self.colors["danger"], 2, cv2.LINE_AA)

        if status.volume_pct is not None:
            self.draw_volume_bar(frame, status.volume_pct, is_muted=status.is_muted)

        self.draw_hud(frame, status, fps=fps)
        return frame
