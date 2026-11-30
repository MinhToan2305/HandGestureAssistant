"""Điểm khởi chạy chính của HandGestureAssistant (Giai Đoạn 6 - Auto-Sleep & System Tray).

Luồng xử lý mỗi khung hình:
    Camera (luồng nền) -> HandDetector -> GestureMath (từng tay) -> GestureEngine
    (Auto-Sleep/Wake + ánh xạ cử chỉ -> lệnh có Cooldown/Hold) -> Controllers
    -> ActionLogger -> Visualizer + WindowManager (Normal / Mini PiP / System Tray).

Ba chế độ điều khiển (chuyển bằng cử chỉ `mode_switch_gesture` giữ lâu hoặc phím `m`):
    - MOUSE: lòng bàn tay di chuyển con trỏ; chụm cái+trỏ = click trái / giữ để kéo thả;
      V_SIGN (2 ngón) = click phải; THREE (3 ngón) = nhấp đúp; POINTING (1 ngón trỏ) =
      cuộn theo góc (135° lên, 90° dừng, 45° xuống); FIST = đứng yên con trỏ.
    - AUDIO: khoảng cách cái-trỏ (3 ngón còn lại gập) = âm lượng; ROCK = bật/tắt tiếng.
    - MEDIA: vuốt ngang bằng lòng bàn tay = chuyển bài; FIST = Play/Pause.

Mọi ánh xạ, ngưỡng và thời gian đọc từ `config/settings.json`.

Tham số dòng lệnh:
    --dry-run           Không điều khiển hệ điều hành thật (chỉ nhận diện + HUD + log).
    --benchmark N       Đo hiệu năng trong N giây rồi in báo cáo (tự bật --dry-run
                        trừ khi có --live).
    --live              Dùng cùng --benchmark để đo khi điều khiển thật.
    --no-window         Không mở cửa sổ hiển thị (dùng khi đo hiệu năng thuần).
    --pip               Khởi động trực tiếp ở chế độ cửa sổ nổi Mini PiP góc màn hình.
    --minimized         Khởi động chạy ngầm dưới System Tray (ẩn cửa sổ camera).
    --no-tray           Tắt biểu tượng System Tray.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.gesture_math import (
    FingerStates,
    GestureMath,
    PinchTracker,
    SwipeDetector,
    finger_direction_angle,
)
from src.core.hand_detector import HandData, HandDetector, HandLandmarkIndex
from src.utils.logger import ActionLogger
from src.utils.visualizer import HUDStatus, Visualizer
from src.utils.window_tray import SystemTrayIcon, TraySnapshot, WindowManager

PROJECT_ROOT: Path = Path(__file__).resolve().parent


# ===========================================================================
# Cấu hình & Camera
# ===========================================================================
def load_settings(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Đọc toàn bộ cấu hình từ `config/settings.json`.

    Args:
        config_path: Đường dẫn tùy chọn; `None` = `config/settings.json` của dự án.

    Returns:
        Từ điển cấu hình ứng dụng.
    """
    path = config_path or PROJECT_ROOT / "config" / "settings.json"
    with path.open("r", encoding="utf-8") as file:
        data: Dict[str, Any] = json.load(file)
    return data


def open_camera(cam_cfg: Dict[str, Any]) -> cv2.VideoCapture:
    """Mở camera theo cấu hình với backend chỉ định (mặc định MSMF trên Windows).

    Đo thực tế trên laptop mục tiêu: MSMF đạt ~30 FPS, DirectShow chỉ ~7.5 FPS.

    Args:
        cam_cfg: Mục `camera` trong settings.json.

    Returns:
        Đối tượng `cv2.VideoCapture` đã mở.

    Raises:
        RuntimeError: Nếu không mở được camera.
    """
    device_id = int(cam_cfg["device_id"])
    backend_map: Dict[str, int] = {
        "MSMF": cv2.CAP_MSMF,
        "DSHOW": cv2.CAP_DSHOW,
        "ANY": cv2.CAP_ANY,
    }
    backend = backend_map.get(str(cam_cfg["backend"]).upper(), cv2.CAP_ANY)
    cap = cv2.VideoCapture(device_id, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(device_id)  # Thử lại với backend mặc định
    if not cap.isOpened():
        raise RuntimeError(
            f"Không mở được camera (device_id={device_id}). "
            "Kiểm tra camera có đang bị ứng dụng khác dùng, hoặc đổi 'device_id' trong settings.json."
        )
    fourcc_str = str(cam_cfg.get("fourcc", "")).strip()
    if len(fourcc_str) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))  # Ưu tiên MJPG để đạt 30-60 FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg["height"]))
    cap.set(cv2.CAP_PROP_FPS, int(cam_cfg["target_fps"]))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, int(cam_cfg["buffer_size"]))  # Giảm độ trễ khung hình
    return cap


class CameraStream:
    """Đọc camera ở luồng nền, luôn giữ khung hình mới nhất.

    Giúp thời gian đọc camera (~33 ms) chạy song song với thời gian nhận diện,
    thay vì cộng dồn tuần tự trong vòng lặp chính.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        """Khởi động luồng đọc camera.

        Args:
            cap: Đối tượng `cv2.VideoCapture` đã mở.
        """
        self._cap = cap
        self._cond = threading.Condition(threading.Lock())
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._ok: bool = True
        self._running: bool = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def actual_size(self) -> Tuple[int, int]:
        """Kích thước khung hình thực tế camera trả về `(width, height)`."""
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def _loop(self) -> None:
        """Vòng lặp nền liên tục lấy khung hình mới nhất từ camera."""
        while self._running:
            ok, frame = self._cap.read()
            with self._cond:
                self._ok = ok
                if ok:
                    self._frame = frame
                    self._frame_id += 1
                self._cond.notify_all()
            if not ok:
                break

    def read(self, last_id: int, timeout_sec: float) -> Tuple[bool, Optional[np.ndarray], int]:
        """Chờ và lấy khung hình mới hơn `last_id` (tránh xử lý trùng một khung).

        Args:
            last_id: Mã khung hình đã xử lý gần nhất.
            timeout_sec: Thời gian chờ tối đa (giây).

        Returns:
            Tuple `(thành_công, khung_hình, mã_khung)`.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id != last_id or not self._ok, timeout=timeout_sec)
            if not self._ok or self._frame is None:
                return False, None, self._frame_id
            return True, self._frame, self._frame_id

    def release(self) -> None:
        """Dừng luồng nền và giải phóng camera."""
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


# ===========================================================================
# Backend giả lập cho chế độ --dry-run (không tác động hệ điều hành)
# ===========================================================================
class NullMouseBackend:
    """Backend chuột giả: ghi nhận lệnh nhưng không di chuyển/click chuột thật."""

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        """Khởi tạo backend giả.

        Args:
            screen_size: Kích thước màn hình `(width, height)` để ánh xạ tọa độ.
        """
        self._size = screen_size

    def size(self) -> Tuple[int, int]:
        """Trả về kích thước màn hình giả lập."""
        return self._size

    def moveTo(self, x: int, y: int, _pause: bool = False) -> None:
        """Bỏ qua lệnh di chuyển."""

    def click(self, button: str = "left", _pause: bool = False) -> None:
        """Bỏ qua lệnh click."""

    def doubleClick(self, button: str = "left", _pause: bool = False) -> None:
        """Bỏ qua lệnh nhấp đúp."""

    def scroll(self, clicks: int, _pause: bool = False) -> None:
        """Bỏ qua lệnh cuộn."""

    def mouseDown(self, button: str = "left", _pause: bool = False) -> None:
        """Bỏ qua lệnh nhấn giữ."""

    def mouseUp(self, button: str = "left", _pause: bool = False) -> None:
        """Bỏ qua lệnh thả chuột."""


class NullMediaBackend:
    """Backend phím media giả: không gửi phím thật."""

    def press(self, keys: str, _pause: bool = False) -> None:
        """Bỏ qua lệnh nhấn phím."""


class NullAudioBackend:
    """Backend âm lượng giả: lưu mức âm lượng/tắt tiếng trong bộ nhớ."""

    def __init__(self) -> None:
        """Khởi tạo với âm lượng 50% và đang bật tiếng."""
        self._level: float = 0.5
        self._mute: int = 0

    def GetMasterVolumeLevelScalar(self) -> float:
        """Lấy mức âm lượng giả lập `[0.0, 1.0]`."""
        return self._level

    def SetMasterVolumeLevelScalar(self, level: float, event_context: Any) -> None:
        """Đặt mức âm lượng giả lập."""
        self._level = max(0.0, min(1.0, float(level)))

    def GetMute(self) -> int:
        """Lấy trạng thái tắt tiếng giả lập."""
        return self._mute

    def SetMute(self, mute: int, event_context: Any) -> None:
        """Đặt trạng thái tắt tiếng giả lập."""
        self._mute = 1 if mute else 0


# ===========================================================================
# Phân tích cử chỉ theo từng bàn tay
# ===========================================================================
@dataclass
class HandAnalysis:
    """Kết quả phân tích cử chỉ của một bàn tay trong khung hình.

    Attributes:
        hand: Dữ liệu 21 điểm mốc và khung bao từ `HandDetector`.
        states: Trạng thái mở/đóng ổn định (đã chống nhiễu) của 5 ngón tay.
        raw_states: Trạng thái tức thời của 5 ngón (dùng cho điều kiện bảo vệ click).
        gesture: Tên cử chỉ tĩnh được phân loại từ `states`.
        pinch: `(đang_chụm, khoảng_cách_px)` giữa ngón cái và ngón trỏ.
        middle_pinch: `(đang_chụm, khoảng_cách_px)` giữa ngón cái và ngón giữa.
    """

    hand: HandData
    states: FingerStates
    raw_states: FingerStates
    gesture: str
    pinch: Tuple[bool, float]
    middle_pinch: Tuple[bool, float]


@dataclass
class HandTracker:
    """Bộ đệm trạng thái riêng cho một bàn tay (giữ ổn định giữa các khung hình).

    Attributes:
        math: Bộ phân tích `GestureMath` (trạng thái ngón + pinch cái-trỏ).
        middle_pinch: Bộ theo dõi pinch cái-giữa.
    """

    math: GestureMath
    middle_pinch: PinchTracker

    def reset(self) -> None:
        """Xóa toàn bộ bộ đệm khi bàn tay rời khỏi khung hình."""
        self.math.reset()
        self.middle_pinch.reset()


def analyze_hands(
    hands: List[HandData],
    trackers: Dict[str, HandTracker],
    math_cfg: Dict[str, Any],
) -> List[HandAnalysis]:
    """Phân tích cử chỉ độc lập cho từng bàn tay, giữ riêng bộ đệm ổn định theo tay.

    Args:
        hands: Danh sách bàn tay phát hiện được ở khung hình hiện tại.
        trackers: Từ điển ánh xạ khóa định danh tay sang `HandTracker` (được cập nhật tại chỗ).
        math_cfg: Mục `gesture_math` để tạo tracker mới khi cần.

    Returns:
        Danh sách `HandAnalysis` tương ứng với `hands`.
    """
    used_keys: set[str] = set()
    results: List[HandAnalysis] = []

    for idx, hand in enumerate(hands):
        # Ưu tiên định danh theo nhãn Left/Right; nếu trùng nhãn thì phân biệt theo chỉ số
        key = hand.handedness if hand.handedness not in used_keys else f"{hand.handedness}_{idx}"
        used_keys.add(key)
        tracker = trackers.get(key)
        if tracker is None:
            tracker = HandTracker(
                math=GestureMath(math_config=math_cfg),
                middle_pinch=PinchTracker(
                    HandLandmarkIndex.THUMB_TIP,
                    HandLandmarkIndex.MIDDLE_FINGER_TIP,
                    float(math_cfg["pinch_threshold_px"]),
                    float(math_cfg["click_release_threshold_px"]),
                ),
            )
            trackers[key] = tracker

        gm = tracker.math
        states = gm.stable_fingers_up(hand.lm_list)
        results.append(
            HandAnalysis(
                hand=hand,
                states=states,
                raw_states=gm.raw_states,
                gesture=gm.classify_static(states),
                pinch=gm.update_pinch(hand.lm_list),
                middle_pinch=tracker.middle_pinch.update(hand.lm_list),
            )
        )

    # Reset bộ đệm của những tay đã rời khỏi khung hình
    for key, tracker in trackers.items():
        if key not in used_keys:
            tracker.reset()
    return results


def select_primary(
    analyses: Sequence[HandAnalysis],
    control_hand: str,
    fallback_to_any: bool,
) -> Optional[HandAnalysis]:
    """Chọn bàn tay điều khiển chính theo cấu hình `app.control_hand`.

    Args:
        analyses: Danh sách kết quả phân tích các bàn tay.
        control_hand: `"Right"`, `"Left"` hoặc `"ANY"`.
        fallback_to_any: Nếu không thấy tay ưu tiên, có dùng tay còn lại hay không.

    Returns:
        `HandAnalysis` của tay điều khiển, hoặc `None` nếu không có tay phù hợp.
    """
    primary, _ = select_hands(analyses, control_hand, fallback_to_any)
    return primary


def select_hands(
    analyses: Sequence[HandAnalysis],
    control_hand: str,
    fallback_to_any: bool,
) -> Tuple[Optional[HandAnalysis], Optional[HandAnalysis]]:
    """Tách bàn tay điều khiển chính (`primary`) và bàn tay bổ trợ phụ (`secondary`).

    Args:
        analyses: Danh sách kết quả phân tích các bàn tay trong khung hình.
        control_hand: `"Right"`, `"Left"` hoặc `"ANY"`.
        fallback_to_any: Nếu không thấy tay ưu tiên, có dùng tay còn lại làm tay chính không.

    Returns:
        Tuple `(primary, secondary)`; phần tử nào không có sẽ là `None`.
    """
    if not analyses:
        return None, None
    primary: Optional[HandAnalysis] = None
    if control_hand.upper() != "ANY":
        matches = [a for a in analyses if a.hand.handedness.lower() == control_hand.lower()]
        if matches:
            primary = max(matches, key=lambda a: a.hand.score)
        elif not fallback_to_any:
            return None, None
    if primary is None:
        primary = max(analyses, key=lambda a: a.hand.score)

    others = [a for a in analyses if a is not primary]
    secondary = max(others, key=lambda a: a.hand.score) if others else None
    return primary, secondary


# ===========================================================================
# Bộ điều phối cử chỉ -> hành động
# ===========================================================================
@dataclass
class ActionEvent:
    """Sự kiện hành động sinh ra trong một khung hình (dùng cho log và HUD).

    Attributes:
        action: Tên hành động (ví dụ `LEFT_CLICK`).
        mode: Chế độ tại thời điểm thực thi.
        gesture: Cử chỉ kích hoạt.
        hand: Nhãn bàn tay.
        detail: Thông tin bổ sung.
        status: `SUCCESS`, `COOLDOWN`, `BLOCKED`, `INFO` hoặc `ERROR`.
    """

    action: str
    mode: str
    gesture: str = ""
    hand: str = ""
    detail: str = ""
    status: str = "SUCCESS"


class GestureHold:
    """Đo thời gian giữ nguyên một cử chỉ, chịu nhiễu nháy ngắn (`grace_sec`).

    Mỗi lượt giữ chỉ kích hoạt tối đa 1 lần; nếu cử chỉ bị nháy sai 1-2 khung
    trong thời gian ngắn hơn `grace_sec` rồi quay lại đúng cử chỉ cũ, tiến trình
    giữ sẽ không bị đặt lại về 0.
    """

    def __init__(self, grace_sec: float = 0.0) -> None:
        """Khởi tạo bộ đo ở trạng thái rỗng.

        Args:
            grace_sec: Khoảng thời gian dung sai (giây) khi cử chỉ bị nháy ngắn.
        """
        self.grace_sec: float = max(0.0, float(grace_sec))
        self._gesture: str = ""
        self._start: float = 0.0
        self._last_seen: float = 0.0
        self._fired: bool = False

    def update(self, gesture: str, now: float) -> float:
        """Cập nhật cử chỉ hiện tại và trả về thời gian đã giữ.

        Args:
            gesture: Tên cử chỉ ổn định ở khung hiện tại.
            now: Thời điểm hiện tại (giây).

        Returns:
            Số giây cử chỉ đã được giữ liên tục.
        """
        if gesture == self._gesture and gesture != "":
            self._last_seen = now
            return now - self._start

        # Nếu đang có cử chỉ giữ và thời gian nháy sang cử chỉ khác < grace_sec -> giữ nguyên
        if self._gesture != "" and self.grace_sec > 0.0 and (now - self._last_seen) <= self.grace_sec:
            return 0.0

        self._gesture, self._start, self._last_seen, self._fired = gesture, now, now, False
        return 0.0

    @property
    def fired(self) -> bool:
        """Lượt giữ hiện tại đã kích hoạt hành động hay chưa."""
        return self._fired

    def try_fire(self) -> bool:
        """Đánh dấu đã kích hoạt cho lượt giữ hiện tại.

        Returns:
            `True` nếu đây là lần kích hoạt đầu tiên của lượt giữ, ngược lại `False`.
        """
        if self._fired:
            return False
        self._fired = True
        return True

    def reset(self) -> None:
        """Xóa trạng thái giữ (gọi khi mất tay)."""
        self._gesture, self._start, self._last_seen, self._fired = "", 0.0, 0.0, False


@dataclass
class EngineView:
    """Thông tin trạng thái của `GestureEngine` để hiển thị lên HUD.

    Attributes:
        mode: Chế độ hiện tại.
        note: Ghi chú ngắn (gợi ý thao tác hoặc tiến trình đổi chế độ).
        volume_pct: Âm lượng hiện tại (chỉ hiển thị ở chế độ AUDIO).
        is_muted: Trạng thái tắt tiếng.
        show_pinch: Có vẽ chỉ báo pinch hay không.
        sleeping: Đang ở trạng thái khóa chống bấm nhầm (`Auto-Sleep`) hay không.
    """

    mode: str
    note: str = ""
    volume_pct: Optional[int] = None
    is_muted: bool = False
    show_pinch: bool = False
    sleeping: bool = False
    active_modifier: str = ""


class GestureEngine:
    """Ánh xạ cử chỉ của tay điều khiển sang lệnh cho các controller theo từng chế độ.

    Mọi ánh xạ và tham số đọc từ mục `gesture_bindings`, `cooldown`, `controllers`.
    Các hành động rời rạc đều qua 2 lớp chống lặp: giữ cử chỉ (`action_hold_sec`,
    mỗi lượt giữ kích hoạt 1 lần) và Cooldown riêng của từng controller.
    """

    def __init__(
        self,
        settings: Dict[str, Any],
        mouse: Any,
        audio: Optional[Any],
        media: Any,
    ) -> None:
        """Khởi tạo bộ điều phối.

        Args:
            settings: Toàn bộ cấu hình ứng dụng.
            mouse: Đối tượng `MouseController`.
            audio: Đối tượng `AudioController` hoặc `None` nếu không khả dụng.
            media: Đối tượng `MediaController`.
        """
        bind: Dict[str, Any] = settings["gesture_bindings"]
        math_cfg: Dict[str, Any] = settings["gesture_math"]
        cd_cfg: Dict[str, Any] = settings["cooldown"]
        self.mouse, self.audio, self.media = mouse, audio, media

        modes = [str(m).upper() for m in bind["modes"]]
        if audio is None and "AUDIO" in modes:
            modes.remove("AUDIO")
        self.modes: List[str] = modes or ["MOUSE"]
        default_mode = str(settings["app"]["default_mode"]).upper()
        self.mode: str = default_mode if default_mode in self.modes else self.modes[0]

        self.switch_gesture: str = str(bind["mode_switch_gesture"])
        self.switch_hold_sec: float = float(bind["mode_switch_hold_sec"])
        self.switch_cooldown_sec: float = float(cd_cfg.get("mode_switch_sec", cd_cfg["default_sec"]))
        self.action_hold_sec: float = float(bind["action_hold_sec"])

        m_cfg: Dict[str, Any] = bind["mouse"]
        self.cursor_id: int = int(m_cfg["cursor_landmark_id"])
        self.freeze_gestures: frozenset[str] = frozenset(m_cfg["freeze_gestures"])
        self.scroll_gesture: str = str(m_cfg["scroll_gesture"])
        self.scroll_neutral_angle_deg: float = float(m_cfg["scroll_neutral_angle_deg"])
        self.scroll_deadzone_deg: float = max(1.0, float(m_cfg["scroll_deadzone_deg"]))
        self.scroll_up_target_angle_deg: float = float(m_cfg["scroll_up_target_angle_deg"])
        self.scroll_up_max_angle_deg: float = float(m_cfg["scroll_up_max_angle_deg"])
        self.scroll_down_target_angle_deg: float = float(m_cfg["scroll_down_target_angle_deg"])
        self.scroll_down_min_angle_deg: float = float(m_cfg["scroll_down_min_angle_deg"])
        self.scroll_max_speed_mult: float = max(1.0, float(m_cfg["scroll_max_speed_mult"]))
        self.drag_hold_sec: float = float(m_cfg["drag_hold_sec"])

        self.static_actions: Dict[str, Dict[str, str]] = {
            "MOUSE": dict(m_cfg.get("static_actions", {})),
            "AUDIO": dict(bind["audio"].get("static_actions", {})),
            "MEDIA": dict(bind["media"].get("static_actions", {})),
        }
        self.swipe_min_fingers: int = max(1, int(bind["media"].get("swipe_min_fingers", 3)))
        self.swipe_gestures: frozenset[str] = frozenset(bind["media"]["swipe_gestures"])
        self.swipe_actions: Dict[str, str] = dict(bind["media"]["swipe_actions"])
        self.swipe = SwipeDetector(
            min_distance_px=float(math_cfg["swipe_min_distance_px"]),
            max_duration_sec=float(math_cfg["swipe_max_duration_sec"]),
            axis_ratio=float(math_cfg["swipe_axis_ratio"]),
            rearm_sec=float(cd_cfg.get("swipe_sec", cd_cfg["default_sec"])),
        )
        self.volume_poll_sec: float = float(settings["controllers"]["audio"]["poll_interval_sec"])

        # Cấu hình khóa chống bấm nhầm (Auto-Sleep & Wake Gesture)
        sleep_cfg: Dict[str, Any] = settings.get("auto_sleep", {})
        self.auto_sleep_enabled: bool = bool(sleep_cfg.get("enabled", False))
        self.no_hand_timeout_sec: float = max(1.0, float(sleep_cfg.get("no_hand_timeout_sec", 6.0)))
        self.idle_timeout_sec: float = max(5.0, float(sleep_cfg.get("idle_timeout_sec", 30.0)))
        self.wake_gesture: str = str(sleep_cfg.get("wake_gesture", "OPEN_PALM"))
        self.wake_hold_sec: float = max(0.15, float(sleep_cfg.get("wake_hold_sec", 0.85)))
        self.wake_max_step_px: float = max(2.0, float(sleep_cfg.get("wake_max_step_px", 25.0)))
        self.wake_grace_sec: float = max(0.0, float(sleep_cfg.get("wake_grace_sec", 0.35)))
        self.activity_move_px: float = max(1.0, float(sleep_cfg.get("activity_move_px", 6.0)))

        # Cấu hình phối hợp 2 bàn tay (Tay phụ làm cụm phím bổ trợ Modifier)
        th_cfg: Dict[str, Any] = settings.get("two_handed", {})
        self.two_hand_enabled: bool = bool(th_cfg.get("enabled", True))
        self.two_hand_modifiers: Dict[str, str] = {
            str(k).upper(): str(v).upper() for k, v in th_cfg.get("modifiers", {}).items()
        }
        self.two_hand_drag_hold_sec: float = float(th_cfg.get("drag_hold_sec", self.drag_hold_sec))
        self.two_hand_scroll_deadzone_px: float = max(1.0, float(th_cfg.get("scroll_deadzone_px", 18.0)))
        self.two_hand_scroll_max_speed_mult: float = max(
            1.0, float(th_cfg.get("scroll_max_speed_mult", 2.5))
        )
        self.two_hand_audio_margin_top: int = max(0, int(th_cfg.get("audio_margin_top_px", 100)))
        self.two_hand_audio_margin_bottom: int = max(0, int(th_cfg.get("audio_margin_bottom_px", 100)))
        self.cam_height: int = int(settings["camera"]["height"])

        # Trạng thái nội bộ
        self._hold = GestureHold(grace_sec=float(bind.get("hold_grace_sec", 0.15)))
        self._wake_hold = GestureHold(grace_sec=float(sleep_cfg.get("wake_hold_grace_sec", 0.12)))
        self._sleeping: bool = bool(sleep_cfg.get("start_sleeping", False)) and self.auto_sleep_enabled
        self._no_hand_since: Optional[float] = None
        self._last_active_t: Optional[float] = None
        self._last_palm_xy: Optional[Tuple[float, float]] = None
        self._just_woke_until: float = -1e9
        self._last_switch_time: float = -1e9
        self._left_press_t: Optional[float] = None
        self._right_latched: bool = False
        self._scroll_active: bool = False
        self._scroll_note: str = ""
        self._scroll_count: int = 0
        self._volume_changed: bool = False
        self._active_modifier: str = ""
        self._mod_click_t: Optional[float] = None
        self._mod_right_fired: bool = False
        self._mod_scroll_anchor_y: Optional[float] = None
        self._mod_scroll_count: int = 0
        self._mod_audio_changed: bool = False
        self._last_hand: str = ""
        self._last_gesture: str = ""
        self._volume_pct: Optional[int] = None
        self._is_muted: bool = False
        self._last_volume_poll: float = -1e9
        self._note: str = f"SLEEP - Hold {self.wake_gesture}" if self._sleeping else ""

    # ------------------------------------------------------------------
    # Thực thi hành động có tên
    # ------------------------------------------------------------------
    def _execute(self, action: str, gesture: str) -> ActionEvent:
        """Thực thi một hành động rời rạc theo tên chuẩn.

        Args:
            action: Tên hành động (`LEFT_CLICK`, `TOGGLE_MUTE`, `NEXT_TRACK`, ...).
            gesture: Cử chỉ kích hoạt (để ghi log).

        Returns:
            `ActionEvent` mô tả kết quả thực thi.
        """
        name = action.upper()
        ok: bool = False
        detail = ""
        if name == "LEFT_CLICK":
            ok = self.mouse.left_click()
        elif name == "RIGHT_CLICK":
            ok = self.mouse.right_click()
        elif name == "DOUBLE_CLICK":
            ok = self.mouse.double_click()
        elif name in ("TOGGLE_MUTE", "VOLUME_UP", "VOLUME_DOWN"):
            if self.audio is None:
                return ActionEvent(name, self.mode, gesture, self._last_hand, "audio N/A", "ERROR")
            if name == "TOGGLE_MUTE":
                muted = self.audio.toggle_mute()
                ok = muted is not None
                if ok:
                    self._is_muted = bool(muted)
                    detail = "muted" if muted else "unmuted"
            else:
                pct = self.audio.step_volume(1 if name == "VOLUME_UP" else -1)
                ok = pct is not None
                if ok:
                    self._volume_pct = pct
                    detail = f"vol={pct}%"
        elif name in ("PLAY_PAUSE", "NEXT_TRACK", "PREV_TRACK", "STOP"):
            ok = self.media.trigger(name)
        else:
            return ActionEvent(name, self.mode, gesture, self._last_hand, "unknown action", "ERROR")
        return ActionEvent(name, self.mode, gesture, self._last_hand, detail, "SUCCESS" if ok else "COOLDOWN")

    # ------------------------------------------------------------------
    # Quản lý chế độ và trạng thái
    # ------------------------------------------------------------------
    def _finish_continuous(self, events: List[ActionEvent]) -> None:
        """Kết thúc các thao tác liên tục (kéo thả, cuộn, chỉnh âm lượng) và ghi log tổng hợp.

        Args:
            events: Danh sách sự kiện để bổ sung bản ghi kết thúc.
        """
        if self.mouse.is_dragging and self.mouse.drag_end():
            events.append(ActionEvent("DRAG_END", self.mode, self._last_gesture, self._last_hand))
        self._left_press_t = None
        self._right_latched = False
        if self._scroll_count != 0:
            direction = "up" if self._scroll_count > 0 else "down"
            events.append(
                ActionEvent("SCROLL", self.mode, self.scroll_gesture, self._last_hand,
                            f"{abs(self._scroll_count)} steps {direction}")
            )
        self._scroll_active, self._scroll_note, self._scroll_count = False, "", 0
        if self._volume_changed:
            events.append(
                ActionEvent("SET_VOLUME", self.mode, self._last_gesture, self._last_hand,
                            f"vol={self._volume_pct}%")
            )
            self._volume_changed = False
        if self.audio is not None:
            self.audio.reset_smoothing()
        self.swipe.reset()
        self._finish_two_hand(events, commit_click=False)

    def _finish_two_hand(self, events: List[ActionEvent], commit_click: bool = True) -> None:
        """Kết thúc trạng thái Modifier 2 tay và chốt các thao tác đang dở.

        Args:
            events: Danh sách sự kiện để bổ sung bản ghi.
            commit_click: Nếu `True` và đang giữ nhanh `CLICK` chưa kéo thả, thực hiện `LEFT_CLICK`.
        """
        if self._mod_click_t is not None:
            if self.mouse.is_dragging:
                if self.mouse.drag_end():
                    events.append(ActionEvent("DRAG_END", self.mode, "2H_CLICK", self._last_hand))
            elif commit_click:
                events.append(self._execute("LEFT_CLICK", "2H_CLICK"))
            self._mod_click_t = None

        self._mod_right_fired = False

        if self._mod_scroll_count != 0:
            direction = "up" if self._mod_scroll_count > 0 else "down"
            events.append(
                ActionEvent(
                    "SCROLL",
                    self.mode,
                    "2H_SCROLL",
                    self._last_hand,
                    f"{abs(self._mod_scroll_count)} steps {direction}",
                )
            )
        self._mod_scroll_anchor_y, self._mod_scroll_count = None, 0

        if self._mod_audio_changed:
            events.append(
                ActionEvent(
                    "SET_VOLUME",
                    self.mode,
                    "2H_AUDIO",
                    self._last_hand,
                    f"vol={self._volume_pct}%",
                )
            )
            self._mod_audio_changed = False
            if self.audio is not None:
                self.audio.reset_smoothing()

        self._active_modifier = ""

    @property
    def is_sleeping(self) -> bool:
        """Trạng thái đang khóa điều khiển chống bấm nhầm (`Auto-Sleep`)."""
        return self._sleeping

    def set_sleeping(
        self,
        sleeping: bool,
        events: List[ActionEvent],
        now: float,
        reason: str = "MANUAL",
    ) -> None:
        """Đặt trạng thái khóa ngủ (`SLEEPING`) hoặc đánh thức (`WAKE_UP`).

        Args:
            sleeping: `True` để khóa điều khiển, `False` để mở khóa.
            events: Danh sách sự kiện để bổ sung bản ghi.
            now: Thời điểm hiện tại (giây).
            reason: Lý do chuyển trạng thái (để ghi log).
        """
        if sleeping and not self._sleeping:
            self._finish_continuous(events)
            self.mouse.reset_smoothing()
            self._hold.reset()
            self._wake_hold.reset()
            self._last_palm_xy = None
            self._sleeping = True
            self._note = f"SLEEP - Hold {self.wake_gesture}"
            events.append(
                ActionEvent("SLEEP_LOCK", self.mode, self._last_gesture, self._last_hand, reason, "INFO")
            )
        elif not sleeping and self._sleeping:
            self._sleeping = False
            self._no_hand_since = None
            self._last_active_t = now
            self._just_woke_until = now + self.wake_grace_sec
            self._hold.reset()
            self._wake_hold.reset()
            self.mouse.reset_smoothing()
            self._note = "AWAKE - Ready"
            events.append(
                ActionEvent("WAKE_UP", self.mode, self._last_gesture, self._last_hand, reason, "SUCCESS")
            )

    def toggle_sleeping(self, events: List[ActionEvent], now: float, reason: str = "MANUAL") -> bool:
        """Đảo trạng thái khóa chống bấm nhầm (`Sleep` <-> `Awake`).

        Args:
            events: Danh sách sự kiện để bổ sung bản ghi.
            now: Thời điểm hiện tại (giây).
            reason: Nguồn kích hoạt (`KEY`, `TRAY`,...).

        Returns:
            Trạng thái `is_sleeping` mới sau khi đảo.
        """
        self.set_sleeping(not self._sleeping, events, now, reason=reason)
        return self._sleeping

    def set_mode(self, mode: str, events: List[ActionEvent], now: float) -> None:
        """Chuyển sang chế độ mới, giải phóng thao tác đang dở.

        Args:
            mode: Tên chế độ đích (phải nằm trong `self.modes`).
            events: Danh sách sự kiện để bổ sung bản ghi.
            now: Thời điểm hiện tại (giây).
        """
        if mode not in self.modes or mode == self.mode:
            return
        self._finish_continuous(events)
        self.mouse.reset_smoothing()
        old = self.mode
        self.mode = mode
        self._last_switch_time = now
        events.append(ActionEvent("MODE_SWITCH", mode, self._last_gesture, self._last_hand, f"{old} -> {mode}"))

    def cycle_mode(self, events: List[ActionEvent], now: float) -> None:
        """Chuyển vòng sang chế độ kế tiếp trong danh sách `modes`.

        Args:
            events: Danh sách sự kiện để bổ sung bản ghi.
            now: Thời điểm hiện tại (giây).
        """
        idx = self.modes.index(self.mode)
        self.set_mode(self.modes[(idx + 1) % len(self.modes)], events, now)

    def release_all(self) -> List[ActionEvent]:
        """Giải phóng mọi thao tác đang giữ (gọi khi tạm dừng hoặc thoát ứng dụng).

        Returns:
            Danh sách sự kiện kết thúc phát sinh.
        """
        events: List[ActionEvent] = []
        self._finish_continuous(events)
        self.mouse.reset_smoothing()
        self._hold.reset()
        return events

    # ------------------------------------------------------------------
    # Xử lý theo từng chế độ
    # ------------------------------------------------------------------
    def _process_mouse(self, a: HandAnalysis, now: float, hold_sec: float, events: List[ActionEvent]) -> None:
        """Xử lý chế độ MOUSE: di chuyển, click trái/phải, kéo thả, cuộn, nhấp đúp.

        Args:
            a: Phân tích của tay điều khiển.
            now: Thời điểm hiện tại (giây).
            hold_sec: Thời gian đã giữ cử chỉ hiện tại.
            events: Danh sách sự kiện để bổ sung.
        """
        g, raw, lm = a.gesture, a.raw_states, a.hand.lm_list
        anchor_x, anchor_y = float(lm[self.cursor_id][1]), float(lm[self.cursor_id][2])
        left_down = a.pinch[0]

        # --- Click trái / kéo thả (chụm cái + trỏ). Bảo vệ: không kích hoạt khi đang
        # ở cử chỉ cuộn và phải có ít nhất 1 trong 3 ngón giữa/áp út/út đang duỗi (tránh FIST).
        if left_down and g != self.scroll_gesture:
            if self._left_press_t is None:
                if any(raw[2:]):
                    self._left_press_t = now
            elif not self.mouse.is_dragging and now - self._left_press_t >= self.drag_hold_sec:
                if self.mouse.drag_start():
                    events.append(ActionEvent("DRAG_START", self.mode, g, self._last_hand))
        elif self._left_press_t is not None:
            if self.mouse.is_dragging:
                if self.mouse.drag_end():
                    events.append(ActionEvent("DRAG_END", self.mode, g, self._last_hand))
            else:
                events.append(self._execute("LEFT_CLICK", "PINCH_INDEX"))
            self._left_press_t = None

        # --- Cuộn: giơ 1 ngón trỏ (POINTING) và điều khiển theo góc hướng ngón trỏ:
        # 135° (nghiêng trái) -> cuộn lên; 90° (±deadzone) -> dừng; 45° (nghiêng phải) -> cuộn xuống.
        if g == self.scroll_gesture and self._left_press_t is None:
            self._scroll_active = True
            mcp = lm[HandLandmarkIndex.INDEX_FINGER_MCP]
            tip = lm[HandLandmarkIndex.INDEX_FINGER_TIP]
            angle = finger_direction_angle((mcp[1], mcp[2]), (tip[1], tip[2]))
            low_stop = self.scroll_neutral_angle_deg - self.scroll_deadzone_deg
            high_stop = self.scroll_neutral_angle_deg + self.scroll_deadzone_deg

            if high_stop < angle <= self.scroll_up_max_angle_deg:
                # Nghiêng về phía 135° -> cuộn lên (tốc độ tăng mượt tới mốc target)
                span = max(1.0, self.scroll_up_target_angle_deg - high_stop)
                ratio = min(1.0, (angle - high_stop) / span)
                speed = 1.0 + ratio * (self.scroll_max_speed_mult - 1.0)
                steps = max(1, int(round(self.mouse.scroll_speed * speed)))
                if self.mouse.scroll(1, steps):
                    self._scroll_count += 1
                self._scroll_note = f"SCROLL UP ({angle:.0f} deg)"
            elif self.scroll_down_min_angle_deg <= angle < low_stop:
                # Nghiêng về phía 45° -> cuộn xuống (tốc độ tăng mượt tới mốc target)
                span = max(1.0, low_stop - self.scroll_down_target_angle_deg)
                ratio = min(1.0, (low_stop - angle) / span)
                speed = 1.0 + ratio * (self.scroll_max_speed_mult - 1.0)
                steps = max(1, int(round(self.mouse.scroll_speed * speed)))
                if self.mouse.scroll(-1, steps):
                    self._scroll_count -= 1
                self._scroll_note = f"SCROLL DOWN ({angle:.0f} deg)"
            else:
                self._scroll_note = f"SCROLL STOP ({angle:.0f} deg)"
        elif self._scroll_active:
            if self._scroll_count != 0:
                direction = "up" if self._scroll_count > 0 else "down"
                events.append(
                    ActionEvent("SCROLL", self.mode, self.scroll_gesture, self._last_hand,
                                f"{abs(self._scroll_count)} steps {direction}")
                )
            self._scroll_active, self._scroll_note, self._scroll_count = False, "", 0

        # --- Di chuyển con trỏ:
        # Đóng băng khi FIST, đang cuộn, giữ cử chỉ tĩnh (V_SIGN/THREE), hoặc đang chụm
        # chuẩn bị click trái (chỉ di chuyển lại khi đã vào chế độ kéo thả DRAG) để không lệch mục tiêu.
        clicking_lock = self._left_press_t is not None and not self.mouse.is_dragging
        if not clicking_lock and g not in self.freeze_gestures and g != self.scroll_gesture:
            self.mouse.move(anchor_x, anchor_y)

        # --- Hành động tĩnh (V_SIGN -> RIGHT_CLICK, THREE -> DOUBLE_CLICK)
        self._process_static(g, hold_sec, events)

        if self.mouse.is_dragging:
            self._note = "DRAGGING..."
        elif self._scroll_active:
            self._note = self._scroll_note
        else:
            self._note = "Pinch:click V:right Point:scroll"

    def _process_audio(self, a: HandAnalysis, now: float, hold_sec: float, events: List[ActionEvent]) -> None:
        """Xử lý chế độ AUDIO: chỉnh âm lượng theo khoảng cách cái-trỏ, bật/tắt tiếng.

        Chỉ chỉnh khi 3 ngón giữa/áp út/út gập và ngón cái hoặc ngón trỏ duỗi
        (dạng L_SHAPE), giúp "khóa" âm lượng khi mở bàn tay.

        Args:
            a: Phân tích của tay điều khiển.
            now: Thời điểm hiện tại (giây).
            hold_sec: Thời gian đã giữ cử chỉ hiện tại.
            events: Danh sách sự kiện để bổ sung.
        """
        if self.audio is None:
            return
        st = a.states
        adjusting = not any(st[2:]) and (st[0] or st[1])
        if adjusting:
            pct = self.audio.set_volume_from_distance(a.pinch[1])
            if pct is not None:
                self._volume_pct = pct
                self._volume_changed = True
            self._note = "ADJUSTING: open hand to lock"
        else:
            if self._volume_changed:
                events.append(
                    ActionEvent("SET_VOLUME", self.mode, a.gesture, self._last_hand, f"vol={self._volume_pct}%")
                )
                self._volume_changed = False
                self.audio.reset_smoothing()
            self._note = "L-shape:volume ROCK:mute"
        self._process_static(a.gesture, hold_sec, events)

    def _process_media(self, a: HandAnalysis, now: float, hold_sec: float, events: List[ActionEvent]) -> None:
        """Xử lý chế độ MEDIA: vuốt ngang để chuyển bài, cử chỉ tĩnh cho Play/Pause.

        Args:
            a: Phân tích của tay điều khiển.
            now: Thời điểm hiện tại (giây).
            hold_sec: Thời gian đã giữ cử chỉ hiện tại.
            events: Danh sách sự kiện để bổ sung.
        """
        g = a.gesture
        open_count = sum(1 for s in a.raw_states if s)
        if g in self.swipe_gestures or open_count >= self.swipe_min_fingers:
            cx, cy = a.hand.center
            direction = self.swipe.update(float(cx), float(cy), now)
            if direction is not None and direction in self.swipe_actions:
                events.append(self._execute(self.swipe_actions[direction], f"SWIPE_{direction}"))
        elif g == "FIST":
            self.swipe.reset()
        self._process_static(g, hold_sec, events)
        self._note = "Swipe palm:track FIST:play"

    def _process_static(self, gesture: str, hold_sec: float, events: List[ActionEvent]) -> None:
        """Kích hoạt hành động gắn với cử chỉ tĩnh sau khi giữ đủ `action_hold_sec`.

        Args:
            gesture: Cử chỉ ổn định hiện tại.
            hold_sec: Thời gian đã giữ cử chỉ.
            events: Danh sách sự kiện để bổ sung.
        """
        action = self.static_actions.get(self.mode, {}).get(gesture)
        if action and hold_sec >= self.action_hold_sec and self._hold.try_fire():
            events.append(self._execute(action, gesture))

    # ------------------------------------------------------------------
    # API chính
    # ------------------------------------------------------------------
    def _handle_sleeping(self, primary: Optional[HandAnalysis], now: float, events: List[ActionEvent]) -> None:
        """Xử lý khung hình khi đang ở trạng thái khóa chống bấm nhầm (`SLEEPING`).

        Yêu cầu giơ `wake_gesture` đồng thời giữ bàn tay tương đối đứng yên
        (dịch chuyển mỗi khung <= `wake_max_step_px`) trong `wake_hold_sec` giây
        để tránh mở khóa nhầm khi người dùng quơ tay nói chuyện.
        """
        if primary is None:
            self._wake_hold.reset()
            self._last_palm_xy = None
            self._note = f"SLEEP - Show {self.wake_gesture}"
            return

        cx, cy = float(primary.hand.center[0]), float(primary.hand.center[1])
        if self._last_palm_xy is not None:
            step_dist = math.hypot(cx - self._last_palm_xy[0], cy - self._last_palm_xy[1])
            if step_dist > self.wake_max_step_px:
                self._wake_hold.reset()
                self._last_palm_xy = (cx, cy)
                self._note = f"SLEEP - Hold {self.wake_gesture} still"
                return
        self._last_palm_xy = (cx, cy)

        g = primary.gesture
        self._last_hand, self._last_gesture = primary.hand.handedness, g
        w_sec = self._wake_hold.update(g, now)
        if g == self.wake_gesture:
            if w_sec >= self.wake_hold_sec:
                self.set_sleeping(False, events, now, reason="GESTURE")
            else:
                pct = min(100, int(100 * w_sec / self.wake_hold_sec))
                self._note = f"WAKING ({self.wake_gesture}): {pct}%"
        else:
            self._note = f"SLEEP - Hold {self.wake_gesture}"

    def _process_two_handed(
        self,
        primary: HandAnalysis,
        secondary: HandAnalysis,
        modifier: str,
        now: float,
        events: List[ActionEvent],
    ) -> None:
        """Điều phối tức thời khi tay phụ giữ cử chỉ bổ trợ (`Modifier`).

        Args:
            primary: Bàn tay điều khiển chính (tay phải).
            secondary: Bàn tay bổ trợ (tay trái).
            modifier: Mã Modifier (`CLICK`, `RIGHT_CLICK`, `SCROLL`, `AUDIO`, `FREEZE`).
            now: Thời điểm hiện tại (giây).
            events: Danh sách sự kiện để bổ sung.
        """
        if modifier != self._active_modifier:
            # Nếu đang chuyển giữa các Modifier khác nhau, kết thúc Modifier trước đó gọn gàng
            self._finish_two_hand(events, commit_click=True)
            self._active_modifier = modifier

        lm = primary.hand.lm_list
        anchor_x, anchor_y = float(lm[self.cursor_id][1]), float(lm[self.cursor_id][2])

        if modifier == "CLICK":
            if self._mod_click_t is None:
                self._mod_click_t = now
            elif not self.mouse.is_dragging and (now - self._mod_click_t) >= self.two_hand_drag_hold_sec:
                if self.mouse.drag_start():
                    events.append(ActionEvent("DRAG_START", self.mode, "2H_CLICK", primary.hand.handedness))
            if self.mouse.is_dragging:
                self.mouse.move(anchor_x, anchor_y)
                self._note = "2H DRAG: move main hand"
            else:
                self._note = "2H CLICK: release off-hand"

        elif modifier == "RIGHT_CLICK":
            if not self._mod_right_fired:
                self._mod_right_fired = True
                events.append(self._execute("RIGHT_CLICK", "2H_RIGHT_CLICK"))
            self._note = "2H RIGHT CLICK"

        elif modifier == "SCROLL":
            if self._mod_scroll_anchor_y is None:
                self._mod_scroll_anchor_y = anchor_y
            dy = self._mod_scroll_anchor_y - anchor_y  # Dương = đưa tay chính lên = cuộn lên
            if abs(dy) > self.two_hand_scroll_deadzone_px:
                span = max(1.0, self.two_hand_scroll_deadzone_px * 3.0)
                ratio = min(1.0, (abs(dy) - self.two_hand_scroll_deadzone_px) / span)
                speed = 1.0 + ratio * (self.two_hand_scroll_max_speed_mult - 1.0)
                steps = max(1, int(round(self.mouse.scroll_speed * speed)))
                direction = 1 if dy > 0 else -1
                if self.mouse.scroll(direction, steps):
                    self._mod_scroll_count += direction
                self._note = "2H SCROLL UP" if direction > 0 else "2H SCROLL DOWN"
            else:
                self._note = "2H SCROLL: move main hand up/down"

        elif modifier == "AUDIO":
            if self.audio is None:
                self._note = "2H AUDIO: unavailable"
                return
            self._poll_volume(now, force_mode=True)
            y_top = float(self.two_hand_audio_margin_top)
            y_bot = float(max(self.two_hand_audio_margin_top + 10, self.cam_height - self.two_hand_audio_margin_bottom))
            # Tay chính càng lên cao -> mức âm lượng càng gần 100%
            ratio = (y_bot - anchor_y) / (y_bot - y_top)
            ratio = max(0.0, min(1.0, ratio))
            pseudo_dist = self.audio.volume_min_dist_px + ratio * (
                self.audio.volume_max_dist_px - self.audio.volume_min_dist_px
            )
            pct = self.audio.set_volume_from_distance(pseudo_dist)
            if pct is not None:
                self._volume_pct = pct
                self._mod_audio_changed = True
            self._note = f"2H AUDIO: {self._volume_pct if self._volume_pct is not None else '--'}%"

        elif modifier == "FREEZE":
            self._note = "2H FREEZE: cursor locked"

    def process(
        self,
        primary: Optional[HandAnalysis],
        now: float,
        secondary: Optional[HandAnalysis] = None,
    ) -> List[ActionEvent]:
        """Xử lý một khung hình: kiểm tra Auto-Sleep/Wake, Modifier 2 tay và điều phối lệnh.

        Args:
            primary: Phân tích của tay điều khiển chính, `None` nếu không có tay.
            now: Thời điểm hiện tại (giây, `time.perf_counter()`).
            secondary: Phân tích của tay phụ đóng vai trò Modifier (tùy chọn).

        Returns:
            Danh sách sự kiện hành động phát sinh trong khung hình.
        """
        events: List[ActionEvent] = []
        if self._last_active_t is None:
            self._last_active_t = now

        if self._sleeping:
            self._handle_sleeping(primary, now, events)
            return events

        self._poll_volume(now)

        if primary is None:
            # Mất tay: thả kéo, reset làm mượt để con trỏ không "giật" khi tay quay lại
            self._finish_continuous(events)
            self.mouse.reset_smoothing()
            self._hold.reset()
            self._last_palm_xy = None
            if self.auto_sleep_enabled:
                if self._no_hand_since is None:
                    self._no_hand_since = now
                elapsed_no_hand = now - self._no_hand_since
                if elapsed_no_hand >= self.no_hand_timeout_sec:
                    self.set_sleeping(True, events, now, reason=f"no_hand {self.no_hand_timeout_sec:.0f}s")
                    return events
                rem = max(1, int(math.ceil(self.no_hand_timeout_sec - elapsed_no_hand)))
                self._note = f"No hand (sleep in {rem}s)"
            else:
                self._note = "No control hand"
            return events

        self._no_hand_since = None
        cx, cy = float(primary.hand.center[0]), float(primary.hand.center[1])
        if self._last_palm_xy is not None:
            if math.hypot(cx - self._last_palm_xy[0], cy - self._last_palm_xy[1]) >= self.activity_move_px:
                self._last_active_t = now
        self._last_palm_xy = (cx, cy)

        g = primary.gesture
        self._last_hand, self._last_gesture = primary.hand.handedness, g

        # Khoảng đệm ngắn ngay sau khi đánh thức: cho phép di chuột êm nhưng chưa nhận click/static
        if now < self._just_woke_until:
            if self.mode == "MOUSE" and g not in self.freeze_gestures and g != self.scroll_gesture:
                lm = primary.hand.lm_list
                self.mouse.move(float(lm[self.cursor_id][1]), float(lm[self.cursor_id][2]))
            self._note = "AWAKE - Ready"
            return events

        # --- Ưu tiên phối hợp 2 bàn tay (Tay phụ làm cụm phím bổ trợ tức thời)
        modifier = ""
        if self.two_hand_enabled and secondary is not None:
            modifier = self.two_hand_modifiers.get(secondary.gesture, "")

        if modifier:
            if not self._active_modifier:
                # Chốt mọi thao tác 1 tay đang dở trước khi vào chế độ Modifier 2 tay
                if self._scroll_active or self._volume_changed or self._left_press_t is not None:
                    self._finish_continuous(events)
            self._process_two_handed(primary, secondary, modifier, now, events)  # type: ignore[arg-type]
            self._last_active_t = now
            return events

        if self._active_modifier:
            self._finish_two_hand(events, commit_click=True)
            self._last_active_t = now

        hold_sec = self._hold.update(g, now)

        # Đổi chế độ bằng cách giữ cử chỉ chuyển chế độ (ưu tiên cao nhất khi dùng 1 tay)
        if g == self.switch_gesture and len(self.modes) > 1:
            self._finish_continuous(events)
            ready = now - self._last_switch_time >= self.switch_cooldown_sec
            if ready and hold_sec >= self.switch_hold_sec and self._hold.try_fire():
                self.cycle_mode(events, now)
                self._last_active_t = now
                self._note = f"Mode -> {self.mode}"
            elif not self._hold.fired:
                pct = min(100, int(100 * hold_sec / max(self.switch_hold_sec, 1e-6)))
                self._note = f"Switch mode: {pct}%" if ready else "Switch mode: cooldown"
            return events

        if self.mode == "MOUSE":
            self._process_mouse(primary, now, hold_sec, events)
        elif self.mode == "AUDIO":
            self._process_audio(primary, now, hold_sec, events)
        elif self.mode == "MEDIA":
            self._process_media(primary, now, hold_sec, events)

        if events or self.mouse.is_dragging or self._scroll_active or self._volume_changed:
            self._last_active_t = now
        elif self.auto_sleep_enabled and (now - self._last_active_t) >= self.idle_timeout_sec:
            self.set_sleeping(True, events, now, reason=f"idle {self.idle_timeout_sec:.0f}s")

        return events

    def _poll_volume(self, now: float, force_mode: bool = False) -> None:
        """Đọc lại âm lượng/tắt tiếng hệ thống định kỳ (đồng bộ khi người dùng đổi bằng phím).

        Args:
            now: Thời điểm hiện tại (giây).
            force_mode: `True` khi đang dùng Modifier 2 tay `AUDIO` ở chế độ khác.
        """
        if (
            self.audio is None
            or (self.mode != "AUDIO" and not force_mode)
            or now - self._last_volume_poll < self.volume_poll_sec
        ):
            return
        self._last_volume_poll = now
        try:
            if not self._volume_changed and not self._mod_audio_changed:
                self._volume_pct = self.audio.get_volume_pct()
            self._is_muted = self.audio.is_muted()
        except OSError:
            pass  # Thiết bị âm thanh có thể vừa bị rút/đổi; thử lại ở lần sau

    def view(self) -> EngineView:
        """Ảnh chụp trạng thái để hiển thị lên HUD.

        Returns:
            `EngineView` của khung hình hiện tại.
        """
        is_audio = (self.mode == "AUDIO" or self._active_modifier == "AUDIO") and not self._sleeping
        return EngineView(
            mode=self.mode,
            note=self._note,
            volume_pct=self._volume_pct if is_audio else None,
            is_muted=self._is_muted,
            show_pinch=(self.mode in ("MOUSE", "AUDIO")) and not self._sleeping and not self._active_modifier,
            sleeping=self._sleeping,
            active_modifier=self._active_modifier,
        )


# ===========================================================================
# Đo hiệu năng
# ===========================================================================
@dataclass
class PerfStats:
    """Thu thập số liệu hiệu năng theo từng khung hình.

    Attributes:
        warmup_frames: Số khung hình đầu bỏ qua (khởi động camera/mô hình).
        frame_dt_ms: Khoảng thời gian giữa 2 khung hình liên tiếp (ms).
        detect_ms: Thời gian nhận diện bàn tay (ms).
        work_ms: Tổng thời gian xử lý một khung (nhận diện + điều khiển + vẽ), không gồm chờ camera.
        hands_frames: Số khung hình có ít nhất một bàn tay.
    """

    warmup_frames: int
    frame_dt_ms: List[float] = field(default_factory=list)
    detect_ms: List[float] = field(default_factory=list)
    work_ms: List[float] = field(default_factory=list)
    hands_frames: int = 0
    _seen: int = 0

    def add(self, frame_dt_ms: float, detect_ms: float, work_ms: float, has_hand: bool) -> None:
        """Ghi nhận số liệu của một khung hình.

        Args:
            frame_dt_ms: Thời gian giữa 2 khung (ms).
            detect_ms: Thời gian nhận diện (ms).
            work_ms: Thời gian xử lý (ms).
            has_hand: Khung có bàn tay hay không.
        """
        self._seen += 1
        if self._seen <= self.warmup_frames:
            return
        self.frame_dt_ms.append(frame_dt_ms)
        self.detect_ms.append(detect_ms)
        self.work_ms.append(work_ms)
        self.hands_frames += int(has_hand)

    @staticmethod
    def _pct(values: List[float], q: float) -> float:
        """Tính phân vị `q` (0-100) của danh sách giá trị.

        Args:
            values: Danh sách số liệu.
            q: Phân vị cần lấy.

        Returns:
            Giá trị phân vị (0.0 nếu danh sách rỗng).
        """
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, max(0, int(round(q / 100.0 * (len(ordered) - 1)))))
        return ordered[idx]

    def report(self) -> str:
        """Tạo báo cáo hiệu năng dạng văn bản.

        Returns:
            Chuỗi báo cáo nhiều dòng.
        """
        n = len(self.frame_dt_ms)
        if n == 0:
            return "Chưa đủ dữ liệu để báo cáo hiệu năng."
        avg_fps = 1000.0 / statistics.fmean(self.frame_dt_ms)
        low_fps = 1000.0 / max(self._pct(self.frame_dt_ms, 95), 1e-6)
        work_p95 = self._pct(self.work_ms, 95)
        return "\n".join(
            [
                f"Số khung đo: {n} (có tay: {100.0 * self.hands_frames / n:.0f}%)",
                f"FPS trung bình: {avg_fps:.1f} | FPS 5% thấp nhất: {low_fps:.1f}",
                f"Nhận diện: TB {statistics.fmean(self.detect_ms):.1f} ms | p95 {self._pct(self.detect_ms, 95):.1f} ms",
                f"Xử lý/khung: TB {statistics.fmean(self.work_ms):.1f} ms | p95 {work_p95:.1f} ms"
                f" -> trần lý thuyết ~{1000.0 / max(work_p95, 1e-6):.0f} FPS (nếu camera đủ nhanh)",
            ]
        )


# ===========================================================================
# Vòng lặp chính
# ===========================================================================
def build_controllers(
    settings: Dict[str, Any],
    dry_run: bool,
    logger: ActionLogger,
) -> Tuple[Any, Optional[Any], Any]:
    """Khởi tạo các controller chuột, âm lượng, media (thật hoặc giả lập).

    Args:
        settings: Toàn bộ cấu hình ứng dụng.
        dry_run: `True` để dùng backend giả, không tác động hệ điều hành.
        logger: Bộ ghi log để báo lỗi khởi tạo.

    Returns:
        Tuple `(mouse, audio_hoặc_None, media)`.
    """
    # Import trễ để chế độ dry-run vẫn chạy được kể cả khi thiếu quyền COM/âm thanh
    import pyautogui

    from src.controllers.audio_ctrl import AudioController
    from src.controllers.media_ctrl import MediaController
    from src.controllers.mouse_ctrl import MouseController

    if dry_run:
        screen = tuple(pyautogui.size())
        mouse = MouseController(settings=settings, backend=NullMouseBackend((screen[0], screen[1])))
        media = MediaController(settings=settings, backend=NullMediaBackend())
        audio: Optional[AudioController] = AudioController(settings=settings, backend=NullAudioBackend())
        return mouse, audio, media

    mouse = MouseController(settings=settings)
    media = MediaController(settings=settings)
    try:
        audio = AudioController(settings=settings)
    except RuntimeError as exc:
        audio = None
        logger.log_event(f"Tắt chế độ AUDIO: {exc}", level="WARNING")
    return mouse, audio, media


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh.

    Args:
        argv: Danh sách tham số (mặc định lấy từ `sys.argv`).

    Returns:
        Đối tượng `argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(description="HandGestureAssistant - điều khiển máy tính bằng cử chỉ tay")
    parser.add_argument("--dry-run", action="store_true", help="Không điều khiển chuột/âm lượng/media thật")
    parser.add_argument("--benchmark", type=float, default=0.0, metavar="GIAY", help="Đo hiệu năng trong N giây")
    parser.add_argument("--live", action="store_true", help="Cho phép điều khiển thật khi --benchmark")
    parser.add_argument("--no-window", action="store_true", help="Không mở cửa sổ hiển thị")
    parser.add_argument("--pip", action="store_true", help="Khởi động ở chế độ cửa sổ nổi Mini PiP")
    parser.add_argument("--minimized", action="store_true", help="Khởi động chạy ngầm dưới System Tray")
    parser.add_argument("--no-tray", action="store_true", help="Tắt biểu tượng System Tray")
    return parser.parse_args(argv)


def run(argv: Optional[Sequence[str]] = None) -> None:
    """Chạy vòng lặp chính của ứng dụng.

    Args:
        argv: Tham số dòng lệnh tùy chọn (phục vụ kiểm thử).
    """
    args = parse_args(argv)
    benchmark_sec = max(0.0, float(args.benchmark))
    dry_run = bool(args.dry_run) or (benchmark_sec > 0 and not args.live)
    show_window = not args.no_window

    settings = load_settings()
    app_cfg, cam_cfg = settings["app"], settings["camera"]
    detector_cfg, math_cfg = settings["hand_detector"], settings["gesture_math"]
    bench_cfg = settings["benchmark"]
    sleep_cfg = settings.get("auto_sleep", {})
    tray_cfg = settings.get("tray", {})

    exit_key = ord(str(app_cfg["exit_key"]))
    pause_key = ord(str(app_cfg["toggle_pause_key"]))
    mode_key = ord(str(app_cfg["cycle_mode_key"]))
    sleep_key = ord(str(app_cfg.get("toggle_sleep_key", "l")))
    view_key = ord(str(app_cfg.get("cycle_view_key", "v")))
    control_hand = str(app_cfg["control_hand"])
    fallback_any = bool(app_cfg["fallback_to_any_hand"])
    opencv_threads = int(app_cfg.get("opencv_num_threads", 0))
    if opencv_threads > 0:
        cv2.setNumThreads(opencv_threads)  # Ổn định luồng xử lý trên CPU hybrid
    max_hands = int(detector_cfg["max_num_hands"])
    idle_detect_interval = max(1, int(detector_cfg.get("idle_detect_interval", 1)))
    sleep_detect_interval = max(idle_detect_interval, int(sleep_cfg.get("sleep_detect_interval", 6)))
    read_timeout = float(cam_cfg["read_timeout_sec"])
    flip = bool(cam_cfg["flip_horizontal"])

    logger = ActionLogger(settings=settings)
    visualizer = Visualizer(settings=settings)
    mouse, audio, media = build_controllers(settings, dry_run, logger)
    engine = GestureEngine(settings, mouse, audio, media)
    win_mgr = WindowManager(
        settings=settings,
        screen_size=(mouse.screen_width, mouse.screen_height),
        enabled=show_window,
    )
    if args.minimized:
        win_mgr.set_state("HIDDEN")
    elif args.pip:
        win_mgr.set_state("MINI_PIP")

    tray_enabled = (
        bool(tray_cfg.get("enabled", True))
        and not args.no_tray
        and benchmark_sec == 0.0
    )
    tray = SystemTrayIcon(enabled=tray_enabled)

    trackers: Dict[str, HandTracker] = {}
    perf = PerfStats(warmup_frames=int(bench_cfg["warmup_frames"]))
    report_every = float(bench_cfg["report_interval_sec"])

    stream = CameraStream(open_camera(cam_cfg))
    actual_w, actual_h = stream.actual_size
    if (actual_w, actual_h) != (int(cam_cfg["width"]), int(cam_cfg["height"])):
        # Tọa độ chuột được ánh xạ theo kích thước cấu hình -> cảnh báo nếu camera trả kích thước khác
        logger.log_event(
            f"Camera trả {actual_w}x{actual_h}, khác cấu hình {cam_cfg['width']}x{cam_cfg['height']}",
            level="WARNING",
        )
    logger.log_event(
        f"Khởi động | mode={engine.mode} | window={win_mgr.state} | tray={tray.is_active} | dry_run={dry_run}",
        action="START",
    )
    print(
        f"Phím: '{app_cfg['exit_key']}' thoát | '{app_cfg['toggle_pause_key']}' tạm dừng | "
        f"'{chr(sleep_key)}' khóa/mở Sleep | '{chr(view_key)}' đổi cửa sổ (Normal/PiP/Ẩn) | "
        f"'{app_cfg['cycle_mode_key']}'/'1-3' đổi chế độ."
    )

    frame_id = 0
    last_det_ver = -1
    paused = False
    should_exit = False
    detect_ms = 0.0
    idle_skip_count = 0
    last_action, last_status = "NONE", "IDLE"
    analyses: List[HandAnalysis] = []
    start_time = time.perf_counter()
    prev_frame_t = start_time
    last_report_t = start_time

    try:
        with HandDetector(detector_config=detector_cfg) as detector:
            while not should_exit:
                ok, raw_frame, frame_id = stream.read(frame_id, read_timeout)
                if not ok or raw_frame is None:
                    logger.log_event("Không đọc được khung hình từ camera.", level="ERROR")
                    break
                t0 = time.perf_counter()
                # flip tạo mảng mới; nếu không flip thì copy để không vẽ đè lên bộ đệm của luồng nền
                frame = cv2.flip(raw_frame, 1) if flip else raw_frame.copy()

                events: List[ActionEvent] = []
                primary: Optional[HandAnalysis] = None
                secondary: Optional[HandAnalysis] = None
                if not paused:
                    # Khi đang ngủ sâu và không thấy tay, giãn quét lên `sleep_detect_interval` để hạ CPU tối đa;
                    # ngay khi thấy tay (để kiểm tra cử chỉ đánh thức hoặc điều khiển) lập tức quét mọi khung.
                    cur_idle_interval = sleep_detect_interval if engine.is_sleeping else idle_detect_interval
                    should_detect = bool(analyses) or idle_skip_count == 0
                    if should_detect:
                        hands = detector.find_hands(frame, draw_landmarks=False)
                        detect_ms = detector.last_detect_ms
                        det_ver = detector.result_version
                        # Chỉ phân tích lại khi MediaPipe trả về khung hình mới (tránh lặp khung cũ ở LIVE_STREAM)
                        if det_ver != last_det_ver:
                            last_det_ver = det_ver
                            analyses = analyze_hands(hands, trackers, math_cfg)
                        idle_skip_count = 0 if analyses else (cur_idle_interval - 1)
                    else:
                        idle_skip_count -= 1
                    primary, secondary = select_hands(analyses, control_hand, fallback_any)
                    events = engine.process(primary, t0, secondary=secondary)
                else:
                    analyses = []
                    idle_skip_count = 0

                for ev in events:
                    logger.log_action(ev.action, ev.mode, ev.gesture, ev.hand, ev.detail, ev.status)
                    last_action, last_status = ev.action, ev.status

                view = engine.view()
                fps = visualizer.update_fps()

                # --- Chỉ kết xuất đồ họa khi cửa sổ đang hiển thị (tiết kiệm CPU khi chạy ngầm System Tray)
                if win_mgr.is_visible:
                    ordered = sorted(analyses, key=lambda a: a is not primary)
                    mode_label = view.mode
                    if view.active_modifier:
                        mode_label += f" [2H:{view.active_modifier}]"
                    if view.sleeping:
                        mode_label += " [SLEEP]"
                    if dry_run:
                        mode_label += " [DRY]"
                    status = HUDStatus(
                        mode=mode_label,
                        gesture=primary.gesture if primary else "NONE",
                        last_action=last_action,
                        action_status="PAUSED" if view.sleeping and last_status == "IDLE" else last_status,
                        paused=paused,
                        hands_count=len(analyses),
                        max_hands=max_hands,
                        detect_ms=detect_ms,
                        volume_pct=view.volume_pct,
                        is_muted=view.is_muted,
                        extra_note="PAUSED - press p" if paused else view.note,
                    )
                    visualizer.render(
                        frame,
                        [a.hand for a in ordered],
                        status,
                        gestures_by_hand=[a.gesture for a in ordered],
                        pinch_info=primary.pinch if (primary is not None and view.show_pinch) else None,
                        fps=fps,
                    )

                key, closed_by_x = win_mgr.present(frame)
                now = time.perf_counter()
                perf.add((t0 - prev_frame_t) * 1000.0, detect_ms, (now - t0) * 1000.0, bool(analyses))
                prev_frame_t = t0

                # --- Đồng bộ trạng thái và xử lý các lệnh từ System Tray
                tray.update_status(
                    TraySnapshot(
                        mode=engine.mode,
                        modes=tuple(engine.modes),
                        sleeping=engine.is_sleeping,
                        paused=paused,
                        window_state=win_mgr.state,
                    )
                )
                for cmd in tray.pop_commands():
                    if cmd == "EXIT":
                        should_exit = True
                    elif cmd == "TOGGLE_WINDOW":
                        new_st = win_mgr.toggle_visibility()
                        logger.log_event(f"Cửa sổ -> {new_st}", action="WINDOW")
                    elif cmd == "TOGGLE_PIP":
                        new_st = win_mgr.toggle_pip()
                        logger.log_event(f"Cửa sổ -> {new_st}", action="WINDOW")
                    elif cmd == "TOGGLE_SLEEP":
                        s_events: List[ActionEvent] = []
                        engine.toggle_sleeping(s_events, now, reason="TRAY")
                        for ev in s_events:
                            logger.log_action(ev.action, ev.mode, "TRAY", ev.hand, ev.detail, ev.status)
                            last_action, last_status = ev.action, ev.status
                    elif cmd == "TOGGLE_PAUSE":
                        paused = not paused
                        for ev in engine.release_all() if paused else []:
                            logger.log_action(ev.action, ev.mode, ev.gesture, ev.hand, ev.detail, ev.status)
                        logger.log_event("Tạm dừng (Tray)" if paused else "Tiếp tục (Tray)", action="PAUSE")
                        visualizer.reset_fps()
                    elif cmd.startswith("MODE:"):
                        target_mode = cmd.split(":", 1)[1]
                        m_events: List[ActionEvent] = []
                        engine.set_mode(target_mode, m_events, now)
                        for ev in m_events:
                            logger.log_action(ev.action, ev.mode, "TRAY", ev.hand, ev.detail, ev.status)
                            last_action, last_status = ev.action, ev.status

                if benchmark_sec > 0:
                    if now - last_report_t >= report_every:
                        last_report_t = now
                        print(f"[Benchmark {now - start_time:5.1f}s] FPS={fps:5.1f} detect={detect_ms:4.1f}ms")
                    if now - start_time >= benchmark_sec:
                        break

                if key == exit_key:
                    break
                if key == pause_key:
                    paused = not paused
                    for ev in engine.release_all() if paused else []:
                        logger.log_action(ev.action, ev.mode, ev.gesture, ev.hand, ev.detail, ev.status)
                    logger.log_event("Tạm dừng" if paused else "Tiếp tục", action="PAUSE")
                    visualizer.reset_fps()
                elif key == sleep_key:
                    s_events = []
                    engine.toggle_sleeping(s_events, now, reason="KEY")
                    for ev in s_events:
                        logger.log_action(ev.action, ev.mode, "KEY", ev.hand, ev.detail, ev.status)
                        last_action, last_status = ev.action, ev.status
                elif key == view_key:
                    new_st = win_mgr.cycle_state()
                    if new_st == "HIDDEN" and not tray.is_active:
                        # Không ẩn hoàn toàn nếu không có System Tray để mở lại
                        new_st = win_mgr.set_state("NORMAL")
                    logger.log_event(f"Chế độ cửa sổ -> {new_st}", action="WINDOW")
                elif key == mode_key:
                    mode_events: List[ActionEvent] = []
                    engine.cycle_mode(mode_events, now)
                    for ev in mode_events:
                        logger.log_action(ev.action, ev.mode, "KEY", ev.hand, ev.detail, ev.status)
                        last_action, last_status = ev.action, ev.status
                elif ord("1") <= key <= ord("9"):
                    idx = key - ord("1")
                    if idx < len(engine.modes):
                        mode_events = []
                        engine.set_mode(engine.modes[idx], mode_events, now)
                        for ev in mode_events:
                            logger.log_action(ev.action, ev.mode, "KEY", ev.hand, ev.detail, ev.status)
                            last_action, last_status = ev.action, ev.status

                # Xử lý khi người dùng bấm nút [X] của cửa sổ camera
                if closed_by_x:
                    if win_mgr.close_to_tray and tray.is_active:
                        win_mgr.set_state("HIDDEN")
                        logger.log_event(
                            "Đã thu gọn xuống System Tray (nhấp đúp biểu tượng ở khay hệ thống để mở lại)",
                            action="MINIMIZE_TRAY",
                        )
                    else:
                        break
    finally:
        for ev in engine.release_all():
            logger.log_action(ev.action, ev.mode, ev.gesture, ev.hand, ev.detail, ev.status)
        tray.stop()
        stream.release()
        win_mgr.close()
        report = perf.report()
        logger.log_event("Dừng ứng dụng", action="STOP")
        print("\n===== BÁO CÁO HIỆU NĂNG =====\n" + report)


if __name__ == "__main__":
    run()
