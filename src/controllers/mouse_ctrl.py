"""Module điều khiển chuột hệ thống tích hợp làm mượt EMA và Cooldown.

Cung cấp lớp `MouseController` để ánh xạ tọa độ bàn tay từ khung hình camera
lên toàn màn hình, làm mượt chuyển động bằng bộ lọc Trung bình trượt hàm mũ
(Exponential Moving Average - EMA), loại bỏ rung nhẹ bằng vùng chết (deadzone)
và thực thi các thao tác click/cuộn chuột với cơ chế chống lặp lệnh (Cooldown).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Tuple

import pyautogui


class MouseBackend(Protocol):
    """Giao diện tối thiểu cho backend điều khiển chuột (hỗ trợ mock khi kiểm thử)."""

    def size(self) -> Tuple[int, int]:
        """Trả về kích thước màn hình `(width, height)`."""
        ...

    def moveTo(self, x: int, y: int, _pause: bool = False) -> None:
        """Di chuyển con trỏ chuột tới tọa độ `(x, y)`."""
        ...

    def click(self, button: str = "left", _pause: bool = False) -> None:
        """Nhấn chuột một lần."""
        ...

    def doubleClick(self, button: str = "left", _pause: bool = False) -> None:
        """Nhấp đúp chuột."""
        ...

    def scroll(self, clicks: int, _pause: bool = False) -> None:
        """Cuộn con lăn chuột."""
        ...

    def mouseDown(self, button: str = "left", _pause: bool = False) -> None:
        """Nhấn giữ nút chuột."""
        ...

    def mouseUp(self, button: str = "left", _pause: bool = False) -> None:
        """Thả nút chuột."""
        ...


class MouseController:
    """Bộ điều khiển chuột mượt bằng EMA và bảo vệ thao tác rời rạc bằng Cooldown.

    Toàn bộ ngưỡng làm mượt, lề vùng hoạt động, vùng chết và thời gian trễ
    cooldown đều được nạp từ `config/settings.json`.
    """

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        settings: Optional[Dict[str, Any]] = None,
        backend: Optional[MouseBackend] = None,
        screen_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Khởi tạo bộ điều khiển chuột từ cấu hình.

        Args:
            config_path: Đường dẫn tới `settings.json`. `None` sẽ dùng đường dẫn
                mặc định `config/settings.json` của dự án.
            settings: Từ điển cấu hình toàn ứng dụng truyền trực tiếp (ưu tiên
                hơn việc đọc file nếu được cung cấp).
            backend: Đối tượng thực thi thao tác chuột (mặc định là `pyautogui`).
            screen_size: Kích thước màn hình `(width, height)`. `None` sẽ tự đọc
                từ backend.

        Raises:
            FileNotFoundError: Nếu không tìm thấy file cấu hình.
            KeyError: Nếu thiếu khóa cấu hình bắt buộc trong `settings.json`.
            ValueError: Nếu kích thước camera hoặc vùng hoạt động không hợp lệ.
        """
        cfg = settings if settings is not None else self._load_settings(config_path)

        cam_cfg: Dict[str, Any] = cfg["camera"]
        mouse_cfg: Dict[str, Any] = cfg["controllers"]["mouse"]
        cooldown_cfg: Dict[str, Any] = cfg["cooldown"]

        self.cam_width: int = int(cam_cfg["width"])
        self.cam_height: int = int(cam_cfg["height"])
        self.frame_margin_px: int = int(mouse_cfg["frame_margin_px"])
        self.margin_left_px: int = int(mouse_cfg.get("margin_left_px", self.frame_margin_px))
        self.margin_right_px: int = int(mouse_cfg.get("margin_right_px", self.frame_margin_px))
        self.margin_top_px: int = int(mouse_cfg.get("margin_top_px", self.frame_margin_px))
        self.margin_bottom_px: int = int(mouse_cfg.get("margin_bottom_px", self.frame_margin_px))

        # Kiểm tra tính hợp lệ của vùng hoạt động trên khung hình camera
        if (
            self.cam_width <= self.margin_left_px + self.margin_right_px
            or self.cam_height <= self.margin_top_px + self.margin_bottom_px
        ):
            raise ValueError(
                "Kích thước camera phải lớn hơn tổng lề trái/phải và trên/dưới để tạo vùng hoạt động hợp lệ."
            )

        self.smoothing_factor: float = float(mouse_cfg["smoothing_factor"])
        # Quy đổi hệ số làm mượt sang alpha cơ sở của EMA:
        # - Nếu smoothing_factor >= 1.0 (ví dụ 5.0): alpha = 1 / smoothing_factor (0.2)
        # - Nếu 0 < smoothing_factor < 1.0: dùng trực tiếp làm alpha
        if self.smoothing_factor >= 1.0:
            self.ema_alpha: float = 1.0 / self.smoothing_factor
        elif self.smoothing_factor > 0.0:
            self.ema_alpha = self.smoothing_factor
        else:
            self.ema_alpha = 1.0

        self.adaptive_smoothing: bool = bool(mouse_cfg.get("adaptive_smoothing", True))
        self.max_ema_alpha: float = max(
            self.ema_alpha, min(1.0, float(mouse_cfg.get("max_ema_alpha", 0.65)))
        )
        self.speed_scale_px: float = max(1.0, float(mouse_cfg.get("speed_scale_px", 120.0)))

        self.scroll_speed: int = int(mouse_cfg["scroll_speed"])
        self.deadzone_px: float = max(0.0, float(mouse_cfg["deadzone_px"]))

        # Thời gian cooldown cho từng loại hành động rời rạc (giây)
        default_cd = float(cooldown_cfg.get("default_sec", 0.5))
        self.cooldowns: Dict[str, float] = {
            "left_click": float(cooldown_cfg.get("left_click_sec", default_cd)),
            "right_click": float(cooldown_cfg.get("right_click_sec", default_cd)),
            "double_click": float(cooldown_cfg.get("double_click_sec", default_cd)),
            "scroll": float(cooldown_cfg.get("scroll_sec", 0.08)),
        }
        self._last_action_time: Dict[str, float] = {}

        # Thiết lập backend điều khiển chuột
        self._backend: MouseBackend = backend if backend is not None else pyautogui
        if backend is None:
            # Tắt độ trễ mặc định 0.1s của pyautogui để giữ tốc độ 30-60 FPS
            pyautogui.PAUSE = 0.0
            pyautogui.MINIMUM_DURATION = 0.0

        if screen_size is not None:
            self.screen_width, self.screen_height = int(screen_size[0]), int(screen_size[1])
        else:
            size = self._backend.size()
            self.screen_width, self.screen_height = int(size[0]), int(size[1])

        # Trạng thái làm mượt EMA và kéo thả
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        self._last_sent_x: Optional[int] = None
        self._last_sent_y: Optional[int] = None
        self._is_dragging: bool = False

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
            resolved = Path(__file__).resolve().parents[2] / "config" / "settings.json"
        else:
            resolved = Path(config_path).resolve()

        if not resolved.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình tại: {resolved}")

        with resolved.open("r", encoding="utf-8") as file:
            data: Dict[str, Any] = json.load(file)
        return data

    # ------------------------------------------------------------------
    # Quản lý Cooldown
    # ------------------------------------------------------------------
    def can_trigger(self, action: str) -> bool:
        """Kiểm tra xem một hành động đã hết thời gian cooldown hay chưa.

        Args:
            action: Tên hành động (`left_click`, `right_click`, `double_click`, `scroll`).

        Returns:
            `True` nếu được phép thực thi ngay, `False` nếu đang trong thời gian chờ.
        """
        cooldown_sec = self.cooldowns.get(action, 0.0)
        if cooldown_sec <= 0.0:
            return True
        last_time = self._last_action_time.get(action)
        if last_time is None:
            return True
        return (time.monotonic() - last_time) >= cooldown_sec

    def get_remaining_cooldown(self, action: str) -> float:
        """Trả về thời gian cooldown còn lại (giây) của một hành động.

        Args:
            action: Tên hành động cần kiểm tra.

        Returns:
            Số giây còn lại (`0.0` nếu đã sẵn sàng).
        """
        cooldown_sec = self.cooldowns.get(action, 0.0)
        last_time = self._last_action_time.get(action)
        if last_time is None or cooldown_sec <= 0.0:
            return 0.0
        remaining = cooldown_sec - (time.monotonic() - last_time)
        return max(0.0, remaining)

    def reset_cooldown(self, action: Optional[str] = None) -> None:
        """Đặt lại bộ đếm cooldown cho một hoặc toàn bộ hành động.

        Args:
            action: Tên hành động cần đặt lại. Nếu là `None`, đặt lại toàn bộ.
        """
        if action is None:
            self._last_action_time.clear()
        else:
            self._last_action_time.pop(action, None)

    def _mark_triggered(self, action: str) -> None:
        """Ghi nhận thời điểm hành động vừa được thực thi."""
        self._last_action_time[action] = time.monotonic()

    # ------------------------------------------------------------------
    # Ánh xạ tọa độ & Làm mượt EMA
    # ------------------------------------------------------------------
    def get_active_zone(self) -> Tuple[int, int, int, int]:
        """Lấy tọa độ khung hình vùng hoạt động trên camera.

        Returns:
            Bộ 4 giá trị `(x_min, y_min, x_max, y_max)` tính theo pixel camera.
        """
        return (
            self.margin_left_px,
            self.margin_top_px,
            self.cam_width - self.margin_right_px,
            self.cam_height - self.margin_bottom_px,
        )

    def map_to_screen(self, cam_x: float, cam_y: float) -> Tuple[float, float]:
        """Ánh xạ tọa độ từ vùng hoạt động camera sang tọa độ màn hình.

        Sử dụng nội suy tuyến tính và kẹp giá trị (clamp) trong phạm vi màn hình
        để người dùng dễ dàng đưa chuột tới các mép mà không cần đưa tay sát rìa camera.

        Args:
            cam_x: Hoành độ điểm điều khiển trên khung hình camera (pixel).
            cam_y: Tung độ điểm điều khiển trên khung hình camera (pixel).

        Returns:
            Tọa độ `(screen_x, screen_y)` đã kẹp trong giới hạn màn hình.
        """
        x_min, y_min, x_max, y_max = self.get_active_zone()

        norm_x = (cam_x - x_min) / (x_max - x_min)
        norm_y = (cam_y - y_min) / (y_max - y_min)

        norm_x = max(0.0, min(1.0, norm_x))
        norm_y = max(0.0, min(1.0, norm_y))

        # Kẹp trong [1, size - 2] để tránh vô tình kích hoạt FailSafe ở góc (0, 0)
        max_x = max(1, self.screen_width - 2)
        max_y = max(1, self.screen_height - 2)

        target_x = 1.0 + norm_x * (max_x - 1)
        target_y = 1.0 + norm_y * (max_y - 1)
        return target_x, target_y

    def reset_smoothing(self) -> None:
        """Đặt lại trạng thái bộ lọc EMA (nên gọi khi mất dấu tay hoặc đổi chế độ)."""
        self._smooth_x = None
        self._smooth_y = None
        self._last_sent_x = None
        self._last_sent_y = None

    def move(self, cam_x: float, cam_y: float) -> Tuple[int, int]:
        """Di chuyển con trỏ chuột mượt theo tọa độ camera bằng thuật toán EMA.

        Công thức EMA: `S_t = S_{t-1} + alpha * (X_t - S_{t-1})`.
        Nếu độ dịch chuyển nhỏ hơn `deadzone_px`, lệnh di chuyển hệ thống sẽ được
        bỏ qua để chống rung tay và tiết kiệm CPU.

        Args:
            cam_x: Hoành độ đầu ngón tay trên khung hình camera (pixel).
            cam_y: Tung độ đầu ngón tay trên khung hình camera (pixel).

        Returns:
            Tọa độ `(x, y)` hiện tại của con trỏ trên màn hình.
        """
        target_x, target_y = self.map_to_screen(cam_x, cam_y)

        if self._smooth_x is None or self._smooth_y is None:
            self._smooth_x = target_x
            self._smooth_y = target_y
        else:
            alpha = self.ema_alpha
            if self.adaptive_smoothing:
                delta = math.hypot(target_x - self._smooth_x, target_y - self._smooth_y)
                ratio = min(1.0, delta / self.speed_scale_px)
                alpha = self.ema_alpha + (self.max_ema_alpha - self.ema_alpha) * ratio
            self._smooth_x += alpha * (target_x - self._smooth_x)
            self._smooth_y += alpha * (target_y - self._smooth_y)

        cur_x = int(round(self._smooth_x))
        cur_y = int(round(self._smooth_y))

        # Kiểm tra vùng chết (deadzone) so với vị trí đã gửi gần nhất
        if self._last_sent_x is not None and self._last_sent_y is not None:
            dist = math.hypot(self._smooth_x - self._last_sent_x, self._smooth_y - self._last_sent_y)
            if dist < self.deadzone_px:
                return self._last_sent_x, self._last_sent_y

        try:
            self._backend.moveTo(cur_x, cur_y, _pause=False)
        except pyautogui.FailSafeException:
            return (self._last_sent_x or cur_x), (self._last_sent_y or cur_y)

        self._last_sent_x = cur_x
        self._last_sent_y = cur_y
        return cur_x, cur_y

    # ------------------------------------------------------------------
    # Thao tác Click, Cuộn & Kéo thả (có Cooldown)
    # ------------------------------------------------------------------
    def left_click(self) -> bool:
        """Thực hiện click chuột trái nếu đã hết thời gian cooldown.

        Returns:
            `True` nếu đã click thành công, `False` nếu bị chặn bởi cooldown.
        """
        if not self.can_trigger("left_click"):
            return False
        try:
            self._backend.click(button="left", _pause=False)
        except pyautogui.FailSafeException:
            return False
        self._mark_triggered("left_click")
        return True

    def right_click(self) -> bool:
        """Thực hiện click chuột phải nếu đã hết thời gian cooldown.

        Returns:
            `True` nếu đã click thành công, `False` nếu bị chặn bởi cooldown.
        """
        if not self.can_trigger("right_click"):
            return False
        try:
            self._backend.click(button="right", _pause=False)
        except pyautogui.FailSafeException:
            return False
        self._mark_triggered("right_click")
        return True

    def double_click(self) -> bool:
        """Thực hiện nhấp đúp chuột trái nếu đã hết thời gian cooldown.

        Returns:
            `True` nếu đã nhấp đúp thành công, `False` nếu bị chặn bởi cooldown.
        """
        if not self.can_trigger("double_click"):
            return False
        try:
            self._backend.doubleClick(button="left", _pause=False)
        except pyautogui.FailSafeException:
            return False
        self._mark_triggered("double_click")
        return True

    def scroll(self, direction: int = 1, steps: Optional[int] = None) -> bool:
        """Cuộn con lăn chuột theo hướng chỉ định với cooldown chống cuộn quá nhanh.

        Args:
            direction: Hướng cuộn (`> 0` là cuộn lên, `< 0` là cuộn xuống).
            steps: Độ lớn bước cuộn. Nếu là `None`, dùng `scroll_speed` trong cấu hình.

        Returns:
            `True` nếu đã cuộn, `False` nếu đang trong cooldown hoặc `direction == 0`.
        """
        if direction == 0 or not self.can_trigger("scroll"):
            return False

        amount = int(steps) if steps is not None else self.scroll_speed
        clicks = amount if direction > 0 else -amount
        try:
            self._backend.scroll(clicks, _pause=False)
        except pyautogui.FailSafeException:
            return False
        self._mark_triggered("scroll")
        return True

    def drag_start(self) -> bool:
        """Bắt đầu giữ chuột trái để kéo thả (chỉ kích hoạt nếu chưa đang giữ).

        Returns:
            `True` nếu bắt đầu kéo thả, `False` nếu đã ở trạng thái kéo từ trước.
        """
        if self._is_dragging:
            return False
        try:
            self._backend.mouseDown(button="left", _pause=False)
        except pyautogui.FailSafeException:
            return False
        self._is_dragging = True
        return True

    def drag_end(self) -> bool:
        """Thả chuột trái để kết thúc kéo thả.

        Returns:
            `True` nếu đã thả chuột, `False` nếu trước đó không ở trạng thái kéo.
        """
        if not self._is_dragging:
            return False
        try:
            self._backend.mouseUp(button="left", _pause=False)
        except pyautogui.FailSafeException:
            return False
        self._is_dragging = False
        return True

    @property
    def is_dragging(self) -> bool:
        """Trạng thái hiện tại có đang giữ chuột để kéo thả hay không."""
        return self._is_dragging
