"""Module điều khiển đa phương tiện (Play/Pause, Next, Previous, Stop) tích hợp Cooldown.

Cung cấp lớp `MediaController` để gửi phím tắt đa phương tiện cấp hệ thống
thông qua `pyautogui`, đồng thời bảo vệ các thao tác rời rạc bằng cơ chế
chống lặp lệnh (Cooldown) và danh sách hành động cho phép trong `config/settings.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Protocol

import pyautogui

# Bảng ánh xạ tên hành động chuẩn sang tên phím của pyautogui
ACTION_KEY_MAP: Dict[str, str] = {
    "PLAY_PAUSE": "playpause",
    "NEXT_TRACK": "nexttrack",
    "PREV_TRACK": "prevtrack",
    "STOP": "stop",
}


class MediaBackend(Protocol):
    """Giao diện tối thiểu cho backend gửi phím đa phương tiện (hỗ trợ mock khi kiểm thử)."""

    def press(self, keys: str, _pause: bool = False) -> None:
        """Nhấn một phím hệ thống."""
        ...


class MediaController:
    """Bộ điều khiển đa phương tiện với Cooldown chống lặp lệnh.

    Trạng thái bật/tắt, danh sách hành động hỗ trợ và thời gian trễ cooldown
    đều được nạp từ `config/settings.json`.
    """

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        settings: Optional[Dict[str, Any]] = None,
        backend: Optional[MediaBackend] = None,
    ) -> None:
        """Khởi tạo bộ điều khiển đa phương tiện từ cấu hình.

        Args:
            config_path: Đường dẫn tới `settings.json`. `None` sẽ dùng đường dẫn
                mặc định `config/settings.json` của dự án.
            settings: Từ điển cấu hình toàn ứng dụng truyền trực tiếp (ưu tiên
                hơn việc đọc file nếu được cung cấp).
            backend: Đối tượng thực thi nhấn phím (mặc định là `pyautogui`).

        Raises:
            FileNotFoundError: Nếu không tìm thấy file cấu hình.
            KeyError: Nếu thiếu khóa cấu hình bắt buộc trong `settings.json`.
        """
        cfg = settings if settings is not None else self._load_settings(config_path)

        media_cfg: Dict[str, Any] = cfg["controllers"]["media"]
        cooldown_cfg: Dict[str, Any] = cfg["cooldown"]

        self.enabled: bool = bool(media_cfg.get("enabled", True))
        raw_actions = media_cfg.get("supported_actions", list(ACTION_KEY_MAP.keys()))
        self.supported_actions: FrozenSet[str] = frozenset(
            str(act).upper() for act in raw_actions if str(act).upper() in ACTION_KEY_MAP
        )

        default_cd = float(cooldown_cfg.get("default_sec", 0.5))
        self.media_cooldown_sec: float = max(
            0.0, float(cooldown_cfg.get("media_action_sec", default_cd))
        )
        self._last_action_time: Dict[str, float] = {}

        self._backend: MediaBackend = backend if backend is not None else pyautogui
        if backend is None:
            # Tắt độ trễ mặc định của pyautogui để không ảnh hưởng tốc độ 30-60 FPS
            pyautogui.PAUSE = 0.0
            pyautogui.MINIMUM_DURATION = 0.0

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
        """Kiểm tra xem một hành động media đã hết thời gian cooldown hay chưa.

        Args:
            action: Tên hành động (`PLAY_PAUSE`, `NEXT_TRACK`, `PREV_TRACK`, `STOP`).

        Returns:
            `True` nếu được phép thực thi ngay, `False` nếu đang trong thời gian chờ.
        """
        normalized = action.upper()
        if self.media_cooldown_sec <= 0.0:
            return True
        last_time = self._last_action_time.get(normalized)
        if last_time is None:
            return True
        return (time.monotonic() - last_time) >= self.media_cooldown_sec

    def get_remaining_cooldown(self, action: str) -> float:
        """Trả về thời gian cooldown còn lại (giây) của một hành động media.

        Args:
            action: Tên hành động cần kiểm tra.

        Returns:
            Số giây còn lại (`0.0` nếu đã sẵn sàng).
        """
        normalized = action.upper()
        last_time = self._last_action_time.get(normalized)
        if last_time is None or self.media_cooldown_sec <= 0.0:
            return 0.0
        remaining = self.media_cooldown_sec - (time.monotonic() - last_time)
        return max(0.0, remaining)

    def reset_cooldown(self, action: Optional[str] = None) -> None:
        """Đặt lại bộ đếm cooldown cho một hoặc toàn bộ hành động media.

        Args:
            action: Tên hành động cần đặt lại. Nếu là `None`, đặt lại toàn bộ.
        """
        if action is None:
            self._last_action_time.clear()
        else:
            self._last_action_time.pop(action.upper(), None)

    # ------------------------------------------------------------------
    # Thực thi phím tắt đa phương tiện
    # ------------------------------------------------------------------
    def trigger(self, action: str) -> bool:
        """Thực thi một hành động đa phương tiện theo tên chuẩn nếu hợp lệ và hết cooldown.

        Args:
            action: Tên hành động (`PLAY_PAUSE`, `NEXT_TRACK`, `PREV_TRACK`, `STOP`).

        Returns:
            `True` nếu đã gửi phím tắt thành công, `False` nếu bị tắt, không hỗ trợ
            hoặc đang trong thời gian cooldown.
        """
        normalized = action.upper()
        if not self.enabled or normalized not in self.supported_actions:
            return False
        if not self.can_trigger(normalized):
            return False

        key_name = ACTION_KEY_MAP[normalized]
        try:
            self._backend.press(key_name, _pause=False)
        except pyautogui.FailSafeException:
            return False

        self._last_action_time[normalized] = time.monotonic()
        return True

    def play_pause(self) -> bool:
        """Phát hoặc tạm dừng đa phương tiện (`PLAY_PAUSE`).

        Returns:
            `True` nếu đã gửi lệnh thành công, `False` nếu bị chặn bởi cooldown hoặc tắt.
        """
        return self.trigger("PLAY_PAUSE")

    def next_track(self) -> bool:
        """Chuyển sang bài tiếp theo (`NEXT_TRACK`).

        Returns:
            `True` nếu đã gửi lệnh thành công, `False` nếu bị chặn bởi cooldown hoặc tắt.
        """
        return self.trigger("NEXT_TRACK")

    def prev_track(self) -> bool:
        """Quay lại bài trước đó (`PREV_TRACK`).

        Returns:
            `True` nếu đã gửi lệnh thành công, `False` nếu bị chặn bởi cooldown hoặc tắt.
        """
        return self.trigger("PREV_TRACK")

    def stop(self) -> bool:
        """Dừng phát đa phương tiện (`STOP`).

        Returns:
            `True` nếu đã gửi lệnh thành công, `False` nếu bị chặn bởi cooldown hoặc tắt.
        """
        return self.trigger("STOP")
