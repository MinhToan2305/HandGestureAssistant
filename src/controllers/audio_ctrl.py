"""Module điều khiển âm lượng hệ thống Windows tích hợp làm mượt EMA và Cooldown.

Cung cấp lớp `AudioController` sử dụng Windows Core Audio API thông qua thư viện
`pycaw` để ánh xạ khoảng cách giữa đầu ngón cái và ngón trỏ thành phần trăm âm lượng,
làm mượt bằng bộ lọc EMA và bảo vệ các thao tác rời rạc (bước âm lượng, bật/tắt tiếng)
bằng cơ chế Cooldown.
"""

from __future__ import annotations

import json
import time
from ctypes import POINTER, cast
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from comtypes import CLSCTX_ALL, CoInitialize
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


class AudioBackend(Protocol):
    """Giao diện tối thiểu cho Windows Audio Endpoint (hỗ trợ mock khi kiểm thử)."""

    def GetMasterVolumeLevelScalar(self) -> float:
        """Lấy mức âm lượng chuẩn hóa trong `[0.0, 1.0]`."""
        ...

    def SetMasterVolumeLevelScalar(self, level: float, event_context: Any) -> None:
        """Đặt mức âm lượng chuẩn hóa trong `[0.0, 1.0]`."""
        ...

    def GetMute(self) -> int:
        """Lấy trạng thái tắt tiếng (`1` nếu đang tắt tiếng, `0` nếu đang bật)."""
        ...

    def SetMute(self, mute: int, event_context: Any) -> None:
        """Đặt trạng thái tắt tiếng (`1` hoặc `0`)."""
        ...


class AudioController:
    """Bộ điều khiển âm lượng hệ thống Windows theo khoảng cách ngón cái - ngón trỏ.

    Toàn bộ ngưỡng khoảng cách, giới hạn phần trăm âm lượng, hệ số làm mượt EMA
    và thời gian cooldown đều được nạp từ `config/settings.json`.
    """

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        settings: Optional[Dict[str, Any]] = None,
        backend: Optional[AudioBackend] = None,
    ) -> None:
        """Khởi tạo bộ điều khiển âm lượng từ cấu hình.

        Args:
            config_path: Đường dẫn tới `settings.json`. `None` sẽ dùng đường dẫn
                mặc định `config/settings.json` của dự án.
            settings: Từ điển cấu hình toàn ứng dụng truyền trực tiếp (ưu tiên
                hơn việc đọc file nếu được cung cấp).
            backend: Đối tượng endpoint âm thanh (mặc định tự kết nối loa chính Windows).

        Raises:
            FileNotFoundError: Nếu không tìm thấy file cấu hình.
            KeyError: Nếu thiếu khóa cấu hình bắt buộc trong `settings.json`.
            ValueError: Nếu khoảng cách hoặc giới hạn âm lượng không hợp lệ.
            RuntimeError: Nếu không thể khởi tạo thiết bị phát âm thanh Windows.
        """
        cfg = settings if settings is not None else self._load_settings(config_path)

        math_cfg: Dict[str, Any] = cfg["gesture_math"]
        audio_cfg: Dict[str, Any] = cfg["controllers"]["audio"]
        cooldown_cfg: Dict[str, Any] = cfg["cooldown"]

        self.volume_min_dist_px: float = float(math_cfg["volume_min_dist_px"])
        self.volume_max_dist_px: float = float(math_cfg["volume_max_dist_px"])
        if self.volume_max_dist_px <= self.volume_min_dist_px:
            raise ValueError("volume_max_dist_px phải lớn hơn volume_min_dist_px.")

        self.min_volume_pct: int = max(0, min(100, int(audio_cfg["min_volume_pct"])))
        self.max_volume_pct: int = max(0, min(100, int(audio_cfg["max_volume_pct"])))
        if self.max_volume_pct <= self.min_volume_pct:
            raise ValueError("max_volume_pct phải lớn hơn min_volume_pct.")

        self.volume_step_pct: int = max(1, int(audio_cfg["volume_step_pct"]))
        alpha = float(audio_cfg["smoothing_alpha"])
        self.smoothing_alpha: float = max(0.01, min(1.0, alpha))

        default_cd = float(cooldown_cfg.get("default_sec", 0.5))
        self.cooldowns: Dict[str, float] = {
            "volume_step": float(cooldown_cfg.get("volume_step_sec", 0.05)),
            "mute_toggle": float(cooldown_cfg.get("mute_toggle_sec", default_cd)),
        }
        self._last_action_time: Dict[str, float] = {}

        self._backend: AudioBackend = backend if backend is not None else self._init_windows_audio()

        # Trạng thái làm mượt EMA và mức âm lượng đã áp dụng gần nhất
        self._smooth_volume_pct: Optional[float] = None
        self._last_applied_pct: Optional[int] = None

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

    @staticmethod
    def _init_windows_audio() -> AudioBackend:
        """Khởi tạo giao diện điều khiển âm lượng mặc định trên Windows.

        Hỗ trợ cả `pycaw` mới (`device.EndpointVolume`) và bản cũ (`device.Activate`).

        Returns:
            Đối tượng `IAudioEndpointVolume` của thiết bị phát mặc định.

        Raises:
            RuntimeError: Khi không tìm thấy thiết bị âm thanh hoặc lỗi COM.
        """
        try:
            try:
                CoInitialize()
            except OSError:
                pass
            device = AudioUtilities.GetSpeakers()
            if device is None:
                raise RuntimeError("Không tìm thấy thiết bị phát âm thanh mặc định.")
            if hasattr(device, "EndpointVolume"):
                return device.EndpointVolume
            interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return cast(interface, POINTER(IAudioEndpointVolume))
        except Exception as exc:
            raise RuntimeError(f"Lỗi khởi tạo Windows Audio Endpoint: {exc}") from exc

    # ------------------------------------------------------------------
    # Quản lý Cooldown
    # ------------------------------------------------------------------
    def can_trigger(self, action: str) -> bool:
        """Kiểm tra xem một hành động đã hết thời gian cooldown hay chưa.

        Args:
            action: Tên hành động (`volume_step`, `mute_toggle`).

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
    # Đọc / Ghi âm lượng & Ánh xạ khoảng cách ngón tay
    # ------------------------------------------------------------------
    def get_volume_pct(self) -> int:
        """Lấy mức âm lượng hiện tại của hệ thống theo phần trăm `[0, 100]`.

        Returns:
            Phần trăm âm lượng hiện tại.
        """
        scalar = float(self._backend.GetMasterVolumeLevelScalar())
        return max(0, min(100, int(round(scalar * 100.0))))

    def set_volume_pct(self, volume_pct: float) -> int:
        """Đặt trực tiếp mức âm lượng hệ thống theo phần trăm.

        Args:
            volume_pct: Mức âm lượng mong muốn (`0.0` - `100.0`), sẽ được kẹp
                trong `[min_volume_pct, max_volume_pct]`.

        Returns:
            Phần trăm âm lượng thực tế đã đặt (`int`).
        """
        clamped = max(float(self.min_volume_pct), min(float(self.max_volume_pct), float(volume_pct)))
        target_pct = int(round(clamped))
        self._backend.SetMasterVolumeLevelScalar(target_pct / 100.0, None)
        self._smooth_volume_pct = clamped
        self._last_applied_pct = target_pct
        return target_pct

    def distance_to_volume_pct(self, distance_px: float) -> float:
        """Ánh xạ khoảng cách ngón cái - ngón trỏ (pixel) sang phần trăm âm lượng.

        Args:
            distance_px: Khoảng cách Euclidean giữa đầu ngón cái và đầu ngón trỏ.

        Returns:
            Mức âm lượng mục tiêu trong `[min_volume_pct, max_volume_pct]`.
        """
        ratio = (distance_px - self.volume_min_dist_px) / (
            self.volume_max_dist_px - self.volume_min_dist_px
        )
        ratio = max(0.0, min(1.0, ratio))
        return self.min_volume_pct + ratio * (self.max_volume_pct - self.min_volume_pct)

    def reset_smoothing(self) -> None:
        """Đặt lại trạng thái làm mượt EMA (nên gọi khi mất dấu tay hoặc đổi chế độ)."""
        self._smooth_volume_pct = None
        self._last_applied_pct = None

    def set_volume_from_distance(self, distance_px: float) -> Optional[int]:
        """Cập nhật âm lượng hệ thống từ khoảng cách ngón cái - ngón trỏ.

        Áp dụng bộ lọc EMA để chống rung và kiểm tra cooldown `volume_step`
        trước khi gọi Windows Audio API. Bỏ qua nếu mức phần trăm làm tròn không đổi.

        Args:
            distance_px: Khoảng cách Euclidean giữa đầu ngón cái và đầu ngón trỏ (pixel).

        Returns:
            Phần trăm âm lượng mới (`0-100`) nếu đã cập nhật lên hệ thống,
            hoặc `None` nếu bị chặn bởi cooldown hoặc giá trị không thay đổi.
        """
        target_pct = self.distance_to_volume_pct(distance_px)

        if self._smooth_volume_pct is None:
            self._smooth_volume_pct = target_pct
        else:
            self._smooth_volume_pct += self.smoothing_alpha * (target_pct - self._smooth_volume_pct)

        if not self.can_trigger("volume_step"):
            return None

        new_pct = int(round(self._smooth_volume_pct))
        new_pct = max(self.min_volume_pct, min(self.max_volume_pct, new_pct))

        if self._last_applied_pct is not None and new_pct == self._last_applied_pct:
            return None

        self._backend.SetMasterVolumeLevelScalar(new_pct / 100.0, None)
        self._last_applied_pct = new_pct
        self._mark_triggered("volume_step")
        return new_pct

    def step_volume(self, direction: int) -> Optional[int]:
        """Tăng hoặc giảm âm lượng theo bước `volume_step_pct` với cooldown.

        Args:
            direction: Hướng điều chỉnh (`> 0` để tăng, `< 0` để giảm).

        Returns:
            Phần trăm âm lượng mới nếu đã thay đổi, `None` nếu `direction == 0`
            hoặc đang trong thời gian cooldown.
        """
        if direction == 0 or not self.can_trigger("volume_step"):
            return None

        current_pct = self.get_volume_pct()
        delta = self.volume_step_pct if direction > 0 else -self.volume_step_pct
        new_pct = self.set_volume_pct(current_pct + delta)
        self._mark_triggered("volume_step")
        return new_pct

    # ------------------------------------------------------------------
    # Bật / Tắt tiếng (Mute)
    # ------------------------------------------------------------------
    def is_muted(self) -> bool:
        """Kiểm tra hệ thống có đang tắt tiếng hay không.

        Returns:
            `True` nếu đang tắt tiếng, `False` nếu đang bật tiếng.
        """
        return bool(self._backend.GetMute())

    def set_mute(self, mute: bool) -> bool:
        """Đặt trạng thái tắt tiếng của hệ thống.

        Args:
            mute: `True` để tắt tiếng, `False` để bật lại tiếng.

        Returns:
            Trạng thái tắt tiếng mới (`bool`).
        """
        self._backend.SetMute(1 if mute else 0, None)
        return mute

    def toggle_mute(self) -> Optional[bool]:
        """Đảo trạng thái bật/tắt tiếng hệ thống với cooldown chống lặp lệnh.

        Returns:
            Trạng thái tắt tiếng mới (`True`/`False`) nếu đã thực hiện,
            hoặc `None` nếu đang bị chặn bởi cooldown `mute_toggle`.
        """
        if not self.can_trigger("mute_toggle"):
            return None

        new_state = not self.is_muted()
        self.set_mute(new_state)
        self._mark_triggered("mute_toggle")
        return new_state
