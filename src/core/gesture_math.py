"""Module tính toán hình học và phân loại cử chỉ bàn tay.

Cung cấp các hàm thuần toán học (khoảng cách Euclidean, góc khớp) và lớp
`GestureMath` để xác định trạng thái đóng/mở của 5 ngón tay, phát hiện thao tác
chụm ngón (pinch) có trễ (hysteresis) và chống nhiễu theo số khung hình ổn định.

Module không phụ thuộc MediaPipe: đầu vào là danh sách điểm mốc dạng
`[(id, x, y), ...]` (21 điểm, theo chuẩn chỉ số của MediaPipe Hands) như
`HandData.lm_list` trả về từ `hand_detector.py`. Toàn bộ phép tính dùng `math`
thuần để tránh chi phí tạo mảng numpy trên dữ liệu nhỏ, đảm bảo 30-60 FPS.
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

# Kiểu dữ liệu dùng chung
Point2D = Tuple[float, float]
Point3DTuple = Tuple[float, float, float]
LandmarkList = Sequence[Tuple[int, int, int]]
FingerStates = Tuple[bool, bool, bool, bool, bool]  # (cái, trỏ, giữa, áp út, út)

# Chỉ số điểm mốc chuẩn của MediaPipe Hands (giữ cục bộ để module độc lập)
WRIST: int = 0
THUMB_MCP: int = 2
THUMB_IP: int = 3
THUMB_TIP: int = 4
INDEX_MCP: int = 5
INDEX_TIP: int = 8
MIDDLE_MCP: int = 9
PINKY_MCP: int = 17

FINGER_NAMES: Tuple[str, str, str, str, str] = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")
# Bộ ba khớp (MCP, PIP, TIP) của 4 ngón dài: trỏ, giữa, áp út, út
LONG_FINGER_JOINTS: Tuple[Tuple[int, int, int], ...] = (
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
)
# Bộ ba khớp (CMC, MCP, IP, TIP) của ngón cái
THUMB_JOINTS: Tuple[int, int, int, int] = (1, 2, 3, 4)

NUM_LANDMARKS: int = 21

# Bảng ánh xạ trạng thái 5 ngón tay -> tên cử chỉ tĩnh
# V_SIGN và THREE chấp nhận cả khi ngón cái hơi hở để dễ thao tác thực tế
STATIC_GESTURES: Dict[FingerStates, str] = {
    (False, False, False, False, False): "FIST",
    (True, True, True, True, True): "OPEN_PALM",
    (False, True, False, False, False): "POINTING",
    (False, True, True, False, False): "V_SIGN",
    (True, True, True, False, False): "V_SIGN",
    (False, True, True, True, False): "THREE",
    (True, True, True, True, False): "THREE",
    (False, True, True, True, True): "FOUR",
    (True, False, False, False, False): "THUMB_ONLY",
    (True, True, False, False, False): "L_SHAPE",
    (True, False, False, False, True): "SHAKA",
    (False, True, False, False, True): "ROCK",
}


# ---------------------------------------------------------------------------
# Hàm toán học thuần
# ---------------------------------------------------------------------------
def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Tính khoảng cách Euclidean giữa hai điểm 2D hoặc 3D.

    Args:
        p1: Tọa độ điểm thứ nhất `(x, y)` hoặc `(x, y, z)`.
        p2: Tọa độ điểm thứ hai, cùng số chiều với `p1`.

    Returns:
        Khoảng cách Euclidean (cùng đơn vị với tọa độ đầu vào).

    Raises:
        ValueError: Nếu hai điểm khác số chiều.
    """
    if len(p1) != len(p2):
        raise ValueError("Hai điểm phải có cùng số chiều.")
    if len(p1) == 2:
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return math.dist(p1, p2)


def joint_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Tính góc tại đỉnh `b` tạo bởi hai đoạn `b->a` và `b->c` (đơn vị độ).

    Góc ~180° nghĩa là ba điểm thẳng hàng (khớp duỗi thẳng); góc nhỏ nghĩa là
    khớp gập mạnh. Hỗ trợ cả tọa độ 2D và 3D.

    Args:
        a: Điểm đầu (ví dụ khớp MCP).
        b: Đỉnh góc (ví dụ khớp PIP).
        c: Điểm cuối (ví dụ đầu ngón TIP).

    Returns:
        Góc trong khoảng `[0.0, 180.0]` độ. Trả về `0.0` nếu một đoạn có độ dài 0.
    """
    ba = [ai - bi for ai, bi in zip(a, b)]
    bc = [ci - bi for ci, bi in zip(c, b)]
    norm_ba = math.sqrt(sum(v * v for v in ba))
    norm_bc = math.sqrt(sum(v * v for v in bc))
    if norm_ba == 0.0 or norm_bc == 0.0:
        return 0.0
    cos_theta = sum(u * v for u, v in zip(ba, bc)) / (norm_ba * norm_bc)
    # Kẹp giá trị để tránh lỗi miền xác định của acos do sai số dấu phẩy động
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def finger_direction_angle(base: Sequence[float], tip: Sequence[float]) -> float:
    """Tính góc hướng của vector `base -> tip` trên khung hình ảnh (độ, `[0.0, 360.0)`).

    Quy ước góc theo hệ tọa độ lượng giác chuẩn (trục Y ảnh hướng xuống đã được đảo dấu):
    - `0°`: hướng ngang sang phải
    - `90°`: hướng thẳng lên trên
    - `135°`: nghiêng chéo lên - trái
    - `180°`: hướng ngang sang trái
    - `270°`: hướng thẳng xuống dưới

    Args:
        base: Tọa độ điểm gốc `(x, y)` (ví dụ khớp MCP ngón trỏ).
        tip: Tọa độ điểm ngọn `(x, y)` (ví dụ đầu ngón trỏ TIP).

    Returns:
        Góc hướng trong khoảng `[0.0, 360.0)` độ. Trả về `0.0` nếu hai điểm trùng nhau.
    """
    dx = float(tip[0]) - float(base[0])
    dy = -(float(tip[1]) - float(base[1]))  # Đảo dấu Y vì trục Y khung hình hướng xuống
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return math.degrees(math.atan2(dy, dx)) % 360.0


def map_range(
    value: float,
    in_min: float,
    in_max: float,
    out_min: float,
    out_max: float,
) -> float:
    """Ánh xạ tuyến tính một giá trị từ khoảng vào sang khoảng ra (có kẹp biên).

    Hữu ích để quy đổi khoảng cách ngón cái - ngón trỏ sang phần trăm âm lượng.

    Args:
        value: Giá trị cần ánh xạ.
        in_min: Cận dưới khoảng vào.
        in_max: Cận trên khoảng vào.
        out_min: Cận dưới khoảng ra.
        out_max: Cận trên khoảng ra.

    Returns:
        Giá trị đã ánh xạ, luôn nằm trong `[out_min, out_max]`.
    """
    if in_max == in_min:
        return out_min
    ratio = (value - in_min) / (in_max - in_min)
    ratio = max(0.0, min(1.0, ratio))
    return out_min + ratio * (out_max - out_min)


# ---------------------------------------------------------------------------
# Lớp phân tích cử chỉ
# ---------------------------------------------------------------------------
class GestureMath:
    """Bộ phân tích hình học bàn tay: trạng thái ngón, góc khớp, pinch, cử chỉ tĩnh.

    Mọi ngưỡng được đọc từ mục `gesture_math` của `config/settings.json`.
    Thuật toán xác định ngón đóng/mở dựa trên tỉ lệ khoảng cách tới cổ tay /
    lòng bàn tay nên **bất biến với xoay và lật tay**, không cần biết tay trái/phải.
    """

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        math_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Khởi tạo bộ phân tích từ cấu hình.

        Args:
            config_path: Đường dẫn tới `settings.json`. `None` = đường dẫn chuẩn của dự án.
            math_config: Từ điển mục `gesture_math` truyền trực tiếp (ưu tiên hơn file).

        Raises:
            FileNotFoundError: Không tìm thấy file cấu hình.
            KeyError: Thiếu khóa cấu hình bắt buộc.
        """
        if math_config is None:
            math_config = self._load_settings(config_path)["gesture_math"]

        self.finger_fold_ratio: float = float(math_config["finger_fold_ratio"])
        self.thumb_fold_ratio: float = float(math_config["thumb_fold_ratio"])
        self.finger_extended_angle_deg: float = float(math_config["finger_extended_angle_deg"])
        self.pinch_threshold_px: float = float(math_config["pinch_threshold_px"])
        self.click_release_threshold_px: float = float(math_config["click_release_threshold_px"])
        self.scale_ref_px: float = float(math_config.get("scale_ref_px", 100.0))
        self.stability_frames: int = max(1, int(math_config["stability_frames"]))

        # Bộ đệm trạng thái để chống nhiễu (debounce) theo số khung hình
        self._state_history: Deque[FingerStates] = deque(maxlen=self.stability_frames)
        self._stable_states: FingerStates = (False, False, False, False, False)
        self._raw_states: FingerStates = (False, False, False, False, False)
        self._is_pinching: bool = False

    @property
    def raw_states(self) -> FingerStates:
        """Trạng thái 5 ngón tức thời (chưa chống nhiễu) của lần gọi `stable_fingers_up` gần nhất."""
        return self._raw_states

    @staticmethod
    def _load_settings(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Đọc file cấu hình JSON.

        Args:
            config_path: Đường dẫn tùy chọn tới `settings.json`.

        Returns:
            Từ điển cấu hình toàn ứng dụng.

        Raises:
            FileNotFoundError: Khi file cấu hình không tồn tại.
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

    # ----------------------------- Tiện ích nội bộ -----------------------------
    @staticmethod
    def _validate(lm_list: LandmarkList) -> bool:
        """Kiểm tra danh sách điểm mốc có đủ 21 điểm hay không.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.

        Returns:
            `True` nếu hợp lệ, ngược lại `False`.
        """
        return lm_list is not None and len(lm_list) >= NUM_LANDMARKS

    @staticmethod
    def _xy(lm_list: LandmarkList, idx: int) -> Point2D:
        """Lấy tọa độ `(x, y)` của điểm mốc theo chỉ số.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.
            idx: Chỉ số điểm mốc (0-20).

        Returns:
            Tọa độ `(x, y)`.
        """
        point = lm_list[idx]
        return float(point[1]), float(point[2])

    # ------------------------------ Khoảng cách -------------------------------
    def distance_between(self, lm_list: LandmarkList, id1: int, id2: int) -> float:
        """Khoảng cách pixel giữa hai điểm mốc.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.
            id1: Chỉ số điểm mốc thứ nhất.
            id2: Chỉ số điểm mốc thứ hai.

        Returns:
            Khoảng cách Euclidean (pixel), hoặc `0.0` nếu dữ liệu không hợp lệ.
        """
        if not self._validate(lm_list):
            return 0.0
        return euclidean_distance(self._xy(lm_list, id1), self._xy(lm_list, id2))

    def hand_scale(self, lm_list: LandmarkList) -> float:
        """Kích thước tham chiếu của bàn tay = khoảng cách cổ tay -> MCP ngón giữa.

        Dùng để chuẩn hóa khoảng cách, giúp ngưỡng ít phụ thuộc vào việc tay gần/xa camera.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.

        Returns:
            Độ dài tham chiếu (pixel), hoặc `0.0` nếu dữ liệu không hợp lệ.
        """
        return self.distance_between(lm_list, WRIST, MIDDLE_MCP)

    def normalized_distance(self, lm_list: LandmarkList, id1: int, id2: int) -> float:
        """Khoảng cách giữa hai điểm mốc chia cho kích thước bàn tay (không thứ nguyên).

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.
            id1: Chỉ số điểm mốc thứ nhất.
            id2: Chỉ số điểm mốc thứ hai.

        Returns:
            Khoảng cách chuẩn hóa, hoặc `0.0` nếu kích thước bàn tay bằng 0.
        """
        scale = self.hand_scale(lm_list)
        if scale == 0.0:
            return 0.0
        return self.distance_between(lm_list, id1, id2) / scale

    # -------------------------------- Góc khớp --------------------------------
    def finger_joint_angles(self, lm_list: LandmarkList) -> Dict[str, float]:
        """Tính góc gập tại khớp PIP của 4 ngón dài và khớp MCP/IP của ngón cái.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.

        Returns:
            Từ điển `{tên_ngón: góc_độ}`; 180° = duỗi thẳng. Rỗng nếu dữ liệu không hợp lệ.
        """
        if not self._validate(lm_list):
            return {}
        angles: Dict[str, float] = {}
        cmc, mcp, ip, tip = THUMB_JOINTS
        # Ngón cái: lấy góc tại khớp IP (MCP - IP - TIP)
        angles[FINGER_NAMES[0]] = joint_angle(
            self._xy(lm_list, mcp), self._xy(lm_list, ip), self._xy(lm_list, tip)
        )
        for name, (f_mcp, f_pip, f_tip) in zip(FINGER_NAMES[1:], LONG_FINGER_JOINTS):
            angles[name] = joint_angle(
                self._xy(lm_list, f_mcp), self._xy(lm_list, f_pip), self._xy(lm_list, f_tip)
            )
        return angles

    # --------------------------- Trạng thái ngón tay --------------------------
    def fingers_up(self, lm_list: LandmarkList) -> FingerStates:
        """Xác định trạng thái mở (`True`) / đóng (`False`) tức thời của 5 ngón tay.

        - 4 ngón dài: ngón mở khi `dist(cổ tay, TIP) * finger_fold_ratio > dist(cổ tay, PIP)`
          **và** góc khớp PIP >= `finger_extended_angle_deg`.
        - Ngón cái: ngón mở khi `dist(TIP, MCP út) * thumb_fold_ratio > dist(IP, MCP út)`,
          tức đầu ngón cái nằm xa lòng bàn tay hơn khớp IP.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.

        Returns:
            Tuple 5 giá trị bool theo thứ tự (cái, trỏ, giữa, áp út, út).
            Trả về toàn `False` nếu dữ liệu không hợp lệ.
        """
        if not self._validate(lm_list):
            return (False, False, False, False, False)

        wrist = self._xy(lm_list, WRIST)
        pinky_mcp = self._xy(lm_list, PINKY_MCP)

        thumb_tip = self._xy(lm_list, THUMB_TIP)
        thumb_ip = self._xy(lm_list, THUMB_IP)
        thumb_open = (
            euclidean_distance(thumb_tip, pinky_mcp) * self.thumb_fold_ratio
            > euclidean_distance(thumb_ip, pinky_mcp)
        )

        states: List[bool] = [thumb_open]
        for f_mcp, f_pip, f_tip in LONG_FINGER_JOINTS:
            mcp_pt = self._xy(lm_list, f_mcp)
            pip_pt = self._xy(lm_list, f_pip)
            tip_pt = self._xy(lm_list, f_tip)
            far_enough = (
                euclidean_distance(wrist, tip_pt) * self.finger_fold_ratio
                > euclidean_distance(wrist, pip_pt)
            )
            straight_enough = joint_angle(mcp_pt, pip_pt, tip_pt) >= self.finger_extended_angle_deg
            states.append(far_enough and straight_enough)

        return (states[0], states[1], states[2], states[3], states[4])

    def stable_fingers_up(self, lm_list: LandmarkList) -> FingerStates:
        """Trạng thái 5 ngón tay đã chống nhiễu theo `stability_frames` khung hình.

        Trạng thái ổn định chỉ được cập nhật khi `stability_frames` khung hình liên tiếp
        cho cùng một kết quả, giúp tránh kích hoạt lệnh sai do landmarks rung.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]` của khung hình hiện tại.

        Returns:
            Tuple 5 giá trị bool ổn định (cái, trỏ, giữa, áp út, út).
        """
        current = self.fingers_up(lm_list)
        self._raw_states = current
        self._state_history.append(current)
        if len(self._state_history) == self.stability_frames and all(
            s == current for s in self._state_history
        ):
            self._stable_states = current
        return self._stable_states

    @staticmethod
    def count_fingers(states: FingerStates) -> int:
        """Đếm số ngón tay đang mở.

        Args:
            states: Tuple trạng thái 5 ngón tay.

        Returns:
            Số ngón đang mở (0-5).
        """
        return sum(1 for s in states if s)

    def scaled_distance(self, lm_list: LandmarkList, id1: int, id2: int) -> float:
        """Khoảng cách giữa hai điểm mốc quy về kích thước bàn tay chuẩn `scale_ref_px`.

        Giúp ngưỡng pinch và thanh âm lượng ổn định bất kể tay đặt gần hay xa camera.
        Nếu `hand_scale` bằng 0 (hoặc `scale_ref_px <= 0`), trả về khoảng cách pixel thô.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.
            id1: Chỉ số điểm mốc thứ nhất.
            id2: Chỉ số điểm mốc thứ hai.

        Returns:
            Khoảng cách đã chuẩn hóa theo quy chiếu bàn tay (đơn vị px chuẩn).
        """
        raw_dist = self.distance_between(lm_list, id1, id2)
        if self.scale_ref_px <= 0.0:
            return raw_dist
        scale = self.hand_scale(lm_list)
        if scale <= 1e-6:
            return raw_dist
        return raw_dist * (self.scale_ref_px / scale)

    # --------------------------- Pinch & cử chỉ tĩnh --------------------------
    def update_pinch(self, lm_list: LandmarkList, id1: int = THUMB_TIP, id2: int = INDEX_TIP) -> Tuple[bool, float]:
        """Cập nhật trạng thái chụm ngón (pinch) có trễ và chuẩn hóa theo kích thước bàn tay.

        Bắt đầu pinch khi khoảng cách quy chuẩn < `pinch_threshold_px`; chỉ kết thúc khi
        > `click_release_threshold_px`. Vùng giữa hai ngưỡng giữ nguyên trạng thái trước đó.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]`.
            id1: Điểm mốc thứ nhất (mặc định đầu ngón cái).
            id2: Điểm mốc thứ hai (mặc định đầu ngón trỏ).

        Returns:
            Tuple `(đang_pinch, khoảng_cách_quy_chuẩn_px)`. Mất tay sẽ đặt lại về `False`.
        """
        if not self._validate(lm_list):
            self._is_pinching = False
            return False, 0.0
        dist = self.scaled_distance(lm_list, id1, id2)
        if self._is_pinching:
            if dist > self.click_release_threshold_px:
                self._is_pinching = False
        elif dist < self.pinch_threshold_px:
            self._is_pinching = True
        return self._is_pinching, dist

    @staticmethod
    def classify_static(states: FingerStates) -> str:
        """Phân loại cử chỉ tĩnh dựa trên tổ hợp trạng thái 5 ngón tay.

        Args:
            states: Tuple trạng thái 5 ngón tay.

        Returns:
            Tên cử chỉ (ví dụ `"FIST"`, `"OPEN_PALM"`, `"POINTING"`, `"V_SIGN"`),
            hoặc `"UNKNOWN"` nếu không khớp mẫu nào.
        """
        return STATIC_GESTURES.get(states, "UNKNOWN")

    def reset(self) -> None:
        """Xóa bộ đệm trạng thái (gọi khi mất tay hoặc chuyển chế độ)."""
        self._state_history.clear()
        self._stable_states = (False, False, False, False, False)
        self._raw_states = (False, False, False, False, False)
        self._is_pinching = False


# ---------------------------------------------------------------------------
# Bộ theo dõi pinch tổng quát & phát hiện vuốt (swipe)
# ---------------------------------------------------------------------------
class PinchTracker:
    """Theo dõi trạng thái chụm của một cặp điểm mốc bất kỳ, có trễ (hysteresis).

    Dùng cho các cặp ngoài cặp mặc định của `GestureMath.update_pinch`, ví dụ
    ngón cái - ngón giữa để click chuột phải.
    """

    def __init__(self, id1: int, id2: int, press_px: float, release_px: float) -> None:
        """Khởi tạo bộ theo dõi pinch.

        Args:
            id1: Chỉ số điểm mốc thứ nhất.
            id2: Chỉ số điểm mốc thứ hai.
            press_px: Ngưỡng bắt đầu chụm (khoảng cách < ngưỡng).
            release_px: Ngưỡng nhả (khoảng cách > ngưỡng), phải >= `press_px`.
        """
        self.id1: int = id1
        self.id2: int = id2
        self.press_px: float = float(press_px)
        self.release_px: float = max(float(release_px), self.press_px)
        self._active: bool = False

    def update(self, lm_list: LandmarkList) -> Tuple[bool, float]:
        """Cập nhật trạng thái pinch theo khung hình hiện tại.

        Args:
            lm_list: Danh sách `[(id, x, y), ...]` gồm 21 điểm mốc.

        Returns:
            Tuple `(đang_chụm, khoảng_cách_px)`; dữ liệu lỗi trả về `(False, 0.0)`.
        """
        if lm_list is None or len(lm_list) < NUM_LANDMARKS:
            self._active = False
            return False, 0.0
        p1, p2 = lm_list[self.id1], lm_list[self.id2]
        dist = math.hypot(p2[1] - p1[1], p2[2] - p1[2])
        if self._active:
            if dist > self.release_px:
                self._active = False
        elif dist < self.press_px:
            self._active = True
        return self._active, dist

    def reset(self) -> None:
        """Đặt lại trạng thái về không chụm."""
        self._active = False


class SwipeDetector:
    """Phát hiện cử chỉ vuốt nhanh theo 4 hướng dựa trên quỹ đạo một điểm.

    Vuốt được ghi nhận khi điểm dịch chuyển >= `min_distance_px` trong cửa sổ
    `max_duration_sec`, và trục chính lớn hơn trục phụ `axis_ratio` lần. Sau mỗi
    lần vuốt, bộ phát hiện "khóa" trong `rearm_sec` để tay quay về vị trí cũ
    không bị nhận nhầm thành cú vuốt ngược chiều.
    """

    def __init__(
        self,
        min_distance_px: float,
        max_duration_sec: float,
        axis_ratio: float,
        rearm_sec: float,
    ) -> None:
        """Khởi tạo bộ phát hiện vuốt.

        Args:
            min_distance_px: Quãng đường tối thiểu (pixel) để tính là vuốt.
            max_duration_sec: Thời gian tối đa (giây) của một cú vuốt.
            axis_ratio: Tỉ lệ tối thiểu giữa trục chính và trục phụ.
            rearm_sec: Thời gian khóa sau mỗi lần vuốt (giây).
        """
        self.min_distance_px: float = float(min_distance_px)
        self.max_duration_sec: float = float(max_duration_sec)
        self.axis_ratio: float = max(1.0, float(axis_ratio))
        self.rearm_sec: float = max(0.0, float(rearm_sec))
        self._history: Deque[Tuple[float, float, float]] = deque()
        self._locked_until: float = 0.0

    def update(self, x: float, y: float, now: float) -> Optional[str]:
        """Thêm một mẫu vị trí và kiểm tra có cú vuốt hay không.

        Args:
            x: Hoành độ điểm theo dõi (pixel).
            y: Tung độ điểm theo dõi (pixel).
            now: Thời điểm hiện tại (giây, đơn điệu tăng).

        Returns:
            Hướng vuốt `"LEFT"`, `"RIGHT"`, `"UP"`, `"DOWN"` hoặc `None`.
        """
        if now < self._locked_until:
            self._history.clear()
            return None

        self._history.append((now, x, y))
        while self._history and now - self._history[0][0] > self.max_duration_sec:
            self._history.popleft()

        _, x0, y0 = self._history[0]
        dx, dy = x - x0, y - y0
        adx, ady = abs(dx), abs(dy)
        direction: Optional[str] = None
        if adx >= self.min_distance_px and adx >= ady * self.axis_ratio:
            direction = "RIGHT" if dx > 0 else "LEFT"
        elif ady >= self.min_distance_px and ady >= adx * self.axis_ratio:
            direction = "DOWN" if dy > 0 else "UP"

        if direction is not None:
            self._history.clear()
            self._locked_until = now + self.rearm_sec
        return direction

    def reset(self) -> None:
        """Xóa quỹ đạo đã lưu (gọi khi mất tay hoặc đổi cử chỉ)."""
        self._history.clear()
