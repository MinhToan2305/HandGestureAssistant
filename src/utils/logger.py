"""Module ghi nhận sự kiện và lịch sử hành động tiết kiệm dung lượng ổ cứng.

Cung cấp lớp `ActionLogger` ghi lịch sử hành động cử chỉ tay ra console và file
CSV (`data/logs/action_history.csv`) với cơ chế tự động cắt tỉa theo giới hạn
`max_log_rows` đọc từ `config/settings.json`, đảm bảo không làm phình to ổ cứng
và giữ hiệu năng ổn định cho vòng lặp 30–60 FPS.
"""

from __future__ import annotations

import csv
import json
import os
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Thứ tự cột chuẩn trong file CSV lịch sử hành động
CSV_HEADERS: Tuple[str, ...] = (
    "timestamp",
    "mode",
    "gesture",
    "action",
    "hand",
    "detail",
    "status",
)


@dataclass(frozen=True)
class ActionRecord:
    """Bản ghi một hành động hoặc sự kiện đã được ghi nhận.

    Attributes:
        timestamp: Thời điểm xảy ra theo định dạng ISO 8601 (tới mili giây).
        mode: Chế độ hoạt động hiện tại (ví dụ `MOUSE`, `AUDIO`, `MEDIA`, `SYSTEM`).
        gesture: Tên cử chỉ tay nhận diện được (có thể rỗng với sự kiện hệ thống).
        action: Tên hành động được thực thi (ví dụ `LEFT_CLICK`, `PLAY_PAUSE`).
        hand: Nhãn bàn tay thực hiện (`Left`, `Right` hoặc chuỗi rỗng).
        detail: Thông tin chi tiết bổ sung (ví dụ `vol=65%`, `x=500,y=300`).
        status: Trạng thái thực thi (`SUCCESS`, `BLOCKED`, `ERROR`, `INFO`).
    """

    timestamp: str
    mode: str
    gesture: str
    action: str
    hand: str
    detail: str
    status: str

    def to_row(self) -> List[str]:
        """Chuyển đổi bản ghi thành danh sách giá trị chuỗi theo đúng thứ tự `CSV_HEADERS`.

        Returns:
            Danh sách 7 chuỗi tương ứng với các cột của file CSV.
        """
        return [
            self.timestamp,
            self.mode,
            self.gesture,
            self.action,
            self.hand,
            self.detail,
            self.status,
        ]

    def format_console(self) -> str:
        """Định dạng bản ghi thành chuỗi ngắn gọn để hiển thị trên console.

        Returns:
            Chuỗi log một dòng dễ đọc.
        """
        parts: List[str] = [f"[{self.timestamp}]", f"[{self.status}]"]
        if self.mode:
            parts.append(f"[{self.mode}]")
        if self.hand:
            parts.append(f"({self.hand})")
        if self.gesture:
            parts.append(f"{self.gesture} ->")
        parts.append(self.action)
        if self.detail:
            parts.append(f"| {self.detail}")
        return " ".join(parts)


class ActionLogger:
    """Bộ ghi log hành động ra console và file CSV có giới hạn số dòng `max_log_rows`.

    Toàn bộ đường dẫn lưu trữ, trạng thái bật/tắt và giới hạn số dòng tối đa đều
    được nạp từ `config/settings.json`. File CSV được tự động cắt giữ lại đúng
    `max_log_rows` dòng mới nhất bằng thao tác ghi file tạm và thay thế nguyên tử
    (`os.replace`) nhằm bảo vệ dữ liệu và dung lượng ổ cứng.
    """

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        settings: Optional[Dict[str, Any]] = None,
        csv_path: Optional[str | Path] = None,
        console_writer: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Khởi tạo `ActionLogger` từ file hoặc từ điển cấu hình.

        Args:
            config_path: Đường dẫn tới `settings.json`. `None` sẽ dùng đường dẫn
                mặc định `config/settings.json` của dự án.
            settings: Từ điển cấu hình toàn ứng dụng truyền trực tiếp (ưu tiên
                hơn việc đọc file nếu được cung cấp).
            csv_path: Đường dẫn ghi đè cho file CSV lịch sử (hữu ích khi kiểm thử).
                Nếu `None`, đọc từ `paths.action_history_csv` trong cấu hình.
            console_writer: Hàm xuất log ra console tùy chọn (mặc định là `print`).

        Raises:
            FileNotFoundError: Nếu không tìm thấy file cấu hình.
            KeyError: Nếu thiếu khóa cấu hình bắt buộc trong `settings.json`.
            ValueError: Nếu `max_log_rows` nhỏ hơn 1.
        """
        cfg = settings if settings is not None else self._load_settings(config_path)

        logger_cfg: Dict[str, Any] = cfg["logger"]
        paths_cfg: Dict[str, Any] = cfg["paths"]

        self.enabled: bool = bool(logger_cfg.get("enabled", True))
        self.log_to_console: bool = bool(logger_cfg.get("log_to_console", True))
        self.log_to_csv: bool = bool(logger_cfg.get("log_to_csv", True))

        # Ưu tiên khóa chuẩn `max_log_rows`, vẫn tương thích ngược với `max_csv_rows`
        raw_max_rows = logger_cfg.get("max_log_rows", logger_cfg.get("max_csv_rows"))
        if raw_max_rows is None:
            raise KeyError("Thiếu khóa cấu hình 'max_log_rows' trong mục 'logger'.")
        self.max_log_rows: int = int(raw_max_rows)
        if self.max_log_rows < 1:
            raise ValueError("max_log_rows phải lớn hơn hoặc bằng 1.")

        self.csv_path: Path = self._resolve_csv_path(
            csv_path if csv_path is not None else paths_cfg["action_history_csv"]
        )
        self._console_writer: Callable[[str], None] = (
            console_writer if console_writer is not None else print
        )
        self._lock = threading.Lock()
        self._current_rows: int = 0

        if self.enabled and self.log_to_csv:
            self._initialize_csv()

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

    @staticmethod
    def _resolve_csv_path(raw_path: str | Path) -> Path:
        """Chuẩn hóa đường dẫn file CSV (tương đối sẽ tính từ thư mục gốc dự án).

        Args:
            raw_path: Đường dẫn tương đối hoặc tuyệt đối tới file CSV.

        Returns:
            Đối tượng `Path` tuyệt đối tới file CSV.
        """
        path = Path(raw_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    # ------------------------------------------------------------------
    # Quản lý file CSV và giới hạn số dòng
    # ------------------------------------------------------------------
    def _initialize_csv(self) -> None:
        """Đảm bảo thư mục cha và file CSV tồn tại đúng chuẩn header, cắt gọn nếu quá giới hạn."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            self._write_csv_atomic([])
            self._current_rows = 0
            return

        self._current_rows = self._count_data_rows()
        if self._current_rows > self.max_log_rows:
            self._trim_csv_locked()

    def _count_data_rows(self) -> int:
        """Đếm số dòng dữ liệu hiện có trong file CSV (không tính dòng tiêu đề).

        Returns:
            Số dòng dữ liệu hợp lệ trong file CSV.
        """
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return 0

        with self.csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            if header is None:
                return 0
            # Nếu dòng đầu không phải header chuẩn, tính luôn nó như một dòng dữ liệu
            count = 0 if tuple(header) == CSV_HEADERS else 1
            for row in reader:
                if row:
                    count += 1
            return count

    def _write_csv_atomic(self, rows: List[List[str]]) -> None:
        """Ghi đè toàn bộ file CSV qua file tạm và thay thế nguyên tử để tránh hỏng dữ liệu.

        Args:
            rows: Danh sách các dòng dữ liệu cần lưu sau dòng tiêu đề `CSV_HEADERS`.
        """
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.csv_path.with_suffix(f"{self.csv_path.suffix}.tmp")
        with temp_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_HEADERS)
            writer.writerows(rows)
        os.replace(temp_path, self.csv_path)

    def _trim_csv_locked(self) -> int:
        """Cắt bớt các dòng cũ nhất trong CSV để giữ lại tối đa `max_log_rows` dòng mới nhất.

        Yêu cầu luồng gọi đã giữ `self._lock`.

        Returns:
            Số dòng đã bị cắt bỏ.
        """
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            self._current_rows = 0
            return 0

        recent_rows: Deque[List[str]] = deque(maxlen=self.max_log_rows)
        total_rows = 0

        with self.csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            first_row = next(reader, None)
            if first_row is not None and tuple(first_row) != CSV_HEADERS and first_row:
                recent_rows.append(first_row)
                total_rows += 1
            for row in reader:
                if row:
                    recent_rows.append(row)
                    total_rows += 1

        if total_rows <= self.max_log_rows:
            self._current_rows = total_rows
            return 0

        self._write_csv_atomic(list(recent_rows))
        self._current_rows = len(recent_rows)
        return total_rows - self._current_rows

    def trim_if_needed(self) -> int:
        """Kiểm tra và cắt gọn file CSV nếu số dòng vượt quá `max_log_rows`.

        Returns:
            Số dòng cũ đã bị xóa bỏ (`0` nếu chưa vượt giới hạn).
        """
        if not self.log_to_csv:
            return 0
        with self._lock:
            return self._trim_csv_locked()

    # ------------------------------------------------------------------
    # Ghi log hành động và sự kiện
    # ------------------------------------------------------------------
    @staticmethod
    def _now_iso() -> str:
        """Tạo dấu thời gian hiện tại theo chuẩn ISO 8601 (chính xác tới mili giây).

        Returns:
            Chuỗi thời gian dạng `YYYY-MM-DDTHH:MM:SS.mmm`.
        """
        return datetime.now().isoformat(timespec="milliseconds")

    def log_action(
        self,
        action: str,
        mode: str = "",
        gesture: str = "",
        hand: str = "",
        detail: str = "",
        status: str = "SUCCESS",
    ) -> Optional[ActionRecord]:
        """Ghi nhận một hành động thực thi từ cử chỉ tay ra console và/hoặc file CSV.

        Args:
            action: Tên hành động (ví dụ `LEFT_CLICK`, `SET_VOLUME`, `PLAY_PAUSE`).
            mode: Chế độ hoạt động hiện tại (`MOUSE`, `AUDIO`, `MEDIA`, `SYSTEM`).
            gesture: Tên cử chỉ tay kích hoạt hành động.
            hand: Nhãn bàn tay thực hiện (`Left`, `Right` hoặc để trống).
            detail: Thông tin bổ sung (ví dụ mức âm lượng, tọa độ chuột).
            status: Trạng thái thực thi (`SUCCESS`, `BLOCKED`, `ERROR`, `INFO`).

        Returns:
            Đối tượng `ActionRecord` vừa được ghi, hoặc `None` nếu logger đang tắt.
        """
        if not self.enabled:
            return None

        record = ActionRecord(
            timestamp=self._now_iso(),
            mode=str(mode).upper() if mode else "",
            gesture=str(gesture),
            action=str(action),
            hand=str(hand),
            detail=str(detail),
            status=str(status).upper() if status else "SUCCESS",
        )

        if self.log_to_console:
            self._console_writer(record.format_console())

        if self.log_to_csv:
            with self._lock:
                # Đảm bảo file có sẵn header nếu bị xóa trong lúc ứng dụng đang chạy
                if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
                    self._write_csv_atomic([])
                    self._current_rows = 0

                with self.csv_path.open("a", encoding="utf-8", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(record.to_row())
                self._current_rows += 1

                if self._current_rows > self.max_log_rows:
                    self._trim_csv_locked()

        return record

    def log_event(
        self,
        message: str,
        level: str = "INFO",
        mode: str = "SYSTEM",
        action: str = "EVENT",
    ) -> Optional[ActionRecord]:
        """Ghi nhận một sự kiện hệ thống (khởi động, tạm dừng, đổi chế độ, cảnh báo, lỗi).

        Args:
            message: Nội dung mô tả sự kiện.
            level: Mức độ sự kiện (`INFO`, `WARNING`, `ERROR`).
            mode: Nhóm chế độ liên quan (mặc định `SYSTEM`).
            action: Mã sự kiện ngắn gọn (mặc định `EVENT`).

        Returns:
            Đối tượng `ActionRecord` vừa được ghi, hoặc `None` nếu logger đang tắt.
        """
        return self.log_action(
            action=action,
            mode=mode,
            gesture="",
            hand="",
            detail=message,
            status=level,
        )

    # ------------------------------------------------------------------
    # Tiện ích truy vấn và quản trị lịch sử
    # ------------------------------------------------------------------
    def get_row_count(self) -> int:
        """Lấy số dòng dữ liệu hiện có trong file CSV lịch sử.

        Returns:
            Số dòng dữ liệu (không bao gồm dòng tiêu đề).
        """
        with self._lock:
            self._current_rows = self._count_data_rows()
            return self._current_rows

    def read_recent(self, limit: int = 20) -> List[Dict[str, str]]:
        """Đọc tối đa `limit` bản ghi hành động gần nhất từ file CSV.

        Args:
            limit: Số lượng bản ghi mới nhất cần lấy (mặc định `20`).

        Returns:
            Danh sách các từ điển ánh xạ tên cột trong `CSV_HEADERS` sang giá trị chuỗi,
            sắp xếp từ cũ hơn đến mới nhất trong phạm vi `limit`.
        """
        if limit <= 0 or not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return []

        with self._lock:
            recent: Deque[Dict[str, str]] = deque(maxlen=limit)
            with self.csv_path.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    recent.append({key: str(row.get(key, "")) for key in CSV_HEADERS})
            return list(recent)

    def clear_history(self) -> None:
        """Xóa toàn bộ các dòng lịch sử trong file CSV và giữ lại dòng tiêu đề chuẩn."""
        with self._lock:
            self._write_csv_atomic([])
            self._current_rows = 0
