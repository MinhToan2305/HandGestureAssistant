"""Module quản lý cửa sổ hiển thị (Normal / Mini PiP / Hidden) và khay hệ thống (System Tray).

Sử dụng trực tiếp Win32 API qua `ctypes` chuẩn sẵn có trên Windows 11 để tạo biểu tượng
System Tray, menu ngữ cảnh tiếng Việt và ghim cửa sổ nổi Mini PiP (`Always-on-Top`) mà
không cần cài đặt thêm bất kỳ thư viện bên thứ ba nào, đảm bảo tiết kiệm ổ cứng và giữ
nguyên tốc độ vòng lặp chính 30–60 FPS.
"""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Các chế độ hiển thị cửa sổ hợp lệ
WINDOW_STATES: Tuple[str, str, str] = ("NORMAL", "MINI_PIP", "HIDDEN")


@dataclass
class TraySnapshot:
    """Ảnh chụp trạng thái ứng dụng để hiển thị trên tooltip và menu của System Tray.

    Attributes:
        mode: Chế độ điều khiển hiện tại (`MOUSE`, `AUDIO`, `MEDIA`).
        modes: Danh sách toàn bộ chế độ hỗ trợ.
        sleeping: Ứng dụng đang ở trạng thái khóa chống bấm nhầm (`Auto-Sleep`) hay không.
        paused: Ứng dụng đang tạm dừng nhận diện hay không.
        window_state: Trạng thái cửa sổ (`NORMAL`, `MINI_PIP`, `HIDDEN`).
    """

    mode: str = "MOUSE"
    modes: Tuple[str, ...] = ("MOUSE", "AUDIO", "MEDIA")
    sleeping: bool = False
    paused: bool = False
    window_state: str = "NORMAL"


# ===========================================================================
# Quản lý cửa sổ hiển thị (Normal / Mini PiP Always-on-Top / Hidden)
# ===========================================================================
class WindowManager:
    """Quản lý vòng đời cửa sổ OpenCV: kích thước chuẩn, Mini PiP nổi góc màn hình và ẩn.

    Mọi kích thước, lề góc màn hình và hành vi đóng cửa sổ đều đọc từ mục `window`
    trong `config/settings.json`.
    """

    def __init__(
        self,
        settings: Dict[str, Any],
        screen_size: Tuple[int, int],
        enabled: bool = True,
    ) -> None:
        """Khởi tạo bộ quản lý cửa sổ.

        Args:
            settings: Từ điển cấu hình toàn ứng dụng.
            screen_size: Kích thước màn hình `(width, height)` tính theo pixel.
            enabled: `False` khi chạy với cờ `--no-window` (luôn tắt hiển thị).
        """
        app_cfg: Dict[str, Any] = settings["app"]
        cam_cfg: Dict[str, Any] = settings["camera"]
        win_cfg: Dict[str, Any] = settings.get("window", {})

        self.title: str = str(app_cfg["window_title"])
        self.normal_width: int = int(cam_cfg["width"])
        self.normal_height: int = int(cam_cfg["height"])
        self.pip_width: int = max(160, int(win_cfg.get("pip_width", 320)))
        self.pip_height: int = max(120, int(win_cfg.get("pip_height", 240)))
        self.pip_corner: str = str(win_cfg.get("pip_corner", "bottom_right")).lower()
        self.pip_margin_x: int = max(0, int(win_cfg.get("pip_margin_x", 20)))
        self.pip_margin_y: int = max(0, int(win_cfg.get("pip_margin_y", 60)))
        self.close_to_tray: bool = bool(win_cfg.get("close_to_tray", True))

        self.screen_width: int = max(640, int(screen_size[0]))
        self.screen_height: int = max(480, int(screen_size[1]))
        self.enabled: bool = bool(enabled)

        initial = str(win_cfg.get("initial_state", "NORMAL")).upper()
        if initial not in WINDOW_STATES:
            initial = "NORMAL"
        self._state: str = initial if self.enabled else "HIDDEN"
        self._last_visible_state: str = "MINI_PIP" if initial == "MINI_PIP" else "NORMAL"
        self._window_created: bool = False
        self._needs_layout: bool = True

    @property
    def state(self) -> str:
        """Trạng thái hiển thị hiện tại (`NORMAL`, `MINI_PIP` hoặc `HIDDEN`)."""
        return self._state

    @property
    def is_visible(self) -> bool:
        """Cửa sổ hiện có đang mở trên màn hình hay không."""
        return self.enabled and self._state != "HIDDEN"

    def set_state(self, new_state: str) -> str:
        """Chuyển cửa sổ sang trạng thái chỉ định.

        Args:
            new_state: Một trong `NORMAL`, `MINI_PIP`, `HIDDEN`.

        Returns:
            Trạng thái thực tế sau khi cập nhật.
        """
        if not self.enabled:
            return "HIDDEN"
        target = new_state.upper()
        if target not in WINDOW_STATES or target == self._state:
            return self._state

        if target == "HIDDEN":
            self._destroy_cv_window()
        else:
            self._last_visible_state = target
            self._needs_layout = True
        self._state = target
        return self._state

    def toggle_pip(self) -> str:
        """Bật/tắt chế độ cửa sổ thu gọn nổi `MINI_PIP`."""
        if self._state == "MINI_PIP":
            return self.set_state("NORMAL")
        return self.set_state("MINI_PIP")

    def toggle_visibility(self) -> str:
        """Ẩn cửa sổ nếu đang hiện, hoặc khôi phục lại trạng thái trước đó nếu đang ẩn."""
        if self._state == "HIDDEN":
            return self.set_state(self._last_visible_state)
        return self.set_state("HIDDEN")

    def cycle_state(self) -> str:
        """Xoay vòng trạng thái hiển thị: `NORMAL` -> `MINI_PIP` -> `HIDDEN` -> `NORMAL`."""
        idx = WINDOW_STATES.index(self._state)
        return self.set_state(WINDOW_STATES[(idx + 1) % len(WINDOW_STATES)])

    def _compute_pip_position(self) -> Tuple[int, int]:
        """Tính tọa độ `(x, y)` đặt cửa sổ Mini PiP theo góc màn hình cấu hình."""
        if "left" in self.pip_corner:
            x = self.pip_margin_x
        else:
            x = max(0, self.screen_width - self.pip_width - self.pip_margin_x)

        if "top" in self.pip_corner:
            y = self.pip_margin_y
        else:
            y = max(0, self.screen_height - self.pip_height - self.pip_margin_y)
        return x, y

    def _apply_layout(self) -> None:
        """Khởi tạo cửa sổ OpenCV (nếu cần) và áp dụng kích thước, vị trí, cờ Topmost."""
        if not self._window_created:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            self._window_created = True

        if self._state == "MINI_PIP":
            cv2.resizeWindow(self.title, self.pip_width, self.pip_height)
            px, py = self._compute_pip_position()
            cv2.moveWindow(self.title, px, py)
            if hasattr(cv2, "WND_PROP_TOPMOST"):
                cv2.setWindowProperty(self.title, cv2.WND_PROP_TOPMOST, 1.0)
        elif self._state == "NORMAL":
            if hasattr(cv2, "WND_PROP_TOPMOST"):
                cv2.setWindowProperty(self.title, cv2.WND_PROP_TOPMOST, 0.0)
            cv2.resizeWindow(self.title, self.normal_width, self.normal_height)

        self._needs_layout = False

    def _destroy_cv_window(self) -> None:
        """Đóng cửa sổ OpenCV an toàn nếu đang tồn tại."""
        if self._window_created:
            try:
                cv2.destroyWindow(self.title)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._window_created = False

    def present(self, frame: np.ndarray) -> Tuple[int, bool]:
        """Hiển thị khung hình theo chế độ hiện tại và đọc phím nhấn.

        Args:
            frame: Khung hình BGR đã được `Visualizer` vẽ giao diện.

        Returns:
            Tuple `(key_code, closed_by_x)`:
            - `key_code`: Mã phím nhấn (`0xFF` nếu không có phím hoặc cửa sổ đang ẩn).
            - `closed_by_x`: `True` nếu người dùng vừa bấm nút `[X]` trên thanh tiêu đề.
        """
        if not self.enabled or self._state == "HIDDEN":
            return 0xFF, False

        first_show = not self._window_created
        if self._needs_layout or first_show:
            self._apply_layout()

        # Ở chế độ MINI_PIP, thu nhỏ khung hình bằng INTER_AREA để nét chữ mượt và nhẹ GPU/GDI
        display_frame = frame
        if self._state == "MINI_PIP" and (
            frame.shape[1] != self.pip_width or frame.shape[0] != self.pip_height
        ):
            display_frame = cv2.resize(
                frame, (self.pip_width, self.pip_height), interpolation=cv2.INTER_AREA
            )

        cv2.imshow(self.title, display_frame)
        if first_show and self._state == "MINI_PIP":
            # Áp lại vị trí/topmost sau lần imshow đầu tiên để một số bản Windows nhận đúng
            self._apply_layout()

        key = cv2.waitKey(1) & 0xFF
        closed_by_x = False
        try:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self._window_created = False
                closed_by_x = True
        except cv2.error:
            self._window_created = False
            closed_by_x = True

        return key, closed_by_x

    def close(self) -> None:
        """Giải phóng hoàn toàn cửa sổ khi thoát ứng dụng."""
        self._destroy_cv_window()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


# ===========================================================================
# Biểu tượng Khay hệ thống Windows 11 (System Tray qua Win32 ctypes thuần)
# ===========================================================================
if sys.platform == "win32":
    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(
        LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )

    class GUID(ctypes.Structure):
        """Cấu trúc GUID chuẩn Win32."""

        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class WNDCLASSW(ctypes.Structure):
        """Cấu trúc đăng ký lớp cửa sổ Win32 Unicode."""

        _fields_ = [
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
        ]

    class NOTIFYICONDATAW(ctypes.Structure):
        """Cấu trúc dữ liệu biểu tượng khay hệ thống Windows Vista/10/11 (976 bytes x64)."""

        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", wintypes.HICON),
            ("szTip", wintypes.WCHAR * 128),
            ("dwState", wintypes.DWORD),
            ("dwStateMask", wintypes.DWORD),
            ("szInfo", wintypes.WCHAR * 256),
            ("uVersion", wintypes.UINT),
            ("szInfoTitle", wintypes.WCHAR * 64),
            ("dwInfoFlags", wintypes.DWORD),
            ("guidItem", GUID),
            ("hBalloonIcon", wintypes.HICON),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        """Header DIB 32-bit dùng để tạo icon màu trạng thái động."""

        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class ICONINFO(ctypes.Structure):
        """Cấu trúc mô tả icon GDI."""

        _fields_ = [
            ("fIcon", wintypes.BOOL),
            ("xHotspot", wintypes.DWORD),
            ("yHotspot", wintypes.DWORD),
            ("hbmMask", wintypes.HBITMAP),
            ("hbmColor", wintypes.HBITMAP),
        ]

    def _configure_win32_apis() -> None:
        """Khai báo đầy đủ kiểu dữ liệu 64-bit cho các hàm Win32 API (tránh OverflowError trên x64)."""
        u32 = ctypes.windll.user32
        g32 = ctypes.windll.gdi32
        s32 = ctypes.windll.shell32
        k32 = ctypes.windll.kernel32

        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HINSTANCE

        g32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(BITMAPINFOHEADER),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        g32.CreateDIBSection.restype = wintypes.HBITMAP
        g32.CreateBitmap.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.c_void_p,
        ]
        g32.CreateBitmap.restype = wintypes.HBITMAP
        g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        g32.DeleteObject.restype = wintypes.BOOL

        u32.GetDC.argtypes = [wintypes.HWND]
        u32.GetDC.restype = wintypes.HDC
        u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        u32.ReleaseDC.restype = ctypes.c_int
        u32.LoadIconW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR]
        u32.LoadIconW.restype = wintypes.HICON
        u32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
        u32.CreateIconIndirect.restype = wintypes.HICON
        u32.DestroyIcon.argtypes = [wintypes.HICON]
        u32.DestroyIcon.restype = wintypes.BOOL

        u32.CreatePopupMenu.argtypes = []
        u32.CreatePopupMenu.restype = wintypes.HMENU
        u32.AppendMenuW.argtypes = [
            wintypes.HMENU,
            wintypes.UINT,
            ctypes.c_size_t,
            wintypes.LPCWSTR,
        ]
        u32.AppendMenuW.restype = wintypes.BOOL
        u32.TrackPopupMenu.argtypes = [
            wintypes.HMENU,
            wintypes.UINT,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            ctypes.c_void_p,
        ]
        u32.TrackPopupMenu.restype = wintypes.BOOL
        u32.DestroyMenu.argtypes = [wintypes.HMENU]
        u32.DestroyMenu.restype = wintypes.BOOL
        u32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        u32.GetCursorPos.restype = wintypes.BOOL
        u32.SetForegroundWindow.argtypes = [wintypes.HWND]
        u32.SetForegroundWindow.restype = wintypes.BOOL

        u32.DefWindowProcW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        u32.DefWindowProcW.restype = LRESULT
        u32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        u32.RegisterClassW.restype = wintypes.ATOM
        u32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        u32.UnregisterClassW.restype = wintypes.BOOL
        u32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            wintypes.LPVOID,
        ]
        u32.CreateWindowExW.restype = wintypes.HWND
        u32.PostMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        u32.PostMessageW.restype = wintypes.BOOL
        u32.DestroyWindow.argtypes = [wintypes.HWND]
        u32.DestroyWindow.restype = wintypes.BOOL
        u32.PostQuitMessage.argtypes = [ctypes.c_int]
        u32.PostQuitMessage.restype = None
        u32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        u32.GetMessageW.restype = wintypes.BOOL
        u32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        u32.TranslateMessage.restype = wintypes.BOOL
        u32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        u32.DispatchMessageW.restype = LRESULT

        s32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
        s32.Shell_NotifyIconW.restype = wintypes.BOOL

    _configure_win32_apis()


# Hằng số thông điệp và cờ Win32
WM_DESTROY: int = 0x0002
WM_CLOSE: int = 0x0010
WM_COMMAND: int = 0x0111
WM_USER: int = 0x0400
WM_TRAYICON: int = WM_USER + 20
WM_LBUTTONDBLCLK: int = 0x0203
WM_RBUTTONUP: int = 0x0205
WM_CONTEXTMENU: int = 0x007B

NIM_ADD: int = 0x00000000
NIM_MODIFY: int = 0x00000001
NIM_DELETE: int = 0x00000002
NIF_MESSAGE: int = 0x00000001
NIF_ICON: int = 0x00000002
NIF_TIP: int = 0x00000004

MF_STRING: int = 0x00000000
MF_SEPARATOR: int = 0x00000800
MF_CHECKED: int = 0x00000008
TPM_LEFTALIGN: int = 0x0000
TPM_BOTTOMALIGN: int = 0x0020
TPM_RIGHTBUTTON: int = 0x0002
IDI_APPLICATION: int = 32512

# Mã định danh mục menu ngữ cảnh
IDM_TOGGLE_WINDOW: int = 1001
IDM_TOGGLE_PIP: int = 1002
IDM_TOGGLE_SLEEP: int = 1003
IDM_TOGGLE_PAUSE: int = 1004
IDM_EXIT: int = 1099
IDM_MODE_BASE: int = 1100


class SystemTrayIcon:
    """Quản lý biểu tượng System Tray chạy trên luồng nền riêng (Windows 11).

    Giao tiếp với vòng lặp chính hoàn toàn bất đồng bộ thông qua hàng đợi lệnh,
    không gây bất kỳ độ trễ nào lên tốc độ xử lý khung hình camera.
    """

    def __init__(self, enabled: bool = True) -> None:
        """Khởi tạo bộ điều khiển System Tray.

        Args:
            enabled: Cho phép bật System Tray hay không (tự tắt nếu không phải Windows).
        """
        self._enabled: bool = bool(enabled) and (sys.platform == "win32")
        self._commands: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._snapshot = TraySnapshot()
        self._last_applied_key: Tuple[str, bool, bool, str] = ("", False, False, "")

        self._hwnd: Optional[int] = None
        self._icons: Dict[str, int] = {}
        self._nid: Any = None
        self._wndproc_ref: Any = None  # Giữ tham chiếu tránh bị GC thu hồi
        self._ready = threading.Event()
        self._active: bool = False
        self._thread: Optional[threading.Thread] = None

        if self._enabled:
            self._thread = threading.Thread(target=self._run_loop, name="TrayThread", daemon=True)
            self._thread.start()
            self._ready.wait(timeout=1.5)

    @property
    def is_active(self) -> bool:
        """Biểu tượng System Tray đã đăng ký thành công với Windows Explorer hay chưa."""
        return self._active

    def pop_commands(self) -> List[str]:
        """Lấy toàn bộ các lệnh người dùng vừa chọn trên System Tray (không chặn).

        Returns:
            Danh sách chuỗi mã lệnh theo thứ tự nhấn.
        """
        items: List[str] = []
        while True:
            try:
                items.append(self._commands.get_nowait())
            except queue.Empty:
                break
        return items

    def update_status(self, snapshot: TraySnapshot) -> None:
        """Cập nhật trạng thái để đổi màu icon và nội dung chú thích trên khay hệ thống.

        Chỉ gọi API hệ điều hành khi trạng thái thực sự thay đổi nhằm tiết kiệm CPU.

        Args:
            snapshot: Đối tượng `TraySnapshot` mô tả trạng thái hiện tại.
        """
        key = (snapshot.mode, snapshot.sleeping, snapshot.paused, snapshot.window_state)
        with self._lock:
            self._snapshot = snapshot
            if not self._active or key == self._last_applied_key:
                return
            self._last_applied_key = key

        self._refresh_tray_icon(snapshot)

    def stop(self) -> None:
        """Gỡ biểu tượng khỏi khay hệ thống và kết thúc luồng thông điệp Win32."""
        if not self._enabled or self._thread is None:
            return
        hwnd = self._hwnd
        if hwnd:
            ctypes.windll.user32.PostMessageW(wintypes.HWND(hwnd), WM_CLOSE, 0, 0)
        self._thread.join(timeout=1.5)
        self._thread = None
        self._active = False

    # ------------------------------------------------------------------
    # Chi tiết cài đặt Win32 GDI & Shell32 ở luồng nền
    # ------------------------------------------------------------------
    @staticmethod
    def _create_badge_icon(bgr: Tuple[int, int, int]) -> int:
        """Tạo icon tròn 32x32 ARGB có viền trắng nổi bật trên cả nền sáng/tối Windows 11.

        Args:
            bgr: Màu tâm biểu tượng `(B, G, R)`.

        Returns:
            Handle `HICON` (hoặc icon mặc định của hệ thống nếu GDI thất bại).
        """
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        size = 32
        # Vẽ mặt nạ tròn khử răng cưa nhẹ bằng numpy
        yy, xx = np.ogrid[:size, :size]
        dist = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)
        bgra = np.zeros((size, size, 4), dtype=np.uint8)

        outer = dist <= 14.0
        inner = dist <= 11.0
        core = dist <= 4.5

        # Viền ngoài tối nhẹ + vòng trắng + nền màu trạng thái + chấm tâm trắng
        bgra[outer] = (245, 245, 245, 255)
        bgra[inner] = (bgr[0], bgr[1], bgr[2], 255)
        bgra[core] = (255, 255, 255, 255)

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = size
        bmi.biHeight = -size  # Top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB

        bits = ctypes.c_void_p()
        hdc = user32.GetDC(None)
        hbm_color = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        user32.ReleaseDC(None, hdc)
        if not hbm_color or not bits.value:
            return int(user32.LoadIconW(None, ctypes.cast(IDI_APPLICATION, wintypes.LPCWSTR)))

        raw = bgra.tobytes()
        ctypes.memmove(bits.value, raw, len(raw))
        hbm_mask = gdi32.CreateBitmap(size, size, 1, 1, None)

        icon_info = ICONINFO(True, 0, 0, hbm_mask, hbm_color)
        hicon = user32.CreateIconIndirect(ctypes.byref(icon_info))

        gdi32.DeleteObject(hbm_color)
        if hbm_mask:
            gdi32.DeleteObject(hbm_mask)

        if not hicon:
            return int(user32.LoadIconW(None, ctypes.cast(IDI_APPLICATION, wintypes.LPCWSTR)))
        return int(hicon)

    def _pick_icon_and_tip(self, snap: TraySnapshot) -> Tuple[int, str]:
        """Chọn handle icon và chuỗi chú thích tiếng Việt tương ứng với `snap`."""
        if snap.paused:
            icon = self._icons.get("paused", self._icons["active"])
            state_txt = "TAM DUNG (Paused)"
        elif snap.sleeping:
            icon = self._icons.get("sleeping", self._icons["active"])
            state_txt = "KHOA CHONG BAM NHAM (Sleep)"
        else:
            icon = self._icons["active"]
            state_txt = "DANG DIEU KHIEN"
        tip = f"HandGestureAssistant | {snap.mode} - {state_txt}"
        return icon, tip[:127]

    def _refresh_tray_icon(self, snap: TraySnapshot) -> None:
        """Gửi lệnh `NIM_MODIFY` cập nhật icon và tooltip trên System Tray."""
        if not self._active or self._nid is None:
            return
        icon, tip = self._pick_icon_and_tip(snap)
        self._nid.hIcon = wintypes.HICON(icon)
        self._nid.szTip = tip
        ctypes.windll.shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(self._nid))

    def _show_context_menu(self, hwnd: int) -> None:
        """Hiển thị menu ngữ cảnh tiếng Việt khi người dùng nhấp chuột phải vào icon Tray."""
        user32 = ctypes.windll.user32
        with self._lock:
            snap = self._snapshot

        hmenu = user32.CreatePopupMenu()
        if not hmenu:
            return

        user32.AppendMenuW.argtypes = [
            wintypes.HMENU,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.LPCWSTR,
        ]

        vis_label = "Ẩn cửa sổ Camera xuống khay" if snap.window_state != "HIDDEN" else "Hiện cửa sổ Camera"
        user32.AppendMenuW(hmenu, MF_STRING, IDM_TOGGLE_WINDOW, vis_label)

        pip_flags = MF_STRING | (MF_CHECKED if snap.window_state == "MINI_PIP" else 0)
        user32.AppendMenuW(hmenu, pip_flags, IDM_TOGGLE_PIP, "Chế độ Mini PiP nổi góc màn hình (v)")

        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)

        sleep_label = (
            "Đánh thức điều khiển ngay (l)"
            if snap.sleeping
            else "Khóa chống bấm nhầm - Sleep (l)"
        )
        sleep_flags = MF_STRING | (MF_CHECKED if snap.sleeping else 0)
        user32.AppendMenuW(hmenu, sleep_flags, IDM_TOGGLE_SLEEP, sleep_label)

        pause_flags = MF_STRING | (MF_CHECKED if snap.paused else 0)
        user32.AppendMenuW(hmenu, pause_flags, IDM_TOGGLE_PAUSE, "Tạm dừng Camera (p)")

        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)

        for idx, mode_name in enumerate(snap.modes):
            m_flags = MF_STRING | (MF_CHECKED if snap.mode == mode_name else 0)
            user32.AppendMenuW(
                hmenu, m_flags, IDM_MODE_BASE + idx, f"Chế độ: {mode_name} ({idx + 1})"
            )

        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
        user32.AppendMenuW(hmenu, MF_STRING, IDM_EXIT, "Thoát ứng dụng (q)")

        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        user32.SetForegroundWindow(wintypes.HWND(hwnd))
        user32.TrackPopupMenu(
            hmenu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON,
            pt.x,
            pt.y,
            0,
            wintypes.HWND(hwnd),
            None,
        )
        user32.PostMessageW(wintypes.HWND(hwnd), 0, 0, 0)
        user32.DestroyMenu(hmenu)

    def _run_loop(self) -> None:
        """Luồng nền khởi tạo cửa sổ ẩn, đăng ký System Tray và chạy vòng lặp thông điệp."""
        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32
        kernel32 = ctypes.windll.kernel32

        def _wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_TRAYICON:
                event = lparam & 0xFFFF
                if event == WM_LBUTTONDBLCLK:
                    self._commands.put("TOGGLE_WINDOW")
                elif event in (WM_RBUTTONUP, WM_CONTEXTMENU):
                    self._show_context_menu(hwnd)
                return 0
            if msg == WM_COMMAND:
                cmd_id = wparam & 0xFFFF
                if cmd_id == IDM_TOGGLE_WINDOW:
                    self._commands.put("TOGGLE_WINDOW")
                elif cmd_id == IDM_TOGGLE_PIP:
                    self._commands.put("TOGGLE_PIP")
                elif cmd_id == IDM_TOGGLE_SLEEP:
                    self._commands.put("TOGGLE_SLEEP")
                elif cmd_id == IDM_TOGGLE_PAUSE:
                    self._commands.put("TOGGLE_PAUSE")
                elif cmd_id == IDM_EXIT:
                    self._commands.put("EXIT")
                elif IDM_MODE_BASE <= cmd_id < IDM_MODE_BASE + 20:
                    with self._lock:
                        modes = self._snapshot.modes
                    idx = cmd_id - IDM_MODE_BASE
                    if 0 <= idx < len(modes):
                        self._commands.put(f"MODE:{modes[idx]}")
                return 0
            if msg == WM_CLOSE:
                user32.DestroyWindow(wintypes.HWND(hwnd))
                return 0
            if msg == WM_DESTROY:
                if self._active and self._nid is not None:
                    shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
                    self._active = False
                user32.PostQuitMessage(0)
                return 0
            return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

        self._wndproc_ref = WNDPROC(_wnd_proc)
        hinst = kernel32.GetModuleHandleW(None)
        class_name = f"HGA_TrayWnd_{threading.get_ident()}"

        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = class_name
        user32.RegisterClassW(ctypes.byref(wc))

        hwnd = user32.CreateWindowExW(
            0, class_name, "HandGestureAssistantTray", 0, 0, 0, 0, 0, None, None, hinst, None
        )
        if not hwnd:
            self._ready.set()
            return

        self._hwnd = int(hwnd)
        self._icons = {
            "active": self._create_badge_icon((128, 255, 0)),    # Xanh ngọc
            "sleeping": self._create_badge_icon((0, 165, 255)),  # Vàng cam
            "paused": self._create_badge_icon((80, 80, 220)),    # Đỏ dịu
        }

        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = WM_TRAYICON
        with self._lock:
            icon, tip = self._pick_icon_and_tip(self._snapshot)
        nid.hIcon = wintypes.HICON(icon)
        nid.szTip = tip
        self._nid = nid

        self._active = bool(shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(self._nid)))
        self._ready.set()

        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        for hicon in set(self._icons.values()):
            if hicon:
                user32.DestroyIcon(wintypes.HICON(hicon))
        self._icons.clear()
        user32.UnregisterClassW(class_name, hinst)
