"""Lightweight stdlib-only cursor feedback: startup loading ring and dictation mic cursor."""
from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import math
import sys
import threading
import time

_BASE_SIZE = 56
_BASE_RADIUS = 22.0
_BASE_HALF_STROKE = 2.4
_BASE_OFFSET_X = 4.0
_BASE_OFFSET_Y = 7.0
_ARC_SPAN = math.radians(240.0)
_TWO_PI = math.tau

# Gradient stops: Pilot cyan (#38BDF8) -> indigo (#6366F1), success green (#22C55E).
_CYAN = (56, 189, 248)
_INDIGO = (99, 102, 241)
_GREEN = (34, 197, 94)

_WS_POPUP = 0x80000000
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_ULW_ALPHA = 0x00000002
_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_SW_SHOWNA = 8
_BI_RGB = 0
_DIB_RGB_COLORS = 0
_PM_REMOVE = 0x0001
_SM_CXCURSOR = 13
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_SPI_SETCURSORS = 0x0057

_SYSTEM_CURSOR_ROLES = (
    32512,  # OCR_NORMAL (arrow)
    32513,  # OCR_IBEAM (text cursor)
    32514,  # OCR_WAIT
    32515,  # OCR_CROSS
    32516,  # OCR_UP
    32642,  # OCR_SIZENWSE
    32643,  # OCR_SIZENESW
    32644,  # OCR_SIZEWE
    32645,  # OCR_SIZENS
    32646,  # OCR_SIZEALL
    32648,  # OCR_NO
    32649,  # OCR_HAND
    32650,  # OCR_APPSTARTING
)


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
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


class _RGBQUAD(ctypes.Structure):
    _fields_ = [
        ("rgbBlue", ctypes.c_ubyte),
        ("rgbGreen", ctypes.c_ubyte),
        ("rgbRed", ctypes.c_ubyte),
        ("rgbReserved", ctypes.c_ubyte),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", _RGBQUAD * 1),
    ]


class _BITMAPINFO_1BPP(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", _RGBQUAD * 2),
    ]


class _ICONINFO(ctypes.Structure):
    _fields_ = [
        ("fIcon", wintypes.BOOL),
        ("xHotspot", wintypes.DWORD),
        ("yHotspot", wintypes.DWORD),
        ("hbmMask", wintypes.HBITMAP),
        ("hbmColor", wintypes.HBITMAP),
    ]


_WNDPROC = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


def _win_user32():
    return ctypes.WinDLL("user32", use_last_error=True)


def _win_gdi32():
    return ctypes.WinDLL("gdi32", use_last_error=True)


def _win_kernel32():
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _ring_geometry(dpi: float) -> tuple[int, float, float, int, int]:
    """Return (size, radius, half_stroke, anchor_dx, anchor_dy) scaled to DPI."""
    scale = max(0.75, min(4.0, float(dpi) / 96.0)) if dpi else 1.0
    size = max(40, int(round(_BASE_SIZE * scale)))
    radius = _BASE_RADIUS * scale
    half_stroke = _BASE_HALF_STROKE * scale
    anchor_dx = -size // 2 + int(round(_BASE_OFFSET_X * scale))
    anchor_dy = -size // 2 + int(round(_BASE_OFFSET_Y * scale))
    return size, radius, half_stroke, anchor_dx, anchor_dy


def _precompute_ring_pixels(size: int, radius: float, half_stroke: float):
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    pixels = []
    for y in range(size):
        dy = y - cy
        for x in range(size):
            dx = x - cx
            dist = math.hypot(dx, dy)
            edge = abs(dist - radius)
            if edge <= half_stroke + 1.0:
                cov = max(0.0, min(1.0, (half_stroke + 0.5 - edge)))
                angle = math.atan2(dy, dx) % _TWO_PI
                pixels.append((y * size + x, cov, angle))
    return pixels


def _clamp_to_virtual_screen(user32, x: int, y: int, size: int) -> tuple[int, int]:
    vx = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)) or 1920
    vh = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)) or 1080
    cx = max(vx, min(vx + vw - size, x))
    cy = max(vy, min(vy + vh - size, y))
    return cx, cy


def _render_frame(buf: bytearray, size: int, ring_pixels, angle: float, alpha_scale: float, green_mix: float):
    buf[:] = b"\x00" * (size * size * 4)
    head = angle % _TWO_PI
    for idx, cov, p_ang in ring_pixels:
        behind = (head - p_ang) % _TWO_PI
        if behind <= _ARC_SPAN:
            t = 1.0 - (behind / _ARC_SPAN)
            r = _CYAN[0] + (_INDIGO[0] - _CYAN[0]) * (1.0 - t)
            g = _CYAN[1] + (_INDIGO[1] - _CYAN[1]) * (1.0 - t)
            b = _CYAN[2] + (_INDIGO[2] - _CYAN[2]) * (1.0 - t)
            if green_mix > 0.0:
                r = r + (_GREEN[0] - r) * green_mix
                g = g + (_GREEN[1] - g) * green_mix
                b = b + (_GREEN[2] - b) * green_mix
            a = cov * (0.22 + 0.78 * (t ** 1.35)) * alpha_scale
        else:
            r, g, b = (_GREEN if green_mix > 0.3 else _CYAN)
            a = cov * (0.16 + 0.55 * green_mix) * alpha_scale
        if a <= 0.002:
            continue
        ai = max(0, min(255, int(a * 255.0 + 0.5)))
        bi = max(0, min(ai, int(b * a + 0.5)))
        gi = max(0, min(ai, int(g * a + 0.5)))
        ri = max(0, min(ai, int(r * a + 0.5)))
        off = idx * 4
        buf[off] = bi
        buf[off + 1] = gi
        buf[off + 2] = ri
        buf[off + 3] = ai


class CursorRing:
    """Click-through spinning gradient circle centered around the cursor during startup."""

    def __init__(self):
        self._lock = threading.Lock()
        self._started = False
        self._stopped = False
        self._fade_ok: bool | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if sys.platform != "win32":
            return
        with self._lock:
            if self._started or self._stopped:
                return
            self._started = True
            self._thread = threading.Thread(target=self._run, daemon=True, name="startup-ring")
            self._thread.start()

    def stop(self, ok: bool = True):
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self._fade_ok = bool(ok)
            thread = self._thread
        self._stop_event.set()
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout=0.5)
            except Exception:  # noqa: BLE001
                pass

    def _run(self):
        user32 = None
        gdi32 = None
        hwnd = None
        screen_dc = None
        mem_dc = None
        hbitmap = None
        old_bmp = None
        cls_name = f"PilotStartupRing_{id(self):x}_{time.monotonic_ns():x}"
        hinst = None
        registered = False
        wndproc_ref = None
        try:
            user32 = _win_user32()
            gdi32 = _win_gdi32()
            kernel32 = _win_kernel32()

            dpi = 96.0
            try:
                if hasattr(user32, "GetDpiForSystem"):
                    dpi = float(user32.GetDpiForSystem() or 96)
            except Exception:  # noqa: BLE001
                dpi = 96.0
            size, radius, half_stroke, anchor_dx, anchor_dy = _ring_geometry(dpi)
            ring_pixels = _precompute_ring_pixels(size, radius, half_stroke)

            kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
            kernel32.GetModuleHandleW.restype = wintypes.HMODULE
            user32.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
            user32.DefWindowProcW.restype = ctypes.c_ssize_t
            user32.RegisterClassExW.argtypes = (ctypes.POINTER(_WNDCLASSEXW),)
            user32.RegisterClassExW.restype = wintypes.ATOM
            user32.UnregisterClassW.argtypes = (wintypes.LPCWSTR, wintypes.HINSTANCE)
            user32.CreateWindowExW.argtypes = (
                wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
            )
            user32.CreateWindowExW.restype = wintypes.HWND
            user32.DestroyWindow.argtypes = (wintypes.HWND,)
            user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
            user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
            user32.GetDC.argtypes = (wintypes.HWND,)
            user32.GetDC.restype = wintypes.HDC
            user32.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
            user32.UpdateLayeredWindow.argtypes = (
                wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE),
                wintypes.HDC, ctypes.POINTER(wintypes.POINT), wintypes.COLORREF,
                ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
            )
            user32.UpdateLayeredWindow.restype = wintypes.BOOL
            user32.PeekMessageW.argtypes = (
                ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT
            )
            user32.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
            user32.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)

            gdi32.CreateCompatibleDC.argtypes = (wintypes.HDC,)
            gdi32.CreateCompatibleDC.restype = wintypes.HDC
            gdi32.DeleteDC.argtypes = (wintypes.HDC,)
            gdi32.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
            gdi32.SelectObject.restype = wintypes.HGDIOBJ
            gdi32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
            gdi32.CreateDIBSection.argtypes = (
                wintypes.HDC, ctypes.POINTER(_BITMAPINFO), wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
            )
            gdi32.CreateDIBSection.restype = wintypes.HBITMAP

            hinst = kernel32.GetModuleHandleW(None)
            wndproc_ref = _WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = wndproc_ref
            wc.hInstance = hinst
            wc.lpszClassName = cls_name
            if not user32.RegisterClassExW(ctypes.byref(wc)):
                return
            registered = True

            pt = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            px, py = _clamp_to_virtual_screen(user32, pt.x + anchor_dx, pt.y + anchor_dy, size)

            ex_style = (
                _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOPMOST
                | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
            )
            hwnd = user32.CreateWindowExW(
                ex_style, cls_name, "PilotStarting", _WS_POPUP,
                px, py, size, size, None, None, hinst, None,
            )
            if not hwnd:
                return

            screen_dc = user32.GetDC(None)
            if not screen_dc:
                return
            mem_dc = gdi32.CreateCompatibleDC(screen_dc)
            if not mem_dc:
                return

            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = size
            bmi.bmiHeader.biHeight = -size  # top-down
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = _BI_RGB
            bits_ptr = ctypes.c_void_p()
            hbitmap = gdi32.CreateDIBSection(
                mem_dc, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0
            )
            if not hbitmap or not bits_ptr.value:
                return
            old_bmp = gdi32.SelectObject(mem_dc, hbitmap)

            nbytes = size * size * 4
            buf = bytearray(nbytes)
            src_pt = wintypes.POINT(0, 0)
            size_s = wintypes.SIZE(size, size)
            blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
            msg = wintypes.MSG()
            angle = 0.0
            fade_start: float | None = None
            fade_dur = 0.16
            t_prev = time.perf_counter()

            user32.ShowWindow(hwnd, _SW_SHOWNA)
            while True:
                while user32.PeekMessageW(ctypes.byref(msg), hwnd, 0, 0, _PM_REMOVE):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))

                now = time.perf_counter()
                dt = min(0.05, max(0.0, now - t_prev))
                t_prev = now
                angle = (angle + dt * 5.8) % _TWO_PI

                alpha_scale = 1.0
                green_mix = 0.0
                if self._stop_event.is_set():
                    if not self._fade_ok:
                        break
                    if fade_start is None:
                        fade_start = now
                    prog = (now - fade_start) / fade_dur
                    if prog >= 1.0:
                        break
                    alpha_scale = 1.0 - prog
                    green_mix = min(1.0, prog * 2.5)

                user32.GetCursorPos(ctypes.byref(pt))
                px, py = _clamp_to_virtual_screen(user32, pt.x + anchor_dx, pt.y + anchor_dy, size)
                dst_pt = wintypes.POINT(px, py)
                _render_frame(buf, size, ring_pixels, angle, alpha_scale, green_mix)
                ctypes.memmove(bits_ptr.value, (ctypes.c_char * nbytes).from_buffer(buf), nbytes)
                user32.UpdateLayeredWindow(
                    hwnd, screen_dc, ctypes.byref(dst_pt), ctypes.byref(size_s),
                    mem_dc, ctypes.byref(src_pt), 0, ctypes.byref(blend), _ULW_ALPHA,
                )
                time.sleep(1.0 / 60.0)
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                if mem_dc and old_bmp and gdi32:
                    gdi32.SelectObject(mem_dc, old_bmp)
                if hbitmap and gdi32:
                    gdi32.DeleteObject(hbitmap)
                if mem_dc and gdi32:
                    gdi32.DeleteDC(mem_dc)
                if screen_dc and user32:
                    user32.ReleaseDC(None, screen_dc)
                if hwnd and user32:
                    user32.DestroyWindow(hwnd)
                if registered and user32 and hinst is not None:
                    user32.UnregisterClassW(cls_name, hinst)
            except Exception:  # noqa: BLE001
                pass


def _dist_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    vx, vy = x2 - x1, y2 - y1
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / denom))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def _mic_sdf_sample(u: float, v: float) -> tuple[float, float, float]:
    """Sample mic icon in normalized [0..1] coords -> (fg_dist, outline_dist, dot_dist).

    Negative distance = inside the shape.
    """
    # Capsule body (rounded vertical pill centered at x=0.47, y=0.22..0.49).
    d_capsule = _dist_segment(u, v, 0.47, 0.25, 0.47, 0.46) - 0.125
    # U-shaped cradle arc centered at (0.47, 0.46), radius 0.215, lower half only.
    if v >= 0.44:
        d_cradle = abs(math.hypot(u - 0.47, v - 0.46) - 0.215) - 0.038
    else:
        d_cradle = min(math.hypot(u - 0.255, v - 0.44), math.hypot(u - 0.685, v - 0.44)) - 0.038
    # Vertical stem and horizontal base bar.
    d_stem = _dist_segment(u, v, 0.47, 0.675, 0.47, 0.815) - 0.038
    d_base = _dist_segment(u, v, 0.31, 0.825, 0.63, 0.825) - 0.042
    d_fg = min(d_capsule, d_cradle, d_stem, d_base)
    # Dark outer halo for readability on light and dark backgrounds.
    d_outline = d_fg - 0.048
    # Red live indicator dot in the upper-right.
    d_dot = math.hypot(u - 0.78, v - 0.22) - 0.115
    return d_fg, d_outline, d_dot


def _render_mic_bitmap(size: int) -> tuple[bytearray, bytearray, int]:
    """Render premultiplied 32-bpp BGRA color buffer and 1-bpp AND mask buffer.

    Mask row stride is 4-byte aligned (`((size + 31) // 32) * 4`) as required by Win32 DIBs.
    """
    samples = 4
    sample_count = samples * samples
    color = bytearray(size * size * 4)
    mask_stride = ((size + 31) // 32) * 4
    mask = bytearray(mask_stride * size)
    # Fill mask with 1s (transparent) and clear bits where icon covers a pixel.
    for i in range(len(mask)):
        mask[i] = 0xFF

    for y in range(size):
        row_color = y * size * 4
        row_mask = y * mask_stride
        for x in range(size):
            r_sum = g_sum = b_sum = a_sum = 0.0
            for sy in range(samples):
                v = (y + (sy + 0.5) / samples) / size
                for sx in range(samples):
                    u = (x + (sx + 0.5) / samples) / size
                    d_fg, d_out, d_dot = _mic_sdf_sample(u, v)
                    if d_dot <= 0.0:
                        # Live red dot with bright inner core.
                        sr, sg, sb, sa = 239.0, 68.0, 68.0, 1.0
                    elif d_dot <= 0.04:
                        sr, sg, sb, sa = 15.0, 23.0, 42.0, 0.94
                    elif d_fg <= 0.0:
                        # Crisp white/cyan mic gradient from top to bottom.
                        t = max(0.0, min(1.0, (v - 0.14) / 0.72))
                        sr = 255.0 + (56.0 - 255.0) * (t * 0.55)
                        sg = 255.0 + (189.0 - 255.0) * (t * 0.45)
                        sb = 255.0 + (248.0 - 255.0) * (t * 0.25)
                        sa = 1.0
                    elif d_out <= 0.0:
                        # Dark slate outline for contrast on white or dark screens.
                        sr, sg, sb, sa = 15.0, 23.0, 42.0, 0.92
                    else:
                        continue
                    r_sum += sr * sa
                    g_sum += sg * sa
                    b_sum += sb * sa
                    a_sum += sa

            if a_sum <= 0.0:
                continue
            a = a_sum / sample_count
            ai = max(0, min(255, int(a * 255.0 + 0.5)))
            ri = max(0, min(ai, int((r_sum / sample_count) + 0.5)))
            gi = max(0, min(ai, int((g_sum / sample_count) + 0.5)))
            bi = max(0, min(ai, int((b_sum / sample_count) + 0.5)))
            off = row_color + x * 4
            color[off] = bi
            color[off + 1] = gi
            color[off + 2] = ri
            color[off + 3] = ai
            if ai >= 24:
                byte_idx = row_mask + (x >> 3)
                mask[byte_idx] &= ~(0x80 >> (x & 7)) & 0xFF
    return color, mask, mask_stride


def _create_mic_hcursor(size: int | None = None):
    """Create a Win32 HCURSOR for the mic icon. Caller must DestroyIcon() it."""
    if sys.platform != "win32":
        return None
    user32 = _win_user32()
    gdi32 = _win_gdi32()
    if size is None:
        raw_sz = int(user32.GetSystemMetrics(_SM_CXCURSOR) or 32)
        size = max(32, min(64, raw_sz))
    color_buf, mask_buf, mask_stride = _render_mic_bitmap(size)

    color_bmp = None
    mask_bmp = None
    try:
        gdi32.CreateDIBSection.argtypes = (
            wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
        )
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
        user32.CreateIconIndirect.argtypes = (ctypes.POINTER(_ICONINFO),)
        user32.CreateIconIndirect.restype = wintypes.HICON

        cbmi = _BITMAPINFO()
        cbmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        cbmi.bmiHeader.biWidth = size
        cbmi.bmiHeader.biHeight = -size  # top-down
        cbmi.bmiHeader.biPlanes = 1
        cbmi.bmiHeader.biBitCount = 32
        cbmi.bmiHeader.biCompression = _BI_RGB
        cbits = ctypes.c_void_p()
        color_bmp = gdi32.CreateDIBSection(
            None, ctypes.byref(cbmi), _DIB_RGB_COLORS, ctypes.byref(cbits), None, 0
        )
        if not color_bmp or not cbits.value:
            return None
        ctypes.memmove(cbits.value, (ctypes.c_char * len(color_buf)).from_buffer(color_buf), len(color_buf))

        mbmi = _BITMAPINFO_1BPP()
        mbmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        mbmi.bmiHeader.biWidth = size
        mbmi.bmiHeader.biHeight = -size  # top-down
        mbmi.bmiHeader.biPlanes = 1
        mbmi.bmiHeader.biBitCount = 1
        mbmi.bmiHeader.biCompression = _BI_RGB
        mbmi.bmiHeader.biSizeImage = mask_stride * size
        mbmi.bmiColors[0] = _RGBQUAD(0, 0, 0, 0)
        mbmi.bmiColors[1] = _RGBQUAD(255, 255, 255, 0)
        mbits = ctypes.c_void_p()
        mask_bmp = gdi32.CreateDIBSection(
            None, ctypes.byref(mbmi), _DIB_RGB_COLORS, ctypes.byref(mbits), None, 0
        )
        if not mask_bmp or not mbits.value:
            return None
        ctypes.memmove(mbits.value, (ctypes.c_char * len(mask_buf)).from_buffer(mask_buf), len(mask_buf))

        info = _ICONINFO(
            fIcon=False,
            xHotspot=size // 2,
            yHotspot=size // 2,
            hbmMask=mask_bmp,
            hbmColor=color_bmp,
        )
        return user32.CreateIconIndirect(ctypes.byref(info)) or None
    finally:
        if mask_bmp:
            gdi32.DeleteObject(mask_bmp)
        if color_bmp:
            gdi32.DeleteObject(color_bmp)


class MicCursor:
    """Temporarily replaces the Windows system cursor with a microphone icon during dictation."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._active = False
        self._atexit_registered = False

    def show(self) -> bool:
        if not self.enabled or sys.platform != "win32":
            return False
        with self._lock:
            if self._active:
                return True
            try:
                user32 = _win_user32()
                user32.CopyIcon.argtypes = (wintypes.HICON,)
                user32.CopyIcon.restype = wintypes.HICON
                user32.SetSystemCursor.argtypes = (wintypes.HICON, wintypes.DWORD)
                user32.SetSystemCursor.restype = wintypes.BOOL
                user32.DestroyIcon.argtypes = (wintypes.HICON,)
                user32.SystemParametersInfoW.argtypes = (
                    wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT
                )
                user32.SystemParametersInfoW.restype = wintypes.BOOL

                base = _create_mic_hcursor()
                if not base:
                    return False
                try:
                    for role in _SYSTEM_CURSOR_ROLES:
                        copy = user32.CopyIcon(base)
                        if not copy or not user32.SetSystemCursor(copy, role):
                            if copy:
                                user32.DestroyIcon(copy)
                            user32.SystemParametersInfoW(_SPI_SETCURSORS, 0, None, 0)
                            return False
                finally:
                    user32.DestroyIcon(base)

                self._active = True
                if not self._atexit_registered:
                    self._atexit_registered = True
                    atexit.register(self.restore)
                return True
            except Exception:  # noqa: BLE001
                return False

    def restore(self) -> bool:
        if sys.platform != "win32":
            return False
        with self._lock:
            if not self._active:
                return False
            self._active = False
            try:
                user32 = _win_user32()
                user32.SystemParametersInfoW.argtypes = (
                    wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT
                )
                user32.SystemParametersInfoW.restype = wintypes.BOOL
                return bool(user32.SystemParametersInfoW(_SPI_SETCURSORS, 0, None, 0))
            except Exception:  # noqa: BLE001
                return False
