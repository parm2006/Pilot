"""Lightweight stdlib-only cursor feedback: startup loading ring, Pilot logo cursor, and mic cursor."""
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

# Pilot metallic silver / graphite palette matching assets/pilot-logo.png.
_SILVER = (228, 228, 232)     # #E4E4E8
_CHARCOAL = (98, 98, 106)     # #62626A
_READY = (245, 245, 248)      # #F5F5F8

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

# Pointer roles replaced by the Pilot cursor-plane logo while actively tracking
# (leaves OCR_IBEAM and window resize cursors usable for editing and resizing).
_ACTIVE_CURSOR_ROLES = (
    32512,  # OCR_NORMAL (arrow)
    32649,  # OCR_HAND (link pointer)
    32650,  # OCR_APPSTARTING
    32514,  # OCR_WAIT
    32516,  # OCR_UP
)

# All standard cursor roles replaced by the microphone cursor during dictation.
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

# Exact two-facet cursor-plane polygon vertices matching assets/pilot-logo.png (fallback).
_PILOT_TIP = (269.0, 214.0)
_PILOT_CREASE_END = (710.0, 723.0)
_PILOT_LIT_POLY = (
    (269.0, 214.0), (710.0, 723.0), (713.0, 688.0), (804.0, 651.0),
    (777.0, 621.0), (681.0, 627.0), (583.0, 508.0), (714.0, 463.0), (719.0, 444.0),
)
_PILOT_SHADE_POLY = (
    (269.0, 214.0), (440.0, 687.0), (459.0, 685.0), (518.0, 564.0),
    (617.0, 682.0), (591.0, 768.0), (613.0, 808.0), (673.0, 722.0), (710.0, 723.0),
)

_BITMAP_CACHE: dict[tuple[str, int], tuple[bytearray, bytearray, int, int, int]] = {}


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


def _render_frame(buf: bytearray, size: int, ring_pixels, angle: float, alpha_scale: float, ready_mix: float):
    buf[:] = b"\x00" * (size * size * 4)
    head = angle % _TWO_PI
    for idx, cov, p_ang in ring_pixels:
        behind = (head - p_ang) % _TWO_PI
        if behind <= _ARC_SPAN:
            t = 1.0 - (behind / _ARC_SPAN)
            r = _SILVER[0] + (_CHARCOAL[0] - _SILVER[0]) * (1.0 - t)
            g = _SILVER[1] + (_CHARCOAL[1] - _SILVER[1]) * (1.0 - t)
            b = _SILVER[2] + (_CHARCOAL[2] - _SILVER[2]) * (1.0 - t)
            if ready_mix > 0.0:
                r = r + (_READY[0] - r) * ready_mix
                g = g + (_READY[1] - g) * ready_mix
                b = b + (_READY[2] - b) * ready_mix
            a = cov * (0.22 + 0.78 * (t ** 1.35)) * alpha_scale
        else:
            r, g, b = (_READY if ready_mix > 0.3 else _SILVER)
            a = cov * (0.16 + 0.55 * ready_mix) * alpha_scale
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
            fade_dur = 0.10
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
                ready_mix = 0.0
                if self._stop_event.is_set():
                    if not self._fade_ok:
                        break
                    if fade_start is None:
                        fade_start = now
                    prog = (now - fade_start) / fade_dur
                    if prog >= 1.0:
                        break
                    alpha_scale = 1.0 - prog
                    ready_mix = min(1.0, prog * 2.5)

                user32.GetCursorPos(ctypes.byref(pt))
                px, py = _clamp_to_virtual_screen(user32, pt.x + anchor_dx, pt.y + anchor_dy, size)
                dst_pt = wintypes.POINT(px, py)
                _render_frame(buf, size, ring_pixels, angle, alpha_scale, ready_mix)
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


def _point_in_poly(px: float, py: float, poly) -> bool:
    inside = False
    n = len(poly)
    x1, y1 = poly[-1]
    for i in range(n):
        x2, y2 = poly[i]
        if (y2 > py) != (y1 > py):
            if px < (x1 - x2) * (py - y2) / (y1 - y2) + x2:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def _poly_edge_dist(px: float, py: float, poly) -> float:
    best = 1e9
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        d = _dist_segment(px, py, x1, y1, x2, y2)
        if d < best:
            best = d
        x1, y1 = x2, y2
    return best


def _pilot_hotspot(size: int) -> tuple[int, int]:
    h = max(2, int(round(size * 0.05)))
    return h, h


def _lerp_rgb(c0, c1, t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, t))
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    )


def _pack_rgba_to_bgra_mask(rgba_img) -> tuple[bytearray, bytearray, int]:
    """Convert an RGBA PIL image into premultiplied 32-bpp BGRA + 4-byte-aligned 1-bpp AND mask."""
    import numpy as np

    arr = np.asarray(rgba_img, dtype=np.uint8)
    size = int(arr.shape[0])
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    pm_rgb = np.clip(rgb * alpha + 0.5, 0, 255).astype(np.uint8)
    bgra = np.empty((size, size, 4), dtype=np.uint8)
    bgra[:, :, 0] = pm_rgb[:, :, 2]
    bgra[:, :, 1] = pm_rgb[:, :, 1]
    bgra[:, :, 2] = pm_rgb[:, :, 0]
    bgra[:, :, 3] = arr[:, :, 3]

    mask_stride = ((size + 31) // 32) * 4
    mask_bits = (arr[:, :, 3] < 24).astype(np.uint8)  # 1 = transparent
    pad_cols = mask_stride * 8 - size
    if pad_cols > 0:
        mask_bits = np.pad(mask_bits, ((0, 0), (0, pad_cols)), constant_values=1)
    mask_bytes = np.packbits(mask_bits, axis=1, bitorder="big")
    return bytearray(bgra.tobytes()), bytearray(mask_bytes.tobytes()), mask_stride


def _render_pilot_bitmap_fast(size: int) -> tuple[bytearray, bytearray, int]:
    """Render the exact user-provided assets/pilot-logo.png directly onto the cursor canvas."""
    import numpy as np
    from PIL import Image
    from pilot_paths import logo_path

    lpath = logo_path()
    if lpath is None:
        raise FileNotFoundError("pilot-logo.png not found")
    with Image.open(lpath) as raw_logo:
        logo = raw_logo.convert("RGBA")
    raw_alpha = np.asarray(logo)[:, :, 3]
    ys_all, xs_all = np.where(raw_alpha > 24)
    if ys_all.size == 0:
        raise ValueError("pilot-logo.png is empty")
    bbox = (int(xs_all.min()), int(ys_all.min()), int(xs_all.max()) + 1, int(ys_all.max()) + 1)
    crop = logo.crop(bbox)
    cw, ch = crop.size
    hx, hy = _pilot_hotspot(size)

    # Locate the exact topmost-leftmost nose pixel inside the cropped mark.
    alpha = np.asarray(crop)[:, :, 3]
    ys, xs = np.where(alpha > 24)
    tip_idx = int(np.argmin(xs + ys))
    tip_x, tip_y = float(xs[tip_idx]), float(ys[tip_idx])

    pad = max(1.0, size * 0.04)
    avail_w = max(1.0, size - hx - pad)
    avail_h = max(1.0, size - hy - pad)
    scale = min(avail_w / max(1.0, cw - tip_x), avail_h / max(1.0, ch - tip_y))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    scaled = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    paste_x = max(0, min(size - nw, int(round(hx - tip_x * scale))))
    paste_y = max(0, min(size - nh, int(round(hy - tip_y * scale))))
    canvas.paste(scaled, (paste_x, paste_y), scaled)
    return _pack_rgba_to_bgra_mask(canvas)


def _render_mic_bitmap_fast(size: int) -> tuple[bytearray, bytearray, int]:
    import numpy as np
    from PIL import Image, ImageDraw

    ss = 4
    W = size * ss

    def draw_mic(draw, color, pad=0.0):
        # Capsule body
        cx = 0.47 * W
        rx = (0.125 + pad) * W
        draw.rounded_rectangle((cx - rx, (0.125 - pad) * W, cx + rx, (0.585 + pad) * W),
                               radius=rx, fill=color)
        # U-shaped cradle arc
        cr = 0.215 * W
        cw = max(2, int(round((0.076 + pad * 2.0) * W)))
        draw.arc((cx - cr - cw * 0.5, 0.46 * W - cr - cw * 0.5,
                  cx + cr + cw * 0.5, 0.46 * W + cr + cw * 0.5),
                 start=0, end=180, fill=color, width=cw)
        # Vertical stem
        sw = (0.038 + pad) * W
        draw.rectangle((cx - sw, 0.66 * W, cx + sw, (0.815 + pad) * W), fill=color)
        # Horizontal base bar
        bh = (0.042 + pad) * W
        draw.rounded_rectangle(((0.268 - pad) * W, 0.825 * W - bh,
                                (0.672 + pad) * W, 0.825 * W + bh),
                               radius=bh, fill=color)

    canvas = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    draw_mic(d, (24, 24, 27, 238), pad=0.048)

    fg_mask = Image.new("L", (W, W), 0)
    draw_mic(ImageDraw.Draw(fg_mask), 255, pad=0.0)
    yy = np.clip((np.linspace(0.0, 1.0, W, dtype=np.float32) - 0.14) / 0.72, 0.0, 1.0)[:, None]
    t1 = np.clip(yy / 0.55, 0.0, 1.0)
    t2 = np.clip((yy - 0.55) / 0.45, 0.0, 1.0)
    c0 = np.array([244, 244, 246], dtype=np.float32)
    c1 = np.array([161, 161, 170], dtype=np.float32)
    c2 = np.array([99, 99, 107], dtype=np.float32)
    row = np.where(yy < 0.55, c0 + (c1 - c0) * t1, c1 + (c2 - c1) * t2)
    grad = np.empty((W, W, 4), dtype=np.uint8)
    grad[:, :, :3] = np.clip(row, 0, 255).astype(np.uint8)[:, None, :]
    grad[:, :, 3] = 255
    canvas.paste(Image.fromarray(grad, "RGBA"), (0, 0), fg_mask)

    # Red live indicator dot with dark ring in upper-right.
    dx, dy = 0.78 * W, 0.22 * W
    dr_out = 0.155 * W
    dr_in = 0.115 * W
    d = ImageDraw.Draw(canvas)
    d.ellipse((dx - dr_out, dy - dr_out, dx + dr_out, dy + dr_out), fill=(24, 24, 27, 240))
    d.ellipse((dx - dr_in, dy - dr_in, dx + dr_in, dy + dr_in), fill=(239, 68, 68, 255))

    small = canvas.resize((size, size), Image.Resampling.LANCZOS)
    return _pack_rgba_to_bgra_mask(small)


def _render_pilot_bitmap(size: int) -> tuple[bytearray, bytearray, int]:
    """Render the Pilot cursor-plane SVG mark as premultiplied BGRA + 4-byte-aligned 1-bpp mask."""
    cache_key = ("pilot", int(size))
    cached = _BITMAP_CACHE.get(cache_key)
    if cached is not None:
        return cached[0], cached[1], cached[2]

    hx, hy = _pilot_hotspot(size)
    try:
        color, mask, mask_stride = _render_pilot_bitmap_fast(int(size))
        _BITMAP_CACHE[cache_key] = (color, mask, mask_stride, hx, hy)
        return color, mask, mask_stride
    except Exception:  # noqa: BLE001
        pass
    # Pure-Python fallback when Pillow/NumPy are unavailable.
    # Fit the SVG mark (span ~408 SVG units) cleanly inside the cursor box with room for outline.
    margin = max(2.0, size * 0.08)
    scale = (size - hx - margin) / 595.0
    outline_px = max(1.1, size * 0.032) / scale

    lit_grad_vec = (804.0 - _PILOT_TIP[0], 651.0 - _PILOT_TIP[1])
    lit_grad_len2 = lit_grad_vec[0] ** 2 + lit_grad_vec[1] ** 2
    shd_grad_vec = (440.0 - _PILOT_TIP[0], 808.0 - _PILOT_TIP[1])
    shd_grad_len2 = shd_grad_vec[0] ** 2 + shd_grad_vec[1] ** 2

    samples = 4
    sample_count = samples * samples
    color = bytearray(size * size * 4)
    mask_stride = ((size + 31) // 32) * 4
    mask = bytearray(b"\xFF" * (mask_stride * size))

    for y in range(size):
        row_color = y * size * 4
        row_mask = y * mask_stride
        for x in range(size):
            r_sum = g_sum = b_sum = a_sum = 0.0
            for sy in range(samples):
                svg_y = _PILOT_TIP[1] + ((y + (sy + 0.5) / samples) - hy) / scale
                for sx in range(samples):
                    svg_x = _PILOT_TIP[0] + ((x + (sx + 0.5) / samples) - hx) / scale
                    in_lit = _point_in_poly(svg_x, svg_y, _PILOT_LIT_POLY)
                    in_shd = (not in_lit) and _point_in_poly(svg_x, svg_y, _PILOT_SHADE_POLY)
                    if in_lit:
                        t = ((svg_x - _PILOT_TIP[0]) * lit_grad_vec[0]
                             + (svg_y - _PILOT_TIP[1]) * lit_grad_vec[1]) / lit_grad_len2
                        sr, sg, sb = _lerp_rgb((180, 180, 184), (118, 118, 122), t)
                        sa = 1.0
                    elif in_shd:
                        t = ((svg_x - _PILOT_TIP[0]) * shd_grad_vec[0]
                             + (svg_y - _PILOT_TIP[1]) * shd_grad_vec[1]) / shd_grad_len2
                        sr, sg, sb = _lerp_rgb((96, 96, 100), (74, 74, 78), t)
                        sa = 1.0
                    else:
                        d_out = min(
                            _poly_edge_dist(svg_x, svg_y, _PILOT_LIT_POLY),
                            _poly_edge_dist(svg_x, svg_y, _PILOT_SHADE_POLY),
                        )
                        if d_out <= outline_px:
                            sr, sg, sb, sa = 63.0, 63.0, 68.0, 0.94
                        else:
                            continue
                    if in_lit or in_shd:
                        d_crease = _dist_segment(
                            svg_x, svg_y, _PILOT_TIP[0], _PILOT_TIP[1],
                            _PILOT_CREASE_END[0], _PILOT_CREASE_END[1],
                        )
                        if d_crease <= 6.0:
                            mix = 0.35 * (1.0 - d_crease / 6.0)
                            sr, sg, sb = _lerp_rgb((sr, sg, sb), (200, 200, 204), mix)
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
                mask[row_mask + (x >> 3)] &= ~(0x80 >> (x & 7)) & 0xFF

    _BITMAP_CACHE[cache_key] = (color, mask, mask_stride, hx, hy)
    return color, mask, mask_stride


def _mic_sdf_sample(u: float, v: float) -> tuple[float, float, float]:
    """Sample mic icon in normalized [0..1] coords -> (fg_dist, outline_dist, dot_dist)."""
    d_capsule = _dist_segment(u, v, 0.47, 0.25, 0.47, 0.46) - 0.125
    if v >= 0.44:
        d_cradle = abs(math.hypot(u - 0.47, v - 0.46) - 0.215) - 0.038
    else:
        d_cradle = min(math.hypot(u - 0.255, v - 0.44), math.hypot(u - 0.685, v - 0.44)) - 0.038
    d_stem = _dist_segment(u, v, 0.47, 0.675, 0.47, 0.815) - 0.038
    d_base = _dist_segment(u, v, 0.31, 0.825, 0.63, 0.825) - 0.042
    d_fg = min(d_capsule, d_cradle, d_stem, d_base)
    d_outline = d_fg - 0.048
    d_dot = math.hypot(u - 0.78, v - 0.22) - 0.115
    return d_fg, d_outline, d_dot


def _render_mic_bitmap(size: int) -> tuple[bytearray, bytearray, int]:
    """Render premultiplied 32-bpp BGRA color buffer and 1-bpp AND mask buffer."""
    cache_key = ("mic", int(size))
    cached = _BITMAP_CACHE.get(cache_key)
    if cached is not None:
        return cached[0], cached[1], cached[2]

    try:
        color, mask, mask_stride = _render_mic_bitmap_fast(int(size))
        _BITMAP_CACHE[cache_key] = (color, mask, mask_stride, size // 2, size // 2)
        return color, mask, mask_stride
    except Exception:  # noqa: BLE001
        pass
    # Pure-Python fallback when Pillow/NumPy are unavailable.

    samples = 4
    sample_count = samples * samples
    color = bytearray(size * size * 4)
    mask_stride = ((size + 31) // 32) * 4
    mask = bytearray(b"\xFF" * (mask_stride * size))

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
                        sr, sg, sb, sa = 239.0, 68.0, 68.0, 1.0
                    elif d_dot <= 0.04:
                        sr, sg, sb, sa = 24.0, 24.0, 27.0, 0.94
                    elif d_fg <= 0.0:
                        t = max(0.0, min(1.0, (v - 0.14) / 0.72))
                        if t < 0.55:
                            sr, sg, sb = _lerp_rgb((244, 244, 246), (161, 161, 170), t / 0.55)
                        else:
                            sr, sg, sb = _lerp_rgb((161, 161, 170), (99, 99, 107), (t - 0.55) / 0.45)
                        sa = 1.0
                    elif d_out <= 0.0:
                        sr, sg, sb, sa = 24.0, 24.0, 27.0, 0.92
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
                mask[row_mask + (x >> 3)] &= ~(0x80 >> (x & 7)) & 0xFF

    _BITMAP_CACHE[cache_key] = (color, mask, mask_stride, size // 2, size // 2)
    return color, mask, mask_stride


def _build_hcursor_from_buffers(
    size: int, color_buf: bytearray, mask_buf: bytearray, mask_stride: int, hx: int, hy: int
):
    if sys.platform != "win32":
        return None
    user32 = _win_user32()
    gdi32 = _win_gdi32()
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
        cbmi.bmiHeader.biHeight = -size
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
        mbmi.bmiHeader.biHeight = -size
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

        info = _ICONINFO(fIcon=False, xHotspot=hx, yHotspot=hy, hbmMask=mask_bmp, hbmColor=color_bmp)
        return user32.CreateIconIndirect(ctypes.byref(info)) or None
    finally:
        if mask_bmp:
            gdi32.DeleteObject(mask_bmp)
        if color_bmp:
            gdi32.DeleteObject(color_bmp)


def _cursor_size() -> int:
    if sys.platform != "win32":
        return 32
    raw_sz = int(_win_user32().GetSystemMetrics(_SM_CXCURSOR) or 32)
    return max(32, min(64, raw_sz))


def _create_pilot_hcursor(size: int | None = None):
    if sys.platform != "win32":
        return None
    sz = _cursor_size() if size is None else int(size)
    color_buf, mask_buf, mask_stride = _render_pilot_bitmap(sz)
    hx, hy = _pilot_hotspot(sz)
    return _build_hcursor_from_buffers(sz, color_buf, mask_buf, mask_stride, hx, hy)


def _create_mic_hcursor(size: int | None = None):
    if sys.platform != "win32":
        return None
    sz = _cursor_size() if size is None else int(size)
    color_buf, mask_buf, mask_stride = _render_mic_bitmap(sz)
    return _build_hcursor_from_buffers(sz, color_buf, mask_buf, mask_stride, sz // 2, sz // 2)


def _apply_hcursor_roles(user32, base_cursor, roles) -> bool:
    for role in roles:
        copy = user32.CopyIcon(base_cursor)
        if not copy or not user32.SetSystemCursor(copy, role):
            if copy:
                user32.DestroyIcon(copy)
            user32.SystemParametersInfoW(_SPI_SETCURSORS, 0, None, 0)
            return False
    return True


def _prep_cursor_user32():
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
    return user32


class CursorTheme:
    """Manages Windows system cursor modes: 'normal', 'pilot' (logo pointer), and 'mic' (dictation)."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._mode = "normal"
        self._atexit_registered = False

    def set_mode(self, mode: str) -> bool:
        if mode not in ("normal", "pilot", "mic"):
            raise ValueError(f"unknown cursor mode {mode!r}")
        if not self.enabled or sys.platform != "win32":
            return False
        with self._lock:
            prev = self._mode
            if mode == prev:
                return True
            try:
                user32 = _prep_cursor_user32()
                if mode == "normal":
                    ok = bool(user32.SystemParametersInfoW(_SPI_SETCURSORS, 0, None, 0))
                    self._mode = "normal"
                    return ok
                # Restore OCR_IBEAM / resize cursors first when coming back from full-mic mode.
                if prev == "mic" and mode == "pilot":
                    user32.SystemParametersInfoW(_SPI_SETCURSORS, 0, None, 0)
                    self._mode = "normal"
                if mode == "pilot":
                    base = _create_pilot_hcursor()
                    roles = _ACTIVE_CURSOR_ROLES
                else:
                    base = _create_mic_hcursor()
                    roles = _SYSTEM_CURSOR_ROLES
                if not base:
                    return False
                try:
                    ok = _apply_hcursor_roles(user32, base, roles)
                finally:
                    user32.DestroyIcon(base)
                self._mode = mode if ok else "normal"
                if ok and not self._atexit_registered:
                    self._atexit_registered = True
                    atexit.register(self.restore)
                return ok
            except Exception:  # noqa: BLE001
                return False

    def restore(self) -> bool:
        return self.set_mode("normal")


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
                user32 = _prep_cursor_user32()
                base = _create_mic_hcursor()
                if not base:
                    return False
                try:
                    if not _apply_hcursor_roles(user32, base, _SYSTEM_CURSOR_ROLES):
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
