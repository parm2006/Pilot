"""Windows UI Automation click snapping to the nearest clickable element within a small radius."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys
import time
from typing import Callable, Optional


# Standard IUIAutomation ControlType IDs for clickable/interactive UI controls.
CLICKABLE_CONTROL_TYPES = frozenset({
    50000,  # Button
    50002,  # CheckBox
    50003,  # ComboBox
    50004,  # Edit
    50005,  # Hyperlink
    50007,  # ListItem
    50011,  # MenuItem
    50013,  # RadioButton
    50015,  # Slider
    50016,  # Spinner
    50019,  # TabItem
    50023,  # TreeItem
    50031,  # SplitButton
})


@dataclass(frozen=True)
class UIElementInfo:
    control_type: int
    enabled: bool
    offscreen: bool
    rect: tuple[int, int, int, int]  # (left, top, right, bottom)


def _edge_distance(x: int, y: int, rect: tuple[int, int, int, int]) -> float:
    l, t, r, b = rect
    dx = max(l - x, 0, x - r)
    dy = max(t - y, 0, y - b)
    return math.hypot(dx, dy)


def _vtbl_call(ptr: ctypes.c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> "_GUID":
        guid = cls()
        ctypes.windll.ole32.CLSIDFromString(text, ctypes.byref(guid))
        return guid


class ClickSnapper:
    """Nudges clicks onto the nearest clickable UI Automation element within `radius` pixels."""

    def __init__(
        self,
        radius: int = 36,
        max_width: int = 500,
        max_height: int = 160,
        budget_s: float = 0.04,
        probe_fn: Optional[Callable[[int, int], Optional[UIElementInfo]]] = None,
    ):
        self.radius = max(0, int(radius))
        self.max_width = max(1, int(max_width))
        self.max_height = max(1, int(max_height))
        self.budget_s = max(0.005, float(budget_s))
        self._probe_fn = probe_fn
        self._uia: Optional[ctypes.c_void_p] = None
        self._walker: Optional[ctypes.c_void_p] = None
        self._com_failed = False

    def _ensure_com(self) -> bool:
        if self._probe_fn is not None:
            return True
        if self._uia is not None:
            return True
        if self._com_failed or not sys.platform.startswith("win"):
            return False
        try:
            ole32 = ctypes.windll.ole32
            # COINIT_APARTMENTTHREADED (0x2); RPC_E_CHANGED_MODE (0x80010106) means thread COM is already active.
            hr_init = ole32.CoInitializeEx(None, 0x2) & 0xFFFFFFFF
            if hr_init not in (0x0, 0x1, 0x80010106):
                self._com_failed = True
                return False
            clsid = _GUID.from_str("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")  # CUIAutomation
            iid = _GUID.from_str("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")    # IID_IUIAutomation
            uia = ctypes.c_void_p()
            hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, 0x1, ctypes.byref(iid), ctypes.byref(uia))
            if hr != 0 or not uia.value:
                self._com_failed = True
                return False
            walker = ctypes.c_void_p()
            hr_w = _vtbl_call(uia, 14, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(uia, ctypes.byref(walker))
            self._uia = uia
            self._walker = walker if hr_w == 0 and walker.value else None
            return True
        except Exception:  # noqa: BLE001
            self._com_failed = True
            return False

    @staticmethod
    def _release(ptr: Optional[ctypes.c_void_p]):
        if ptr is not None and ptr.value:
            try:
                _vtbl_call(ptr, 2, ctypes.c_ulong)(ptr)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _read_info(elem: ctypes.c_void_p) -> Optional[UIElementInfo]:
        ctype = ctypes.c_int(0)
        enabled = wintypes.BOOL(0)
        offscreen = wintypes.VARIANT_BOOL(0)
        rect = wintypes.RECT()
        hr1 = _vtbl_call(elem, 21, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(elem, ctypes.byref(ctype))
        hr2 = _vtbl_call(elem, 28, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(elem, ctypes.byref(enabled))
        hr3 = _vtbl_call(elem, 38, ctypes.c_long, ctypes.POINTER(wintypes.VARIANT_BOOL))(elem, ctypes.byref(offscreen))
        hr4 = _vtbl_call(elem, 43, ctypes.c_long, ctypes.POINTER(wintypes.RECT))(elem, ctypes.byref(rect))
        if min(hr1, hr2, hr3, hr4) < 0:
            return None
        return UIElementInfo(
            control_type=int(ctype.value),
            enabled=bool(enabled.value),
            offscreen=bool(offscreen.value),
            rect=(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
        )

    def _probe_com(self, x: int, y: int) -> Optional[UIElementInfo]:
        if not self._ensure_com() or self._uia is None:
            return None
        elem = ctypes.c_void_p()
        hr = _vtbl_call(self._uia, 7, ctypes.c_long, wintypes.POINT, ctypes.POINTER(ctypes.c_void_p))(
            self._uia, wintypes.POINT(int(x), int(y)), ctypes.byref(elem)
        )
        if hr != 0 or not elem.value:
            return None

        cur = elem
        try:
            for step in range(3):
                info = self._read_info(cur)
                if info is not None and info.control_type in CLICKABLE_CONTROL_TYPES:
                    return info
                if self._walker is None or step == 2:
                    return info
                parent = ctypes.c_void_p()
                hr_p = _vtbl_call(
                    self._walker, 3, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
                )(self._walker, cur, ctypes.byref(parent))
                if hr_p != 0 or not parent.value:
                    return info
                if cur is not elem:
                    self._release(cur)
                cur = parent
            return None
        finally:
            if cur is not elem:
                self._release(cur)
            self._release(elem)

    def _probe(self, x: int, y: int) -> Optional[UIElementInfo]:
        if self._probe_fn is not None:
            return self._probe_fn(x, y)
        return self._probe_com(x, y)

    def _is_valid_clickable(self, info: Optional[UIElementInfo]) -> bool:
        if info is None or not info.enabled or info.offscreen:
            return False
        if info.control_type not in CLICKABLE_CONTROL_TYPES:
            return False
        l, t, r, b = info.rect
        w, h = r - l, b - t
        return 4 <= w <= self.max_width and 4 <= h <= self.max_height

    def snap(self, x: int, y: int, screen_w: int, screen_h: int) -> tuple[int, int, bool]:
        if self.radius <= 0:
            return x, y, False
        if self._probe_fn is None and not self._ensure_com():
            return x, y, False

        t0 = time.perf_counter()
        direct = self._probe(x, y)
        if self._is_valid_clickable(direct):
            l, t, r, b = direct.rect
            if l <= x <= r and t <= y <= b:
                return x, y, False

        best_score: Optional[tuple[float, float]] = None
        best_center: Optional[tuple[int, int]] = None
        seen_rects: set[tuple[int, int, int, int]] = set()

        for ring_frac in (0.45, 0.95):
            r_px = max(2.0, self.radius * ring_frac)
            for k in range(8):
                if time.perf_counter() - t0 >= self.budget_s:
                    break
                ang = k * (math.pi / 4.0)
                px = max(0, min(screen_w - 1, int(round(x + r_px * math.cos(ang)))))
                py = max(0, min(screen_h - 1, int(round(y + r_px * math.sin(ang)))))
                cand = self._probe(px, py)
                if not self._is_valid_clickable(cand):
                    continue
                if cand.rect in seen_rects:
                    continue
                seen_rects.add(cand.rect)
                edge_d = _edge_distance(x, y, cand.rect)
                if edge_d > self.radius:
                    continue
                l, t, r, b = cand.rect
                cx = max(0, min(screen_w - 1, (l + r) // 2))
                cy = max(0, min(screen_h - 1, (t + b) // 2))
                score = (edge_d, math.hypot(cx - x, cy - y))
                if best_score is None or score < best_score:
                    best_score = score
                    best_center = (cx, cy)

        if best_center is not None:
            return best_center[0], best_center[1], True
        return x, y, False

    def close(self):
        self._release(self._walker)
        self._release(self._uia)
        self._walker = None
        self._uia = None
