"""Windows UI Automation click snapping to the nearest clickable element within a small radius."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import queue
import re
import sys
import threading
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


@dataclass(frozen=True)
class UIAElement:
    index: int
    name: str
    control_type: int
    rect: tuple[int, int, int, int]  # (left, top, right, bottom)

    @property
    def center(self) -> tuple[int, int]:
        l, t, r, b = self.rect
        return ((l + r) // 2, (t + b) // 2)


def _norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(text).lower())).strip()


def match_element_by_name(elements: list[UIAElement], query: str) -> Optional[UIAElement]:
    """Match a spoken target phrase against visible UIA elements (exact > words > substring > prefix)."""
    q = _norm_label(query)
    if not q or len(q) < 2:
        return None
    q_tokens = q.split()
    best_key: Optional[tuple] = None
    best_el: Optional[UIAElement] = None
    for el in elements:
        name = _norm_label(el.name)
        if not name:
            continue
        l, t, r, b = el.rect
        area = max(1, (r - l) * (b - t))
        tokens = name.split()
        key: Optional[tuple] = None
        if name == q:
            key = (0, 0, len(name), area)
        elif name.startswith(q + " ") or all(qt in tokens for qt in q_tokens):
            key = (1, len(tokens), len(name), area)
        elif len(q) >= 3 and q in name:
            key = (2, len(name), area, 0)
        elif len(q) >= 3 and all(any(nt.startswith(qt) for nt in tokens) for qt in q_tokens):
            key = (3, len(tokens), len(name), area)
        if key is not None and (best_key is None or key < best_key):
            best_key = key
            best_el = el
    return best_el


def _dedupe_and_sort_elements(
    raw: list[tuple[str, int, tuple[int, int, int, int]]],
    max_items: int = 99,
) -> list[UIAElement]:
    """Deduplicate nearly-identical element centers (preferring named/smaller controls) in reading order."""
    kept: list[tuple[str, int, tuple[int, int, int, int]]] = []
    # Smaller controls with names win ties when two elements overlap the same spot.
    ordered = sorted(
        raw,
        key=lambda item: (0 if item[0].strip() else 1, (item[2][2] - item[2][0]) * (item[2][3] - item[2][1])),
    )
    for name, ctype, rect in ordered:
        cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        if any(abs(cx - (kr[0] + kr[2]) // 2) <= 10 and abs(cy - (kr[1] + kr[3]) // 2) <= 10 for _, _, kr in kept):
            continue
        kept.append((name, ctype, rect))
    kept.sort(key=lambda item: (item[2][1] // 16, item[2][0]))
    return [
        UIAElement(index=i + 1, name=name, control_type=ctype, rect=rect)
        for i, (name, ctype, rect) in enumerate(kept[:max(1, int(max_items))])
    ]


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
        ole32 = ctypes.WinDLL("ole32")
        ole32.CLSIDFromString.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(cls))
        ole32.CLSIDFromString.restype = ctypes.c_long
        ole32.CLSIDFromString(text, ctypes.byref(guid))
        return guid


class _VARIANT_DATA(ctypes.Union):
    _fields_ = [
        ("lVal", ctypes.c_long),
        ("boolVal", wintypes.VARIANT_BOOL),
        ("pad", ctypes.c_byte * 16),
    ]


class _VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("wReserved2", wintypes.WORD),
        ("wReserved3", wintypes.WORD),
        ("data", _VARIANT_DATA),
    ]


def _variant_i4(value: int) -> _VARIANT:
    v = _VARIANT()
    v.vt = 3  # VT_I4
    v.data.lVal = int(value)
    return v


def _variant_bool(value: bool) -> _VARIANT:
    v = _VARIANT()
    v.vt = 11  # VT_BOOL
    v.data.boolVal = -1 if value else 0
    return v


def _bstr_to_str(bstr: ctypes.c_void_p) -> str:
    if not bstr.value:
        return ""
    try:
        return ctypes.wstring_at(bstr.value)
    finally:
        oleaut32 = ctypes.WinDLL("oleaut32")
        oleaut32.SysFreeString.argtypes = (ctypes.c_void_p,)
        oleaut32.SysFreeString.restype = None
        oleaut32.SysFreeString(bstr)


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
        self._enum_cond: Optional[ctypes.c_void_p] = None
        self._enum_cache: Optional[ctypes.c_void_p] = None
        self._co_init = False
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
            self._co_init = hr_init in (0x0, 0x1)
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

    def _ensure_enum_query(self) -> bool:
        if self._enum_cond is not None and self._enum_cache is not None:
            return True
        if self._uia is None:
            return False
        create_prop = _vtbl_call(self._uia, 23, ctypes.c_long, ctypes.c_int, _VARIANT, ctypes.POINTER(ctypes.c_void_p))
        create_and = _vtbl_call(
            self._uia, 25, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )
        conds: list[ctypes.c_void_p] = []
        or_cond = ctypes.c_void_p()
        c_off = ctypes.c_void_p()
        c_en = ctypes.c_void_p()
        c_vis = ctypes.c_void_p()
        full_cond = ctypes.c_void_p()
        cache = ctypes.c_void_p()
        try:
            for ct in sorted(CLICKABLE_CONTROL_TYPES):
                c = ctypes.c_void_p()
                if create_prop(self._uia, 30003, _variant_i4(ct), ctypes.byref(c)) != 0 or not c.value:
                    return False
                conds.append(c)
            c_arr = (ctypes.c_void_p * len(conds))(*[c.value for c in conds])
            if _vtbl_call(
                self._uia, 30, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
            )(self._uia, c_arr, len(conds), ctypes.byref(or_cond)) != 0 or not or_cond.value:
                return False
            if create_prop(self._uia, 30022, _variant_bool(False), ctypes.byref(c_off)) != 0 or not c_off.value:
                return False
            if create_prop(self._uia, 30010, _variant_bool(True), ctypes.byref(c_en)) != 0 or not c_en.value:
                return False
            if create_and(self._uia, c_off, c_en, ctypes.byref(c_vis)) != 0 or not c_vis.value:
                return False
            if create_and(self._uia, or_cond, c_vis, ctypes.byref(full_cond)) != 0 or not full_cond.value:
                return False
            if _vtbl_call(self._uia, 20, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                self._uia, ctypes.byref(cache)
            ) != 0 or not cache.value:
                return False
            add_prop = _vtbl_call(cache, 3, ctypes.c_long, ctypes.c_int)
            for prop_id in (30001, 30003, 30005):  # BoundingRect, ControlType, Name
                if add_prop(cache, prop_id) != 0:
                    return False
            # TreeScope_Element (0x1) caches the matched elements themselves; Mode_None (0) drops live proxies.
            _vtbl_call(cache, 7, ctypes.c_long, ctypes.c_int)(cache, 0x1)
            _vtbl_call(cache, 11, ctypes.c_long, ctypes.c_int)(cache, 0)
            self._enum_cond, self._enum_cache = full_cond, cache
            full_cond, cache = ctypes.c_void_p(), ctypes.c_void_p()
            return True
        finally:
            for ptr in (*conds, or_cond, c_off, c_en, c_vis, full_cond, cache):
                self._release(ptr)

    def enumerate_clickable(
        self,
        hwnd: Optional[int],
        screen_w: int,
        screen_h: int,
        *,
        max_items: int = 99,
        max_width: int = 620,
        max_height: int = 180,
        budget_s: float = 0.25,
    ) -> list[UIAElement]:
        """Collect visible enabled clickable controls in `hwnd` in a single FindAllBuildCache RPC."""
        if not sys.platform.startswith("win") or not self._ensure_com() or self._uia is None:
            return []
        if not self._ensure_enum_query() or self._enum_cond is None or self._enum_cache is None:
            return []
        target_hwnd = hwnd
        if not target_hwnd:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            target_hwnd = user32.GetForegroundWindow()
        if not target_hwnd:
            return []

        root = ctypes.c_void_p()
        arr = ctypes.c_void_p()
        try:
            # IUIAutomation::ElementFromHandle (slot 6)
            hr = _vtbl_call(self._uia, 6, ctypes.c_long, wintypes.HWND, ctypes.POINTER(ctypes.c_void_p))(
                self._uia, wintypes.HWND(target_hwnd), ctypes.byref(root)
            )
            if hr != 0 or not root.value:
                return []
            # IUIAutomationElement::FindAllBuildCache (slot 8)
            hr = _vtbl_call(
                root, 8, ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )(root, 0x4, self._enum_cond, self._enum_cache, ctypes.byref(arr))
            if hr != 0 or not arr.value:
                return []

            length = ctypes.c_int(0)
            if _vtbl_call(arr, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(arr, ctypes.byref(length)) != 0:
                return []

            t0 = time.perf_counter()
            raw: list[tuple[str, int, tuple[int, int, int, int]]] = []
            get_el = _vtbl_call(arr, 4, ctypes.c_long, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
            cap = min(int(length.value), 500)
            for i in range(cap):
                if time.perf_counter() - t0 >= budget_s:
                    break
                el = ctypes.c_void_p()
                if get_el(arr, i, ctypes.byref(el)) != 0 or not el.value:
                    continue
                try:
                    ctype = ctypes.c_int(0)
                    if _vtbl_call(el, 53, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(el, ctypes.byref(ctype)) != 0:
                        continue
                    rect = wintypes.RECT()
                    if _vtbl_call(el, 75, ctypes.c_long, ctypes.POINTER(wintypes.RECT))(el, ctypes.byref(rect)) != 0:
                        continue
                    l, t, r, b = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
                    w, h = r - l, b - t
                    if w < 6 or h < 6 or w > max_width or h > max_height:
                        continue
                    if r <= 0 or b <= 0 or l >= screen_w or t >= screen_h:
                        continue
                    clamped = (max(0, l), max(0, t), min(screen_w - 1, r), min(screen_h - 1, b))
                    bstr = ctypes.c_void_p()
                    name = ""
                    if _vtbl_call(el, 55, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(el, ctypes.byref(bstr)) == 0:
                        name = _bstr_to_str(bstr).strip()
                    raw.append((name, int(ctype.value), clamped))
                finally:
                    self._release(el)
            return _dedupe_and_sort_elements(raw, max_items=max_items)
        except Exception:  # noqa: BLE001
            return []
        finally:
            self._release(arr)
            self._release(root)

    def close(self):
        self._release(self._enum_cache)
        self._release(self._enum_cond)
        self._release(self._walker)
        self._release(self._uia)
        self._enum_cache = None
        self._enum_cond = None
        self._walker = None
        self._uia = None
        if self._co_init and sys.platform.startswith("win"):
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:  # noqa: BLE001
                pass
            self._co_init = False


class NumberOverlay:
    """Click-through topmost numbered badge overlay shown only on 'show numbers' voice request."""

    _CHROMA = "#010203"
    _BADGE_BG = "#142721"
    _BADGE_FG = "#ADF4D4"

    def __init__(self, screen_w: int, screen_h: int):
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self._lock = threading.Lock()
        self._elements: list[UIAElement] = []
        self._owner_hwnd: Optional[int] = None
        self._cmd_q: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    @property
    def visible(self) -> bool:
        with self._lock:
            return bool(self._elements)

    @property
    def owner_hwnd(self) -> Optional[int]:
        with self._lock:
            return self._owner_hwnd

    def lookup(self, number: int) -> Optional[UIAElement]:
        with self._lock:
            for el in self._elements:
                if el.index == number:
                    return el
        return None

    def show(self, elements: list[UIAElement], owner_hwnd: Optional[int] = None):
        with self._lock:
            self._elements = list(elements)
            self._owner_hwnd = owner_hwnd
        if not elements:
            self.hide()
            return
        if sys.platform.startswith("win"):
            self._ensure_thread()
            self._cmd_q.put(("show", list(elements)))

    def hide(self):
        with self._lock:
            self._elements = []
            self._owner_hwnd = None
        if self._thread is not None:
            self._cmd_q.put(("hide", None))

    def close(self):
        self._stop.set()
        with self._lock:
            self._elements = []
            self._owner_hwnd = None
        if self._thread is not None:
            self._cmd_q.put(("quit", None))
            self._thread.join(timeout=1.5)
            self._thread = None

    def _ensure_thread(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_ui, daemon=True, name="number-overlay")
        self._thread.start()

    @staticmethod
    def _make_click_through(hwnd: int):
        user32 = ctypes.WinDLL("user32")
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_long.argtypes = (wintypes.HWND, ctypes.c_int)
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        set_long.restype = ctypes.c_ssize_t
        style = get_long(wintypes.HWND(hwnd), GWL_EXSTYLE)
        set_long(
            wintypes.HWND(hwnd),
            GWL_EXSTYLE,
            style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        )

    def _run_ui(self):
        try:
            import tkinter as tk
        except Exception:  # noqa: BLE001
            return
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-transparentcolor", self._CHROMA)
        root.configure(bg=self._CHROMA)
        root.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        canvas = tk.Canvas(root, width=self.screen_w, height=self.screen_h, bg=self._CHROMA, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        root.withdraw()
        root.update_idletasks()
        try:
            self._make_click_through(root.winfo_id())
        except Exception:  # noqa: BLE001
            pass

        def _render(elements: list[UIAElement]):
            canvas.delete("all")
            for el in elements:
                cx, cy = el.center
                label = str(el.index)
                pad_x = 6 if len(label) == 1 else 5
                half_w = max(11, 5 * len(label) + pad_x)
                half_h = 11
                x0 = max(1, min(self.screen_w - 2 * half_w - 1, cx - half_w))
                y0 = max(1, min(self.screen_h - 2 * half_h - 1, cy - half_h))
                x1, y1 = x0 + 2 * half_w, y0 + 2 * half_h
                canvas.create_rectangle(x0, y0, x1, y1, fill=self._BADGE_BG, outline=self._BADGE_FG, width=2)
                canvas.create_text((x0 + x1) // 2, (y0 + y1) // 2, text=label, fill=self._BADGE_FG,
                                   font=("Segoe UI", 10, "bold"))
            root.deiconify()
            try:
                user32 = ctypes.windll.user32
                user32.ShowWindow(wintypes.HWND(root.winfo_id()), 8)  # SW_SHOWNA (never steal focus)
                user32.SetWindowPos(
                    wintypes.HWND(root.winfo_id()), wintypes.HWND(-1), 0, 0, self.screen_w, self.screen_h,
                    0x0010 | 0x0040,  # SWP_NOACTIVATE | SWP_SHOWWINDOW
                )
            except Exception:  # noqa: BLE001
                pass

        def _poll():
            if self._stop.is_set():
                root.destroy()
                return
            while True:
                try:
                    kind, payload = self._cmd_q.get_nowait()
                except queue.Empty:
                    break
                if kind == "quit":
                    root.destroy()
                    return
                if kind == "hide":
                    canvas.delete("all")
                    root.withdraw()
                elif kind == "show":
                    _render(payload)
            root.after(40, _poll)

        root.after(40, _poll)
        try:
            root.mainloop()
        except Exception:  # noqa: BLE001
            pass
