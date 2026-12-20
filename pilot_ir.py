"""Automatic low-light night vision using Windows Hello active IR cameras.

When a laptop has a built-in infrared sensor camera (KSCATEGORY_SENSOR_CAMERA,
used by Windows Hello), Pilot switches to it automatically in a dark room.
It uses the laptop's own IR illuminator - zero screen overlay, zero noise
amplification, full ~30 fps face and blink tracking even in complete darkness.
On machines without an IR camera, this module stays completely inactive.
"""
from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
import struct
import sys
import threading
import time
from typing import Callable, Optional
import uuid

import cv2
import numpy as np

# BT.601 studio-range [16..235] -> full-range [0..255] for NV12 / YUY2 luma
_NV12_LUT = np.clip((np.arange(256, dtype=np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0).astype(np.uint8)

SUBTYPE_NAMES = {
    "00000032-0000-0010-8000-00aa00389b71": "L8",
    "00000051-0000-0010-8000-00aa00389b71": "L16",
    "3231564e-0000-0010-8000-00aa00389b71": "NV12",
    "32595559-0000-0010-8000-00aa00389b71": "YUY2",
}


def frame_luma(frame_bgr: Optional[np.ndarray]) -> float:
    """Fast subsampled mean luminance (0..255) of a BGR or grayscale frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    sub = frame_bgr[::8, ::8]
    if sub.ndim == 2:
        return float(sub.mean())
    return float((0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]).mean())


def decode_ir_buffer(buf, width: int, height: int, subtype: str, stride: int = 0) -> Optional[np.ndarray]:
    """Decode raw Media Foundation IR buffer (NV12 / L8 / L16 / YUY2) to uint8 grayscale (H, W)."""
    if width <= 0 or height <= 0:
        return None
    arr = buf if isinstance(buf, np.ndarray) else np.frombuffer(buf, dtype=np.uint8)
    row_bytes = abs(int(stride)) if stride else 0
    flip_v = int(stride) < 0

    if subtype in ("NV12", "L8"):
        step = max(row_bytes, width)
        if arr.size < step * height:
            return None
        y = arr[:step * height].reshape(height, step)[:, :width]
        if flip_v:
            y = y[::-1]
        if subtype == "NV12":
            return cv2.LUT(y, _NV12_LUT)
        return y.copy()

    if subtype == "YUY2":
        step = max(row_bytes, width * 2)
        if arr.size < step * height:
            return None
        y = arr[:step * height].reshape(height, step)[:, :width * 2:2]
        if flip_v:
            y = y[::-1]
        return cv2.LUT(y, _NV12_LUT)

    if subtype == "L16":
        step = max(row_bytes, width * 2)
        if arr.size < step * height:
            return None
        rows = arr[:step * height].reshape(height, step)[:, :width * 2]
        img16 = np.frombuffer(np.ascontiguousarray(rows).tobytes(), dtype=np.uint16).reshape(height, width)
        if flip_v:
            img16 = img16[::-1]
        hi = max(float(np.percentile(img16[::4, ::4], 99.5)), 256.0)
        return np.clip(img16.astype(np.float32) * (255.0 / hi), 0.0, 255.0).astype(np.uint8)

    return None


class StrobeFilter:
    """Separates IR-illuminated frames from ambient-only frames on alternating-strobe cameras.

    Windows Hello IR cameras typically alternate dark (IR LED off) and bright (IR LED on)
    frames at 60 fps. Steady-on IR cameras emit uniform frames at 30 fps. This filter
    handles both automatically without hardcoded brightness assumptions.
    """

    def __init__(self, window: int = 8, strobe_gap: float = 10.0, dark_floor: float = 20.0):
        self._means: deque[float] = deque(maxlen=window)
        self.strobe_gap = float(strobe_gap)
        self.dark_floor = float(dark_floor)
        self.last_ambient: Optional[float] = None

    def accept(self, mean_val: float, illum_meta: int = -1) -> bool:
        """Return True if this frame is IR-illuminated and should be used for tracking."""
        m = float(mean_val)
        if m < 5.0:
            return False
        if illum_meta == 1:
            return True
        if illum_meta == 0:
            self.last_ambient = m
            return False

        self._means.append(m)
        if len(self._means) < 2:
            return m >= self.dark_floor + 2.0
        lo, hi = min(self._means), max(self._means)
        if hi - lo >= self.strobe_gap:
            mid = 0.5 * (lo + hi)
            if m < mid:
                self.last_ambient = m
                return False
            return True
        return hi >= self.dark_floor


class IRExposureController:
    """Deadband closed-loop manual exposure controller for IR cameras (100 ns ticks).

    Keeps the face cleanly exposed (no white clipping, no dark loss) and holds exposure
    completely steady once inside the comfort band so tracking never flickers.
    """

    def __init__(
        self,
        min_ticks: int = 5_000,
        max_ticks: int = 2_000_000,
        initial_ticks: int = 35_000,
        soft_max_ticks: int = 55_000,
        hard_max_ticks: int = 85_000,
    ):
        self.min_ticks = max(1, int(min_ticks))
        self.max_ticks = max(self.min_ticks, int(max_ticks))
        self.soft_max_ticks = min(self.max_ticks, max(self.min_ticks, int(soft_max_ticks)))
        self.hard_max_ticks = min(self.max_ticks, max(self.soft_max_ticks, int(hard_max_ticks)))
        self.ticks = min(self.soft_max_ticks, max(self.min_ticks, int(initial_ticks)))
        self._since_change = 0
        self._over_streak = 0
        self._under_streak = 0
        self._flood_since: Optional[float] = None
        self.flooded = False

    def update(self, y_img: np.ndarray, t: float, ambient: Optional[float] = None) -> Optional[int]:
        """Inspect a lit grayscale IR frame. Returns new exposure ticks if an adjustment is needed."""
        h, w = y_img.shape[:2]
        crop = y_img[h // 5:max(h // 5 + 1, 4 * h // 5), w // 5:max(w // 5 + 1, 4 * w // 5)]
        sub = crop[::2, ::2]
        p92 = float(np.percentile(sub, 92))
        sat = float((sub >= 245).mean() * 100.0)

        # Detect direct sunlight flooding the IR sensor even at minimum exposure
        at_min = self.ticks <= int(self.min_ticks * 1.15)
        sun_flood = (ambient is not None and ambient > 95.0) or (at_min and sat > 30.0)
        if sun_flood:
            if self._flood_since is None:
                self._flood_since = t
            self.flooded = (t - self._flood_since) >= 2.5
        else:
            self._flood_since = None
            self.flooded = False

        self._since_change += 1
        if sat <= 3.5 and 125.0 <= p92 <= 220.0:
            self._over_streak = 0
            self._under_streak = 0
            return None

        if sat > 4.5 or p92 > 232.0:
            self._over_streak += 1
            self._under_streak = 0
            if self._over_streak >= 3 and self._since_change >= 12:
                nxt = max(self.min_ticks, int(round(self.ticks * 0.78)))
                self._over_streak = 0
                if nxt != self.ticks:
                    self.ticks = nxt
                    self._since_change = 0
                    return self.ticks
        elif p92 < 115.0 and sat < 0.5:
            self._under_streak += 1
            self._over_streak = 0
            if self._under_streak >= 4 and self._since_change >= 12:
                cap = self.hard_max_ticks if p92 < 80.0 else self.soft_max_ticks
                nxt = min(cap, int(round(self.ticks * 1.25)))
                self._under_streak = 0
                if nxt != self.ticks:
                    self.ticks = nxt
                    self._since_change = 0
                    return self.ticks
        else:
            self._over_streak = 0
            self._under_streak = 0
        return None


# --------------------------------------------------------------------------- #
# Windows Media Foundation COM bindings (Windows only, zero extra packages)
# --------------------------------------------------------------------------- #
if sys.platform == "win32":
    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        def __init__(self, s: str = "00000000-0000-0000-0000-000000000000"):
            u = uuid.UUID(s)
            super().__init__()
            self.Data1 = u.time_low
            self.Data2 = u.time_mid
            self.Data3 = u.time_hi_version
            for i, b in enumerate(u.bytes[8:]):
                self.Data4[i] = b

        def __str__(self) -> str:
            raw = bytes([
                (self.Data1 >> 24) & 0xFF, (self.Data1 >> 16) & 0xFF,
                (self.Data1 >> 8) & 0xFF, self.Data1 & 0xFF,
                (self.Data2 >> 8) & 0xFF, self.Data2 & 0xFF,
                (self.Data3 >> 8) & 0xFF, self.Data3 & 0xFF,
            ]) + bytes(self.Data4)
            return str(uuid.UUID(bytes=raw)).lower()

    _MF_VERSION = (0x0002 << 16) | 0x0070
    _MFSTARTUP_NOSOCKET = 1
    _COINIT_MULTITHREADED = 0x0

    _MF_DEVSOURCE_ATTR_SOURCE_TYPE = _GUID("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
    _MF_DEVSOURCE_ATTR_VIDCAP_GUID = _GUID("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
    _MF_DEVSOURCE_ATTR_VIDCAP_CATEGORY = _GUID("77f0ae69-c3bd-4509-941d-467e4d24899e")
    _MF_DEVSOURCE_ATTR_FRIENDLY_NAME = _GUID("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
    _KSCATEGORY_SENSOR_CAMERA = _GUID("24e552d7-6523-47f7-a647-d3465bf1f5ca")

    _GUID_NULL = _GUID("00000000-0000-0000-0000-000000000000")
    _IID_IMFMediaSource = _GUID("279a808d-aec7-40c8-9c6b-a6b492c78a66")
    _IID_IMFGetService = _GUID("fa993888-4383-415a-a930-dd472a8cf6f7")
    _IID_IMFExtendedCameraController = _GUID("b91ebfee-ca03-4af4-8a82-a31752f4a0fc")
    _IID_IMFAttributes = _GUID("2cd2d921-c447-44a7-a13c-4adabfc247e3")

    _MF_MT_SUBTYPE = _GUID("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
    _MF_MT_FRAME_SIZE = _GUID("1652c33d-d6b2-4012-b834-72030849a37d")
    _MF_MT_DEFAULT_STRIDE = _GUID("644b4e48-1e02-4516-b0eb-c01ca9d49ac6")
    _MFSampleExtension_CaptureMetadata = _GUID("2ebe23a8-faf5-444a-a6a2-eb810880ab5d")
    _MF_CAPTURE_METADATA_FRAME_ILLUMINATION = _GUID("6d688ffc-63d3-46fe-bada-5b947db0d080")

    _KSPROP_EXPOSUREMODE = 12
    _VIDEOPROC_AUTO = 0x1
    _VIDEOPROC_MANUAL = 0x2

    _CLSID_SensorManager = _GUID("77a1c827-fcd2-4689-8915-9d613cc5fa3e")
    _IID_ISensorManager = _GUID("bd77db67-45a8-42dc-8d00-6dcf15f8377a")
    _SENSOR_TYPE_AMBIENT_LIGHT = _GUID("97f115c8-599a-4153-8894-d2d12899918a")
    _PKEY_LIGHT_LEVEL_LUX_FMTID = _GUID("e4c77ce2-dcb7-46e9-8439-4fec548833a6")

    class _PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]

    class _PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.USHORT),
            ("r1", wintypes.WORD),
            ("r2", wintypes.WORD),
            ("r3", wintypes.WORD),
            ("val", ctypes.c_uint64),
            ("pad", ctypes.c_uint64),
        ]

    _PKEY_LIGHT_LEVEL_LUX = _PROPERTYKEY(_PKEY_LIGHT_LEVEL_LUX_FMTID, 2)
    _VT_R4 = 4
    _VT_R8 = 5

    def _vtbl(ptr, slot: int, restype, *argpairs):
        vt = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
        fn_addr = ctypes.cast(vt, ctypes.POINTER(ctypes.c_void_p))[slot]
        fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *(a[0] for a in argpairs))(fn_addr)
        return fn(ptr, *(a[1] for a in argpairs))

    def _com_release(ptr):
        if ptr:
            try:
                _vtbl(ptr, 2, ctypes.c_ulong)
            except Exception:  # noqa: BLE001
                pass

    def _enum_sensor_cameras():
        """Must be called inside an initialized COM + MF session. Returns (ole32, devices, count)."""
        ole32 = ctypes.WinDLL("ole32")
        mfplat = ctypes.WinDLL("mfplat")
        mf = ctypes.WinDLL("mf")
        attrs = ctypes.c_void_p()
        if mfplat.MFCreateAttributes(ctypes.byref(attrs), 2) < 0:
            return ole32, None, 0
        try:
            if _vtbl(attrs, 24, ctypes.c_long,
                     (ctypes.POINTER(_GUID), ctypes.byref(_MF_DEVSOURCE_ATTR_SOURCE_TYPE)),
                     (ctypes.POINTER(_GUID), ctypes.byref(_MF_DEVSOURCE_ATTR_VIDCAP_GUID))) < 0:
                return ole32, None, 0
            if _vtbl(attrs, 24, ctypes.c_long,
                     (ctypes.POINTER(_GUID), ctypes.byref(_MF_DEVSOURCE_ATTR_VIDCAP_CATEGORY)),
                     (ctypes.POINTER(_GUID), ctypes.byref(_KSCATEGORY_SENSOR_CAMERA))) < 0:
                return ole32, None, 0
            devices = ctypes.POINTER(ctypes.c_void_p)()
            count = wintypes.UINT(0)
            if mf.MFEnumDeviceSources(attrs, ctypes.byref(devices), ctypes.byref(count)) < 0:
                return ole32, None, 0
            return ole32, devices, int(count.value)
        finally:
            _com_release(attrs)


_IR_PROBE_CACHE: Optional[bool] = None


def has_ir_camera(use_cache: bool = True) -> bool:
    """Return True if a Windows Hello / KSCATEGORY_SENSOR_CAMERA IR device is present."""
    global _IR_PROBE_CACHE
    if sys.platform != "win32":
        return False
    if use_cache and _IR_PROBE_CACHE is not None:
        return _IR_PROBE_CACHE

    result = [False]

    def _probe():
        ole32 = ctypes.WinDLL("ole32")
        mfplat = ctypes.WinDLL("mfplat")
        co_hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        mf_ok = False
        try:
            if mfplat.MFStartup(_MF_VERSION, _MFSTARTUP_NOSOCKET) < 0:
                return
            mf_ok = True
            _, devices, count = _enum_sensor_cameras()
            result[0] = count > 0
            if devices:
                for i in range(count):
                    _com_release(devices[i])
                ole32.CoTaskMemFree(devices)
        except Exception:  # noqa: BLE001
            result[0] = False
        finally:
            if mf_ok:
                mfplat.MFShutdown()
            if co_hr >= 0:
                ole32.CoUninitialize()

    t = threading.Thread(target=_probe, daemon=True, name="ir-probe")
    t.start()
    t.join(timeout=3.0)
    if use_cache and not t.is_alive():
        _IR_PROBE_CACHE = result[0]
    return result[0]


class IRCamera:
    """Duck-typed cv2.VideoCapture replacement backed by Windows Media Foundation IR camera.

    Runs Media Foundation in its own COM MTA thread so it never collides with STA UI/DirectShow
    threads, drains 60 fps alternating strobe frames continuously, locks steady manual exposure
    via IMFExtendedCameraController, and serves crisp ~30 fps BGR frames via .read().
    """

    def __init__(self, device_index: int = 0, init_timeout: float = 4.0):
        self.device_index = int(device_index)
        self.name = "IR Camera"
        self.width = 0
        self.height = 0
        self.subtype = ""
        self.flooded = False
        self.last_ambient: Optional[float] = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._opened = False
        self._err: Optional[str] = None
        self._cond = threading.Condition()
        self._latest: Optional[np.ndarray] = None
        self._seq = 0
        self._last_read_seq = 0
        self._thread: Optional[threading.Thread] = None

        if sys.platform == "win32":
            self._thread = threading.Thread(target=self._run, daemon=True, name="ir-camera")
            self._thread.start()
            self._ready.wait(timeout=init_timeout)

    def isOpened(self) -> bool:
        return self._opened and not self._stop.is_set()

    def read(self, timeout: float = 0.5) -> tuple[bool, Optional[np.ndarray]]:
        if not self._opened:
            return False, None
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == self._last_read_seq and not self._stop.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False, None
                self._cond.wait(timeout=rem)
            if self._stop.is_set() or self._latest is None:
                return False, None
            self._last_read_seq = self._seq
            return True, self._latest

    def release(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._opened = False

    # ------------------------------------------------------------------ #
    def _set_exposure(self, ctrl, flag: int, ticks: int = 0) -> bool:
        if not ctrl:
            return False
        c = ctypes.c_void_p()
        if _vtbl(ctrl, 3, ctypes.c_long, (wintypes.DWORD, 0xFFFFFFFF),
                 (wintypes.ULONG, _KSPROP_EXPOSUREMODE),
                 (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(c))) < 0 or not c:
            return False
        try:
            if _vtbl(c, 4, ctypes.c_long, (ctypes.c_uint64, flag)) < 0:
                return False
            if ticks > 0:
                pbuf, plen = ctypes.c_void_p(), wintypes.ULONG(0)
                if _vtbl(c, 6, ctypes.c_long,
                         (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(pbuf)),
                         (ctypes.POINTER(wintypes.ULONG), ctypes.byref(plen))) >= 0:
                    try:
                        if plen.value >= 24 and pbuf.value:
                            ctypes.c_uint64.from_address(pbuf.value + 16).value = int(ticks)
                    finally:
                        _vtbl(c, 7, ctypes.c_long)
            return _vtbl(c, 8, ctypes.c_long) >= 0
        finally:
            _com_release(c)

    def _query_exposure_range(self, ctrl) -> Optional[tuple[int, int]]:
        if not ctrl:
            return None
        c = ctypes.c_void_p()
        if _vtbl(ctrl, 3, ctypes.c_long, (wintypes.DWORD, 0xFFFFFFFF),
                 (wintypes.ULONG, _KSPROP_EXPOSUREMODE),
                 (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(c))) < 0 or not c:
            return None
        try:
            cap = _vtbl(c, 3, ctypes.c_uint64)
            if not (cap & _VIDEOPROC_MANUAL):
                return None
            pbuf, plen = ctypes.c_void_p(), wintypes.ULONG(0)
            if _vtbl(c, 6, ctypes.c_long,
                     (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(pbuf)),
                     (ctypes.POINTER(wintypes.ULONG), ctypes.byref(plen))) < 0:
                return None
            try:
                if plen.value < 24 or not pbuf.value:
                    return None
                raw = bytes((ctypes.c_ubyte * 16).from_address(pbuf.value))
                _, mn, mx, _ = struct.unpack("<Iiii", raw)
                return (max(1, int(mn)), max(int(mn), int(mx)))
            finally:
                _vtbl(c, 7, ctypes.c_long)
        finally:
            _com_release(c)

    def _read_illum_meta(self, sample) -> int:
        meta = ctypes.c_void_p()
        # IMFAttributes::GetUnknown is vtable slot 17
        hr = _vtbl(sample, 17, ctypes.c_long,
                   (ctypes.POINTER(_GUID), ctypes.byref(_MFSampleExtension_CaptureMetadata)),
                   (ctypes.POINTER(_GUID), ctypes.byref(_IID_IMFAttributes)),
                   (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(meta)))
        if hr < 0 or not meta:
            return -1
        try:
            v = ctypes.c_uint64(0)
            # IMFAttributes::GetUINT64 is vtable slot 8 (TYPE: UINT64 in mfapi.h).
            if _vtbl(meta, 8, ctypes.c_long,
                     (ctypes.POINTER(_GUID), ctypes.byref(_MF_CAPTURE_METADATA_FRAME_ILLUMINATION)),
                     (ctypes.POINTER(ctypes.c_uint64), ctypes.byref(v))) >= 0:
                return 1 if int(v.value) != 0 else 0
            return -1
        finally:
            _com_release(meta)

    def _run(self):
        ole32 = ctypes.WinDLL("ole32")
        mfplat = ctypes.WinDLL("mfplat")
        mfreadwrite = ctypes.WinDLL("mfreadwrite")
        co_hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        mf_ok = False
        devices = None
        count = 0
        act = None
        src = None
        ctrl = None
        reader = None
        manual_exp_active = False
        try:
            if mfplat.MFStartup(_MF_VERSION, _MFSTARTUP_NOSOCKET) < 0:
                self._err = "MFStartup failed"
                return
            mf_ok = True
            _, devices, count = _enum_sensor_cameras()
            if count <= self.device_index or not devices:
                self._err = "no IR camera found"
                return
            act = devices[self.device_index]

            # Read friendly name
            name_ptr = ctypes.c_wchar_p()
            cch = wintypes.UINT(0)
            if _vtbl(act, 13, ctypes.c_long,
                     (ctypes.POINTER(_GUID), ctypes.byref(_MF_DEVSOURCE_ATTR_FRIENDLY_NAME)),
                     (ctypes.POINTER(ctypes.c_wchar_p), ctypes.byref(name_ptr)),
                     (ctypes.POINTER(wintypes.UINT), ctypes.byref(cch))) >= 0 and name_ptr:
                self.name = name_ptr.value or self.name
                ole32.CoTaskMemFree(name_ptr)

            # Activate IMFMediaSource (slot 33)
            src_p = ctypes.c_void_p()
            if _vtbl(act, 33, ctypes.c_long,
                     (ctypes.POINTER(_GUID), ctypes.byref(_IID_IMFMediaSource)),
                     (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(src_p))) < 0 or not src_p:
                self._err = "ActivateObject failed"
                return
            src = src_p

            # Optional IMFExtendedCameraController for manual exposure lock
            gs = ctypes.c_void_p()
            if _vtbl(src, 0, ctypes.c_long,
                     (ctypes.POINTER(_GUID), ctypes.byref(_IID_IMFGetService)),
                     (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(gs))) >= 0 and gs:
                try:
                    c_p = ctypes.c_void_p()
                    if _vtbl(gs, 3, ctypes.c_long,
                             (ctypes.POINTER(_GUID), ctypes.byref(_GUID_NULL)),
                             (ctypes.POINTER(_GUID), ctypes.byref(_IID_IMFExtendedCameraController)),
                             (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(c_p))) >= 0 and c_p:
                        ctrl = c_p
                finally:
                    _com_release(gs)

            reader_p = ctypes.c_void_p()
            if mfreadwrite.MFCreateSourceReaderFromMediaSource(src, None, ctypes.byref(reader_p)) < 0 or not reader_p:
                self._err = "MFCreateSourceReader failed"
                return
            reader = reader_p

            # Read current media type (slot 6)
            mt = ctypes.c_void_p()
            if _vtbl(reader, 6, ctypes.c_long, (wintypes.DWORD, 0),
                     (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(mt))) < 0 or not mt:
                self._err = "GetCurrentMediaType failed"
                return
            try:
                sub = _GUID()
                _vtbl(mt, 10, ctypes.c_long,
                      (ctypes.POINTER(_GUID), ctypes.byref(_MF_MT_SUBTYPE)),
                      (ctypes.POINTER(_GUID), ctypes.byref(sub)))
                sz = ctypes.c_uint64(0)
                _vtbl(mt, 8, ctypes.c_long,
                      (ctypes.POINTER(_GUID), ctypes.byref(_MF_MT_FRAME_SIZE)),
                      (ctypes.POINTER(ctypes.c_uint64), ctypes.byref(sz)))
                stride_val = ctypes.c_int32(0)
                has_stride = _vtbl(mt, 7, ctypes.c_long,
                                   (ctypes.POINTER(_GUID), ctypes.byref(_MF_MT_DEFAULT_STRIDE)),
                                   (ctypes.POINTER(ctypes.c_int32), ctypes.byref(stride_val))) >= 0
                self.width = int(sz.value >> 32)
                self.height = int(sz.value & 0xFFFFFFFF)
                self.subtype = SUBTYPE_NAMES.get(str(sub), "")
                stride = int(stride_val.value) if has_stride else 0
            finally:
                _com_release(mt)

            if not self.subtype or self.width <= 0 or self.height <= 0:
                self._err = f"unsupported IR format {self.subtype} {self.width}x{self.height}"
                return

            exp_ctl: Optional[IRExposureController] = None
            exp_range = self._query_exposure_range(ctrl)
            if exp_range is not None:
                exp_ctl = IRExposureController(min_ticks=exp_range[0], max_ticks=exp_range[1])
                if self._set_exposure(ctrl, _VIDEOPROC_MANUAL, exp_ctl.ticks):
                    manual_exp_active = True
                else:
                    exp_ctl = None

            strobe = StrobeFilter()
            self._opened = True
            self._ready.set()

            err_streak = 0
            while not self._stop.is_set():
                actual_stream = wintypes.DWORD(0)
                flags = wintypes.DWORD(0)
                ts = ctypes.c_int64(0)
                sample = ctypes.c_void_p()
                hr = _vtbl(reader, 9, ctypes.c_long,
                           (wintypes.DWORD, 0), (wintypes.DWORD, 0),
                           (ctypes.POINTER(wintypes.DWORD), ctypes.byref(actual_stream)),
                           (ctypes.POINTER(wintypes.DWORD), ctypes.byref(flags)),
                           (ctypes.POINTER(ctypes.c_int64), ctypes.byref(ts)),
                           (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(sample)))
                if hr < 0:
                    err_streak += 1
                    if err_streak >= 10:
                        break
                    time.sleep(0.02)
                    continue
                err_streak = 0
                if not sample:
                    continue
                try:
                    illum = self._read_illum_meta(sample)
                    buf = ctypes.c_void_p()
                    if _vtbl(sample, 41, ctypes.c_long,
                             (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(buf))) < 0 or not buf:
                        continue
                    try:
                        dp, ml, cl = ctypes.c_void_p(), wintypes.DWORD(0), wintypes.DWORD(0)
                        if _vtbl(buf, 3, ctypes.c_long,
                                 (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(dp)),
                                 (ctypes.POINTER(wintypes.DWORD), ctypes.byref(ml)),
                                 (ctypes.POINTER(wintypes.DWORD), ctypes.byref(cl))) < 0 or not dp or cl.value == 0:
                            continue
                        try:
                            raw = np.frombuffer(
                                (ctypes.c_ubyte * cl.value).from_address(dp.value), dtype=np.uint8
                            )
                            y = decode_ir_buffer(raw, self.width, self.height, self.subtype, stride)
                        finally:
                            _vtbl(buf, 4, ctypes.c_long)
                    finally:
                        _com_release(buf)
                finally:
                    _com_release(sample)

                if y is None:
                    continue
                mean_val = float(y[::4, ::4].mean())
                if not strobe.accept(mean_val, illum):
                    self.last_ambient = strobe.last_ambient
                    continue

                if exp_ctl is not None:
                    new_ticks = exp_ctl.update(y, time.monotonic(), strobe.last_ambient)
                    self.flooded = exp_ctl.flooded
                    if new_ticks is not None:
                        self._set_exposure(ctrl, _VIDEOPROC_MANUAL, new_ticks)

                bgr = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
                with self._cond:
                    self._latest = bgr
                    self._seq += 1
                    self._cond.notify_all()
        except Exception as e:  # noqa: BLE001
            self._err = str(e)
        finally:
            self._opened = False
            self._ready.set()
            with self._cond:
                self._cond.notify_all()
            if manual_exp_active and ctrl:
                self._set_exposure(ctrl, _VIDEOPROC_AUTO, 0)
            _com_release(reader)
            _com_release(ctrl)
            if src:
                try:
                    _vtbl(src, 12, ctypes.c_long)  # IMFMediaSource::Shutdown
                except Exception:  # noqa: BLE001
                    pass
                _com_release(src)
            if act:
                try:
                    _vtbl(act, 34, ctypes.c_long)  # IMFActivate::ShutdownObject
                except Exception:  # noqa: BLE001
                    pass
            if devices:
                for i in range(count):
                    _com_release(devices[i])
                ole32.CoTaskMemFree(devices)
            if mf_ok:
                mfplat.MFShutdown()
            if co_hr >= 0:
                ole32.CoUninitialize()


class AmbientLightSensor:
    """Non-blocking background reader for the Windows Ambient Light Sensor (ISensorManager).

    Lets AutoCamera detect when normal indoor lighting returns while active IR is running,
    without interrupting or probing the webcam. Gracefully stays at None on machines without
    ALS hardware or on non-Windows platforms.
    """

    def __init__(self, poll_interval: float = 0.5):
        self.poll_interval = max(0.1, float(poll_interval))
        self.lux: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if sys.platform != "win32":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ambient-light")
        self._thread.start()

    def read_lux(self) -> Optional[float]:
        return self.lux

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _run(self) -> None:
        ole32 = ctypes.WinDLL("ole32")
        co_hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        mgr = ctypes.c_void_p()
        coll = ctypes.c_void_p()
        sensor = ctypes.c_void_p()
        try:
            hr = ole32.CoCreateInstance(
                ctypes.byref(_CLSID_SensorManager), None, 1,
                ctypes.byref(_IID_ISensorManager), ctypes.byref(mgr),
            )
            if hr < 0 or not mgr:
                return
            hr = _vtbl(
                mgr, 4, ctypes.c_long,
                (ctypes.POINTER(_GUID), ctypes.byref(_SENSOR_TYPE_AMBIENT_LIGHT)),
                (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(coll)),
            )
            if hr < 0 or not coll:
                return
            cnt = wintypes.ULONG(0)
            if _vtbl(coll, 4, ctypes.c_long, (ctypes.POINTER(wintypes.ULONG), ctypes.byref(cnt))) < 0 or cnt.value == 0:
                return
            hr = _vtbl(coll, 3, ctypes.c_long, (wintypes.ULONG, 0), (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(sensor)))
            if hr < 0 or not sensor:
                return

            while not self._stop.is_set():
                report = ctypes.c_void_p()
                hr = _vtbl(sensor, 13, ctypes.c_long, (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(report)))
                if hr >= 0 and report:
                    try:
                        pv = _PROPVARIANT()
                        hr2 = _vtbl(
                            report, 4, ctypes.c_long,
                            (ctypes.POINTER(_PROPERTYKEY), ctypes.byref(_PKEY_LIGHT_LEVEL_LUX)),
                            (ctypes.POINTER(_PROPVARIANT), ctypes.byref(pv)),
                        )
                        if hr2 >= 0:
                            val: Optional[float] = None
                            if pv.vt == _VT_R4:
                                val = float(ctypes.c_float.from_buffer_copy(ctypes.c_uint32(pv.val & 0xFFFFFFFF)).value)
                            elif pv.vt == _VT_R8:
                                val = float(ctypes.c_double.from_buffer_copy(ctypes.c_uint64(pv.val)).value)
                            if val is not None and np.isfinite(val) and val >= 0.0:
                                self.lux = val
                    finally:
                        _com_release(report)
                self._stop.wait(self.poll_interval)
        except Exception:  # noqa: BLE001
            pass
        finally:
            _com_release(sensor)
            _com_release(coll)
            _com_release(mgr)
            if co_hr >= 0:
                ole32.CoUninitialize()


class NightVisionSwitch:
    """Decides when to switch between RGB and IR cameras without thrashing."""

    DARK_LUMA = 28.0        # very dark room -> switch to IR quickly
    DARK_HOLD = 0.6
    MIN_DARK_FRAMES = 6     # ignore single cold-start black frames in bright rooms
    DIM_LOSS_LUMA = 48.0    # dim room with lost face -> switch to IR
    DIM_LOSS_HOLD = 1.2
    MIN_DIM_FRAMES = 8
    FLOOD_HOLD = 2.5        # direct sunlight saturating IR -> switch back to RGB
    BRIGHT_LUX = 35.0       # normal indoor light -> switch back to RGB
    BRIGHT_LUX_DELTA = 20.0 # hysteresis above entry lux when entering IR in dim light
    BRIGHT_HOLD = 2.0       # sustained normal light before switching back
    COOLDOWN_S = 3.0

    def __init__(self):
        self._dark_since: Optional[float] = None
        self._dark_frames = 0
        self._dim_loss_since: Optional[float] = None
        self._dim_frames = 0
        self._flood_since: Optional[float] = None
        self._bright_since: Optional[float] = None
        self._ir_entry_lux: Optional[float] = None
        self.last_rgb_reason: str = ""
        self._last_switch: float = -1e9

    def reset(self, t: float, *, entry_lux: Optional[float] = None):
        self._dark_since = None
        self._dark_frames = 0
        self._dim_loss_since = None
        self._dim_frames = 0
        self._flood_since = None
        self._bright_since = None
        self._ir_entry_lux = entry_lux
        self.last_rgb_reason = ""
        self._last_switch = t

    def set_ir_entry_lux(self, lux: float) -> None:
        self._ir_entry_lux = float(lux)

    @staticmethod
    def _held(since: Optional[float], cond: bool, t: float) -> Optional[float]:
        if not cond:
            return None
        return t if since is None else since

    def want_ir(self, t: float, rgb_luma: float, face_ok: bool) -> bool:
        if t - self._last_switch < self.COOLDOWN_S:
            return False
        is_dark = rgb_luma < self.DARK_LUMA
        self._dark_since = self._held(self._dark_since, is_dark, t)
        self._dark_frames = (self._dark_frames + 1) if is_dark else 0

        is_dim_loss = (not face_ok) and rgb_luma < self.DIM_LOSS_LUMA
        self._dim_loss_since = self._held(self._dim_loss_since, is_dim_loss, t)
        self._dim_frames = (self._dim_frames + 1) if is_dim_loss else 0

        if (self._dark_since is not None
                and self._dark_frames >= self.MIN_DARK_FRAMES
                and t - self._dark_since >= self.DARK_HOLD):
            return True
        if (self._dim_loss_since is not None
                and self._dim_frames >= self.MIN_DIM_FRAMES
                and t - self._dim_loss_since >= self.DIM_LOSS_HOLD):
            return True
        return False

    def want_rgb(self, t: float, ir_flooded: bool, ambient_lux: Optional[float] = None) -> bool:
        if t - self._last_switch < self.COOLDOWN_S:
            return False
        self._flood_since = self._held(self._flood_since, ir_flooded, t)
        if self._flood_since is not None and t - self._flood_since >= self.FLOOD_HOLD:
            self.last_rgb_reason = "sunlight"
            return True

        lux_thr = (
            max(self.BRIGHT_LUX, self._ir_entry_lux + self.BRIGHT_LUX_DELTA)
            if self._ir_entry_lux is not None
            else self.BRIGHT_LUX
        )
        is_bright = ambient_lux is not None and ambient_lux >= lux_thr
        self._bright_since = self._held(self._bright_since, is_bright, t)
        if self._bright_since is not None and t - self._bright_since >= self.BRIGHT_HOLD:
            self.last_rgb_reason = "normal_light"
            return True
        return False


class AutoCamera:
    """Transparent camera wrapper: uses RGB in normal light and switches to IR in the dark."""

    IR_RETRY_COOLDOWN_S = 30.0

    def __init__(
        self,
        rgb_cam,
        rgb_open: Callable[[], object],
        ir_open: Callable[[], object],
        lux_reader: Optional[Callable[[], Optional[float]]] = None,
    ):
        self._cam = rgb_cam
        self._rgb_open = rgb_open
        self._ir_open = ir_open
        self._lux_reader = lux_reader
        self._als: Optional[AmbientLightSensor] = None
        self.is_ir = False
        self.last_luma = 255.0
        self._switch = NightVisionSwitch()
        self._ir_blocked_until = -1e9

    def _read_lux(self) -> Optional[float]:
        if self._lux_reader is not None:
            try:
                return self._lux_reader()
            except Exception:  # noqa: BLE001
                return None
        if self._als is not None:
            return self._als.read_lux()
        return None

    def _start_als(self) -> None:
        if self._lux_reader is not None:
            return
        if self._als is None:
            self._als = AmbientLightSensor()
        self._als.start()

    def _stop_als(self) -> None:
        if self._als is not None:
            self._als.close()
            self._als = None

    def isOpened(self) -> bool:
        return self._cam is not None and (not hasattr(self._cam, "isOpened") or bool(self._cam.isOpened()))

    def read(self):
        if self._cam is None:
            return False, None
        ok, frame = self._cam.read()
        if ok and frame is not None and not self.is_ir:
            self.last_luma = frame_luma(frame)
        return ok, frame

    def notify(self, t: float, face_ok: bool) -> bool:
        """Update auto night-vision state after face tracking. Returns True if camera switched."""
        if not self.is_ir:
            if t < self._ir_blocked_until:
                return False
            if self._switch.want_ir(t, self.last_luma, face_ok):
                return self._switch_to_ir(t)
        else:
            flooded = bool(getattr(self._cam, "flooded", False))
            lux = self._read_lux()
            if (
                self._switch._ir_entry_lux is None
                and lux is not None
                and (t - self._switch._last_switch) < 1.5
            ):
                self._switch.set_ir_entry_lux(lux)
            if self._switch.want_rgb(t, flooded, ambient_lux=lux):
                return self._switch_to_rgb(t, reason=self._switch.last_rgb_reason, lux=lux)
        return False

    def _switch_to_ir(self, t: float) -> bool:
        prev_luma = self.last_luma
        self._close_active()
        ir = None
        try:
            ir = self._ir_open()
        except Exception:  # noqa: BLE001
            ir = None
        if ir is not None and (not hasattr(ir, "isOpened") or ir.isOpened()):
            self._cam = ir
            self.is_ir = True
            self._start_als()
            self._switch.reset(t, entry_lux=self._read_lux())
            name = getattr(ir, "name", "IR camera")
            print(f"[IR] dark room (brightness {prev_luma:.0f}) - switched to {name}", flush=True)
            return True
        if ir is not None:
            try:
                ir.release()
            except Exception:  # noqa: BLE001
                pass
        self._ir_blocked_until = t + self.IR_RETRY_COOLDOWN_S
        rgb = None
        try:
            rgb = self._rgb_open()
        except Exception:  # noqa: BLE001
            rgb = None
        self._cam = rgb if (rgb is not None and (not hasattr(rgb, "isOpened") or rgb.isOpened())) else None
        self.is_ir = False
        self._switch.reset(t)
        return True

    def _switch_to_rgb(self, t: float, reason: str = "sunlight", lux: Optional[float] = None) -> bool:
        self._close_active()
        rgb = None
        try:
            rgb = self._rgb_open()
        except Exception:  # noqa: BLE001
            rgb = None
        if rgb is not None and (not hasattr(rgb, "isOpened") or rgb.isOpened()):
            self._cam = rgb
            self.is_ir = False
            self._stop_als()
            self.last_luma = 255.0
            self._switch.reset(t)
            if reason == "normal_light" and lux is not None:
                print(f"[IR] normal room light detected ({lux:.0f} lux) - switched back to RGB camera", flush=True)
            else:
                print("[IR] bright sunlight detected - switched back to RGB camera", flush=True)
            return True
        # Fall back to IR if RGB reopen failed
        ir = None
        try:
            ir = self._ir_open()
        except Exception:  # noqa: BLE001
            ir = None
        ok_ir = ir is not None and (not hasattr(ir, "isOpened") or ir.isOpened())
        if not ok_ir and ir is not None:
            try:
                ir.release()
            except Exception:  # noqa: BLE001
                pass
            ir = None
        self._cam = ir
        self.is_ir = ok_ir
        if not ok_ir:
            self._stop_als()
        self._switch.reset(t, entry_lux=self._read_lux() if ok_ir else None)
        return True

    def _close_active(self):
        if self._cam is not None:
            try:
                self._cam.release()
            except Exception:  # noqa: BLE001
                pass
            self._cam = None

    def release(self):
        self._stop_als()
        self._close_active()
        self.is_ir = False
