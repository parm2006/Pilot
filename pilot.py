#!/usr/bin/env python3
"""
pilot.py - hands-free cursor control with frame-counted wink clicking
========================================================================

* Uses calm, jitter-free bubble-glide cursor movement.
* LEFT wink = primary click (RIGHT wink = right click, optional)
* Hold the primary wink: single clicks at frames 4, 11, and 18, then reopen to reset.
* --right flag swaps roles: your RIGHT eye becomes primary click, left eye = right click
* Secondary wink: short deliberate hold (~0.18-0.50 s) = right click; sustained hold (~0.50 s+) = left-button drag until eye opens.
* VOICE (local, pilot_voice.py + commands.json): say a command and it runs. Face an open PALM with
  fingers spread toward the camera to mute voice input. Say "control c" etc. for Ctrl+letter.
  "pause listener" = silence voice only, "stop pilot" = close the desktop session.
* Webcam is assumed to sit top-middle of the screen, so "looking straight
  into the camera" is calibrated as the top-middle of the screen.
* Guided calibration at start (9 screen points + a wink calibration).
  Pilot saves your calibration and reuses it the next time you launch.

Install (run this with *Windows* Python, not inside WSL):
    pip install mediapipe opencv-python numpy pyautogui pynput vosk sounddevice
    (optional fuzzy phrases: install Ollama, then  ollama pull all-minilm)

Run:
    python pilot.py --dry-run        # test tracking WITHOUT moving your real mouse
    python pilot.py                  # the real thing
    python pilot.py --right          # right-eye wink = left click (left-eye = right click)
    python pilot.py --input auto     # let calibration pick head / eyes / hybrid
    python pilot.py --control joystick
    python pilot.py --recalibrate

Safety / controls
    Close BOTH eyes for ~1.2 s ........ pause / resume (works hands-free)
    F8 ................................ pause / resume   (global hotkey)
    F7 ................................ re-centre        (global hotkey)
    F9 ................................ recalibrate      (global hotkey)
    F10 ............................... quit             (global hotkey)
    Preview window keys: q/Esc quit, p pause, r recalibrate, w wink-calibrate,
                         c re-centre, m cycle cursor mode, i cycle input
    F6 (global) / V (preview) .......... pause / resume the voice listener only
    Say "dictate", then speak and pause: local Whisper inserts your text.
    Ctrl+C in the terminal also quits.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
import threading
import time
import urllib.request
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

warnings.filterwarnings("ignore", message=r".*SymbolDatabase\.GetPrototype\(\) is deprecated.*", category=UserWarning)

from pilot_paths import APP_DIR, cached_data, icon_path, migrate_settings, session_log
from pilot_snap import ClickSnapper, NumberOverlay, match_element_by_name
from pilot_ir import AutoCamera, IRCamera, has_ir_camera
from pilot_dictation import foreground_window, window_title
from pilot_ring import CursorTheme

try:
    from pilot_startup import signal_startup_ready
except ImportError:
    def signal_startup_ready():
        return False

try:
    from pilot_voice import VoiceSystem
except ImportError as _voice_err:  # pilot_voice.py missing -> run without voice
    VoiceSystem = None
    print(f"(voice disabled: {_voice_err})")

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = APP_DIR / "face_landmarker.task"
PROFILE_PATH = APP_DIR / "profile.json"

# MediaPipe 478-point mesh. Eye corners are ordered (image-left, image-right)
# in an un-mirrored frame so both eyes share the same horizontal convention.
EYE_R = (33, 133)       # subject's RIGHT eye (appears on the image left)
EYE_L = (362, 263)      # subject's LEFT  eye (appears on the image right)
EYE_R_LIDS = (159, 145) # upper/lower eyelid landmarks for EYE_R
EYE_L_LIDS = (386, 374) # upper/lower eyelid landmarks for EYE_L
IRIS_CENTRES = (468, 473)
PREVIEW_POINTS = (33, 133, 362, 263, 468, 473, 1)

# feature vector = [yaw deg, pitch deg, gaze_x, gaze_y]
FEATURE_FLOOR = np.array([0.5, 0.5, 0.004, 0.004])   # min std used when normalising
INPUT_SETS = {"head": [0, 1], "eyes": [2, 3], "hybrid": [0, 1, 2, 3]}
INPUT_ORDER = ["head", "eyes", "hybrid"]

# 3x3 calibration grid as screen fractions. The webcam is top-middle, so
# "look into the camera" is (0.5, 0.0).
CAL_POINTS = [
    (0.5, 0.0, "Look straight into the CAMERA (top-middle)"),
    (0.5, 0.5, "Look at the CENTRE of the screen"),
    (0.5, 1.0, "Look at the BOTTOM-middle"),
    (0.0, 0.5, "Look at the LEFT-middle"),
    (1.0, 0.5, "Look at the RIGHT-middle"),
    (0.0, 0.0, "Look at the TOP-LEFT corner"),
    (1.0, 0.0, "Look at the TOP-RIGHT corner"),
    (0.0, 1.0, "Look at the BOTTOM-LEFT corner"),
    (1.0, 1.0, "Look at the BOTTOM-RIGHT corner"),
]
GAZE_EMA = 0.25     # per-frame weight of the newest iris sample (lower = smoother)
SETTLE_S = 1.0      # time to move head/eyes to the dot before sampling
CAPTURE_S = 1.2     # sampling time per dot

DEFAULT_WINK = {
    "swap": False,   # True if eyeBlinkLeft turned out to be the user's right eye
    "left": {"enabled": True, "close": 0.50, "other_max": 0.40},
    "right": {"enabled": True, "close": 0.50, "other_max": 0.40},
}


class CalibrationAborted(Exception):
    pass


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def put_text(img, text, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def put_centered(img, text, cy, scale, color=(255, 255, 255), thick=2):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    put_text(img, text, ((img.shape[1] - tw) // 2, cy), scale, color, thick)


def beep(high=True):
    def _play():
        try:
            import winsound
            winsound.Beep(1000 if high else 600, 80)
        except Exception:
            pass
    threading.Thread(target=_play, daemon=True).start()


def check_platform():
    if sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower():
        sys.exit("This looks like WSL. WSL cannot reach your webcam or move the Windows cursor.\n"
                 "Run this script with the Windows Python instead, e.g. in PowerShell:\n"
                 "    py -3.12 pilot.py")


def ensure_model() -> Path:
    cached_model = cached_data(MODEL_PATH.name)
    if cached_model.exists() and cached_model.stat().st_size > 1_000_000:
        return cached_model
    script_dir = Path(__file__).resolve().parent
    for cand in (Path("face_landmarker.task"), script_dir / "face_landmarker.task"):
        if cand.exists() and cand.stat().st_size > 1_000_000:
            return cand
    APP_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading MediaPipe face_landmarker.task (~4 MB) ...")
    tmp = MODEL_PATH.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as resp, tmp.open("wb") as out:
            out.write(resp.read())
        tmp.replace(MODEL_PATH)
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        sys.exit(f"Could not download the model ({e}).\nDownload it manually from\n  {MODEL_URL}\n"
                 f"and save it as\n  {MODEL_PATH}")
    return MODEL_PATH


def _open_rgb_camera(index: int, width: int, height: int):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def open_camera_optional(index: int, width: int, height: int):
    ir_box = [False, 0.0]

    def _probe_ir():
        if index == 0 and sys.platform == "win32":
            t_ir = time.perf_counter()
            try:
                ir_box[0] = bool(has_ir_camera())
            except Exception:  # noqa: BLE001
                ir_box[0] = False
            ir_box[1] = (time.perf_counter() - t_ir) * 1000.0

    probe_t = threading.Thread(target=_probe_ir, daemon=True, name="ir-probe")
    probe_t.start()
    t_cam = time.perf_counter()
    cap = _open_rgb_camera(index, width, height)
    cam_ms = (time.perf_counter() - t_cam) * 1000.0
    probe_t.join(timeout=1.0)
    print(f"[startup] _open_rgb_camera took {cam_ms:.0f}ms; has_ir={ir_box[0]} ({ir_box[1]:.0f}ms)", flush=True)
    if cap is None:
        return None
    if ir_box[0]:
        return AutoCamera(cap, lambda: _open_rgb_camera(index, width, height), lambda: IRCamera())
    return cap


def open_camera(index: int, width: int, height: int):
    cap = open_camera_optional(index, width, height)
    if cap is None:
        sys.exit(f"Cannot open camera {index}. Try --camera 1, and close other apps using the webcam.")
    return cap


def read_frame(cam):
    ok, frame = cam.read()
    if not ok or frame is None:
        time.sleep(0.01)
        return None
    return frame


class _FrameGrabber:
    """Reads a live camera continuously on a daemon thread so cursor ticks hit 60-120 Hz."""

    def __init__(self, cam):
        self._cam = cam
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._last_seq = 0
        self._ok = True
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="cam-grabber")
        self._thread.start()

    @property
    def is_ir(self) -> bool:
        return bool(getattr(self._cam, "is_ir", False))

    def notify(self, t: float, face_ok: bool) -> bool:
        fn = getattr(self._cam, "notify", None)
        return bool(fn(t, face_ok)) if fn is not None else False

    def isOpened(self) -> bool:
        return not self._stop.is_set() and (not hasattr(self._cam, "isOpened") or bool(self._cam.isOpened()))

    def _run(self):
        while not self._stop.is_set():
            try:
                ok, frame = self._cam.read()
            except Exception:  # noqa: BLE001
                ok, frame = False, None
            with self._lock:
                self._ok = bool(ok and frame is not None)
                if self._ok:
                    self._frame = frame
                    self._seq += 1
            if not self._ok:
                self._stop.wait(0.01)

    def read(self):
        with self._lock:
            return (True, self._frame) if (self._ok and self._frame is not None) else (False, None)

    def poll_new(self):
        """Return (frame, is_new, ok) without blocking the cursor interpolation loop."""
        with self._lock:
            if not self._ok or self._frame is None:
                return None, False, False
            is_new = self._seq != self._last_seq
            self._last_seq = self._seq
            return self._frame, is_new, True

    def release(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        try:
            self._cam.release()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# face tracking (MediaPipe Face Landmarker, Tasks API)
# --------------------------------------------------------------------------- #
@dataclass
class Obs:
    t: float
    yaw: float            # degrees, sign is learned during calibration
    pitch: float
    gaze: np.ndarray      # (2,) iris offset in eye-widths (last valid value)
    gaze_fresh: bool
    blink_l: float        # USER's left eye, 0 = open .. 1 = closed
    blink_r: float
    jaw: float
    pts: np.ndarray       # (478, 2) normalised image coords

    def features(self) -> np.ndarray:
        return np.array([self.yaw, self.pitch, self.gaze[0], self.gaze[1]], float)


class FaceTracker:
    def __init__(self, model_path, swap_eyes: bool = False):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.lm = vision.FaceLandmarker.create_from_options(options)
        self.swap_eyes = swap_eyes
        self._last_ts = -1
        self.last_gaze = np.zeros(2)

    @staticmethod
    def head_angles(M) -> tuple[float, float]:
        """yaw/pitch of the face's forward axis (3rd column of the rotation)."""
        R = np.asarray(M, float)[:3, :3]
        f = R[:, 2]
        f = f / (np.linalg.norm(f) + 1e-9)
        yaw = math.degrees(math.atan2(f[0], abs(f[2])))
        pitch = math.degrees(math.atan2(f[1], math.hypot(f[0], f[2])))
        return yaw, pitch

    @staticmethod
    def eye_gaze(pix, a, b) -> Optional[np.ndarray]:
        """Iris offset from the eye-corner midpoint, in units of eye width,
        expressed along (corner->corner, perpendicular) so it survives head roll."""
        A, B = pix[a], pix[b]
        c = (A + B) / 2
        u = B - A
        w = float(np.linalg.norm(u))
        if w < 1.0:
            return None
        u = u / w
        v = np.array([-u[1], u[0]])
        cand = pix[list(IRIS_CENTRES)] - c
        d = cand[int(np.argmin(np.linalg.norm(cand, axis=1)))]   # iris nearest to this eye
        return np.array([d @ u, d @ v]) / w

    @staticmethod
    def eye_openness(pix, corners, lids) -> float:
        """Geometric eyelid openness (vertical lid gap / eye width), invariant to swap_eyes."""
        w = float(np.linalg.norm(pix[corners[1]] - pix[corners[0]]))
        if w < 1.0:
            return 0.0
        h = float(np.linalg.norm(pix[lids[1]] - pix[lids[0]]))
        return clamp((h / w - 0.10) / 0.12, 0.0, 1.0)

    def process(self, frame_bgr, t: float) -> Optional[Obs]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = int(t * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        res = self.lm.detect_for_video(mp_img, ts)
        if not res.face_landmarks or not res.facial_transformation_matrixes:
            return None

        pts = np.array([[p.x, p.y] for p in res.face_landmarks[0]], np.float32)
        pix = pts * np.array([w, h], np.float32)
        bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
        a, b = bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0)     # subject's L / R
        bl, br = (b, a) if self.swap_eyes else (a, b)

        yaw, pitch = self.head_angles(res.facial_transformation_matrixes[0])

        g_r = self.eye_gaze(pix, *EYE_R)
        g_l = self.eye_gaze(pix, *EYE_L)
        w_r = self.eye_openness(pix, EYE_R, EYE_R_LIDS) if g_r is not None else 0.0
        w_l = self.eye_openness(pix, EYE_L, EYE_L_LIDS) if g_l is not None else 0.0
        w_sum = w_r + w_l
        fresh = w_sum > 0.0
        if fresh:
            acc = np.zeros(2)
            if g_r is not None and w_r > 0.0:
                acc += w_r * g_r
            if g_l is not None and w_l > 0.0:
                acc += w_l * g_l
            self.last_gaze = acc / w_sum
        return Obs(t, yaw, pitch, self.last_gaze.copy(), fresh, bl, br,
                   bs.get("jawOpen", 0.0), pts)


# --------------------------------------------------------------------------- #
# filtering and mapping
# --------------------------------------------------------------------------- #
class OneEuro:
    """1-Euro filter (Casiez et al. 2012): heavy smoothing when slow, light when fast."""

    def __init__(self, min_cutoff: float, beta: float = 2.8, d_cutoff: float = 1.0,
                 scale: float = 2202.9, speed_floor: float = 0.015):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.scale = max(1.0, float(scale))
        self.speed_floor = max(0.0, float(speed_floor))
        self.reset()

    def reset(self, value=None, t=None):
        self.x = None if value is None else np.asarray(value, float).copy()
        self.t = t if value is not None else None
        self.dx = np.zeros(2)

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None or self.t is None:
            self.x, self.t, self.dx = x.copy(), t, np.zeros_like(x)
            return x.copy()
        dt = clamp(t - self.t, 1e-3, 0.10)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        speed_norm = float(np.linalg.norm(self.dx)) / self.scale
        eff_speed = max(0.0, speed_norm - self.speed_floor)
        cutoff = self.min_cutoff + self.beta * eff_speed
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


class Mapper:
    """Ridge regression: feature vector -> screen pixels. Because it is *learned*
    from the calibration dots, axis directions/signs never have to be guessed."""

    def __init__(self, lam: float = 0.25):
        self.lam = lam

    def fit(self, F, P, cols):
        self.cols = list(cols)
        X = np.asarray(F, float)[:, self.cols]
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), FEATURE_FLOOR[self.cols])
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        reg = self.lam * np.eye(Z.shape[1])
        reg[-1, -1] = 0.0                       # don't shrink the bias
        self.W = np.linalg.solve(Z.T @ Z + reg, Z.T @ np.asarray(P, float))
        return self

    def predict(self, f):
        z = (np.asarray(f, float)[self.cols] - self.mu) / self.sd
        return np.append(z, 1.0) @ self.W


def loo_error(F, P, cols, W, H):
    """Leave-one-out RMS error as % of screen width / height."""
    F, P = np.asarray(F, float), np.asarray(P, float)
    err = []
    for i in range(len(F)):
        keep = np.arange(len(F)) != i
        err.append(Mapper().fit(F[keep], P[keep], cols).predict(F[i]) - P[i])
    e = np.array(err)
    return (float(np.sqrt((e[:, 0] ** 2).mean()) / W * 100),
            float(np.sqrt((e[:, 1] ** 2).mean()) / H * 100))


def build_mapper(F, P, W, H, input_name, verbose=True):
    table = {name: loo_error(F, P, cols, W, H) for name, cols in INPUT_SETS.items()}
    if verbose:
        print("\nCalibration quality (leave-one-out error, % of screen; lower is better):")
        for name, (ex, ey) in table.items():
            print(f"  {name:7s} x \u00b1{ex:4.1f}%   y \u00b1{ey:4.1f}%")
    if input_name == "auto":
        input_name = min(table, key=lambda k: math.hypot(*table[k]))
    if verbose:
        print(f"Using input: {input_name}\n")
    return Mapper().fit(F, P, INPUT_SETS[input_name]), input_name


# --------------------------------------------------------------------------- #
# cursor engine (dynamic bubble smoothing)
# --------------------------------------------------------------------------- #
class CursorEngine:
    def __init__(self, W, H, mapper, gain=1.0, smoothing=0.6):
        self.W, self.H = W, H
        self.mapper = mapper
        self.gain = gain
        self.diag = max(1.0, math.hypot(W, H))
        self.scale = max(0.25, H / 1080.0)
        self.filt = OneEuro(
            min_cutoff=2.2 * (0.05 ** clamp(smoothing, 0.0, 1.0)),
            beta=2.8,
            scale=self.diag,
            speed_floor=0.015,
        )
        self.centre = np.array([(W - 1) / 2, (H - 1) / 2])
        self.half = np.array([W / 2, H / 2])
        self.offset = np.zeros(2)
        self.drag_offset = np.zeros(2)
        self.pos = self.centre.copy()
        self.hist: deque = deque(maxlen=90)
        self.last_t: Optional[float] = None
        self._feats: Optional[np.ndarray] = None   # features with gaze low-passed
        self.bubble = self.centre.copy()
        self._target = self.centre.copy()
        self._prev_raw: Optional[np.ndarray] = None
        self._pending_spike: Optional[np.ndarray] = None

    @staticmethod
    def _dt_alpha(a: float, dt: float) -> float:
        return 1.0 - (1.0 - clamp(a, 0.0, 1.0)) ** (dt * 30.0)

    def _smooth_feats(self, feats, dt: float = 1.0 / 30.0) -> np.ndarray:
        """Iris position is ~3x noisier than head angle, so low-pass just the gaze part."""
        f = np.asarray(feats, float).copy()
        if self._feats is not None:
            a = self._dt_alpha(GAZE_EMA, dt if dt > 0.0 else 1.0 / 30.0)
            f[2:] = a * f[2:] + (1.0 - a) * self._feats[2:]
        self._feats = f.copy()
        return f

    def _reject_spike(self, raw: np.ndarray, dt: float) -> np.ndarray:
        """Debounce impossible single-frame landmark glitches while passing real fast sweeps."""
        if self._prev_raw is not None and 0.0 < dt < 0.08:
            jump = float(np.hypot(raw[0] - self._prev_raw[0], raw[1] - self._prev_raw[1]))
            if jump > 0.22 * self.diag:
                if (self._pending_spike is not None
                        and float(np.hypot(raw[0] - self._pending_spike[0], raw[1] - self._pending_spike[1])) <= 0.15 * self.diag):
                    self._pending_spike = None
                    self._prev_raw = raw.copy()
                    return raw
                self._pending_spike = raw.copy()
                return self._prev_raw.copy()
        self._pending_spike = None
        self._prev_raw = raw.copy()
        return raw

    def _advance(self, step_dt: float, t: float) -> np.ndarray:
        # Stage 1: Resolution- and FPS-normalized bubble smoothing
        speed = float(np.hypot(self._target[0] - self.bubble[0], self._target[1] - self.bubble[1])) / self.scale
        bubble_alpha = self._dt_alpha(float(np.interp(speed, [0.0, 200.0], [0.025, 0.28])), step_dt)
        self.bubble = (bubble_alpha * self._target) + ((1.0 - bubble_alpha) * self.bubble)

        # Stage 2: Smooth continuous ramp from calm fine aiming to snappy cross-screen motion
        dist = float(np.hypot(self.bubble[0] - self.pos[0], self.bubble[1] - self.pos[1]))
        u = clamp((dist / self.scale) / 70.0, 0.0, 1.0)
        smooth_u = u * u * (3.0 - 2.0 * u)
        active_alpha = self._dt_alpha(0.06 + (0.34 - 0.06) * smooth_u, step_dt)
        self.pos = (active_alpha * self.bubble) + ((1.0 - active_alpha) * self.pos)

        # Screen boundary clamp
        self.pos = np.clip(self.pos, 0, [self.W - 1, self.H - 1])
        self.hist.append((t, self.pos.copy()))
        return self.pos

    def predict(self, feats) -> np.ndarray:
        p = self.mapper.predict(feats) + self.offset + self.drag_offset
        return self.centre + self.gain * (p - self.centre)

    def update(self, t, feats) -> np.ndarray:
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.1)
        self.last_t = t
        step_dt = dt if dt > 0.0 else 1.0 / 30.0
        # After release() seeded hist, warm-start OneEuro at self.pos to avoid a 1-frame unfiltered snap.
        if self.filt.x is None and self.hist:
            self.filt.reset(self.pos, max(0.0, t - step_dt))
        raw = self.predict(self._smooth_feats(feats, step_dt))
        raw = self._reject_spike(raw, step_dt)
        q = self.filt(raw, t)
        self._target = np.clip(q, 0, [self.W - 1, self.H - 1])
        return self._advance(step_dt, t)

    def step(self, t) -> np.ndarray:
        """Advance bubble-glide smoothing between camera frames for silky 60-120 Hz cursor updates."""
        if self.last_t is None:
            self.last_t = t
            return self.pos
        dt = clamp(t - self.last_t, 0.0, 0.05)
        self.last_t = t
        if dt <= 0.0:
            return self.pos
        return self._advance(dt, t)

    def sync_pos(self, x: float, y: float):
        pt = np.clip(np.array([x, y], float), 0, [self.W - 1, self.H - 1])
        self.pos = pt.copy()
        self.bubble = pt.copy()
        self._target = pt.copy()

    def recenter(self, feats):
        """Treat the current pose as 'looking at the screen centre'."""
        f = np.asarray(feats, float).copy()
        self._feats = f.copy()
        self.drag_offset[:] = 0.0
        self.offset = self.centre - self.mapper.predict(f)
        self.filt.reset()
        self.hist.clear()
        self._prev_raw = None
        self._pending_spike = None
        self.bubble = self.centre.copy()
        self._target = self.centre.copy()
        self.pos = self.centre.copy()

    def begin_drag(self, t, feats):
        """Pin predictions to self.pos at drag onset so eye squint adds zero jump."""
        f = self._smooth_feats(feats)
        raw = self.centre + self.gain * (self.mapper.predict(f) + self.offset - self.centre)
        g = self.gain if abs(self.gain) > 1e-6 else 1.0
        self.drag_offset = (self.pos - raw) / g
        self.release(t)
        # Keep the smoothed gaze state used for drag_offset so eyes/hybrid doesn't jump next frame.
        self._feats = f.copy()

    def end_drag(self, t):
        """Clear temporary drag bias and resume normal tracking smoothly."""
        self.drag_offset[:] = 0.0
        self.release(t)

    def rewind(self, t_back, max_dist: Optional[float] = None):
        """Jump back to where the cursor was just before a blink/wink started."""
        if not self.hist:
            return
        chosen = self.hist[-1][1]
        for ts, p in self.hist:
            if ts >= t_back:
                chosen = p
                break
        if max_dist is not None:
            delta = chosen - self.pos
            d = float(np.hypot(delta[0], delta[1]))
            if d > max_dist > 0.0:
                chosen = self.pos + delta * (max_dist / d)
        self.pos = chosen.copy()
        self.bubble = chosen.copy()
        self._target = chosen.copy()

    def release(self, t):
        """Resume after a freeze without a jump."""
        self._feats = None
        self.last_t = t
        self.filt.reset()
        self._prev_raw = None
        self._pending_spike = None
        self.bubble = self.pos.copy()
        self._target = self.pos.copy()
        self.hist.clear()
        self.hist.append((t, self.pos.copy()))


# --------------------------------------------------------------------------- #
# gesture detectors
# --------------------------------------------------------------------------- #
class WinkDetector:
    """Primary wink clicks at frames 4/11/18; secondary wink short hold right-clicks, long hold drags."""

    def __init__(self, prof, long_hold=0.14, drag_hold=0.40, min_frames=2,
                 freeze_thr=0.50, settle=0.10, pause_hold=1.2,
                 right_click_enabled=True, eye_drag_enabled=True, drag_open_frames=3):
        self.p = prof
        self.long_hold = float(long_hold)
        self.drag_hold = max(float(drag_hold), self.long_hold + 0.10)
        self.min_frames = min_frames
        self.freeze_thr, self.settle, self.pause_hold = float(freeze_thr), settle, pause_hold
        self.right_click_enabled = bool(right_click_enabled)
        self.eye_drag_enabled = bool(eye_drag_enabled)
        self.drag_open_frames = max(1, int(drag_open_frames))
        self.pause_armed = True
        self.clear()

    def clear(self, *, keep_pause: bool = False):
        self.state = {
            "left": {"since": None, "frames": 0, "miss_frames": 0, "fired_long": False, "peak": 0.0},
            "right": {"since": None, "frames": 0, "miss_frames": 0, "fired_long": False,
                      "armed_click": False, "dragging": False, "open_frames": 0, "peak": 0.0},
        }
        self.last_closed = -1e9
        self._idle_freeze_since: Optional[float] = None
        if not keep_pause:
            self.both_since: Optional[float] = None

    @property
    def is_eye_dragging(self) -> bool:
        return bool(self.state["right"]["dragging"])

    def cancel_drag(self):
        self.state["right"].update(since=None, frames=0, miss_frames=0, fired_long=False,
                                   armed_click=False, dragging=False, open_frames=0, peak=0.0)

    def update(self, t, bl, br, *, allow_toggle_pause: bool = True) -> list[tuple[str, bool]]:
        events = []
        both_shut = min(bl, br) >= 0.55

        # Secondary eye ("right"): short hold -> right click on release; sustained hold -> left-button drag
        cfg_r, st_r = self.p["right"], self.state["right"]
        close_r = min(float(cfg_r["close"]), 0.42)
        other_max_r = max(float(cfg_r["other_max"]), 0.54)
        if st_r["dragging"]:
            if br < min(float(cfg_r["close"]) * 0.70, 0.32):
                st_r["open_frames"] += 1
                if st_r["open_frames"] >= self.drag_open_frames:
                    events.append(("drag_end", True))
                    self.cancel_drag()
                    self.last_closed = t
            else:
                st_r["open_frames"] = 0
                st_r["peak"] = max(st_r["peak"], br)
        else:
            active_sec = cfg_r["enabled"] and (self.right_click_enabled or self.eye_drag_enabled)
            cond_r = (active_sec and not both_shut and br >= close_r and bl <= other_max_r
                      and (br - bl) >= 0.12)
            if cond_r:
                if st_r["since"] is None:
                    st_r["since"], st_r["frames"] = t, 0
                st_r["frames"] += 1
                st_r["miss_frames"] = 0
                st_r["peak"] = max(st_r["peak"], br)
                dur = t - st_r["since"]
                if self.eye_drag_enabled and dur >= self.drag_hold and st_r["frames"] >= self.min_frames:
                    st_r["dragging"] = True
                    st_r["armed_click"] = False
                    st_r["open_frames"] = 0
                    self.last_closed = -1e9
                    events.append(("drag_start", True))
                elif self.right_click_enabled and dur >= self.long_hold and st_r["frames"] >= self.min_frames:
                    if self.eye_drag_enabled:
                        st_r["armed_click"] = True
                    elif not st_r["fired_long"]:
                        st_r["fired_long"] = True
                        events.append(("right", True))
            elif st_r["since"] is not None:
                clearly_open = br < close_r * 0.72
                if both_shut or clearly_open:
                    if self.eye_drag_enabled and self.right_click_enabled and st_r["armed_click"] and not both_shut:
                        events.append(("right", True))
                    self.cancel_drag()
                else:
                    st_r["miss_frames"] += 1
                    if st_r["miss_frames"] > 2:
                        if self.eye_drag_enabled and self.right_click_enabled and st_r["armed_click"]:
                            events.append(("right", True))
                        self.cancel_drag()

        # Primary eye ("left"): suppressed while secondary-eye drag is active
        cfg_l, st_l = self.p["left"], self.state["left"]
        close_l = min(float(cfg_l["close"]), 0.42)
        other_max_l = max(float(cfg_l["other_max"]), 0.54)
        if st_r["dragging"]:
            st_l.update(since=None, frames=0, miss_frames=0, fired_long=False, peak=0.0)
        else:
            cond_l = (cfg_l["enabled"] and not both_shut and bl >= close_l and br <= other_max_l
                      and (bl - br) >= 0.12)
            if cond_l:
                if st_l["since"] is None:
                    st_l["since"], st_l["frames"] = t, 0
                st_l["frames"] += 1
                st_l["miss_frames"] = 0
                st_l["peak"] = max(st_l["peak"], bl)
                if st_l["frames"] in (4, 11, 18):
                    events.append(("left", True))
            elif st_l["since"] is not None:
                # Only fast-reset on a sharp drop once the eyelid has actually crossed below close_l.
                clearly_open = bl < close_l * 0.75 or (bl < close_l and bl < st_l["peak"] - 0.18)
                if both_shut or clearly_open:
                    st_l.update(since=None, frames=0, miss_frames=0, fired_long=False, peak=0.0)
                else:
                    st_l["miss_frames"] += 1
                    if st_l["miss_frames"] > 1:
                        st_l.update(since=None, frames=0, miss_frames=0, fired_long=False, peak=0.0)

        # Phase-aware freeze: lock aim during active winks, pauses, and brief blinks,
        # but never get stuck frozen on relaxed/downward-looking open eyes (common in IR).
        if st_r["dragging"]:
            self._idle_freeze_since = None
            if st_r["open_frames"] > 0 or bl >= 0.55:
                self.last_closed = t
        elif st_l["since"] is not None or st_r["since"] is not None or min(bl, br) >= 0.55:
            self._idle_freeze_since = None
            self.last_closed = t
        elif max(bl, br) >= self.freeze_thr:
            if self._idle_freeze_since is None:
                self._idle_freeze_since = t
            if t - self._idle_freeze_since < 0.45:
                self.last_closed = t
        else:
            self._idle_freeze_since = None

        if allow_toggle_pause and min(bl, br) >= 0.62:  # both eyes firmly shut -> pause / resume
            if self.both_since is None:
                self.both_since = t
            if self.pause_armed and t - self.both_since >= self.pause_hold:
                self.pause_armed = False
                events.append(("toggle_pause", False))
        else:
            self.both_since = None
            if max(bl, br) < 0.45:
                self.pause_armed = True
        return events

    def frozen(self, t) -> bool:
        return (t - self.last_closed) < self.settle


def analyse_wink(rest, left, right) -> dict:
    """rest/left/right: arrays (n, 2) of raw (eyeBlinkLeft, eyeBlinkRight)."""
    rest, left, right = (np.asarray(x, float) for x in (rest, left, right))

    def strongest(arr):
        d = np.abs(arr[:, 0] - arr[:, 1])
        idx = np.argsort(-d)[:max(5, len(arr) // 3)]
        return np.median(arr[idx], axis=0)

    open_ = np.median(rest, axis=0)
    wl, wr = strongest(left), strongest(right)
    score = (wl[0] - wl[1]) + (wr[1] - wr[0])           # >0: eyeBlinkLeft really is the user's left
    swap = bool(score < 0)
    li, ri = (1, 0) if swap else (0, 1)                 # indices of user's left / right eye

    out = {"swap": swap, "ok": abs(score) >= 0.3}
    for side, w, me, ot in (("left", wl, li, ri), ("right", wr, ri, li)):
        closed, other, op = float(w[me]), float(w[ot]), float(open_[me])
        out[side] = {
            "enabled": bool(closed - other >= 0.30),
            "close": float(clamp(op + 0.55 * (closed - op), 0.25, 0.70)),
            "other_max": float(clamp(other + 0.50 * (closed - other), 0.20, 0.60)),
        }
    return out


# --------------------------------------------------------------------------- #
# calibration UI (full-screen OpenCV window)
# --------------------------------------------------------------------------- #
_CV_ICON_HANDLES: dict[str, tuple[int, int]] = {}


def apply_cv_window_icon(title: str):
    """Apply Pilot's .ico logo to an OpenCV window's titlebar and Alt+Tab entry."""
    if sys.platform != "win32":
        return
    ico = icon_path()
    if ico is None:
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowW.restype = wintypes.HWND
        user32.LoadImageW.argtypes = (
            wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        )
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.SendMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        user32.SendMessageW.restype = ctypes.c_ssize_t

        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return
        key = str(ico)
        handles = _CV_ICON_HANDLES.get(key)
        if handles is None:
            IMAGE_ICON, LR_LOADFROMFILE = 1, 0x0010
            hsmall = user32.LoadImageW(None, key, IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
            hbig = user32.LoadImageW(None, key, IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
            handles = (int(hsmall or 0), int(hbig or 0))
            _CV_ICON_HANDLES[key] = handles
        WM_SETICON = 0x0080
        if handles[0]:
            user32.SendMessageW(hwnd, WM_SETICON, 0, handles[0])
        if handles[1]:
            user32.SendMessageW(hwnd, WM_SETICON, 1, handles[1])
    except Exception:  # noqa: BLE001
        pass


def bring_window_to_front(title: str, *, topmost: bool = True):
    """Raise an OpenCV window in front of other apps, especially after hidden wake launch."""
    try:
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1.0 if topmost else 0.0)
    except Exception:  # noqa: BLE001
        pass
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowW.restype = wintypes.HWND
        user32.IsIconic.argtypes = (wintypes.HWND,)
        user32.IsIconic.restype = wintypes.BOOL
        user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
        user32.ShowWindow.restype = wintypes.BOOL
        user32.SetWindowPos.argtypes = (
            wintypes.HWND, wintypes.HWND,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
        )
        user32.SetWindowPos.restype = wintypes.BOOL
        user32.GetForegroundWindow.argtypes = ()
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        kernel32.GetCurrentThreadId.argtypes = ()
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        user32.AttachThreadInput.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL)
        user32.AttachThreadInput.restype = wintypes.BOOL
        user32.BringWindowToTop.argtypes = (wintypes.HWND,)
        user32.BringWindowToTop.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
        user32.SetForegroundWindow.restype = wintypes.BOOL

        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return
        apply_cv_window_icon(title)
        SW_RESTORE, SW_SHOW = 9, 5
        HWND_TOPMOST = wintypes.HWND(-1)
        HWND_NOTOPMOST = wintypes.HWND(-2)
        SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW = 0x0002, 0x0001, 0x0040
        user32.ShowWindow(hwnd, SW_RESTORE if user32.IsIconic(hwnd) else SW_SHOW)
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        fg_hwnd = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        cur_tid = kernel32.GetCurrentThreadId()
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        if not topmost:
            user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
    except Exception:  # noqa: BLE001
        pass


class Fullscreen:
    NAME = "Pilot - calibration"

    def __init__(self, W, H):
        self.W, self.H = W, H
        self._focused = False
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.NAME, self.blank())
        cv2.waitKey(1)
        bring_window_to_front(self.NAME, topmost=True)

    def blank(self):
        return np.full((self.H, self.W, 3), 18, np.uint8)

    def show(self, img):
        cv2.imshow(self.NAME, img)
        if not self._focused:
            self._focused = True
            bring_window_to_front(self.NAME, topmost=True)
        if ((cv2.waitKey(1) & 0xFF) in (27, ord("q"))
                or cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) < 1):
            raise CalibrationAborted()

    def close(self):
        try:
            cv2.destroyWindow(self.NAME)
            cv2.waitKey(1)
        except cv2.error:
            pass


def draw_point_screen(img, mx, my, title, subtitle, idx, total, el, face_ok):
    H, W = img.shape[:2]
    s = H / 1080.0
    ty = int(0.74 * H) if my < H * 0.45 else int(0.26 * H)
    put_centered(img, f"[{idx + 1}/{total}]  {title}", ty, 1.2 * s, (255, 255, 255), max(1, int(2 * s)))
    put_centered(img, subtitle, ty + int(46 * s), 0.7 * s, (190, 190, 190), 1)
    if el < SETTLE_S:
        ring = int((22 + 60 * (1 - el / SETTLE_S)) * s)
        cv2.circle(img, (mx, my), ring, (120, 120, 120), max(1, int(3 * s)), cv2.LINE_AA)
    else:
        frac = clamp((el - SETTLE_S) / CAPTURE_S, 0, 1)
        cv2.ellipse(img, (mx, my), (int(36 * s),) * 2, -90, 0, 360 * frac, (0, 220, 0),
                    max(2, int(4 * s)), cv2.LINE_AA)
    cv2.circle(img, (mx, my), int(14 * s), (0, 200, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (mx, my), int(3 * s), (0, 0, 0), -1, cv2.LINE_AA)
    if not face_ok:
        put_centered(img, "face not detected - face the camera, check lighting", H - int(40 * s),
                     0.8 * s, (60, 60, 255), 2)
    return img


def capture_point(ui, cam, tracker, mx, my, title, subtitle, idx, total):
    t0 = time.perf_counter()
    got = []
    while True:
        frame = read_frame(cam)
        now = time.perf_counter()
        el = now - t0
        obs = tracker.process(frame, now) if frame is not None else None
        if frame is not None and hasattr(cam, "notify"):
            cam.notify(now, obs is not None)
        ok = obs is not None and obs.gaze_fresh and max(obs.blink_l, obs.blink_r) < 0.4
        if el >= SETTLE_S and ok:
            got.append(obs.features())
        ui.show(draw_point_screen(ui.blank(), mx, my, title, subtitle, idx, total, el, obs is not None))
        if el >= SETTLE_S + CAPTURE_S:
            break
    return np.median(np.array(got), axis=0) if len(got) >= 8 else None


def calibrate_pose(ui, cam, tracker, W, H):
    print("Calibration 1/2: follow the dots. Point your NOSE at each dot and keep your eyes on it.")
    inset = int(40 * H / 1080.0) + 10
    F, P = [], []
    for i, (fx, fy, label) in enumerate(CAL_POINTS):
        px, py = fx * (W - 1), fy * (H - 1)
        mx, my = int(clamp(px, inset, W - 1 - inset)), int(clamp(py, inset, H - 1 - inset))
        sub = ("Your webcam is right above this dot. Sit the way you normally will."
               if i == 0 else "Turn / tilt your head so your nose points at the dot, eyes on it.")
        feat = None
        for _ in range(3):
            feat = capture_point(ui, cam, tracker, mx, my, label, sub, i, len(CAL_POINTS))
            if feat is not None:
                break
        if feat is None:
            raise RuntimeError("Could not see your face during calibration.")
        F.append(feat)
        P.append([mx, my])
    F, P = np.array(F), np.array(P)
    span = F[:, :2].max(0) - F[:, :2].min(0)
    if span.min() < 2.0:
        print(f"WARNING: you moved your head very little (yaw span {span[0]:.1f}\u00b0, pitch span "
              f"{span[1]:.1f}\u00b0). Re-run with --recalibrate and turn your head more.")
    return F, P


def calibrate_wink(ui, cam, tracker):
    print("Calibration 2/2: wink test.")
    prev_swap = tracker.swap_eyes
    new_swap = prev_swap
    tracker.swap_eyes = False                    # collect RAW eyeBlinkLeft / eyeBlinkRight
    steps = [("rest", "Relax - keep BOTH eyes open", 1.8, 0.5),
             ("left", "Close ONLY your LEFT eye and hold it", 3.4, 1.4),
             ("right", "Close ONLY your RIGHT eye and hold it", 3.4, 1.4)]
    data = {}
    try:
        for key, text, dur, skip in steps:
            t0 = time.perf_counter()
            rows = []
            while True:
                frame = read_frame(cam)
                now = time.perf_counter()
                el = now - t0
                obs = tracker.process(frame, now) if frame is not None else None
                if frame is not None and hasattr(cam, "notify"):
                    cam.notify(now, obs is not None)
                img = ui.blank()
                s = ui.H / 1080.0
                put_centered(img, text, int(ui.H * 0.4), 1.4 * s, (255, 255, 255), max(1, int(2 * s)))
                put_centered(img, "(winks are detected from a few eye-closing measurements)"
                             if key == "rest" else "Get ready... then hold it until the bar fills",
                             int(ui.H * 0.4) + int(50 * s), 0.7 * s, (190, 190, 190), 1)
                bw = int(500 * s)
                x0, y0 = (ui.W - bw) // 2, int(ui.H * 0.55)
                cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + int(14 * s)), (90, 90, 90), 1)
                cv2.rectangle(img, (x0, y0), (x0 + int(bw * clamp(el / dur, 0, 1)), y0 + int(14 * s)),
                              (0, 220, 0), -1)
                if obs is None:
                    put_centered(img, "face not detected", int(ui.H * 0.7), 0.9 * s, (60, 60, 255), 2)
                elif el >= skip:
                    rows.append([obs.blink_l, obs.blink_r])
                ui.show(img)
                if el >= dur:
                    break
            if len(rows) < 8:
                raise RuntimeError("Could not see your face during wink calibration.")
            data[key] = np.array(rows)
        res = analyse_wink(data["rest"], data["left"], data["right"])
        if not res["ok"]:
            print("  Could not clearly separate your two eyes - using defaults. Try --recalibrate in good light.")
            res = copy.deepcopy(DEFAULT_WINK)
        new_swap = res["swap"]
        for side in ("left", "right"):
            if not res[side]["enabled"]:
                print(f"  Your {side} wink wasn't distinct enough from a blink -> {side} wink DISABLED.")
        return {k: res[k] for k in ("swap", "left", "right")}
    finally:
        tracker.swap_eyes = new_swap


# --------------------------------------------------------------------------- #
# profile persistence
# --------------------------------------------------------------------------- #
def load_profile(W, H) -> dict:
    try:
        d = json.loads(PROFILE_PATH.read_text())
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(d, dict) or not all(k in d for k in ("F", "P", "wink")):
        return {}
    screen = d.get("screen")
    if screen != [W, H]:
        if (isinstance(screen, (list, tuple)) and len(screen) == 2
                and screen[0] > 0 and screen[1] > 0 and isinstance(d["P"], list) and d["P"]):
            sx, sy = W / screen[0], H / screen[1]
            d["P"] = [[round(float(x) * sx, 2), round(float(y) * sy, 2)] for x, y in d["P"]]
            d["screen"] = [W, H]
        else:
            return {}
    return d


def save_profile(d: dict):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(PROFILE_PATH)


def ensure_calibration(profile, cam, tracker, W, H, force_pose=False, force_wink=False):
    need_pose = force_pose or "F" not in profile
    need_wink = force_wink or "wink" not in profile
    if not (need_pose or need_wink):
        return profile
    ui = Fullscreen(W, H)
    try:
        if need_pose:
            F, P = calibrate_pose(ui, cam, tracker, W, H)
            profile["F"], profile["P"] = F.tolist(), P.tolist()
        if need_wink:
            profile["wink"] = calibrate_wink(ui, cam, tracker)
    finally:
        ui.close()
    profile["screen"] = [W, H]
    save_profile(profile)
    return profile


# --------------------------------------------------------------------------- #
# mouse, hotkeys, preview
# --------------------------------------------------------------------------- #
_WIN_MOUSE_TYPES = None


def _win_send_mouse(flags: int, x: Optional[int] = None, y: Optional[int] = None, W: int = 1, H: int = 1) -> bool:
    """Dispatch native Win32 SendInput mouse event so dragging holds across OS/browser windows."""
    if sys.platform != "win32":
        return False
    global _WIN_MOUSE_TYPES
    try:
        import ctypes
        from ctypes import wintypes

        if _WIN_MOUSE_TYPES is None:
            class _MOUSEINPUT(ctypes.Structure):
                _fields_ = [
                    ("dx", wintypes.LONG),
                    ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD),
                    ("dwExtraInfo", ctypes.c_size_t),
                ]

            class _INPUT(ctypes.Structure):
                _fields_ = [("type", wintypes.DWORD), ("mi", _MOUSEINPUT)]

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
            user32.SendInput.restype = wintypes.UINT
            _WIN_MOUSE_TYPES = (user32, _MOUSEINPUT, _INPUT)

        user32, _MOUSEINPUT, _INPUT = _WIN_MOUSE_TYPES
        dx = dy = 0
        if x is not None and y is not None:
            flags |= 0x8001  # MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_MOVE
            dx = int(round(clamp(x, 0, max(W - 1, 1)) * 65535 / max(W - 1, 1)))
            dy = int(round(clamp(y, 0, max(H - 1, 1)) * 65535 / max(H - 1, 1)))
        inp = _INPUT(type=0, mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0))
        return user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) == 1
    except Exception:  # noqa: BLE001
        return False


class Mouse:
    def __init__(self, dry=False):
        self.dry = dry
        self._pg = None
        self._pg_lock = threading.Lock()
        self.W = 0
        self.H = 0
        self.x = 0
        self.y = 0
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
                user32.GetSystemMetrics.restype = ctypes.c_int
                user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
                user32.GetCursorPos.restype = wintypes.BOOL
                w = int(user32.GetSystemMetrics(0))
                h = int(user32.GetSystemMetrics(1))
                pt = wintypes.POINT()
                if w > 0 and h > 0:
                    self.W, self.H = w, h
                    if user32.GetCursorPos(ctypes.byref(pt)):
                        self.x, self.y = int(pt.x), int(pt.y)
            except Exception:  # noqa: BLE001
                self.W = self.H = 0
        if self.W <= 0 or self.H <= 0:
            size = self.pg.size()
            self.W, self.H = int(size[0]), int(size[1])
            pos = self.pg.position()
            self.x, self.y = int(pos[0]), int(pos[1])

    @property
    def pg(self):
        if self._pg is None:
            with self._pg_lock:
                if self._pg is None:
                    try:
                        import pyautogui
                    except Exception as e:  # noqa: BLE001
                        sys.exit(f"pyautogui is required ({e}). pip install pyautogui")
                    pyautogui.FAILSAFE = False
                    pyautogui.PAUSE = 0
                    self._pg = pyautogui
        return self._pg

    def move(self, x, y):
        self.x, self.y = int(x), int(y)
        if not self.dry:
            if not _win_send_mouse(0, self.x, self.y, self.W, self.H):
                self.pg.moveTo(self.x, self.y, _pause=False)

    def click(self, button="left"):
        if self.dry:
            print(f"[DRY RUN] Click {button} at ({self.x}, {self.y})")
            return
        if button == "left":
            if _win_send_mouse(0x0002 | 0x0004):
                return
        elif button == "right":
            if _win_send_mouse(0x0008 | 0x0010):
                return
        self.pg.click(button=button, _pause=False)

    def down(self, button="left"):
        if self.dry:
            print(f"[DRY RUN] Mouse down {button} at ({self.x}, {self.y})")
            return
        flag = 0x0002 if button == "left" else 0x0008
        if not _win_send_mouse(flag):
            self.pg.mouseDown(button=button, _pause=False)

    def up(self, button="left"):
        if self.dry:
            print(f"[DRY RUN] Mouse up {button} at ({self.x}, {self.y})")
            return
        flag = 0x0004 if button == "left" else 0x0010
        if not _win_send_mouse(flag):
            self.pg.mouseUp(button=button, _pause=False)


class Controls:
    def __init__(self):
        self._lock = threading.Lock()
        self._pending: set = set()

    def push(self, cmd):
        with self._lock:
            self._pending.add(cmd)

    def take(self, cmd) -> bool:
        with self._lock:
            if cmd in self._pending:
                self._pending.discard(cmd)
                return True
            return False

    def clear(self):
        with self._lock:
            self._pending.clear()


def start_hotkeys(ctl: Controls):
    try:
        from pynput import keyboard
    except Exception:  # noqa: BLE001
        print("(pynput not installed - global F7-F10 hotkeys disabled; use the preview window keys)")
        return None
    K = keyboard.Key
    table = {K.f6: "voice", K.f7: "reset", K.f8: "pause", K.f9: "recal", K.f10: "quit"}

    def on_press(key):
        cmd = table.get(key)
        if cmd:
            ctl.push(cmd)

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()
    return listener


@dataclass
class Hud:
    state: str = "TRACKING"
    input: str = "head"
    pos: tuple = (0, 0)
    screen: tuple = (1920, 1080)
    flash: str = ""
    fps: float = 0.0
    dragging: bool = False
    right_swap: bool = False
    ir: bool = False
    voice: str = ""
    heard: str = ""


STATE_COLOURS = {"TRACKING": (0, 220, 0), "PAUSED": (0, 165, 255),
                 "NO FACE": (0, 0, 255), "FROZEN": (0, 255, 255),
                 "DICTATING": (255, 200, 0)}
KEYMAP = {27: "quit"}


class Preview:
    NAME = "Pilot"

    def __init__(self, width=1200, screen=None):
        if screen:
            max_w = int(screen[0] * 0.85)
            max_w_from_h = int(screen[1] * 0.85 * 4 / 3)
            width = min(width, max(480, max_w), max(480, max_w_from_h))
        self.width, self.height = int(width), int(round(width * 3 / 4))
        self.screen, self._placed = screen, False
        cv2.namedWindow(self.NAME, cv2.WINDOW_AUTOSIZE)

    def render(self, frame, obs: Optional[Obs], hud: Hud):
        flipped = cv2.flip(frame, 1)                               # mirror: feels natural
        h, w = flipped.shape[:2]
        W2, H2 = self.width, self.height
        s = W2 / 480.0
        scale = min(W2 / max(w, 1), H2 / max(h, 1))
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(flipped, (rw, rh))
        if rw == W2 and rh == H2:
            img = resized
            ox = oy = 0
        else:
            img = np.zeros((H2, W2, 3), dtype=np.uint8)
            ox, oy = (W2 - rw) // 2, (H2 - rh) // 2
            img[oy:oy + rh, ox:ox + rw] = resized
        if obs is not None:
            dot_r = max(2, int(round(2 * s)))
            for i in PREVIEW_POINTS:
                cv2.circle(img, (ox + int((1 - obs.pts[i, 0]) * rw), oy + int(obs.pts[i, 1] * rh)), dot_r,
                           (0, 255, 255), -1, cv2.LINE_AA)
        colour = STATE_COLOURS.get(hud.state, (255, 255, 255))
        if hud.state == "PAUSED":
            state_label = "PAUSED (look at cam + close eyes 1.2s / 'resume')"
        else:
            state_label = hud.state
        if hud.right_swap:
            state_label += " [R-SWAP]"
        if hud.ir:
            state_label += " [IR]"
        th1 = max(1, int(round(s)))
        th2 = max(1, int(round(1.6 * s)))
        put_text(img, state_label + ("  [DRAG]" if hud.dragging else ""),
                 (int(8 * s), int(22 * s)), 0.60 * s, colour, th2)
        put_text(img, f"{hud.input} | {hud.fps:4.0f} fps",
                 (int(8 * s), int(44 * s)), 0.48 * s, thick=th1)
        if obs is not None:
            put_text(img, f"yaw {obs.yaw:+5.1f}  pitch {obs.pitch:+5.1f}",
                     (int(8 * s), int(64 * s)), 0.48 * s, thick=th1)
            # Label bars according to --right swap:
            bars = (("R*", obs.blink_r), ("L", obs.blink_l)) if hud.right_swap else (("L*", obs.blink_l), ("R", obs.blink_r))
            bar_w = int(22 * s)
            bar_h = int(48 * s)
            bar_y1 = H2 - int(22 * s)
            bar_y0 = bar_y1 - bar_h
            for k, (name, v) in enumerate(bars):
                x = int((10 + k * 34) * s)
                cv2.rectangle(img, (x, bar_y0), (x + bar_w, bar_y1), (255, 255, 255), max(1, int(round(s))))
                cv2.rectangle(img, (x, bar_y1 - int(bar_h * clamp(v, 0, 1))), (x + bar_w, bar_y1),
                              (0, 200, 255), -1)
                put_text(img, name, (x + int(4 * s), H2 - int(6 * s)), 0.48 * s, thick=th1)
        if hud.flash:
            put_centered(img, hud.flash, int(H2 * 0.5), 1.0 * s, (0, 255, 0), max(2, int(round(2 * s))))
        mw, mh = int(128 * s), int(80 * s)                          # mini screen map
        x0, y0 = W2 - mw - int(8 * s), H2 - mh - int(8 * s)
        cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), (255, 255, 255), max(1, int(round(s))))
        cv2.rectangle(img, (x0 + mw // 2 - int(5 * s), y0 - int(4 * s)),
                      (x0 + mw // 2 + int(5 * s), y0), (0, 200, 255), -1)
        sw, sh = hud.screen
        cv2.circle(img, (x0 + int(hud.pos[0] / max(sw - 1, 1) * mw),
                         y0 + int(hud.pos[1] / max(sh - 1, 1) * mh)), max(3, int(round(4 * s))), (0, 0, 255), -1)
        put_text(img, "Pause: close eyes 1.2s | Unpause: look at cam + 1.2s | 'dictate' | 'stop pilot'",
                 (int(8 * s), int(84 * s)), 0.30 * s, thick=th1)
        if hud.voice:
            vcol = (0, 220, 0) if "LISTENING" in hud.voice else (0, 165, 255)
            put_text(img, hud.voice, (int(8 * s), int(102 * s)), 0.42 * s, vcol, th1)
        if hud.heard:
            put_text(img, hud.heard[:60], (int(8 * s), int(118 * s)), 0.38 * s, (255, 255, 255), th1)
        return img

    def show(self, img) -> int:
        cv2.imshow(self.NAME, img)
        if not self._placed:
            if self.screen:
                try:   # center horizontally near bottom-right without going off-screen
                    tx = max(20, min(self.screen[0] - img.shape[1] - 20, (self.screen[0] - img.shape[1]) // 2))
                    ty = max(20, min(self.screen[1] - img.shape[0] - 60, (self.screen[1] - img.shape[0]) // 2))
                    cv2.moveWindow(self.NAME, tx, ty)
                except Exception:  # noqa: BLE001
                    pass
            bring_window_to_front(self.NAME, topmost=False)
            self._placed = True
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) < 1:
            return 27
        return key


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Head/eye cursor control with frame-counted wink clicking",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--cam-width", type=int, default=640)
    p.add_argument("--cam-height", type=int, default=480)
    p.add_argument("--input", choices=INPUT_ORDER + ["auto"], default="head",
                   help="what drives the cursor: head pose, iris gaze, both, or best-by-calibration")
    p.add_argument("--gain", type=float, default=1.0, help=">1 reaches the edges with smaller movements")
    p.add_argument("--smoothing", type=float, default=0.6, help="0 = raw/jittery .. 1 = very smooth")
    p.add_argument("--deadband", type=float, default=1.5, help="ignore moves under N px")
    p.add_argument("--long-hold", type=float, default=0.14,
                   help="seconds the secondary eye must stay closed for a single right click")
    p.add_argument("--drag-hold", type=float, default=0.40,
                   help="seconds the secondary eye must stay closed to start dragging")
    p.add_argument("--right", action="store_true",
                   help="swap eyes: RIGHT-eye wink = left click, LEFT-eye wink = right click")
    p.add_argument("--pause-hold", type=float, default=1.2,
                   help="seconds both eyes must be shut to toggle pause")
    p.add_argument("--no-right-click", action="store_true", help="disable right-wink = right click")
    p.add_argument("--no-eye-drag", action="store_true",
                   help="disable holding the secondary eye to drag")
    p.add_argument("--click-snap-radius", type=int, default=36,
                   help="px radius to nudge clicks onto nearest clickable UI button/link (0 disables)")
    p.add_argument("--no-click-snap", action="store_true",
                   help="disable snapping clicks onto nearby UI Automation controls")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--from-wake", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true", help="track and show everything but never touch the mouse")
    p.add_argument("--paused", "--start-paused", dest="start_paused", action="store_true",
                   help="start with cursor control paused (close both eyes ~1.2s or say 'resume pilot')")
    g = p.add_argument_group("voice")
    g.add_argument("--no-voice", action="store_true", help="run without the voice listener")
    g.add_argument("--no-hand-mute", action="store_true",
                   help="disable voice muting by a camera-facing open palm with fingers spread")
    g.add_argument("--hand-every", type=int, default=3, help="check for a hand every N camera frames")
    g.add_argument("--commands", default=None, help="path to commands.json (default: next to pilot.py)")
    g.add_argument("--mic", default=None, help="microphone device index or name (default: system default)")
    g.add_argument("--vosk-model", default=None, help="folder of a Vosk model (default: auto-download small en-US)")
    g.add_argument("--voice-confidence", type=float, default=None,
                   help="minimum Vosk word confidence for a direct phrase match (default from commands.json)")
    g.add_argument("--embed-backend", choices=["ollama", "st", "none"], default="none",
                   help="fuzzy phrase matching: Ollama embeddings, a sentence-transformers model/folder, or off")
    g.add_argument("--embed-model", default="all-minilm",
                   help="Ollama model name, or sentence-transformers name/folder (e.g. your fine-tuned weights)")
    g.add_argument("--embed-threshold", type=float, default=0.60, help="minimum cosine similarity for a fuzzy match")
    g.add_argument("--embed-margin", type=float, default=0.04,
                   help="best match must beat the next different command by this much")
    g.add_argument("--voice-verbose", action="store_true", help="print every transcript and fuzzy-match scores")
    g.add_argument("--whisper-model", default="base.en", help="local Whisper dictation model from Pilot's cache")
    g.add_argument("--dictation-gap", type=float, default=0.75, help="seconds of pause flushing a live-dictated clause (0.2 to 5)")
    return p.parse_args(argv)


def make_wink(profile, args) -> WinkDetector:
    wp = copy.deepcopy(profile["wink"])
    if args.right:                                  # swap roles AND per-eye thresholds
        wp["left"], wp["right"] = wp["right"], wp["left"]
    return WinkDetector(
        wp,
        long_hold=args.long_hold,
        drag_hold=args.drag_hold,
        pause_hold=args.pause_hold,
        right_click_enabled=not args.no_right_click,
        eye_drag_enabled=not args.no_eye_drag,
    )


def run(args, *, on_calibrated=None, startup_ring=None):
    with session_log("pilot.run"):
        return _run(args, on_calibrated=on_calibrated, startup_ring=startup_ring)


def _run(args, *, on_calibrated=None, startup_ring=None):
    t_start = time.perf_counter()
    check_platform()
    migrate_settings()
    t_mouse = time.perf_counter()
    mouse = Mouse(dry=args.dry_run)
    W, H = mouse.W, mouse.H
    mouse_ms = (time.perf_counter() - t_mouse) * 1000.0
    model = ensure_model()
    profile = {} if args.recalibrate else load_profile(W, H)
    profile_ready = bool(profile and "F" in profile and "wink" in profile)
    from_wake = bool(getattr(args, "from_wake", False))
    startup_waiting = (startup_ring is not None) or from_wake
    cam = None
    ctl = Controls()
    hotkeys = None
    preview = None
    dragging = False
    voice = None
    snapper = None if (args.no_click_snap or args.click_snap_radius <= 0) else ClickSnapper(
        radius=args.click_snap_radius
    )
    uia_query = snapper if snapper is not None else ClickSnapper(radius=0)
    overlay = NumberOverlay(W, H)
    cursor_theme = CursorTheme(enabled=not args.dry_run)

    def _move_and_sync(tx: int, ty: int):
        nonlocal last_sent
        cx = int(clamp(tx, 0, W - 1))
        cy = int(clamp(ty, 0, H - 1))
        engine.sync_pos(cx, cy)
        mouse.move(cx, cy)
        last_sent = (cx, cy)

    def _target_fg_hwnd():
        fg = foreground_window()
        if fg and window_title(fg) in ("Pilot", "Pilot - calibration"):
            return None
        return fg

    def release_drag(t=None):
        nonlocal dragging
        if dragging:
            mouse.up()
            dragging = False
            wink.cancel_drag()
            engine.end_drag(time.perf_counter() if t is None else t)

    tracker_box = [None, None, 0.0]

    def _init_tracker():
        t_tr = time.perf_counter()
        try:
            tracker_box[0] = FaceTracker(model)
        except BaseException as exc:  # noqa: BLE001
            tracker_box[1] = exc
        finally:
            tracker_box[2] = (time.perf_counter() - t_tr) * 1000.0

    tracker = None
    tracker_thread = threading.Thread(target=_init_tracker, daemon=True, name="tracker-init")
    tracker_thread.start()
    voice_box = [None, None, 0.0]
    voice_init_thread = None
    voice_failed = False

    def _init_voice():
        t_v = time.perf_counter()
        try:
            vs = VoiceSystem(args, mouse, Path(__file__).resolve().parent)
            vs.start()
            voice_box[0] = vs
        except BaseException as exc:  # noqa: BLE001
            voice_box[1] = exc
        finally:
            voice_box[2] = (time.perf_counter() - t_v) * 1000.0

    try:
        # Initialize & start VoiceSystem in parallel with camera & tracker when already calibrated.
        if profile_ready and not args.no_voice and VoiceSystem is not None:
            voice_init_thread = threading.Thread(target=_init_voice, daemon=True, name="voice-init")
            voice_init_thread.start()
        t_cam = time.perf_counter()
        raw_cam = open_camera(args.camera, args.cam_width, args.cam_height)
        is_live_cam = isinstance(raw_cam, (cv2.VideoCapture, AutoCamera, IRCamera))
        cam = _FrameGrabber(raw_cam) if is_live_cam else raw_cam
        cam_ms = (time.perf_counter() - t_cam) * 1000.0
        tracker_thread.join()
        if voice_init_thread is not None:
            voice_init_thread.join()
            voice_init_thread = None
            if voice_box[1] is not None:
                voice_failed = True
                print(f"[voice] unavailable: {voice_box[1]}", flush=True)
            else:
                voice = voice_box[0]
                voice_box[0] = None
        if tracker_box[1] is not None:
            raise tracker_box[1]
        tracker = tracker_box[0]
        print(
            f"[startup] mouse={mouse_ms:.0f}ms, camera={cam_ms:.0f}ms, "
            f"tracker={tracker_box[2]:.0f}ms, voice_init={voice_box[2]:.0f}ms, "
            f"total={(time.perf_counter() - t_start) * 1000:.0f}ms",
            flush=True,
        )
        hotkeys = start_hotkeys(ctl)
        if not profile_ready:
            if startup_ring is not None:
                startup_ring.stop(ok=False)
                startup_ring = None
            if from_wake:
                signal_startup_ready()
            startup_waiting = False
        try:
            profile = ensure_calibration(profile, cam, tracker, W, H)
        except CalibrationAborted:
            print("Calibration aborted.")
            return
        ctl.clear()
        if on_calibrated is not None:
            on_calibrated()
        tracker.swap_eyes = profile["wink"]["swap"]
        F, P = np.array(profile["F"]), np.array(profile["P"])
        cam_yaw = clamp(float(F[0, 0]), -18.0, 18.0) if F.ndim == 2 and F.shape[0] > 0 else 0.0
        cam_pitch = clamp(float(F[0, 1]), -18.0, 18.0) if F.ndim == 2 and F.shape[0] > 0 else 0.0
        mapper, input_name = build_mapper(F, P, W, H, args.input)
        engine = CursorEngine(W, H, mapper, args.gain, args.smoothing)
        engine.sync_pos(mouse.x, mouse.y)
        preview = None
        wink = make_wink(profile, args)
        if voice is None and not voice_failed and not args.no_voice and VoiceSystem is not None:
            voice = VoiceSystem(args, mouse, Path(__file__).resolve().parent)
            voice.start()

        paused, was_frozen, was_dictating = args.start_paused, False, False
        ring_deadline = time.perf_counter() + 10.0
        last_sent = None
        flash_text, flash_until = "", 0.0
        lost_since = None
        cam_lost_since: Optional[float] = None
        cam_retry_at = 0.0
        cam_backoff = 0.5
        fps, prev_t = 0.0, time.perf_counter()
        next_cursor_tick = prev_t
        hud = Hud(screen=(W, H), right_swap=args.right)
        init_state = "PAUSED" if paused else "ACTIVE"
        swap_str = " [SWAP: Right=click, Left=right-click]" if args.right else ""
        print(f"Running. Cursor control is {init_state}{swap_str}. Close eyes ~1.2s to pause/resume, "
              f"or use voice ('center cursor', 'recalibrate', 'dictate', 'show numbers', 'stop pilot').")

        def _is_dictating() -> bool:
            return voice is not None and voice.engine.status in ("DICTATING", "TRANSCRIBING")

        def _update_cursor_theme():
            if startup_waiting or startup_ring is not None:
                return
            if _is_dictating():
                cursor_theme.set_mode("mic")
            elif paused:
                cursor_theme.set_mode("normal")
            else:
                cursor_theme.set_mode("pilot")

        def _finish_startup():
            nonlocal startup_ring, startup_waiting, preview
            if startup_ring is not None:
                startup_ring.stop(ok=True)
                startup_ring = None
            if startup_waiting:
                if from_wake:
                    signal_startup_ready()
                    time.sleep(0.03)
                startup_waiting = False
            _update_cursor_theme()
            if preview is None and not args.no_preview:
                preview = Preview(screen=(W, H))

        def set_paused(new_paused: bool, t_now: float, note: str = ""):
            nonlocal paused, flash_text, flash_until
            paused = bool(new_paused)
            beep(not paused)
            if paused:
                release_drag(t_now)
            else:
                engine.release(t_now)
            _update_cursor_theme()
            flash_text, flash_until = ("PAUSED" if paused else "RESUMED"), t_now + 0.9
            status_str = "PAUSED" if paused else "ACTIVE"
            suffix = f" ({note})" if note else ""
            print(f"[CURSOR CONTROL] {status_str}{suffix}", flush=True)

        def _sync_dictation(t_now: float) -> bool:
            nonlocal was_dictating, was_frozen
            dictating = _is_dictating()
            if dictating and not was_dictating:
                release_drag(t_now)
                wink.clear()
                cursor_theme.set_mode("mic")
                was_dictating = True
            elif was_dictating and not dictating:
                engine.release(t_now)
                wink.clear()
                was_frozen = False
                was_dictating = False
                _update_cursor_theme()
            return dictating

        def _handle_voice(frame_or_none, t_now: float) -> bool:
            nonlocal flash_text, flash_until, dragging, last_sent
            if voice is None:
                return False
            stop_all = False
            for b in voice.pump(frame_or_none, t_now):
                if isinstance(b, tuple):
                    kind, arg = b
                    if kind == "click_element":
                        fg = _target_fg_hwnd()
                        els = uia_query.enumerate_clickable(fg, W, H, max_items=500) if fg else []
                        hit = match_element_by_name(els, str(arg))
                        if hit is not None:
                            overlay.hide()
                            cx, cy = hit.center
                            _move_and_sync(cx, cy)
                            mouse.click("left")
                            flash_text, flash_until = f"CLICK {hit.name[:18]}", t_now + 0.8
                            print(f"[UIA] clicked {hit.name!r} at ({cx}, {cy})", flush=True)
                        else:
                            flash_text, flash_until = f"NOT FOUND: {str(arg)[:14]}", t_now + 1.0
                            print(f"[UIA] no visible control matching {arg!r}", flush=True)
                    elif kind == "click_number":
                        hit = overlay.lookup(int(arg))
                        if hit is not None:
                            overlay.hide()
                            cx, cy = hit.center
                            _move_and_sync(cx, cy)
                            mouse.click("left")
                            flash_text, flash_until = f"CLICK #{hit.index}", t_now + 0.7
                            print(f"[UIA] clicked #{hit.index} ({hit.name!r}) at ({cx}, {cy})", flush=True)
                        else:
                            flash_text, flash_until = f"NO #{arg}", t_now + 0.8
                elif b == "show_numbers":
                    fg = _target_fg_hwnd()
                    els = uia_query.enumerate_clickable(fg, W, H) if fg else []
                    if els:
                        overlay.show(els, owner_hwnd=fg)
                        flash_text, flash_until = f"{len(els)} NUMBERS", t_now + 0.8
                        print(f"[UIA] showing {len(els)} numbered targets", flush=True)
                    else:
                        overlay.hide()
                        flash_text, flash_until = "NO TARGETS", t_now + 0.9
                elif b == "hide_numbers":
                    overlay.hide()
                    flash_text, flash_until = "NUMBERS HIDDEN", t_now + 0.6
                elif b == "mouse_down" and not dragging:
                    dx, dy = int(round(engine.pos[0])), int(round(engine.pos[1]))
                    mouse.move(dx, dy)
                    last_sent = (dx, dy)
                    mouse.down("left")
                    dragging = True
                    flash_text, flash_until = "HOLD CLICK", t_now + 0.7
                elif b == "mouse_up":
                    if dragging:
                        release_drag(t_now)
                        flash_text, flash_until = "RELEASED", t_now + 0.7
                elif b == "stop_all":
                    stop_all = True
                elif b == "pause_pilot" and not paused:
                    set_paused(True, t_now, "voice")
                elif b == "resume_pilot" and paused:
                    set_paused(False, t_now, "voice")
                elif b == "recenter":
                    ctl.push("reset")
                elif b in ("recal", "wink", "input", "swap_eyes"):
                    ctl.push(b)
            return stop_all

        if startup_waiting or startup_ring is not None:
            while startup_waiting or startup_ring is not None:
                if ctl.take("quit"):
                    return
                if voice is None or voice.engine.status != "STARTING" or time.perf_counter() >= ring_deadline:
                    _finish_startup()
                    break
                time.sleep(0.01)
        else:
            _finish_startup()
        prev_t = time.perf_counter()
        next_cursor_tick = prev_t
        print(f"[startup] ready and active in {prev_t - t_start:.2f}s", flush=True)

        while True:
            is_new_frame = True
            if hasattr(cam, "poll_new"):
                frame, is_new_frame, ok = cam.poll_new()
                if not ok:
                    frame = None
            else:
                frame = read_frame(cam) if cam is not None else None
            now = time.perf_counter()
            if overlay.visible and overlay.owner_hwnd is not None:
                cur_fg = foreground_window()
                if cur_fg != overlay.owner_hwnd:
                    overlay.hide()
            if hasattr(cam, "poll_new") and frame is not None and not is_new_frame:
                if voice is not None and not voice.events.empty():
                    if _handle_voice(None, now):
                        print("[VOICE] closing the Pilot session")
                        break
                dictating = _sync_dictation(now)
                # 120 Hz smooth cursor interpolation between camera frames.
                if not paused and not was_frozen and not dictating and lost_since is None and now >= next_cursor_tick:
                    next_cursor_tick = now + 1.0 / 120.0
                    engine.step(now)
                    x, y = int(round(engine.pos[0])), int(round(engine.pos[1]))
                    if last_sent is None or math.hypot(x - last_sent[0], y - last_sent[1]) >= args.deadband:
                        mouse.move(x, y)
                        last_sent = (x, y)
                if ctl.take("quit"):
                    break
                time.sleep(0.004)
                continue
            if frame is None:
                cam_lost_since = cam_lost_since or now
                if now - cam_lost_since >= 0.45:
                    release_drag(now)
                    wink.clear()
                if now - cam_lost_since >= 0.75 and now >= cam_retry_at:
                    if cam is not None:
                        try:
                            cam.release()
                        except Exception:  # noqa: BLE001
                            pass
                        cam = None
                    new_cam = open_camera_optional(args.camera, args.cam_width, args.cam_height)
                    if new_cam is not None:
                        cam = _FrameGrabber(new_cam) if isinstance(new_cam, (cv2.VideoCapture, AutoCamera, IRCamera)) else new_cam
                        cam_lost_since = None
                        cam_backoff = 0.5
                        engine.release(now)
                        flash_text, flash_until = "CAMERA RECONNECTED", now + 1.0
                        print("[CAMERA] Reconnected.")
                    else:
                        cam_retry_at = now + cam_backoff
                        cam_backoff = min(cam_backoff * 2.0, 5.0)
                if ctl.take("quit"):
                    break
                if preview is not None:
                    key = cv2.waitKey(1) & 0xFF
                    if key in KEYMAP:
                        ctl.push(KEYMAP[key])
                    try:
                        if cv2.getWindowProperty(preview.NAME, cv2.WND_PROP_VISIBLE) < 1:
                            ctl.push("quit")
                    except cv2.error:
                        ctl.push("quit")
                    if ctl.take("quit"):
                        break
                continue
            cam_lost_since = None
            cam_backoff = 0.5
            fps = 0.9 * fps + 0.1 / max(now - prev_t, 1e-3)
            prev_t = now
            obs = tracker.process(frame, now)
            cam_switched = False
            if hasattr(cam, "notify") and cam.notify(now, obs is not None):
                release_drag(now)
                wink.clear()
                engine.release(now)
                prev_t = time.perf_counter()
                obs = None
                cam_switched = True

            # ---------------- commands (hotkeys + preview keys) -----------------
            if ctl.take("quit"):
                break
            if ctl.take("pause"):
                set_paused(not paused, now)
            if ctl.take("voice") and voice is not None:
                voice.engine.paused = not voice.engine.paused
                if voice.engine.paused:
                    voice.engine.cancel_dictation()
                    voice.act.auto = 0
                print(f"[VOICE] {'PAUSED' if voice.engine.paused else 'LISTENING'}")
            if ctl.take("swap_eyes"):
                release_drag(now)
                args.right = not args.right
                wink = make_wink(profile, args)
                label = "RIGHT EYE CLICK" if args.right else "LEFT EYE CLICK"
                flash_text, flash_until = label, now + 0.9
                print(f"[EYES] primary click eye switched -> {label}", flush=True)
            if ctl.take("input"):
                release_drag(now)
                input_name = INPUT_ORDER[(INPUT_ORDER.index(input_name) + 1) % 3]
                engine.mapper = Mapper().fit(F, P, INPUT_SETS[input_name])
                engine.filt.reset()
            if ctl.take("reset") or ctl.take("recenter"):
                release_drag(now)
                if obs is not None:
                    engine.recenter(obs.features())
                else:
                    engine.sync_pos(*engine.centre)
                    engine.offset[:] = 0.0
                    engine.drag_offset[:] = 0.0
                    engine.hist.clear()
                    engine._feats = None
                    engine._prev_raw = None
                    engine._pending_spike = None
                    engine.filt.reset()
                rx, ry = int(round(engine.pos[0])), int(round(engine.pos[1]))
                mouse.move(rx, ry)
                last_sent = (rx, ry)
                flash_text, flash_until = "RESET / RECENTER", now + 0.8
                beep(high=True)
                print(f"[RESET] Cursor centered at ({rx}, {ry})")

            for cmd in ("recal", "wink"):
                if ctl.take(cmd):
                    release_drag(now)
                    cursor_theme.set_mode("normal")
                    try:
                        profile = ensure_calibration(profile, cam, tracker, W, H,
                                                     force_pose=(cmd == "recal"),
                                                     force_wink=(cmd in ("recal", "wink")))
                        tracker.swap_eyes = profile["wink"]["swap"]
                        F, P = np.array(profile["F"]), np.array(profile["P"])
                        cam_yaw = clamp(float(F[0, 0]), -18.0, 18.0) if F.ndim == 2 and F.shape[0] > 0 else 0.0
                        cam_pitch = clamp(float(F[0, 1]), -18.0, 18.0) if F.ndim == 2 and F.shape[0] > 0 else 0.0
                        engine.mapper = build_mapper(F, P, W, H, input_name)[0]
                        if cmd == "recal":
                            engine.offset[:] = 0.0
                            engine.drag_offset[:] = 0.0
                            engine.hist.clear()
                            engine._feats = None
                        engine.filt.reset()
                        wink = make_wink(profile, args)
                    except CalibrationAborted:
                        print("Calibration aborted - keeping the previous one.")
                    except RuntimeError as e:
                        print(e)
                    finally:
                        wink.clear()
                        if voice is not None:
                            voice.clear_events()
                        ctl.clear()
                        _update_cursor_theme()
                    obs = None

            # ---------------- voice (+ hand mute) --------------------------------
            if voice is not None and not cam_switched:
                if _handle_voice(frame, now):
                    print("[VOICE] closing the Pilot session")
                    break

            dictating = _sync_dictation(now)

            # ---------------- cursor + gestures -----------------------------------
            state = "TRACKING"
            frozen = False
            if dictating:
                state = "DICTATING"
                lost_since = None
                was_frozen = False
            elif obs is None:
                state = "NO FACE"
                lost_since = lost_since or now
                if now - lost_since > 0.45:
                    release_drag(now)
                    wink.clear()
                if now - lost_since > 1.0:
                    engine.filt.reset()
            else:
                lost_since = None
                eye_a, eye_b = (obs.blink_r, obs.blink_l) if args.right else (obs.blink_l, obs.blink_r)
                allow_toggle = (not paused) or (
                    abs(obs.yaw - cam_yaw) <= 15.0 and abs(obs.pitch - cam_pitch) <= 14.0
                )
                events = wink.update(now, eye_a, eye_b, allow_toggle_pause=allow_toggle)
                if any(ev[0] == "toggle_pause" for ev in events):
                    set_paused(not paused, now, "both eyes closed ~1.2 s")
                if paused:
                    wink.clear(keep_pause=True)
                frozen = wink.frozen(now)

                if not paused:
                    drag_started = False
                    for side, _ in events:
                        if side == "drag_start" and not dragging:
                            dx, dy = int(round(engine.pos[0])), int(round(engine.pos[1]))
                            mouse.move(dx, dy)
                            last_sent = (dx, dy)
                            mouse.down("left")
                            dragging = True
                            engine.begin_drag(now, obs.features())
                            beep(high=True)
                            flash_text, flash_until = "DRAG ON", now + 0.6
                            drag_started = True
                            print(f"[DRAG] START at ({dx}, {dy})", flush=True)
                        elif side == "drag_end" and dragging:
                            engine.rewind(now - 0.06, max_dist=35.0 * engine.scale)
                            dx, dy = int(round(engine.pos[0])), int(round(engine.pos[1]))
                            mouse.move(dx, dy)
                            last_sent = (dx, dy)
                            mouse.up("left")
                            dragging = False
                            engine.end_drag(now)
                            beep(high=False)
                            flash_text, flash_until = "DRAG OFF", now + 0.6
                            print(f"[DRAG] END at ({dx}, {dy})", flush=True)

                    if drag_started:
                        pass
                    elif frozen:
                        if not was_frozen:
                            engine.rewind(now - 0.06, max_dist=35.0 * engine.scale)
                            rx, ry = int(round(engine.pos[0])), int(round(engine.pos[1]))
                            mouse.move(rx, ry)
                            last_sent = (rx, ry)
                    else:
                        if was_frozen:
                            engine.release(now)
                        engine.update(now, obs.features())
                        next_cursor_tick = now + 1.0 / 120.0
                        x, y = int(round(engine.pos[0])), int(round(engine.pos[1]))
                        if last_sent is None or math.hypot(x - last_sent[0], y - last_sent[1]) >= args.deadband:
                            mouse.move(x, y)
                            last_sent = (x, y)

                    for side, _ in events:
                        if side in ("left", "right"):
                            if snapper is not None and not dragging:
                                sx, sy, snapped = snapper.snap(mouse.x, mouse.y, W, H)
                                if snapped:
                                    _move_and_sync(sx, sy)
                            mouse.click(side)
                            click_name = "CLICK" if side == "left" else "RIGHT CLICK"
                            if args.right:
                                click_name = "RIGHT EYE CLICK" if side == "left" else "LEFT EYE CLICK"
                            flash_text, flash_until = click_name, now + 0.6
                was_frozen = frozen

            # ---------------- preview ---------------------------------------------
            if preview is not None:
                if paused:
                    state = "PAUSED"
                elif frozen:
                    state = "FROZEN"
                hud.state, hud.input = state, input_name
                hud.pos = (mouse.x, mouse.y)
                hud.fps, hud.dragging = fps, dragging
                hud.flash = flash_text if now < flash_until else ""
                hud.right_swap = args.right
                hud.ir = bool(getattr(cam, "is_ir", False))
                if voice is not None:
                    hud.voice, hud.heard = voice.hud_line(), voice.hud_heard()
                key = preview.show(preview.render(frame, obs, hud))
                if key in KEYMAP:
                    ctl.push(KEYMAP[key])
    except KeyboardInterrupt:
        pass
    finally:
        cursor_theme.restore()
        if startup_ring is not None:
            startup_ring.stop(ok=False)
        if from_wake:
            signal_startup_ready()
        if dragging:
            mouse.up()
        overlay.close()
        uia_query.close()
        if voice_init_thread is not None:
            try:
                voice_init_thread.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        if voice is not None:
            voice.stop()
        elif voice_box[0] is not None:
            try:
                voice_box[0].stop()
            except Exception:  # noqa: BLE001
                pass
        if cam is not None:
            try:
                cam.release()
            except Exception:  # noqa: BLE001
                pass
        if tracker is not None and hasattr(getattr(tracker, "lm", None), "close"):
            try:
                tracker.lm.close()
            except Exception:  # noqa: BLE001
                pass
        cv2.destroyAllWindows()
        if hotkeys is not None:
            hotkeys.stop()


if __name__ == "__main__":
    run(parse_args())
