#!/usr/bin/env python3
"""
pilot.py - hands-free cursor control with frame-counted wink clicking
========================================================================

* Uses calm, jitter-free bubble-glide cursor movement.
* LEFT wink = primary click (RIGHT wink = right click, optional)
* Hold the primary wink: single clicks at frames 7, 14, and 21, then reopen to reset.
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
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from pilot_paths import APP_DIR, cached_data, migrate_settings
from pilot_snap import ClickSnapper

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
CONTROL_ORDER = ["absolute", "joystick"]
NIGHT_MODES = ["auto", "on", "off"]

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
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        sys.exit(f"Could not download the model ({e}).\nDownload it manually from\n  {MODEL_URL}\n"
                 f"and save it as\n  {MODEL_PATH}")
    return MODEL_PATH


def open_camera_optional(index: int, width: int, height: int):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def open_camera(index: int, width: int, height: int):
    cap = open_camera_optional(index, width, height)
    if cap is None:
        sys.exit(f"Cannot open camera {index}. Try --camera 1, and close other apps using the webcam.")
    return cap


class NightEnhancer:
    """Fast adaptive low-light lift (gamma + CLAHE on Y channel) for dim rooms."""

    def __init__(self, mode: str = "auto", dark_thr: float = 85.0):
        self.mode = mode if mode in NIGHT_MODES else "auto"
        self.dark_thr = float(dark_thr)
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._lut_gamma: Optional[float] = None
        self._lut: Optional[np.ndarray] = None

    def cycle(self) -> str:
        self.mode = NIGHT_MODES[(NIGHT_MODES.index(self.mode) + 1) % len(NIGHT_MODES)]
        return self.mode

    def _get_lut(self, gamma: float) -> np.ndarray:
        key = round(gamma, 2)
        if self._lut_gamma != key or self._lut is None:
            self._lut_gamma = key
            self._lut = np.array(
                [int(round(((i / 255.0) ** key) * 255.0)) for i in range(256)],
                dtype=np.uint8,
            )
        return self._lut

    def enhance(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.mode == "off" or frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr, False
        sub = frame_bgr[::8, ::8]
        mean_luma = float(0.114 * sub[:, :, 0].mean() + 0.587 * sub[:, :, 1].mean() + 0.299 * sub[:, :, 2].mean())
        if self.mode == "auto" and mean_luma >= self.dark_thr:
            return frame_bgr, False
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        denom = math.log(clamp(mean_luma, 8.0, 220.0) / 255.0)
        gamma = clamp(math.log(122.0 / 255.0) / denom, 0.35, 0.92)
        y = cv2.LUT(ycrcb[:, :, 0], self._get_lut(gamma))
        ycrcb[:, :, 0] = self._clahe.apply(y)
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), True


def read_frame(cam):
    ok, frame = cam.read()
    if not ok or frame is None:
        time.sleep(0.01)
        return None
    return frame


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
        dt = max(t - self.t, 1e-3)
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
    def __init__(self, W, H, mapper, control="absolute", gain=1.0, smoothing=0.6,
                 speed=1.0, deadzone=0.12):
        self.W, self.H = W, H
        self.mapper, self.control = mapper, control
        self.gain, self.speed, self.dz = gain, speed, clamp(deadzone, 0.0, 0.9)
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

    @staticmethod
    def _dt_alpha(a: float, dt: float) -> float:
        return 1.0 - (1.0 - clamp(a, 0.0, 1.0)) ** (dt * 30.0)

    def _smooth_feats(self, feats) -> np.ndarray:
        """Iris position is ~3x noisier than head angle, so low-pass just the gaze part."""
        f = np.asarray(feats, float).copy()
        if self._feats is not None:
            f[2:] = GAZE_EMA * f[2:] + (1 - GAZE_EMA) * self._feats[2:]
        self._feats = f.copy()
        return f

    def predict(self, feats) -> np.ndarray:
        p = self.mapper.predict(feats) + self.offset + self.drag_offset
        return self.centre + self.gain * (p - self.centre)

    def update(self, t, feats) -> np.ndarray:
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.1)
        self.last_t = t
        q = self.filt(self.predict(self._smooth_feats(feats)), t)
        if self.control == "absolute":
            step_dt = dt if dt > 0.0 else 1.0 / 30.0
            target = np.clip(q, 0, [self.W - 1, self.H - 1])

            # Stage 1: Resolution- and FPS-normalized bubble smoothing
            speed = float(np.hypot(target[0] - self.bubble[0], target[1] - self.bubble[1])) / self.scale
            bubble_alpha = self._dt_alpha(float(np.interp(speed, [0.0, 200.0], [0.025, 0.28])), step_dt)
            self.bubble = (bubble_alpha * target) + ((1.0 - bubble_alpha) * self.bubble)

            # Stage 2: Smooth continuous ramp from calm fine aiming to snappy cross-screen motion
            dist = float(np.hypot(self.bubble[0] - self.pos[0], self.bubble[1] - self.pos[1]))
            u = clamp((dist / self.scale) / 70.0, 0.0, 1.0)
            smooth_u = u * u * (3.0 - 2.0 * u)
            active_alpha = self._dt_alpha(0.06 + (0.34 - 0.06) * smooth_u, step_dt)
            self.pos = (active_alpha * self.bubble) + ((1.0 - active_alpha) * self.pos)

            # Screen boundary clamp
            self.pos = np.clip(self.pos, 0, [self.W - 1, self.H - 1])
        else:
            s = np.clip((q - self.centre) / self.half, -1.5, 1.5)
            mag = np.maximum(np.abs(s) - self.dz, 0.0) / (1.0 - self.dz)
            vel = np.sign(s) * mag ** 1.5 * self.speed * np.array([self.W, self.H])
            self.pos = np.clip(self.pos + vel * dt, 0, [self.W - 1, self.H - 1])
        self.hist.append((t, self.pos.copy()))
        return self.pos

    def recenter(self, feats):
        """Treat the current pose as 'looking at the screen centre'."""
        f = np.asarray(feats, float).copy()
        self._feats = f.copy()
        self.drag_offset[:] = 0.0
        self.offset = self.centre - self.mapper.predict(f)
        self.filt.reset()
        self.hist.clear()
        self.bubble = self.centre.copy()
        self.pos = self.centre.copy()

    def begin_drag(self, t, feats):
        """Pin predictions to self.pos at drag onset so eye squint adds zero jump."""
        f = self._smooth_feats(feats)
        raw = self.centre + self.gain * (self.mapper.predict(f) + self.offset - self.centre)
        g = self.gain if abs(self.gain) > 1e-6 else 1.0
        self.drag_offset = (self.pos - raw) / g
        self.release(t)

    def end_drag(self, t):
        """Clear temporary drag bias and resume normal tracking smoothly."""
        self.drag_offset[:] = 0.0
        self.release(t)

    def rewind(self, t_back):
        """Jump back to where the cursor was just before a blink/wink started."""
        if not self.hist:
            return
        chosen = self.hist[-1][1]
        for ts, p in self.hist:
            if ts >= t_back:
                chosen = p
                break
        self.pos = chosen.copy()
        self.bubble = chosen.copy()

    def release(self, t):
        """Resume after a freeze without a jump."""
        self._feats = None
        self.last_t = t
        self.filt.reset()
        self.bubble = self.pos.copy()
        self.hist.clear()
        self.hist.append((t, self.pos.copy()))


# --------------------------------------------------------------------------- #
# gesture detectors
# --------------------------------------------------------------------------- #
class WinkDetector:
    """Primary wink clicks at frames 7/14/21; secondary wink short hold right-clicks, long hold drags."""

    def __init__(self, prof, long_hold=0.18, drag_hold=0.50, min_frames=2,
                 freeze_thr=0.30, settle=0.10, pause_hold=1.2,
                 right_click_enabled=True, eye_drag_enabled=True, drag_open_frames=3):
        self.p = prof
        self.long_hold = long_hold
        self.drag_hold = max(float(drag_hold), self.long_hold + 0.10)
        self.min_frames = min_frames
        self.freeze_thr, self.settle, self.pause_hold = float(freeze_thr), settle, pause_hold
        self.right_click_enabled = bool(right_click_enabled)
        self.eye_drag_enabled = bool(eye_drag_enabled)
        self.drag_open_frames = max(1, int(drag_open_frames))
        self.pause_armed = True
        self.clear()

    def clear(self):
        self.state = {
            "left": {"since": None, "frames": 0, "fired_long": False, "peak": 0.0},
            "right": {"since": None, "frames": 0, "fired_long": False, "armed_click": False,
                      "dragging": False, "open_frames": 0, "peak": 0.0},
        }
        self.last_closed = -1e9
        self.both_since: Optional[float] = None

    @property
    def is_eye_dragging(self) -> bool:
        return bool(self.state["right"]["dragging"])

    def cancel_drag(self):
        self.state["right"].update(since=None, frames=0, fired_long=False, armed_click=False,
                                   dragging=False, open_frames=0, peak=0.0)

    def update(self, t, bl, br) -> list[tuple[str, bool]]:
        events = []

        # Secondary eye ("right"): short hold -> right click on release; sustained hold -> left-button drag
        cfg_r, st_r = self.p["right"], self.state["right"]
        if st_r["dragging"]:
            if br < cfg_r["close"] * 0.65:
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
            cond_r = (active_sec and br >= cfg_r["close"] and bl <= cfg_r["other_max"]
                      and (br - bl) >= 0.20)
            if cond_r:
                if st_r["since"] is None:
                    st_r["since"], st_r["frames"] = t, 0
                st_r["frames"] += 1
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
                both_closed = bl > cfg_r["other_max"]
                reopened = (
                    br < cfg_r["close"] * 0.85
                    or br < st_r["peak"] - 0.15
                    or both_closed
                    or (br - bl) < 0.14
                )
                if reopened:
                    if self.eye_drag_enabled and self.right_click_enabled and st_r["armed_click"] and not both_closed:
                        events.append(("right", True))
                    self.cancel_drag()

        # Primary eye ("left"): suppressed while secondary-eye drag is active
        cfg_l, st_l = self.p["left"], self.state["left"]
        if st_r["dragging"]:
            st_l.update(since=None, frames=0, fired_long=False, peak=0.0)
        else:
            cond_l = (cfg_l["enabled"] and bl >= cfg_l["close"] and br <= cfg_l["other_max"]
                      and (bl - br) >= 0.20)
            if cond_l:
                if st_l["since"] is None:
                    st_l["since"], st_l["frames"] = t, 0
                st_l["frames"] += 1
                st_l["peak"] = max(st_l["peak"], bl)
                if st_l["frames"] in (7, 14, 21):
                    events.append(("left", True))
            elif st_l["since"] is not None:
                reopened = (
                    bl < cfg_l["close"] * 0.85
                    or bl < st_l["peak"] - 0.15
                    or br > cfg_l["other_max"]
                    or (bl - br) < 0.14
                )
                if reopened:
                    st_l.update(since=None, frames=0, fired_long=False, peak=0.0)

        # Phase-aware freeze: unfreeze during active drag except for open-eye blinks or drop confirmation
        if st_r["dragging"]:
            if st_r["open_frames"] > 0 or bl >= self.freeze_thr:
                self.last_closed = t
        elif max(bl, br) >= self.freeze_thr:
            self.last_closed = t

        if min(bl, br) >= 0.6:                          # both eyes held shut -> pause
            if self.both_since is None:
                self.both_since = t
            if self.pause_armed and t - self.both_since >= self.pause_hold:
                self.pause_armed = False
                events.append(("toggle_pause", False))
        else:
            self.both_since = None
            if max(bl, br) < 0.3:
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
class Fullscreen:
    NAME = "Pilot - calibration"

    def __init__(self, W, H):
        self.W, self.H = W, H
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def blank(self):
        return np.full((self.H, self.W, 3), 18, np.uint8)

    def show(self, img):
        cv2.imshow(self.NAME, img)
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


def capture_point(ui, cam, tracker, mx, my, title, subtitle, idx, total, enhancer=None):
    t0 = time.perf_counter()
    got = []
    while True:
        frame = read_frame(cam)
        now = time.perf_counter()
        el = now - t0
        if frame is not None and enhancer is not None:
            frame, _ = enhancer.enhance(frame)
        obs = tracker.process(frame, now) if frame is not None else None
        ok = obs is not None and obs.gaze_fresh and max(obs.blink_l, obs.blink_r) < 0.4
        if el >= SETTLE_S and ok:
            got.append(obs.features())
        ui.show(draw_point_screen(ui.blank(), mx, my, title, subtitle, idx, total, el, obs is not None))
        if el >= SETTLE_S + CAPTURE_S:
            break
    return np.median(np.array(got), axis=0) if len(got) >= 8 else None


def calibrate_pose(ui, cam, tracker, W, H, enhancer=None):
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
            feat = capture_point(ui, cam, tracker, mx, my, label, sub, i, len(CAL_POINTS), enhancer=enhancer)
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


def calibrate_wink(ui, cam, tracker, enhancer=None):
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
                if frame is not None and enhancer is not None:
                    frame, _ = enhancer.enhance(frame)
                obs = tracker.process(frame, now) if frame is not None else None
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
    if d.get("screen") != [W, H]:
        print("Screen size changed since last calibration - recalibrating.")
        return {}
    return d


def save_profile(d: dict):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(PROFILE_PATH)


def ensure_calibration(profile, cam, tracker, W, H, force_pose=False, force_wink=False, enhancer=None):
    need_pose = force_pose or "F" not in profile
    need_wink = force_wink or "wink" not in profile
    if not (need_pose or need_wink):
        return profile
    ui = Fullscreen(W, H)
    try:
        if need_pose:
            F, P = calibrate_pose(ui, cam, tracker, W, H, enhancer=enhancer)
            profile["F"], profile["P"] = F.tolist(), P.tolist()
        if need_wink:
            profile["wink"] = calibrate_wink(ui, cam, tracker, enhancer=enhancer)
    finally:
        ui.close()
    profile["screen"] = [W, H]
    save_profile(profile)
    return profile


# --------------------------------------------------------------------------- #
# mouse, hotkeys, preview
# --------------------------------------------------------------------------- #
class Mouse:
    def __init__(self, dry=False):
        try:
            import pyautogui
        except Exception as e:  # noqa: BLE001
            sys.exit(f"pyautogui is required ({e}). pip install pyautogui")
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        self.pg, self.dry = pyautogui, dry
        size = pyautogui.size()
        self.W, self.H = int(size[0]), int(size[1])
        pos = pyautogui.position()
        self.x, self.y = int(pos[0]), int(pos[1])

    def move(self, x, y):
        self.x, self.y = int(x), int(y)
        if not self.dry:
            self.pg.moveTo(self.x, self.y, _pause=False)

    def click(self, button="left"):
        if self.dry:
            print(f"[DRY RUN] Click {button} at ({self.x}, {self.y})")
            return
        self.pg.click(button=button, _pause=False)

    def down(self, button="left"):
        if self.dry:
            print(f"[DRY RUN] Mouse down {button} at ({self.x}, {self.y})")
            return
        self.pg.mouseDown(button=button, _pause=False)

    def up(self, button="left"):
        if self.dry:
            print(f"[DRY RUN] Mouse up {button} at ({self.x}, {self.y})")
            return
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
    control: str = "absolute"
    input: str = "head"
    pos: tuple = (0, 0)
    screen: tuple = (1920, 1080)
    flash: str = ""
    fps: float = 0.0
    dragging: bool = False
    right_swap: bool = False
    night_active: bool = False
    voice: str = ""
    heard: str = ""


STATE_COLOURS = {"TRACKING": (0, 220, 0), "PAUSED": (0, 165, 255),
                 "NO FACE": (0, 0, 255), "FROZEN": (0, 255, 255)}
KEYMAP = {
    27: "quit", ord("q"): "quit", ord("Q"): "quit",
    ord("p"): "pause", ord("P"): "pause", ord(" "): "pause",
    ord("c"): "reset", ord("C"): "reset",
    ord("w"): "wink", ord("W"): "wink",
    ord("r"): "recal", ord("R"): "recal",
    ord("m"): "control", ord("M"): "control",
    ord("i"): "input", ord("I"): "input",
    ord("v"): "voice", ord("V"): "voice",
    ord("n"): "night", ord("N"): "night",
}


class Preview:
    NAME = "Pilot"

    def __init__(self, width=480, screen=None):
        self.width, self.screen, self._placed = width, screen, False
        cv2.namedWindow(self.NAME, cv2.WINDOW_AUTOSIZE)

    def render(self, frame, obs: Optional[Obs], hud: Hud):
        img = cv2.flip(frame, 1)                                   # mirror: feels natural
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.width, int(h * self.width / w)))
        H2, W2 = img.shape[:2]
        if obs is not None:
            for i in PREVIEW_POINTS:
                cv2.circle(img, (int((1 - obs.pts[i, 0]) * W2), int(obs.pts[i, 1] * H2)), 2,
                           (0, 255, 255), -1, cv2.LINE_AA)
        colour = STATE_COLOURS.get(hud.state, (255, 255, 255))
        state_label = f"{hud.state} (SPACE: toggle)" if hud.state in ("TRACKING", "PAUSED") else hud.state
        if hud.right_swap:
            state_label += " [R-SWAP]"
        if hud.night_active:
            state_label += " [NIGHT]"
        put_text(img, state_label + ("  [DRAG]" if hud.dragging else ""), (8, 22), 0.65, colour, 2)
        put_text(img, f"{hud.control} | {hud.input} | {hud.fps:4.0f} fps", (8, 44), 0.5)
        if obs is not None:
            put_text(img, f"yaw {obs.yaw:+5.1f}  pitch {obs.pitch:+5.1f}", (8, 64), 0.5)
            # Label bars according to --right swap:
            bars = (("R*", obs.blink_r), ("L", obs.blink_l)) if hud.right_swap else (("L*", obs.blink_l), ("R", obs.blink_r))
            for k, (name, v) in enumerate(bars):
                x = 10 + k * 34
                cv2.rectangle(img, (x, H2 - 70), (x + 22, H2 - 22), (255, 255, 255), 1)
                cv2.rectangle(img, (x, H2 - 22 - int(48 * clamp(v, 0, 1))), (x + 22, H2 - 22),
                              (0, 200, 255), -1)
                put_text(img, name, (x + 4, H2 - 6), 0.5)
        if hud.flash:
            put_centered(img, hud.flash, int(H2 * 0.5), 1.0, (0, 255, 0), 2)
        mw, mh = 128, 80                                           # mini screen map
        x0, y0 = W2 - mw - 8, H2 - mh - 8
        cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), (255, 255, 255), 1)
        cv2.rectangle(img, (x0 + mw // 2 - 5, y0 - 4), (x0 + mw // 2 + 5, y0), (0, 200, 255), -1)
        sw, sh = hud.screen
        cv2.circle(img, (x0 + int(hud.pos[0] / max(sw - 1, 1) * mw),
                         y0 + int(hud.pos[1] / max(sh - 1, 1) * mh)), 4, (0, 0, 255), -1)
        put_text(img, "c: centre | r: recal | n: night | v: voice | 7/14/21f click | hold 2nd eye: drag",
                 (8, 84), 0.34)
        if hud.voice:
            vcol = (0, 220, 0) if "LISTENING" in hud.voice else (0, 165, 255)
            put_text(img, hud.voice, (8, 102), 0.42, vcol, 1)
        if hud.heard:
            put_text(img, hud.heard[:60], (8, 118), 0.38, (255, 255, 255), 1)
        return img

    def show(self, img) -> int:
        cv2.imshow(self.NAME, img)
        if not self._placed and self.screen:
            self._placed = True
            try:   # park it bottom-right so it covers as little as possible
                cv2.moveWindow(self.NAME, max(self.screen[0] - img.shape[1] - 20, 0),
                               max(self.screen[1] - img.shape[0] - 90, 0))
            except Exception:  # noqa: BLE001
                pass
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")
        return key


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Head/eye cursor control with frame-counted wink clicking",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--cam-width", type=int, default=1280)
    p.add_argument("--cam-height", type=int, default=720)
    p.add_argument("--input", choices=INPUT_ORDER + ["auto"], default="head",
                   help="what drives the cursor: head pose, iris gaze, both, or best-by-calibration")
    p.add_argument("--control", choices=CONTROL_ORDER, default="absolute",
                   help="absolute: pose = screen position; joystick: pose offset = cursor speed")
    p.add_argument("--gain", type=float, default=1.0, help=">1 reaches the edges with smaller movements")
    p.add_argument("--smoothing", type=float, default=0.6, help="0 = raw/jittery .. 1 = very smooth")
    p.add_argument("--deadband", type=float, default=3.0, help="absolute mode: ignore moves under N px")
    p.add_argument("--speed", type=float, default=1.0, help="joystick: screens per second at full tilt")
    p.add_argument("--deadzone", type=float, default=0.12, help="joystick: neutral zone (0..0.9)")
    p.add_argument("--long-hold", type=float, default=0.18,
                   help="seconds the secondary eye must stay closed for a single right click")
    p.add_argument("--drag-hold", type=float, default=0.50,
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
    p.add_argument("--night-mode", choices=NIGHT_MODES, default="auto",
                   help="brighten dark webcam frames before tracking (auto, on, off)")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="track and show everything but never touch the mouse")
    p.add_argument("--paused", "--start-paused", dest="start_paused", action="store_true",
                   help="start with cursor control paused (press SPACE to activate)")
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
    g.add_argument("--embed-backend", choices=["ollama", "st", "none"], default="ollama",
                   help="fuzzy phrase matching: Ollama embeddings, a sentence-transformers model/folder, or off")
    g.add_argument("--embed-model", default="all-minilm",
                   help="Ollama model name, or sentence-transformers name/folder (e.g. your fine-tuned weights)")
    g.add_argument("--embed-threshold", type=float, default=0.60, help="minimum cosine similarity for a fuzzy match")
    g.add_argument("--embed-margin", type=float, default=0.04,
                   help="best match must beat the next different command by this much")
    g.add_argument("--voice-verbose", action="store_true", help="print every transcript and fuzzy-match scores")
    g.add_argument("--whisper-model", default="distil-medium.en", help="local Whisper dictation model from Pilot's cache")
    g.add_argument("--dictation-gap", type=float, default=1.0, help="seconds of silence ending a dictated phrase (0.2 to 5)")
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


def run(args, *, on_calibrated=None):
    check_platform()
    migrate_settings()
    mouse = Mouse(dry=args.dry_run)
    W, H = mouse.W, mouse.H
    model = ensure_model()
    cam = open_camera(args.camera, args.cam_width, args.cam_height)
    ctl = Controls()
    hotkeys = None
    preview = None
    dragging = False
    voice = None
    enhancer = NightEnhancer(args.night_mode)
    snapper = None if (args.no_click_snap or args.click_snap_radius <= 0) else ClickSnapper(
        radius=args.click_snap_radius
    )

    def release_drag(t=None):
        nonlocal dragging
        if dragging:
            mouse.up()
            dragging = False
            wink.cancel_drag()
            engine.end_drag(time.perf_counter() if t is None else t)

    try:
        tracker = FaceTracker(model)
        hotkeys = start_hotkeys(ctl)
        profile = {} if args.recalibrate else load_profile(W, H)
        try:
            profile = ensure_calibration(profile, cam, tracker, W, H, enhancer=enhancer)
        except CalibrationAborted:
            print("Calibration aborted.")
            return
        ctl.clear()
        if on_calibrated is not None:
            on_calibrated()
        tracker.swap_eyes = profile["wink"]["swap"]
        F, P = np.array(profile["F"]), np.array(profile["P"])
        mapper, input_name = build_mapper(F, P, W, H, args.input)
        engine = CursorEngine(W, H, mapper, args.control, args.gain, args.smoothing,
                              args.speed, args.deadzone)
        engine.pos[:] = (mouse.x, mouse.y)
        engine.bubble[:] = (mouse.x, mouse.y)
        preview = None if args.no_preview else Preview(screen=(W, H))
        wink = make_wink(profile, args)
        if not args.no_voice and VoiceSystem is not None:
            voice = VoiceSystem(args, mouse, Path(__file__).resolve().parent)
            voice.start()

        paused, was_frozen = args.start_paused, False
        last_sent = None
        flash_text, flash_until = "", 0.0
        lost_since = None
        cam_lost_since: Optional[float] = None
        cam_retry_at = 0.0
        cam_backoff = 0.5
        fps, prev_t = 0.0, time.perf_counter()
        hud = Hud(screen=(W, H), right_swap=args.right)
        init_state = "PAUSED" if paused else "ACTIVE"
        swap_str = " [SWAP: Right=click, Left=right-click]" if args.right else ""
        print(f"Running. Cursor control is {init_state}{swap_str}. F7 centres, F9 recalibrates, F8 toggles pause (or c/r/SPACE in preview).")

        while True:
            frame = read_frame(cam) if cam is not None else None
            now = time.perf_counter()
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
                        cam = new_cam
                        cam_lost_since = None
                        cam_backoff = 0.5
                        engine.filt.reset()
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
            proc_frame, night_on = enhancer.enhance(frame)
            obs = tracker.process(proc_frame, now)

            # ---------------- commands (hotkeys + preview keys) -----------------
            if ctl.take("quit"):
                break
            if ctl.take("pause"):
                paused = not paused
                beep(not paused)
                if paused:
                    release_drag(now)
                else:
                    engine.release(now)
                status_str = "PAUSED" if paused else "ACTIVE"
                print(f"[CURSOR CONTROL] {status_str} (Press SPACE, 'p', or F8 to toggle)")
            if ctl.take("voice") and voice is not None:
                voice.engine.paused = not voice.engine.paused
                if voice.engine.paused:
                    voice.engine.cancel_dictation()
                print(f"[VOICE] {'PAUSED' if voice.engine.paused else 'LISTENING'}")
            if ctl.take("control"):
                release_drag(now)
                engine.control = CONTROL_ORDER[(CONTROL_ORDER.index(engine.control) + 1) % 2]
                engine.filt.reset()
            if ctl.take("input"):
                release_drag(now)
                input_name = INPUT_ORDER[(INPUT_ORDER.index(input_name) + 1) % 3]
                engine.mapper = Mapper().fit(F, P, INPUT_SETS[input_name])
                engine.filt.reset()
            if ctl.take("night"):
                mode = enhancer.cycle()
                flash_text, flash_until = f"NIGHT: {mode.upper()}", now + 0.8
                print(f"[NIGHT MODE] {mode}")
            if ctl.take("reset") or ctl.take("recenter"):
                release_drag(now)
                if obs is not None:
                    engine.recenter(obs.features())
                else:
                    engine.pos[:] = engine.centre
                    engine.bubble[:] = engine.centre
                    engine.drag_offset[:] = 0.0
                    engine.hist.clear()
                    engine._feats = None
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
                    try:
                        profile = ensure_calibration(profile, cam, tracker, W, H,
                                                     force_pose=(cmd == "recal"),
                                                     force_wink=(cmd == "wink"),
                                                     enhancer=enhancer)
                        tracker.swap_eyes = profile["wink"]["swap"]
                        F, P = np.array(profile["F"]), np.array(profile["P"])
                        engine.mapper = build_mapper(F, P, W, H, input_name)[0]
                        if cmd == "recal":
                            engine.offset[:] = 0.0
                            engine.drag_offset[:] = 0.0
                            engine.hist.clear()
                            engine._feats = None
                        engine.filt.reset()
                        wink = make_wink(profile, args)
                        if voice is not None:
                            voice.clear_events()
                    except CalibrationAborted:
                        print("Calibration aborted - keeping the previous one.")
                    except RuntimeError as e:
                        print(e)
                    finally:
                        ctl.clear()
                    obs = None

            # ---------------- voice (+ hand mute) --------------------------------
            if voice is not None:
                stop_all = False
                for b in voice.pump(proc_frame, now):
                    if b == "stop_all":
                        stop_all = True
                    elif b == "pause_pilot" and not paused:
                        ctl.push("pause")
                    elif b == "resume_pilot" and paused:
                        ctl.push("pause")
                    elif b == "recenter":
                        ctl.push("reset")
                    elif b in ("recal", "wink", "control", "input"):
                        ctl.push(b)
                if stop_all:
                    print("[VOICE] closing the Pilot session")
                    break

            # ---------------- cursor + gestures -----------------------------------
            state = "TRACKING"
            frozen = False
            if obs is None:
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
                events = wink.update(now, eye_a, eye_b)
                if any(ev[0] == "toggle_pause" for ev in events):
                    paused = not paused
                    beep(not paused)
                    if paused:
                        release_drag(now)
                    else:
                        engine.release(now)
                    status_str = "PAUSED" if paused else "ACTIVE"
                    print(f"[CURSOR CONTROL] {status_str} (both eyes closed ~1.2 s)")
                if paused:
                    wink.clear()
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
                        elif side == "drag_end" and dragging:
                            engine.rewind(now - 0.08)
                            dx, dy = int(round(engine.pos[0])), int(round(engine.pos[1]))
                            mouse.move(dx, dy)
                            last_sent = (dx, dy)
                            mouse.up("left")
                            dragging = False
                            engine.end_drag(now)
                            beep(high=False)
                            flash_text, flash_until = "DRAG OFF", now + 0.6

                    if drag_started:
                        pass
                    elif frozen:
                        if not was_frozen:
                            engine.rewind(now - 0.10)
                            rx, ry = int(round(engine.pos[0])), int(round(engine.pos[1]))
                            mouse.move(rx, ry)
                            last_sent = (rx, ry)
                    else:
                        if was_frozen:
                            engine.release(now)
                        engine.update(now, obs.features())
                        x, y = int(round(engine.pos[0])), int(round(engine.pos[1]))
                        db = args.deadband if engine.control == "absolute" else 1.0
                        if last_sent is None or math.hypot(x - last_sent[0], y - last_sent[1]) >= db:
                            mouse.move(x, y)
                            last_sent = (x, y)

                    for side, _ in events:
                        if side in ("left", "right"):
                            if snapper is not None and not dragging:
                                sx, sy, snapped = snapper.snap(mouse.x, mouse.y, W, H)
                                if snapped:
                                    mouse.move(sx, sy)
                                    last_sent = (sx, sy)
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
                hud.state, hud.control, hud.input = state, engine.control, input_name
                hud.pos = (mouse.x, mouse.y)
                hud.fps, hud.dragging = fps, dragging
                hud.night_active = night_on
                hud.flash = flash_text if now < flash_until else ""
                hud.right_swap = args.right
                if voice is not None:
                    hud.voice, hud.heard = voice.hud_line(), voice.hud_heard()
                key = preview.show(preview.render(proc_frame, obs, hud))
                if key in KEYMAP:
                    ctl.push(KEYMAP[key])
    except KeyboardInterrupt:
        pass
    finally:
        if dragging:
            mouse.up()
        if snapper is not None:
            snapper.close()
        if voice is not None:
            voice.stop()
        if cam is not None:
            try:
                cam.release()
            except Exception:  # noqa: BLE001
                pass
        cv2.destroyAllWindows()
        if hotkeys is not None:
            hotkeys.stop()


if __name__ == "__main__":
    run(parse_args())
