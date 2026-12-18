"""Local Whisper dictation from the same 16 kHz PCM stream as voice commands."""
from collections import deque
import os
from pathlib import Path
import sys

import numpy as np

from pilot_paths import APP_DIR, LEGACY_DIR

SAMPLE_RATE = 16000
FRAME_BYTES = 640  # WebRTC VAD accepts 20 ms of mono int16 audio at 16 kHz.
DEFAULT_WHISPER_MODEL = "distil-medium.en"


class SpeechBuffer:
    """Capture one phrase, finishing after a pause or returning b'' after no speech."""

    def __init__(self, gap=0.8, vad=None):
        if not 0.2 <= gap <= 5.0:
            raise ValueError("dictation gap must be between 0.2 and 5 seconds")
        if vad is None:
            import webrtcvad
            vad = webrtcvad.Vad(1)
        self.vad = vad
        self.gap_frames = round(gap / 0.02)
        self.pending = b""
        self.lead = deque(maxlen=15)
        self.frames = []
        self.speech_frames = 0
        self.silent_frames = 0
        self.total_frames = 0

    def feed(self, data):
        self.pending += data
        while len(self.pending) >= FRAME_BYTES:
            frame, self.pending = self.pending[:FRAME_BYTES], self.pending[FRAME_BYTES:]
            speech = self.vad.is_speech(frame, SAMPLE_RATE)
            self.total_frames += 1
            if speech:
                if not self.frames:
                    self.frames.extend(self.lead)
                    self.lead.clear()
                self.frames.append(frame)
                self.speech_frames += 1
                self.silent_frames = 0
            elif self.frames:
                self.frames.append(frame)
                self.silent_frames += 1
            else:
                self.lead.append(frame)
            if self.frames and self.silent_frames >= self.gap_frames:
                return b"".join(self.frames) if self.speech_frames >= 4 else b""
            if not self.frames and self.total_frames >= 500:  # ten seconds to begin speaking
                return b""
            # shortcut: cap a single phrase at 60 seconds; use chunked decoding for longer dictation.
            if len(self.frames) >= 3000:
                return b"".join(self.frames)
        return None


def ensure_whisper_model(model_name: str = DEFAULT_WHISPER_MODEL) -> str:
    """Return a local path to the requested Whisper model, downloading into APP_DIR on cache miss."""
    if Path(model_name).is_dir():
        return str(Path(model_name))
    from faster_whisper.utils import download_model

    cache_dirs: list[Path] = []
    for directory in (APP_DIR / "whisper", LEGACY_DIR / "whisper"):
        if directory not in cache_dirs:
            cache_dirs.append(directory)

    for directory in cache_dirs:
        if not directory.exists():
            continue
        try:
            return download_model(model_name, cache_dir=str(directory), local_files_only=True)
        except ValueError:
            raise
        except OSError:
            continue
        except Exception as e:  # noqa: BLE001
            if "LocalEntryNotFound" in type(e).__name__ or "NotFound" in type(e).__name__:
                continue
            raise

    target = APP_DIR / "whisper"
    target.mkdir(parents=True, exist_ok=True)
    print(f"[dictation] downloading Whisper '{model_name}' into {target} (~400 MB, first run only) ...",
          flush=True)
    try:
        return download_model(model_name, cache_dir=str(target), local_files_only=False)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"could not download Whisper model '{model_name}' into {target}: {e}. "
            f"Check your network connection or pass --whisper-model <local_path>."
        ) from e


class LocalWhisper:
    def __init__(self, model_name=DEFAULT_WHISPER_MODEL):
        from faster_whisper import WhisperModel
        resolved = ensure_whisper_model(model_name)
        cpu_threads = min(4, os.cpu_count() or 4)
        self.model = WhisperModel(resolved, device="cpu", compute_type="int8",
                                  cpu_threads=cpu_threads, local_files_only=True)

    def transcribe(self, pcm):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""
        audio -= audio.mean()
        peak = float(np.max(np.abs(audio)))
        if peak < 0.003:
            return ""
        if peak < 0.5:
            audio *= min(0.8 / peak, 8.0)
        segments, _ = self.model.transcribe(audio, language="en", beam_size=5,
                                             no_speech_threshold=0.7,
                                             condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segments if s.text.strip())


def foreground_window():
    if not sys.platform.startswith("win"):
        return None
    import ctypes
    get_window = ctypes.windll.user32.GetForegroundWindow
    get_window.restype = ctypes.c_void_p
    return get_window()


def type_text(text):
    # pynput uses Windows Unicode input for characters outside the keyboard layout.
    from pynput.keyboard import Controller
    Controller().type(text)
