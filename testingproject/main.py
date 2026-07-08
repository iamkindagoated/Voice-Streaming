"""
main.py — wake-word gated voice commands for the Arduino UNO Q (also runs on a laptop).

Install (one shot):
    pip install -r requirements.txt

Linux users also need PortAudio system libs:
    sudo apt install libportaudio2

Architecture:
    Audio thread (sounddevice callback) -> queue.Queue -> Worker thread (state machine).
    Capture runs at the mic's native rate and is decimated by an integer factor to 16 kHz.

    Worker state machine:
      IDLE      — only openWakeWord runs, on 1280-sample (80 ms) frames. A rolling
                  preroll buffer keeps the last ~192 ms so the first words of a
                  command spoken in the same breath as the wake word survive.
      LISTENING — entered when the "hey jarvis" score exceeds WAKE_THRESHOLD.
                  Silero VAD endpoints the utterance on 512-sample windows; after
                  ~700 ms of trailing silence the utterance is flushed to
                  faster-whisper, the transcript is fuzzy-matched against the
                  target command, and the worker returns to IDLE. If no speech is
                  detected within LISTEN_TIMEOUT_S, it returns to IDLE silently.

    On the UNO Q a matched command fires Bridge.call("set_backlight", True); on a
    laptop (no arduino module) it just prints what it would have done.
    Ctrl+C exits cleanly.
"""

from __future__ import annotations

import os
import queue
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import sounddevice as sd

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_SIZE = "base.en"            # faster-whisper model: "tiny.en", "base.en", "small.en"
DEVICE_INDEX = None               # input device index, or None for the system default
CAPTURE_RATE = None               # mic capture rate override; None = auto-detect
MATCH_THRESHOLD = 80              # 0-100; fuzzy score needed to accept the command
TARGET_COMMAND = "turn on the backlight"

SAMPLE_RATE = 16_000              # What openWakeWord, Silero VAD + Whisper expect
VAD_WINDOW = 512                  # Silero requires exactly 512 samples at 16 kHz (~32 ms)
VAD_THRESHOLD = 0.5
SILENCE_MS_TO_FLUSH = 700
MAX_UTTERANCE_S = 10
PREROLL_WINDOWS = 6               # ~192 ms of audio kept from before the trigger

WAKE_MODEL = "hey_jarvis"         # bundled openWakeWord model name
WAKE_THRESHOLD = 0.5              # wake score needed to enter LISTENING (tune with wake_test.py)
WAKE_COOLDOWN_S = 2.0             # ignore wake triggers this soon after the last one
LISTEN_TIMEOUT_S = 6.0            # give up LISTENING if VAD hears no speech in time
WAKE_CHUNK = 1280                 # openWakeWord expects 80 ms frames at 16 kHz

# Words stripped from the transcript and the command before matching. Includes
# the wake phrase so "hey jarvis turn on the backlight" still matches.
FILLER_WORDS = {
    "the", "a", "an", "please", "can", "you", "could", "would",
    "hey", "um", "uh", "just", "jarvis",
}

# --------------------------------------------------------------------------
# Board bridge (real relay on the UNO Q, print-only on a laptop)
# --------------------------------------------------------------------------
try:
    from arduino.app_utils import Bridge  # only exists on the UNO Q
    LAPTOP_MODE = False
except ImportError:
    Bridge = None
    LAPTOP_MODE = True


def set_backlight(on: bool) -> None:
    if LAPTOP_MODE:
        print(f"[laptop mode] Bridge.call('set_backlight', {on})", flush=True)
    else:
        Bridge.call("set_backlight", on)


# --------------------------------------------------------------------------
# Fuzzy matcher (rapidfuzz preferred, difflib fallback)
# --------------------------------------------------------------------------
try:
    from rapidfuzz import fuzz

    def _similarity(a: str, b: str) -> float:
        return fuzz.ratio(a, b)
except ImportError:
    from difflib import SequenceMatcher

    def _similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, drop filler words, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w not in FILLER_WORDS]
    return " ".join(words)


NORMALIZED_TARGET = normalize(TARGET_COMMAND)


def handle_command(transcript: str) -> None:
    norm = normalize(transcript)
    if not norm:
        return
    score = _similarity(norm, NORMALIZED_TARGET)
    if score >= MATCH_THRESHOLD:
        print(f'[MATCH] "{TARGET_COMMAND}" (score {score:.0f})', flush=True)
        set_backlight(True)
    else:
        print(f"[no match] best score {score:.0f} (threshold {MATCH_THRESHOLD})", flush=True)


# --------------------------------------------------------------------------
# Devices / capture rate
# --------------------------------------------------------------------------
def resolve_device_index() -> int:
    if DEVICE_INDEX is not None:
        return DEVICE_INDEX
    info = sd.query_devices(kind="input")
    return int(info["index"])


def resolve_capture_rate(device_idx: int, requested: int | None) -> int:
    """
    Pick a capture rate that the device will accept.
    If CAPTURE_RATE is set, validate it. Otherwise try the device's default,
    then common rates (48000, 44100, 32000, 16000).
    """
    info = sd.query_devices(device_idx)
    candidates: list[int] = []
    if requested is not None:
        candidates.append(int(requested))
    else:
        default = int(info["default_samplerate"])
        candidates.append(default)
        for r in (48000, 44100, 32000, 16000):
            if r not in candidates:
                candidates.append(r)

    for rate in candidates:
        if rate % SAMPLE_RATE != 0:
            # We use integer decimation; require rate to be a multiple of 16 kHz.
            continue
        try:
            sd.check_input_settings(
                device=device_idx, samplerate=rate, channels=1, dtype="float32"
            )
            return rate
        except Exception:
            continue

    raise RuntimeError(
        f"Device [{device_idx}] '{info['name']}' did not accept any of these sample rates "
        f"as an integer multiple of 16 kHz: {candidates}. "
        f"Set DEVICE_INDEX or CAPTURE_RATE at the top of this file."
    )


def make_audio_callback(
    audio_q: "queue.Queue[np.ndarray]",
    shutdown_evt: threading.Event,
    decimate: int,
):
    """
    Callback runs in PortAudio's high-priority thread. Keep it cheap:
    take mono channel, decimate by integer factor (mean of N samples),
    enqueue. No locks, no model calls.
    """
    def cb(indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        if shutdown_evt.is_set():
            return
        mono = indata[:, 0]
        if decimate == 1:
            audio_q.put(mono.copy())
        else:
            # frames is guaranteed to be a multiple of `decimate` because
            # blocksize = VAD_WINDOW * decimate.
            ds = mono.reshape(-1, decimate).mean(axis=1).astype(np.float32, copy=False)
            audio_q.put(ds.copy())
    return cb


# --------------------------------------------------------------------------
# openWakeWord
# --------------------------------------------------------------------------
def load_wake_model():
    import glob

    import openwakeword
    import openwakeword.utils
    from openwakeword.model import Model

    # Wake model files are versioned on disk (e.g. hey_jarvis_v0.1.onnx).
    models_dir = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    have_features = all(
        os.path.exists(os.path.join(models_dir, f))
        for f in ("melspectrogram.onnx", "embedding_model.onnx")
    )
    have_wake = bool(glob.glob(os.path.join(models_dir, f"{WAKE_MODEL}*.onnx")))
    if not (have_features and have_wake):
        print("openWakeWord model files missing — downloading once (internet required)...", flush=True)
        openwakeword.utils.download_models(model_names=[WAKE_MODEL])
    return Model(wakeword_models=[WAKE_MODEL], inference_framework="onnx")


# --------------------------------------------------------------------------
# Worker: IDLE (wake word) / LISTENING (VAD + Whisper) state machine
# --------------------------------------------------------------------------
def transcriber_loop(
    audio_q: "queue.Queue[np.ndarray]",
    shutdown_evt: threading.Event,
    whisper_model,
    vad_model,
    wake_model,
) -> None:
    import torch

    silence_window_thresh = max(
        1, int(round(SILENCE_MS_TO_FLUSH / (VAD_WINDOW * 1000 / SAMPLE_RATE)))
    )
    max_samples = MAX_UTTERANCE_S * SAMPLE_RATE
    preroll_max = PREROLL_WINDOWS * VAD_WINDOW

    raw_buf = np.zeros(0, dtype=np.float32)
    speech_buf: list[np.ndarray] = []
    # Preroll holds mixed chunk sizes (1280 in IDLE, 512 in LISTENING), so it is
    # bounded by sample count rather than entry count.
    preroll: deque[np.ndarray] = deque()
    preroll_size = 0
    state = "IDLE"
    in_speech = False
    silence_windows = 0
    last_wake = float("-inf")
    listen_start = 0.0

    def preroll_push(chunk: np.ndarray) -> None:
        nonlocal preroll_size
        preroll.append(chunk)
        preroll_size += chunk.size
        while preroll_size - preroll[0].size >= preroll_max:
            preroll_size -= preroll.popleft().size

    def preroll_take() -> list[np.ndarray]:
        nonlocal preroll_size
        chunks = list(preroll)
        preroll.clear()
        preroll_size = 0
        return chunks

    def flush() -> None:
        nonlocal state, in_speech, silence_windows, speech_buf
        audio = (
            np.concatenate(speech_buf).astype(np.float32, copy=False)
            if speech_buf else None
        )
        speech_buf = []
        in_speech = False
        silence_windows = 0
        state = "IDLE"
        if audio is None:
            return
        try:
            vad_model.reset_states()
        except Exception:
            pass
        try:
            start = time.perf_counter()
            segments, _info = whisper_model.transcribe(
                audio,
                language="en",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = "".join(seg.text for seg in segments).strip()
            elapsed = time.perf_counter() - start
        except Exception as e:
            print(f"[transcribe error] {e}", file=sys.stderr)
            return
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f'[{ts}] "{text}"  '
            f"(transcribed in {elapsed:.2f} s, audio {audio.size / SAMPLE_RATE:.1f} s)",
            flush=True,
        )
        if text:
            handle_command(text)

    while not shutdown_evt.is_set() or not audio_q.empty():
        if (
            state == "LISTENING"
            and not in_speech
            and time.monotonic() - listen_start > LISTEN_TIMEOUT_S
        ):
            print("[TIMEOUT]", flush=True)
            speech_buf = []
            silence_windows = 0
            state = "IDLE"

        try:
            chunk = audio_q.get(timeout=0.1)
        except queue.Empty:
            continue

        raw_buf = np.concatenate([raw_buf, chunk]) if raw_buf.size else chunk

        while True:
            if state == "IDLE":
                # Only openWakeWord runs here — no VAD, no Whisper.
                if raw_buf.size < WAKE_CHUNK:
                    break
                frame = raw_buf[:WAKE_CHUNK]
                raw_buf = raw_buf[WAKE_CHUNK:]
                preroll_push(frame)
                score = wake_model.predict((frame * 32767).astype(np.int16))[WAKE_MODEL]
                now = time.monotonic()
                if score >= WAKE_THRESHOLD and now - last_wake >= WAKE_COOLDOWN_S:
                    last_wake = now
                    wake_model.reset()  # don't let wake-phrase residue re-trigger
                    print(f"[WAKE] score={score:.2f}", flush=True)
                    # Seed with preroll so a command spoken in the same breath
                    # as the wake word keeps its first words.
                    speech_buf = preroll_take()
                    state = "LISTENING"
                    listen_start = now
                    in_speech = False
                    silence_windows = 0
            else:  # LISTENING — VAD endpointing, unchanged from before
                if raw_buf.size < VAD_WINDOW:
                    break
                window = raw_buf[:VAD_WINDOW]
                raw_buf = raw_buf[VAD_WINDOW:]

                with torch.no_grad():
                    prob = vad_model(torch.from_numpy(window), SAMPLE_RATE).item()
                is_speech = prob >= VAD_THRESHOLD

                if is_speech:
                    if not in_speech:
                        in_speech = True
                        speech_buf.extend(preroll_take())
                    speech_buf.append(window)
                    silence_windows = 0
                else:
                    if in_speech:
                        speech_buf.append(window)
                        silence_windows += 1
                        if silence_windows >= silence_window_thresh:
                            flush()
                            continue
                    else:
                        preroll_push(window)

                if in_speech:
                    total = sum(a.size for a in speech_buf)
                    if total >= max_samples:
                        flush()

    if in_speech:
        flush()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    try:
        device_idx = resolve_device_index()
        info = sd.query_devices(device_idx)
    except Exception as e:
        print(f"ERROR: no usable input device ({e}).", file=sys.stderr)
        return 2
    print(f"Using input device [{device_idx}]: {info['name']}", flush=True)

    try:
        capture_rate = resolve_capture_rate(device_idx, CAPTURE_RATE)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    decimate = capture_rate // SAMPLE_RATE
    if capture_rate != SAMPLE_RATE:
        print(
            f"Capturing at {capture_rate} Hz, decimating x{decimate} to {SAMPLE_RATE} Hz.",
            flush=True,
        )

    print(f"Loading faster-whisper model '{MODEL_SIZE}'...", flush=True)
    from faster_whisper import WhisperModel

    try:
        import torch as _torch
        has_cuda = bool(_torch.cuda.is_available())
    except Exception:
        has_cuda = False
    device, compute_type = ("cuda", "float16") if has_cuda else ("cpu", "int8")

    whisper_model = WhisperModel(MODEL_SIZE, device=device, compute_type=compute_type)
    print(f"Whisper ready on {device} ({compute_type}).", flush=True)

    print("Loading Silero VAD...", flush=True)
    from silero_vad import load_silero_vad
    vad_model = load_silero_vad()
    print("VAD ready.", flush=True)

    print(f"Loading openWakeWord ('{WAKE_MODEL}', onnx)...", flush=True)
    wake_model = load_wake_model()
    print("Wake word ready.", flush=True)

    mode = "laptop (print-only)" if LAPTOP_MODE else "UNO Q (Bridge relay)"
    print(f"Mode: {mode} | wake threshold {WAKE_THRESHOLD} | match threshold {MATCH_THRESHOLD}")

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
    shutdown_evt = threading.Event()

    worker = threading.Thread(
        target=transcriber_loop,
        args=(audio_q, shutdown_evt, whisper_model, vad_model, wake_model),
        name="transcriber",
        daemon=False,
    )
    worker.start()

    print(f'Idle — say "hey jarvis" to wake. Press Ctrl+C to stop.', flush=True)
    try:
        with sd.InputStream(
            samplerate=capture_rate,
            blocksize=VAD_WINDOW * decimate,
            device=device_idx,
            channels=1,
            dtype="float32",
            callback=make_audio_callback(audio_q, shutdown_evt, decimate),
        ):
            while not shutdown_evt.is_set():
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"[stream error] {e}", file=sys.stderr)
    finally:
        shutdown_evt.set()
        worker.join(timeout=10)
        try:
            del whisper_model
        except Exception:
            pass
        print("\nStopped.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
