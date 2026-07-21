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
                  COMMANDS table, and the worker returns to IDLE. If no speech is
                  detected within LISTEN_TIMEOUT_S, it returns to IDLE silently.

    On the UNO Q a matched command fires Bridge.call("set_relay", channel, state),
    which the sketch maps to the 4-channel relay board; on a laptop (no arduino
    module) it just prints what it would have done. Ctrl+C exits cleanly.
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
DEVICE_NAME_HINT = "usb"          # auto-pick the input device whose name contains
                                  # this (case-insensitive), whatever index ALSA
                                  # gives it today. Set to "" to disable and use
                                  # DEVICE_INDEX instead.
DEVICE_INDEX = None               # fallback when no name match: fixed index, or
                                  # None = system default
CAPTURE_RATE = None               # mic capture rate override; None = auto-detect
MATCH_THRESHOLD = 80              # 0-100; fuzzy score needed to accept a command
AMBIGUITY_MARGIN = 4              # 0-100; if two DIFFERENT actions score this close,
                                  # refuse instead of guessing (on/off safety)
MIN_UTTERANCE_S = 0.3             # skip clips shorter than this (Whisper hallucinates
                                  # on near-silent audio)
DEBUG_AUDIO = True                # when True, print a wake-score line ONLY when
                                  # the model reacts (score >= 0.10); console
                                  # stays silent otherwise
DEBUG_CAPTURE_S = 0               # at startup, record this many seconds of mic
                                  # audio, save to debug_capture.wav and print
                                  # what Whisper hears in it; 0 = disabled

SAMPLE_RATE = 16_000              # What openWakeWord, Silero VAD + Whisper expect
VAD_WINDOW = 512                  # Silero requires exactly 512 samples at 16 kHz (~32 ms)
VAD_THRESHOLD = 0.5
SILENCE_MS_TO_FLUSH = 700
MAX_UTTERANCE_S = 10
PREROLL_WINDOWS = 6               # ~192 ms of audio kept from before the trigger

WAKE_MODEL = "hey_jarvis"         # bundled openWakeWord model name
WAKE_THRESHOLD = 0.45             # base score for the streak path; raise if it
                                  # wakes randomly, lower if it misses you
WAKE_THRESHOLD_INSTANT = 0.75     # a SINGLE frame this confident triggers
                                  # immediately (fast catch for clear calls)
WAKE_CONSECUTIVE = 2              # otherwise: frames in a row above
                                  # WAKE_THRESHOLD needed (noise-spike filter)
WAKE_COOLDOWN_S = 2.0             # ignore wake triggers this soon after the last one
LISTEN_TIMEOUT_S = 6.0            # give up LISTENING if VAD hears no speech in time
WAKE_CHUNK = 1280                 # openWakeWord expects 80 ms frames at 16 kHz

# Words stripped from the transcript and the commands before matching. Includes
# the wake phrase so "hey jarvis turn on the backlight" still matches.
FILLER_WORDS = {
    "the", "a", "an", "please", "can", "you", "could", "would",
    "hey", "um", "uh", "just", "jarvis",
}

# --------------------------------------------------------------------------
# Commands — ONLY these phrases are recognized after the wake word.
# Channel map (must match RELAY_PINS order in sketch.ino):
#   0 = backlight (D2), 1 = lamp (D3), 2 = room light (D4), 3 = pc light (D5)
# To add a command later (e.g. sensor readings), add a line here for relay
# actions, or a new action type in handle_command for non-relay ones.
# --------------------------------------------------------------------------
NUM_CHANNELS = 4
CHANNEL_NAMES = {0: "backlight", 1: "lamp", 2: "room light", 3: "pc light"}

COMMANDS: dict[str, tuple[int | str, bool]] = {
    # ---- ON ----
    "turn on backlight":       (0, True),
    "turn on the backlight":   (0, True),
    "turn on the lamp":        (1, True),
    "make the room brighter":  (2, True),
    "turn on the pc light":    (3, True),
    # ---- OFF ----
    "turn off backlight":      (0, False),
    "turn off the backlight":  (0, False),
    "turn off the lamp":       (1, False),
    "make the room darker":    (2, False),
    "turn off the room light": (2, False),
    "turn off the pc light":   (3, False),
}

# --------------------------------------------------------------------------
# Board bridge (real relays on the UNO Q, print-only on a laptop)
# --------------------------------------------------------------------------
try:
    from arduino.app_utils import Bridge  # only exists on the UNO Q
    LAPTOP_MODE = False
except ImportError:
    Bridge = None
    LAPTOP_MODE = True


def set_relay(channel: int | str, state: bool) -> None:
    """Fire one relay channel, or all of them ("all")."""
    channels = list(range(NUM_CHANNELS)) if channel == "all" else [channel]
    for ch in channels:
        if LAPTOP_MODE:
            print(f"[laptop mode] Bridge.call('set_relay', {ch}, {state})",
                  flush=True)
        else:
            try:
                # Name string must EXACTLY match Bridge.provide() in sketch.ino.
                Bridge.call("set_relay", int(ch), bool(state))
            except Exception as e:
                print(f"[bridge error] {e}", file=sys.stderr)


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


def _key(text: str) -> str:
    """Normalized and space-stripped, so 'back light' == 'backlight'."""
    return normalize(text).replace(" ", "")


NORMALIZED_COMMANDS = {phrase: _key(phrase) for phrase in COMMANDS}


def handle_command(transcript: str) -> None:
    norm = _key(transcript)
    if not norm:
        return
    scored = sorted(
        ((_similarity(norm, nkey), phrase)
         for phrase, nkey in NORMALIZED_COMMANDS.items()),
        reverse=True,
    )
    best_score, best_phrase = scored[0]

    if best_score < MATCH_THRESHOLD:
        print(f'[no match] best "{best_phrase}" score {best_score:.0f} '
              f"(threshold {MATCH_THRESHOLD})", flush=True)
        return

    # Ambiguity guard: a garbled on/off must never fire the opposite action.
    second_score, second_phrase = scored[1]
    if (COMMANDS[second_phrase] != COMMANDS[best_phrase]
            and best_score - second_score < AMBIGUITY_MARGIN):
        print(f'[ambiguous] "{best_phrase}" {best_score:.0f} vs '
              f'"{second_phrase}" {second_score:.0f} — ignoring', flush=True)
        return

    channel, state = COMMANDS[best_phrase]
    print(f'[MATCH] "{best_phrase}" (score {best_score:.0f}) '
          f"-> set_relay({channel}, {state})", flush=True)
    set_relay(channel, state)
    done = ("ALL DEVICES" if channel == "all"
            else CHANNEL_NAMES.get(channel, f"relay {channel}").upper())
    print(f">>> DONE: {done} {'ON' if state else 'OFF'}", flush=True)


# --------------------------------------------------------------------------
# Devices / capture rate
# --------------------------------------------------------------------------
def list_input_devices() -> None:
    print("Available input devices:", flush=True)
    for idx, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"  [{idx:>2}] {d['name']} "
                  f"({int(d['default_samplerate'])} Hz)", flush=True)


def resolve_device_index() -> int:
    devices = sd.query_devices()
    if DEVICE_NAME_HINT:
        usb_idx = usb_card = usb_dev = None
        for idx, d in enumerate(devices):
            if (d["max_input_channels"] > 0
                    and DEVICE_NAME_HINT.lower() in d["name"].lower()):
                usb_idx = idx
                m = re.search(r"hw:(\d+),(\d+)", d["name"])
                if m:
                    usb_card, usb_dev = m.group(1), m.group(2)
                break
        if usb_idx is not None:
            # Prefer the matching plug_ wrapper (auto-converts rate/format).
            if usb_card is not None:
                want = f"plug_card_{usb_card}_dev_{usb_dev}"
                for idx, d in enumerate(devices):
                    if (d["max_input_channels"] > 0
                            and d["name"].startswith(want)):
                        print(f"(auto-picked [{idx}] {d['name']} for the "
                              f"'{DEVICE_NAME_HINT}' mic)", flush=True)
                        return idx
            print(f"(auto-picked [{usb_idx}] {devices[usb_idx]['name']})",
                  flush=True)
            return usb_idx
        print(f"WARNING: no input device matching '{DEVICE_NAME_HINT}' found "
              f"-- IS THE USB MIC PLUGGED IN? Falling back.", flush=True)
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
        # Try native 16 kHz first: the ALSA plug wrapper resamples with a
        # proper filter, which beats our boxcar decimation for model accuracy.
        default = int(info["default_samplerate"])
        for r in (16000, default, 48000, 44100, 32000):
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
    try:
        # Speech-gate the detector: non-speech audio (fans, clicks, hum) is
        # zeroed before scoring, so noise can't cause wakes at all.
        return Model(wakeword_models=[WAKE_MODEL], inference_framework="onnx",
                     vad_threshold=0.3)
    except TypeError:  # older openwakeword without vad_threshold
        return Model(wakeword_models=[WAKE_MODEL], inference_framework="onnx")


# --------------------------------------------------------------------------
# Worker: IDLE (wake word) / LISTENING (VAD + Whisper) state machine
# --------------------------------------------------------------------------
def _debug_dump_capture(audio: np.ndarray, whisper_model) -> None:
    """Save what the app heard to a WAV and print Whisper's transcript of it."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "debug_capture.wav")
    try:
        import wave
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        print(f"[capture] saved {audio.size / SAMPLE_RATE:.1f}s to {path}",
              flush=True)
    except Exception as e:
        print(f"[capture] wav save failed: {e}", file=sys.stderr)
    try:
        segments, _ = whisper_model.transcribe(
            audio, language="en", beam_size=5,
            vad_filter=False, condition_on_previous_text=False,
        )
        text = "".join(s.text for s in segments).strip()
        print(f'[capture] WHISPER HEARD: "{text}"', flush=True)
    except Exception as e:
        print(f"[capture] transcribe failed: {e}", file=sys.stderr)
    print("[capture] to listen back (app stopped): "
          "aplay ~/ArduinoApps/qnova/python/debug_capture.wav", flush=True)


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
    min_samples = int(MIN_UTTERANCE_S * SAMPLE_RATE)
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
    meter_last = time.monotonic()
    meter_max = 0.0
    wake_streak = 0
    cap_target = int(DEBUG_CAPTURE_S * SAMPLE_RATE) if DEBUG_CAPTURE_S > 0 else 0
    cap_buf: list[np.ndarray] = []
    cap_size = 0
    if cap_target:
        print(f"[capture] recording the first {DEBUG_CAPTURE_S:.0f}s of mic "
              f"audio -- SAY 'hey jarvis' 2-3 times NOW", flush=True)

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
        if audio is None or audio.size < min_samples:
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
                beam_size=2,   # small beam: fine for a fixed 11-phrase
                               # vocabulary, roughly halves transcribe time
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

        if cap_target and cap_size < cap_target:
            cap_buf.append(chunk)
            cap_size += chunk.size
            if cap_size >= cap_target:
                _debug_dump_capture(np.concatenate(cap_buf), whisper_model)
                cap_buf = []

        raw_buf = np.concatenate([raw_buf, chunk]) if raw_buf.size else chunk

        while True:
            if state == "IDLE":
                # Only openWakeWord runs here — no VAD, no Whisper.
                if raw_buf.size < WAKE_CHUNK:
                    break
                frame = raw_buf[:WAKE_CHUNK]
                raw_buf = raw_buf[WAKE_CHUNK:]
                preroll_push(frame)
                scores = wake_model.predict(
                    (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16))
                # Key is the versioned file name (e.g. "hey_jarvis_v0.1"),
                # not WAKE_MODEL — with one model loaded, take the max.
                score = max(scores.values()) if scores else 0.0
                now = time.monotonic()
                if DEBUG_AUDIO:
                    meter_max = max(meter_max, score)
                    if now - meter_last >= 0.5:
                        bar = "#" * int(meter_max * 30)
                        print(f"[wake level] {meter_max:.2f} |{bar}",
                              flush=True)
                        meter_last, meter_max = now, 0.0
                wake_streak = wake_streak + 1 if score >= WAKE_THRESHOLD else 0
                triggered = (score >= WAKE_THRESHOLD_INSTANT
                             or wake_streak >= WAKE_CONSECUTIVE)
                if triggered and now - last_wake >= WAKE_COOLDOWN_S:
                    wake_streak = 0
                    last_wake = now
                    wake_model.reset()  # don't let wake-phrase residue re-trigger
                    print(f"[WAKE] score={score:.2f}", flush=True)
                    print("HELLO SIR — listening for your command...",
                          flush=True)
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
    list_input_devices()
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

    mode = "laptop (print-only)" if LAPTOP_MODE else "UNO Q (Bridge relays)"
    print(f"Mode: {mode} | wake threshold {WAKE_THRESHOLD} | "
          f"match threshold {MATCH_THRESHOLD}", flush=True)
    print("Recognized commands:", flush=True)
    for phrase in COMMANDS:
        print(f"  - {phrase}", flush=True)

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
    shutdown_evt = threading.Event()

    worker = threading.Thread(
        target=transcriber_loop,
        args=(audio_q, shutdown_evt, whisper_model, vad_model, wake_model),
        name="transcriber",
        daemon=True,
    )
    worker.start()

    print('Idle — say "hey jarvis" to wake. Press Ctrl+C to stop.', flush=True)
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
