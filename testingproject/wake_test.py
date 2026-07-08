"""
wake_test.py — standalone openWakeWord tuner.

Runs ONLY the wake-word model on the mic and prints scores continuously so you
can tune WAKE_THRESHOLD in main.py for your voice and mic. One line per 80 ms
frame whenever the score exceeds PRINT_THRESHOLD, plus a loud WAKE! line above
WAKE_THRESHOLD. Ctrl+C to stop.

Usage:
    python wake_test.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import sounddevice as sd

# --------------------------------------------------------------------------
# Configuration (keep in sync with main.py)
# --------------------------------------------------------------------------
DEVICE_INDEX = None               # input device index, or None for the system default
CAPTURE_RATE = None               # mic capture rate override; None = auto-detect
SAMPLE_RATE = 16_000
WAKE_MODEL = "hey_jarvis"
WAKE_THRESHOLD = 0.5
WAKE_CHUNK = 1280                 # openWakeWord expects 80 ms frames at 16 kHz
PRINT_THRESHOLD = 0.1             # print a score line above this


def resolve_device_index() -> int:
    if DEVICE_INDEX is not None:
        return DEVICE_INDEX
    info = sd.query_devices(kind="input")
    return int(info["index"])


def resolve_capture_rate(device_idx: int, requested: int | None) -> int:
    """Pick a capture rate the device accepts that is a multiple of 16 kHz."""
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
        f"as an integer multiple of 16 kHz: {candidates}."
    )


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

    print(f"Loading openWakeWord ('{WAKE_MODEL}', onnx)...", flush=True)
    model = load_wake_model()
    print(
        f'Listening — say "hey jarvis". Threshold {WAKE_THRESHOLD}, '
        f"printing scores > {PRINT_THRESHOLD}. Ctrl+C to stop.",
        flush=True,
    )

    try:
        with sd.InputStream(
            samplerate=capture_rate,
            blocksize=WAKE_CHUNK * decimate,
            device=device_idx,
            channels=1,
            dtype="float32",
        ) as stream:
            while True:
                block, _overflowed = stream.read(WAKE_CHUNK * decimate)
                mono = block[:, 0]
                if decimate > 1:
                    mono = mono.reshape(-1, decimate).mean(axis=1).astype(np.float32)
                score = model.predict((mono * 32767).astype(np.int16))[WAKE_MODEL]
                if score >= WAKE_THRESHOLD:
                    print(f"WAKE!  score={score:.3f}  " + "<" * 20, flush=True)
                elif score > PRINT_THRESHOLD:
                    print(f"score={score:.3f}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
