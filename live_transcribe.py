"""
live_transcribe.py — real-time speech-to-text from any microphone using faster-whisper.

Install (one shot):
    pip install faster-whisper sounddevice silero-vad numpy torch

Linux users also need PortAudio system libs:
    sudo apt install libportaudio2

Usage:
    python live_transcribe.py --list-devices
    python live_transcribe.py --device 9
    python live_transcribe.py --device 9 --model small --language en
    python live_transcribe.py --device 9 --language auto
    python live_transcribe.py --device 9 --capture-rate 44100

Architecture:
    Audio thread (sounddevice callback) -> queue.Queue -> Worker thread (Silero VAD + Whisper).
    Capture runs at the mic's native rate (48 kHz default — what most Windows mics + WASAPI use).
    The callback decimates to 16 kHz for Silero/Whisper. VAD chunks speech naturally; an utterance
    flushes to Whisper after ~700 ms of trailing silence or once buffered audio exceeds ~10 s.
    Ctrl+C exits cleanly.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000              # What Silero VAD + Whisper expect
VAD_WINDOW = 512                  # Silero requires exactly 512 samples at 16 kHz (~32 ms)
VAD_THRESHOLD = 0.5
SILENCE_MS_TO_FLUSH = 700
MAX_UTTERANCE_S = 10
PREROLL_WINDOWS = 6               # ~192 ms of audio captured before VAD trigger


def list_input_devices() -> None:
    devices = sd.query_devices()
    print("Available input devices:")
    found = False
    for idx, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            found = True
            print(
                f"  [{idx:>2}] {d['name']}  "
                f"({d['max_input_channels']} ch, {int(d['default_samplerate'])} Hz, "
                f"hostapi={sd.query_hostapis(d['hostapi'])['name']})"
            )
    if not found:
        print("  (none detected)")


def choose_device(arg_device: int | None) -> int:
    if arg_device is not None:
        return arg_device
    list_input_devices()
    try:
        raw = input("Select input device index: ").strip()
        return int(raw)
    except (EOFError, ValueError):
        print("No device selected. Aborting.", file=sys.stderr)
        sys.exit(2)


def validate_device(idx: int) -> dict:
    try:
        info = sd.query_devices(idx)
    except Exception as e:
        print(f"Invalid device index {idx}: {e}", file=sys.stderr)
        sys.exit(2)
    if info["max_input_channels"] < 1:
        print(f"Device [{idx}] '{info['name']}' has no input channels.", file=sys.stderr)
        sys.exit(2)
    return info


def resolve_capture_rate(device_idx: int, requested: int | None) -> int:
    """
    Pick a capture rate that the device will accept.
    If --capture-rate is provided, validate it. Otherwise try the device's default,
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
        f"Try a different --device or pass --capture-rate <rate>."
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


def transcriber_loop(
    audio_q: "queue.Queue[np.ndarray]",
    shutdown_evt: threading.Event,
    whisper_model,
    language: str,
    vad_model,
) -> None:
    import torch

    silence_window_thresh = max(
        1, int(round(SILENCE_MS_TO_FLUSH / (VAD_WINDOW * 1000 / SAMPLE_RATE)))
    )
    max_samples = MAX_UTTERANCE_S * SAMPLE_RATE
    whisper_lang = None if language == "auto" else language

    raw_buf = np.zeros(0, dtype=np.float32)
    speech_buf: list[np.ndarray] = []
    preroll: deque[np.ndarray] = deque(maxlen=PREROLL_WINDOWS)
    in_speech = False
    silence_windows = 0

    def flush() -> None:
        nonlocal in_speech, silence_windows, speech_buf
        if not speech_buf:
            in_speech = False
            silence_windows = 0
            return
        audio = np.concatenate(speech_buf).astype(np.float32, copy=False)
        speech_buf = []
        in_speech = False
        silence_windows = 0
        try:
            vad_model.reset_states()
        except Exception:
            pass
        try:
            segments, _info = whisper_model.transcribe(
                audio,
                language=whisper_lang,
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = "".join(seg.text for seg in segments).strip()
        except Exception as e:
            print(f"[transcribe error] {e}", file=sys.stderr)
            return
        if text:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {text}", flush=True)

    while not shutdown_evt.is_set() or not audio_q.empty():
        try:
            chunk = audio_q.get(timeout=0.1)
        except queue.Empty:
            continue

        raw_buf = np.concatenate([raw_buf, chunk]) if raw_buf.size else chunk

        while raw_buf.size >= VAD_WINDOW:
            window = raw_buf[:VAD_WINDOW]
            raw_buf = raw_buf[VAD_WINDOW:]

            with torch.no_grad():
                prob = vad_model(torch.from_numpy(window), SAMPLE_RATE).item()
            is_speech = prob >= VAD_THRESHOLD

            if is_speech:
                if not in_speech:
                    in_speech = True
                    speech_buf.extend(preroll)
                    preroll.clear()
                speech_buf.append(window)
                silence_windows = 0
            else:
                if in_speech:
                    speech_buf.append(window)
                    silence_windows += 1
                    if silence_windows >= silence_window_thresh:
                        flush()
                else:
                    preroll.append(window)

            if in_speech:
                total = sum(a.size for a in speech_buf)
                if total >= max_samples:
                    flush()

    flush()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Real-time speech-to-text via faster-whisper."
    )
    parser.add_argument("--device", type=int, default=None, help="Input device index.")
    parser.add_argument(
        "--model",
        type=str,
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help='Source language code (e.g. "en", "es") or "auto" for detection.',
    )
    parser.add_argument(
        "--capture-rate",
        type=int,
        default=None,
        help="Override the mic capture sample rate (must be an integer multiple of 16000). "
             "Auto-detected if omitted.",
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List input devices and exit."
    )
    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
        return 0

    device_idx = choose_device(args.device)
    info = validate_device(device_idx)
    print(f"Using input device [{device_idx}]: {info['name']}", flush=True)

    try:
        capture_rate = resolve_capture_rate(device_idx, args.capture_rate)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    decimate = capture_rate // SAMPLE_RATE
    if capture_rate != SAMPLE_RATE:
        print(
            f"Capturing at {capture_rate} Hz, decimating x{decimate} to {SAMPLE_RATE} Hz.",
            flush=True,
        )

    print(f"Loading faster-whisper model '{args.model}'...", flush=True)
    from faster_whisper import WhisperModel

    try:
        import torch as _torch
        has_cuda = bool(_torch.cuda.is_available())
    except Exception:
        has_cuda = False
    device, compute_type = ("cuda", "float16") if has_cuda else ("cpu", "int8")

    whisper_model = WhisperModel(args.model, device=device, compute_type=compute_type)
    print(f"Whisper ready on {device} ({compute_type}).", flush=True)

    print("Loading Silero VAD...", flush=True)
    from silero_vad import load_silero_vad
    vad_model = load_silero_vad()
    print("VAD ready.", flush=True)

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
    shutdown_evt = threading.Event()

    worker = threading.Thread(
        target=transcriber_loop,
        args=(audio_q, shutdown_evt, whisper_model, args.language, vad_model),
        name="transcriber",
        daemon=False,
    )
    worker.start()

    print("Listening. Press Ctrl+C to stop.", flush=True)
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