#!/usr/bin/env python3
"""
Voice command detection with local Whisper transcription.

Flow:
  1. Load the Whisper model once at startup.
  2. Wait for Enter, record from the default mic until silence (6 s cap).
  3. Transcribe locally, fuzzy-match against the known command list.
  4. Print the transcript, "1" + matched command or "0", and latency.
  5. Loop.
"""

import re
import sys
import time

import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_NAME = "base.en"          # Whisper model: "tiny.en", "base.en", "small.en"
SIMILARITY_THRESHOLD = 80       # 0-100; best fuzzy score must reach this to count
SAMPLE_RATE = 16_000            # Hz, mono
BLOCK_DURATION = 0.03           # seconds of audio per analysis block
MAX_RECORD_SECONDS = 6.0        # hard cap on a single recording
SILENCE_DURATION = 0.8          # stop after this many seconds of silence
ENERGY_THRESHOLD = 0.010        # RMS level above which a block counts as speech
SPEECH_START_TIMEOUT = 3.0      # give up if no speech within this many seconds

# Words stripped from both the transcript and the commands before matching.
FILLER_WORDS = {
    "the", "a", "an", "please", "can", "you", "could", "would",
    "hey", "um", "uh", "just",
}

COMMANDS = [
    "Turn on Study Table",
    "Turn on PC back light",
    "Make room bright",
    "Make room cold",
    "Make room warm",
    "Turn on Lamp",
    "Turn on Fan",
    "What about the kitchen",
    "What about the moisture in air",
]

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


# Normalize the command list once at import time.
NORMALIZED_COMMANDS = [(cmd, normalize(cmd)) for cmd in COMMANDS]


def match_command(transcript: str):
    """Return (matched_command_or_None, best_score)."""
    norm = normalize(transcript)
    if not norm:
        return None, 0.0

    best_cmd, best_score = None, 0.0
    for original, norm_cmd in NORMALIZED_COMMANDS:
        score = _similarity(norm, norm_cmd)
        if score > best_score:
            best_cmd, best_score = original, score

    if best_score >= SIMILARITY_THRESHOLD:
        return best_cmd, best_score
    return None, best_score


# --------------------------------------------------------------------------
# Audio capture
# --------------------------------------------------------------------------
def record_audio(sd):
    """
    Record from the default microphone until the speaker goes quiet.

    Returns a float32 mono numpy array at SAMPLE_RATE, or None if no speech
    was detected before SPEECH_START_TIMEOUT.
    """
    block_size = int(SAMPLE_RATE * BLOCK_DURATION)
    max_blocks = int(MAX_RECORD_SECONDS / BLOCK_DURATION)
    silence_blocks_needed = int(SILENCE_DURATION / BLOCK_DURATION)
    start_timeout_blocks = int(SPEECH_START_TIMEOUT / BLOCK_DURATION)

    frames = []
    speech_started = False
    silent_blocks = 0
    waited_blocks = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_size,
    ) as stream:
        print("Listening... speak now.")
        while len(frames) < max_blocks:
            block, _overflowed = stream.read(block_size)
            block = block[:, 0]
            frames.append(block)  # keep pre-speech audio so the first syllable isn't clipped
            rms = float(np.sqrt(np.mean(block ** 2)))

            if not speech_started:
                if rms >= ENERGY_THRESHOLD:
                    speech_started = True
                else:
                    waited_blocks += 1
                    if waited_blocks >= start_timeout_blocks:
                        return None
            else:
                if rms < ENERGY_THRESHOLD:
                    silent_blocks += 1
                    if silent_blocks >= silence_blocks_needed:
                        break
                else:
                    silent_blocks = 0

    return np.concatenate(frames)


# --------------------------------------------------------------------------
# Transcription
# --------------------------------------------------------------------------
def load_model():
    from faster_whisper import WhisperModel

    print(f"Loading Whisper model '{MODEL_NAME}' (CPU, int8)... ", end="", flush=True)
    start = time.perf_counter()
    model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    print(f"done in {time.perf_counter() - start:.1f} s.")
    return model


def transcribe(model, audio: np.ndarray):
    """Return (transcript, elapsed_seconds)."""
    start = time.perf_counter()
    segments, _info = model.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=False,
    )
    text = " ".join(segment.text for segment in segments).strip()
    return text, time.perf_counter() - start


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    try:
        import sounddevice as sd
    except ImportError:
        print("ERROR: sounddevice is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"ERROR: PortAudio library not found ({e}).", file=sys.stderr)
        print("On Debian/Ubuntu run: sudo apt install libportaudio2", file=sys.stderr)
        return 1

    # Verify a usable input device exists before loading the model.
    try:
        device_info = sd.query_devices(kind="input")
        print(f"Using microphone: {device_info['name']}")
    except (sd.PortAudioError, ValueError) as e:
        print(f"ERROR: no microphone / input device found ({e}).", file=sys.stderr)
        return 1

    try:
        model = load_model()
    except ImportError:
        print("ERROR: faster-whisper is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: could not load Whisper model '{MODEL_NAME}': {e}", file=sys.stderr)
        print("If this is the first run, the model must be downloaded once (internet required).", file=sys.stderr)
        return 1

    print(f"Threshold: {SIMILARITY_THRESHOLD} | Commands loaded: {len(COMMANDS)}")
    print("Press Ctrl+C to quit.\n")

    while True:
        try:
            input("Press Enter to speak...")
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            return 0

        try:
            audio = record_audio(sd)
        except sd.PortAudioError as e:
            print(f"ERROR: audio capture failed ({e}). Is the microphone still connected?", file=sys.stderr)
            continue

        if audio is None:
            print("No speech detected (timed out waiting for you to start talking).\n")
            print("0")
            continue

        transcript, elapsed = transcribe(model, audio)
        print(f'Transcript: "{transcript}"')
        print(f"Transcription time: {elapsed:.2f} s "
              f"(audio length: {len(audio) / SAMPLE_RATE:.1f} s)")

        matched, score = match_command(transcript)
        if matched is not None:
            print("1")
            print(f"Matched command: {matched} (score {score:.0f})")
        else:
            print("0")
            print(f"(best score {score:.0f}, below threshold {SIMILARITY_THRESHOLD})")
        print()


if __name__ == "__main__":
    sys.exit(main())
