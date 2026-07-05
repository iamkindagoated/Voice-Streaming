# Voice Command Detection (offline Whisper)

Listens to the microphone, transcribes speech locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), fuzzy-matches the
transcript against a fixed list of 9 commands, and prints `1` (plus the matched
command) or `0`. Fully CPU-only — no GPU required.

## Setup (Debian / Ubuntu, incl. Arduino UNO Q)

```bash
# 1. System packages (PortAudio backend for sounddevice, ALSA utils, venv)
sudo apt update
sudo apt install -y python3-venv python3-pip libportaudio2 alsa-utils

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Python dependencies
pip install -r requirements.txt
```

### Setup (Windows / macOS, for development)

No system packages needed — PortAudio ships bundled with the `sounddevice`
wheel. Just create a venv and `pip install -r requirements.txt`.

## First run — model download

The first run downloads the Whisper model (~75 MB for `base.en`) from Hugging
Face and caches it in `~/.cache/huggingface/`. **Internet is needed once**;
after that everything runs fully offline. To pre-download on a connected
machine and copy to the target device, copy that cache directory over.

## Run

```bash
python voice_command.py
```

- Press **Enter**, speak a command, then stop talking. Recording ends
  automatically after ~0.8 s of silence (6 s hard cap).
- Output per attempt: the transcript, transcription time (for latency
  benchmarking), then `1` + matched command, or `0`.
- **Ctrl+C** to quit.

## Configuration

All tunables are at the top of `voice_command.py`:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `base.en` | Swap to `tiny.en` for faster/`small.en` for more accurate |
| `SIMILARITY_THRESHOLD` | `80` | Min fuzzy score (0–100) to count as a match |
| `ENERGY_THRESHOLD` | `0.010` | Mic RMS level that counts as speech — raise in noisy rooms, lower for quiet mics |
| `SILENCE_DURATION` | `0.8` | Seconds of silence that end the recording |
| `MAX_RECORD_SECONDS` | `6.0` | Hard recording cap |

## Troubleshooting

- **`No module named 'sounddevice'` / PortAudio errors** → make sure
  `libportaudio2` is installed (Debian) and the venv is active.
- **No microphone found** → check `arecord -l` lists a capture device; select
  the right ALSA default in `~/.asoundrc` if needed.
- **Recording stops before you start speaking / never stops** → tune
  `ENERGY_THRESHOLD`. Watch what levels your mic produces by temporarily
  printing the `rms` value inside `record_audio`.
- **Slow transcription on the ARM board** → try `MODEL_NAME = "tiny.en"`; the
  script already uses `int8` quantization and greedy decoding (`beam_size=1`)
  for minimum latency.

## The 9 commands

1. Turn on Study Table
2. Turn on PC back light
3. Make room bright
4. Make room cold
5. Make room warm
6. Turn on Lamp
7. Turn on Fan
8. What about the kitchen
9. What about the moisture in air

Matching is fuzzy: casing, punctuation, and filler words ("the", "please",
"can you"…) are stripped from both sides before comparing, so "turn on the
lamp please" still matches "Turn on Lamp".
