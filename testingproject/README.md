# "Hey Jarvis" — Offline Wake-Word Voice Control

A hands-free voice assistant that runs **fully offline** on a laptop or an
**Arduino UNO Q** (Debian, ARM64). It sits silently listening for the wake
phrase **"hey jarvis"**; only after hearing it does it record your next
sentence, transcribe it locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), and — if you said
the target command — fire the relay.

**What it will do, end to end:**

> You say: **"hey jarvis, turn on the backlight"**
>
> 1. `[WAKE] score=0.87` — the wake word was detected.
> 2. Your sentence is recorded and cut off automatically ~0.7 s after you stop talking.
> 3. It's transcribed on-device and fuzzy-matched against `"turn on the backlight"`.
> 4. On a match: `Bridge.call("set_backlight", True)` switches the backlight on
>    (on the UNO Q). On a laptop it prints what it *would* have done instead —
>    same code, no hardware needed for development.
> 5. It goes back to sleep, waiting for the next "hey jarvis".

Nothing you say is ever sent anywhere — the wake-word model, the voice
activity detector, and Whisper all run on the device. Speech that isn't
preceded by the wake word is **never transcribed at all**.

## Files

| File | Purpose |
|---|---|
| `main.py` | The full pipeline: wake word → record → transcribe → match → relay |
| `wake_test.py` | Standalone wake-word tuner — prints detection scores so you can calibrate `WAKE_THRESHOLD` for your voice/mic |
| `requirements.txt` | Python dependencies |
| `voice_command.py` | Older push-to-talk demo (press Enter to speak, 9 commands). See `HOW_TO_USE.md` |

## How it works

```
                     ┌───────────────────────── one microphone stream ──┐
 mic (native rate, e.g. 48 kHz)                                         │
   │  sounddevice callback: decimate to 16 kHz, push to queue           │
   ▼                                                                    │
 queue.Queue ──► worker thread (state machine)                          │
                                                                        │
   IDLE ────────────────────────────────────────────────┐               │
   │  openWakeWord only (ONNX, 80 ms frames).           │               │
   │  Whisper + VAD are NOT running. A rolling          │               │
   │  ~192 ms "preroll" of recent audio is kept.        │               │
   │                                                    │               │
   │  score > WAKE_THRESHOLD?                           │               │
   ▼                                                    │               │
   LISTENING                                            │               │
   │  Silero VAD watches 32 ms windows. Speech is       │               │
   │  buffered (seeded with the preroll, so a command   │ no speech     │
   │  spoken in the same breath as "hey jarvis" keeps   │ for 6 s →     │
   │  its first words). After ~700 ms of silence the    │ [TIMEOUT],    │
   │  utterance is flushed to faster-whisper.           │ back to IDLE  │
   ▼                                                    │               │
   transcript → fuzzy match vs "turn on the backlight"  │               │
   │  match → Bridge.call("set_backlight", True)        │               │
   └─► back to IDLE ◄───────────────────────────────────┘               │
```

Key behaviors:

- **Wake gate** — three neural nets, but only the tiny wake-word model
  (~1 MB, ONNX) runs while idle, so idle CPU usage is minimal.
- **Preroll seeding** — you don't have to pause after "hey jarvis";
  "hey jarvis turn on the backlight" in one breath works.
- **Cooldown** — repeat wake triggers within 2 s are ignored.
- **Fuzzy matching** — casing, punctuation, and filler words ("the",
  "please", "hey", "jarvis"…) are stripped before comparing, so
  "please turn the backlight on" still scores high. A match needs a
  similarity score ≥ 80/100.
- **Dual mode** — `main.py` detects at startup whether the Arduino `Bridge`
  module exists. On the UNO Q it drives the real relay; on a laptop it prints
  `[laptop mode] Bridge.call('set_backlight', True)` instead. Same file, no
  changes needed.
- **Ctrl+C** always shuts down cleanly.

## Setup

### Windows / macOS (development)

No system packages needed — PortAudio ships inside the `sounddevice` wheel.

```
cd C:\whisperproject\testingproject
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Debian / Ubuntu / Arduino UNO Q

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip libportaudio2 alsa-utils
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Check the mic is visible with `arecord -l` before going further.

### First run — one-time model downloads (internet required once)

On the first launch the models are downloaded and cached; afterwards
everything runs fully offline:

| Model | Size | Cached in |
|---|---|---|
| Whisper `base.en` | ~75 MB | `~/.cache/huggingface/` |
| Silero VAD | ~2 MB | inside the `silero-vad` package |
| openWakeWord `hey_jarvis` + feature models | ~5 MB | inside the `openwakeword` package (`resources/models/`) |

`main.py` and `wake_test.py` download the openWakeWord files automatically if
they're missing (you'll see *"openWakeWord model files missing — downloading
once..."*). For an offline target device, run once on a connected machine and
copy the venv + huggingface cache over.

## Recommended first run: tune the wake word

Every voice and mic is different, so calibrate before running the full thing:

```
python wake_test.py
```

Say **"hey jarvis"** ten or so times, at your normal distance from the mic.
You'll see one `score=0.xxx` line per 80 ms frame whenever the score exceeds
0.1, and a loud `WAKE!` line when it crosses the threshold:

```
score=0.213
score=0.671
WAKE!  score=0.874  <<<<<<<<<<<<<<<<
```

Also let it run silently for a minute and talk normally *without* the wake
word, to see your false-positive floor. Then set `WAKE_THRESHOLD` in
`main.py` roughly midway between your typical peaks and that floor
(default `0.5` works for most setups). Ctrl+C to quit.

## Run

```
python main.py
```

Typical session:

```
Using input device [1]: Microphone Array
Capturing at 48000 Hz, decimating x3 to 16000 Hz.
Loading faster-whisper model 'base.en'...
Whisper ready on cpu (int8).
Loading Silero VAD...
VAD ready.
Loading openWakeWord ('hey_jarvis', onnx)...
Wake word ready.
Mode: laptop (print-only) | wake threshold 0.5 | match threshold 80
Idle — say "hey jarvis" to wake. Press Ctrl+C to stop.

[WAKE] score=0.87
[14:32:07] "Hey Jarvis, turn on the backlight."  (transcribed in 0.62 s, audio 2.3 s)
[MATCH] "turn on the backlight" (score 100)
[laptop mode] Bridge.call('set_backlight', True)
```

What the messages mean:

| Output | Meaning |
|---|---|
| `[WAKE] score=…` | Wake word heard — now recording your command |
| `[TIMEOUT]` | Woke up but heard no speech for 6 s — went back to sleep |
| `[14:32:07] "…" (transcribed in …)` | What it heard, with latency for benchmarking |
| `[MATCH] …` | Command recognized — relay fires (or laptop-mode print) |
| `[no match] best score …` | Transcribed, but it wasn't the target command |

On the UNO Q the startup line reads `Mode: UNO Q (Bridge relay)` and a match
actually calls `Bridge.call("set_backlight", True)`.

## Configuration

All tunables are at the top of `main.py`:

| Variable | Default | Meaning |
|---|---|---|
| `WAKE_MODEL` | `"hey_jarvis"` | openWakeWord model to listen for |
| `WAKE_THRESHOLD` | `0.5` | Wake score needed to start listening — tune with `wake_test.py` |
| `WAKE_COOLDOWN_S` | `2.0` | Ignore repeat wake triggers within this many seconds |
| `LISTEN_TIMEOUT_S` | `6.0` | Give up listening if no speech is heard after waking |
| `WAKE_CHUNK` | `1280` | Wake-word frame size (80 ms @ 16 kHz) — don't change |
| `MODEL_SIZE` | `"base.en"` | Whisper model: `tiny.en` = faster, `small.en` = more accurate |
| `DEVICE_INDEX` | `None` | Input device index; `None` = system default |
| `CAPTURE_RATE` | `None` | Mic capture rate; `None` = auto-detect (must be a multiple of 16 kHz) |
| `MATCH_THRESHOLD` | `80` | Fuzzy score (0–100) needed to accept the command |
| `TARGET_COMMAND` | `"turn on the backlight"` | The phrase that fires the relay |
| `VAD_THRESHOLD` | `0.5` | Speech probability needed per 32 ms window |
| `SILENCE_MS_TO_FLUSH` | `700` | Trailing silence that ends your utterance |
| `MAX_UTTERANCE_S` | `10` | Hard cap on a single utterance |
| `PREROLL_WINDOWS` | `6` | ~192 ms of audio kept from before the trigger |

## Troubleshooting

- **Wake word never triggers** → run `wake_test.py`; if your peaks sit below
  0.5, lower `WAKE_THRESHOLD` (e.g. `0.4`). Speak the phrase naturally —
  over-enunciating actually scores worse.
- **Wakes up on random speech/TV** → raise `WAKE_THRESHOLD` (e.g. `0.6`–`0.7`);
  the cooldown already suppresses rapid re-triggers.
- **First words of the command get cut off** → they shouldn't, thanks to the
  preroll; if they do, raise `PREROLL_WINDOWS` (e.g. `10`).
- **It cuts you off mid-sentence when you pause** → raise
  `SILENCE_MS_TO_FLUSH` (e.g. `1000`).
- **Command transcribed correctly but `[no match]`** → the printed score tells
  you how close it was; lower `MATCH_THRESHOLD` just below the scores you see.
- **PortAudio errors (Linux)** → `sudo apt install libportaudio2`; check
  `arecord -l` shows your mic.
- **Wrong microphone picked** → set `DEVICE_INDEX` explicitly (list devices
  with `python -c "import sounddevice; print(sounddevice.query_devices())"`).
- **"did not accept any of these sample rates"** → your mic's native rate
  isn't a multiple of 16 kHz; set `CAPTURE_RATE = 48000` (or another multiple)
  or pick a different `DEVICE_INDEX`.
- **Slow transcription on the UNO Q** → set `MODEL_SIZE = "tiny.en"`.
- **Board still prints `[laptop mode]` on the UNO Q** → the Arduino Bridge
  import (`from arduino.app_utils import Bridge` in `main.py`) didn't resolve;
  adjust it to match your App Lab environment.

## Old push-to-talk demo

`voice_command.py` is the earlier press-Enter-to-speak version that matches
against 9 commands and prints `1`/`0` — kept for reference and benchmarking.
Full beginner's instructions for it are in `HOW_TO_USE.md`.
