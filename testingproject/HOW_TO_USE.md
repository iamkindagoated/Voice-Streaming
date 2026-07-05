# How to Use the Voice Command Program — Complete Beginner's Guide

This guide explains, step by step, how to set up and run `voice_command.py` —
a program that listens to your voice, figures out what you said (completely
offline, no internet needed after setup), and tells you whether you said one
of 9 known commands.

**No programming experience needed.** Just follow the steps in order.

---

## Table of Contents

1. [What this program does](#1-what-this-program-does)
2. [What you need before starting](#2-what-you-need-before-starting)
3. [Step-by-step setup on Windows](#3-step-by-step-setup-on-windows)
4. [Step-by-step setup on Linux (Debian/Ubuntu/Arduino UNO Q)](#4-step-by-step-setup-on-linux-debianubuntuarduino-uno-q)
5. [Running the program](#5-running-the-program)
6. [Understanding what you see on screen](#6-understanding-what-you-see-on-screen)
7. [The 9 voice commands](#7-the-9-voice-commands)
8. [Changing settings](#8-changing-settings)
9. [Fixing common problems](#9-fixing-common-problems)
10. [Quick reference card](#10-quick-reference-card)

---

## 1. What this program does

When you run the program:

1. It loads a speech-recognition model called **Whisper** into memory
   (this takes a few seconds, and only happens once at startup).
2. It shows: `Press Enter to speak...`
3. You press the **Enter** key and say a command out loud, for example
   *"Turn on lamp"*.
4. The program records your voice and **automatically stops** when you stop
   talking (or after 6 seconds maximum).
5. It converts your speech into text (this is called "transcription").
6. It compares that text against a list of 9 known commands.
7. It prints:
   - The text of what it heard (so you can check it heard you correctly)
   - How long the transcription took (in seconds)
   - **`1`** if what you said matches one of the 9 commands
     (plus WHICH command it matched)
   - **`0`** if it does not match any command
8. It goes back to step 2, so you can keep testing without restarting.

Everything runs **on your own computer**. Your voice is never sent anywhere.

---

## 2. What you need before starting

- A computer running **Windows**, or **Linux** (Debian/Ubuntu — including the
  Arduino UNO Q board), or macOS.
- A **working microphone** (built-in laptop mic is fine).
- An **internet connection for the setup only** (to download the software and
  the speech model, about 100–200 MB total). After setup, no internet is
  needed ever again.
- About **15 minutes**.

---

## 3. Step-by-step setup on Windows

### Step 3.1 — Check if Python is installed

Python is the language this program is written in. To check if you have it:

1. Press the **Windows key**, type `cmd`, and press Enter.
   A black window opens — this is the "Command Prompt". You will type
   commands into it and press Enter to run them.
2. Type this and press Enter:

   ```
   python --version
   ```

3. If you see something like `Python 3.11.5` — great, skip to Step 3.3.
4. If you see an error like *"'python' is not recognized"*, or the Microsoft
   Store opens, go to Step 3.2.

### Step 3.2 — Install Python (only if Step 3.1 failed)

1. Open your web browser and go to: **https://www.python.org/downloads/**
2. Click the big yellow **"Download Python 3.x.x"** button.
3. Run the downloaded installer.
4. ⚠️ **VERY IMPORTANT:** On the first screen of the installer, tick the
   checkbox at the bottom that says **"Add python.exe to PATH"**.
   If you miss this, the `python` command will not work.
5. Click **"Install Now"** and wait for it to finish.
6. **Close and reopen** the Command Prompt (it must be reopened to notice
   the new installation), then repeat Step 3.1 to confirm it works.

### Step 3.3 — Open the project folder in the Command Prompt

In the Command Prompt, type this and press Enter:

```
cd C:\whisperproject\testingproject
```

(`cd` means "change directory" — it moves you into the project folder.
If your project is somewhere else, use that path instead.)

### Step 3.4 — Create a "virtual environment"

A virtual environment is a private box where this project's software gets
installed, so it can't mess with anything else on your computer. Type:

```
python -m venv venv
```

Wait ~15 seconds. This creates a folder called `venv` inside the project.
You only ever do this once.

### Step 3.5 — Activate the virtual environment

Type:

```
venv\Scripts\activate
```

You'll know it worked because `(venv)` appears at the start of the line,
like this:

```
(venv) C:\whisperproject\testingproject>
```

⚠️ **Remember:** every time you open a NEW Command Prompt window to use this
program, you must run this activate command again first.

### Step 3.6 — Install the required software packages

Type:

```
pip install -r requirements.txt
```

This downloads and installs the four packages the program needs
(the Whisper speech engine, microphone access, and text matching).
It may take a few minutes. Lots of text will scroll by — that's normal.
It's done when you get your prompt back with no red error messages.

### Step 3.7 — Done! Go to [Section 5](#5-running-the-program) to run it.

---

## 4. Step-by-step setup on Linux (Debian/Ubuntu/Arduino UNO Q)

### Step 4.1 — Open a terminal

- On a desktop: press **Ctrl + Alt + T**, or find "Terminal" in your apps.
- On the Arduino UNO Q: connect over SSH or use its console.

### Step 4.2 — Install the system packages

These give Python access to your microphone. Type (you'll be asked for your
password — typing it shows nothing on screen, that's normal, just type it
and press Enter):

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip libportaudio2 alsa-utils
```

### Step 4.3 — Go to the project folder

```bash
cd /path/to/testingproject
```

Replace `/path/to/testingproject` with wherever you copied the project files
(`voice_command.py`, `requirements.txt`). For example, if it's in your home
folder: `cd ~/testingproject`

### Step 4.4 — Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

You'll see `(venv)` appear at the start of your prompt.

⚠️ **Remember:** in every new terminal, run `source venv/bin/activate` again
before using the program.

### Step 4.5 — Install the required Python packages

```bash
pip install -r requirements.txt
```

This may take several minutes, especially on the Arduino UNO Q.

### Step 4.6 — Check your microphone is detected

```bash
arecord -l
```

You should see at least one "card" listed (e.g. a USB microphone). If the
list is empty, plug in a mic and run the command again.

### Step 4.7 — Done! Continue to Section 5 below.

---

## 5. Running the program

### Step 5.1 — Make sure you're set up

Your terminal / Command Prompt must:
- be **inside the project folder** (Step 3.3 / 4.3), and
- show **`(venv)`** at the start of the line (Step 3.5 / 4.4).

### Step 5.2 — Start the program

**Windows:**
```
python voice_command.py
```

**Linux:**
```bash
python3 voice_command.py
```

### Step 5.3 — First run only: wait for the model download

The very first time, the program downloads the Whisper speech model
(about 75 MB). This needs internet and can take a couple of minutes.
It is saved on your computer, so **every run after this works fully
offline** and starts much faster.

### Step 5.4 — Use it!

When you see:

```
Press Enter to speak...
```

1. Press **Enter**.
2. When you see `Listening... speak now.`, say a command clearly,
   e.g. **"Turn on lamp"**.
3. Stop talking. About one second after you go quiet, recording stops
   automatically and the result prints.
4. It loops back to `Press Enter to speak...` — test as many times
   as you like.

### Step 5.5 — Quitting

Press **Ctrl + C** (hold the Ctrl key and tap C) at any time to quit.

---

## 6. Understanding what you see on screen

Here is a real example of one round, explained line by line:

```
Press Enter to speak...          ← waiting for you; press Enter when ready
Listening... speak now.          ← it is recording NOW — talk!
Transcript: "Turn on the lamp."  ← the exact text it heard you say
Transcription time: 0.84 s (audio length: 2.1 s)
                                 ← how long the speech-to-text took
                                    (useful for speed benchmarking)
1                                ← 1 = MATCH! (0 would mean no match)
Matched command: Turn on Lamp (score 100)
                                 ← which of the 9 commands it matched,
                                    and how confident it is (0–100)
```

And an example of something that is NOT a command:

```
Transcript: "What's the weather today?"
Transcription time: 0.79 s (audio length: 1.8 s)
0                                ← 0 = no match
(best score 41, below threshold 80)
                                 ← the closest command only scored 41,
                                    which is below the required 80
```

Special message you might see:

```
No speech detected (timed out waiting for you to start talking).
0
```

This means you pressed Enter but the program didn't hear anything for
3 seconds. Just press Enter and try again — and see
[Section 9](#9-fixing-common-problems) if it keeps happening.

---

## 7. The 9 voice commands

These are the only phrases that produce a `1`:

| # | Say this |
|---|----------|
| 1 | Turn on Study Table |
| 2 | Turn on PC back light |
| 3 | Make room bright |
| 4 | Make room cold |
| 5 | Make room warm |
| 6 | Turn on Lamp |
| 7 | Turn on Fan |
| 8 | What about the kitchen |
| 9 | What about the moisture in air |

**You don't have to say them perfectly.** The matching is "fuzzy":

- Capital letters and punctuation don't matter.
- Small extra words are ignored: *"turn on **the** lamp **please**"* still
  matches "Turn on Lamp". *"**Can you** make **the** room warm"* still
  matches "Make room warm".
- Minor differences are tolerated: *"PC backlight"* (one word) still matches
  "PC back light".

But saying something genuinely different — *"turn off everything"*,
*"open the door"* — correctly gives `0`.

**Want to add or change commands?** Open `voice_command.py` in any text
editor (Notepad works), find the `COMMANDS = [` list near the top, and
add/edit lines following the same pattern (each phrase in quotes, followed
by a comma). Save the file and restart the program.

---

## 8. Changing settings

All settings are at the **top of `voice_command.py`**. Open it in any text
editor, change a value, save, and restart the program.

| Setting | Default | What it does | When to change it |
|---|---|---|---|
| `MODEL_NAME` | `"base.en"` | Which Whisper model to use | Set to `"tiny.en"` for ~2–3× faster but slightly less accurate (good for the Arduino UNO Q). Set to `"small.en"` for more accurate but slower. Changing this triggers a one-time download of the new model. |
| `SIMILARITY_THRESHOLD` | `80` | How close a match must be (0–100) to count as `1` | Lower it (e.g. `70`) if real commands are wrongly getting `0`. Raise it (e.g. `85`) if wrong phrases are getting `1`. |
| `ENERGY_THRESHOLD` | `0.010` | How loud a sound must be to count as "speaking" | Raise it (e.g. `0.02`) in a noisy room. Lower it (e.g. `0.005`) if it keeps saying "No speech detected" even though you spoke. |
| `SILENCE_DURATION` | `0.8` | Seconds of quiet before recording stops | Raise it (e.g. `1.2`) if it cuts you off mid-sentence when you pause. |
| `MAX_RECORD_SECONDS` | `6.0` | Maximum recording length no matter what | Rarely needs changing. |

---

## 9. Fixing common problems

### "python is not recognized..." (Windows)
Python isn't installed, or wasn't added to PATH. Redo Step 3.2 and make sure
you tick **"Add python.exe to PATH"** in the installer. Then close and
reopen the Command Prompt.

### "No module named 'sounddevice'" (or faster_whisper, numpy, rapidfuzz)
Two likely causes:
1. You forgot to activate the virtual environment. Check for `(venv)` at the
   start of your prompt. If missing: `venv\Scripts\activate` (Windows) or
   `source venv/bin/activate` (Linux).
2. The install didn't finish. Run `pip install -r requirements.txt` again.

### "PortAudio library not found" (Linux)
Run: `sudo apt install libportaudio2` and try again.

### "ERROR: no microphone / input device found"
- Check the mic is plugged in / enabled.
- **Windows:** Settings → Privacy & security → Microphone → make sure
  microphone access is turned ON (desktop apps too).
- **Linux:** run `arecord -l` — if no devices are listed, the system can't
  see your mic at all (check the connection/drivers first).

### It keeps saying "No speech detected" even though I spoke
Your mic is too quiet for the current sensitivity setting.
1. Speak louder / move closer to the mic, OR
2. Check your system's microphone input level/boost is not near zero, OR
3. Lower `ENERGY_THRESHOLD` in the settings (try `0.005`, then `0.003`).

### It starts "recording" before I speak, or never stops recording
The room is noisy enough to count as speech. Raise `ENERGY_THRESHOLD`
(try `0.02`, then `0.03`). Note the 6-second cap means it always stops
eventually, so this is annoying but never breaks anything.

### The transcript is wrong / gibberish
- Speak clearly and a bit slower, closer to the microphone.
- Reduce background noise (fans, music, TV).
- Try the more accurate model: set `MODEL_NAME = "small.en"`.

### The first run fails while downloading the model
You need internet for the first run only. If the target machine (e.g. the
Arduino UNO Q) has no internet: run the program once on a connected machine,
then copy the folder `~/.cache/huggingface/` from that machine to the same
location on the target machine.

### Transcription is very slow
- Use the smallest model: `MODEL_NAME = "tiny.en"`.
- Close other heavy programs.
- On the Arduino UNO Q, ~1–3 seconds per command with `tiny.en` is normal
  for that hardware.

### Text like "(score 76, below threshold 80)" after a real command
It ALMOST matched. Either say the command more completely, or lower
`SIMILARITY_THRESHOLD` to just below the scores you're seeing (e.g. `75`).

---

## 10. Quick reference card

**Every time you want to use the program (after setup is done once):**

Windows:
```
cd C:\whisperproject\testingproject
venv\Scripts\activate
python voice_command.py
```

Linux:
```bash
cd ~/testingproject
source venv/bin/activate
python3 voice_command.py
```

Then: **Enter** → speak → read result → repeat. **Ctrl + C** to quit.

| Output | Meaning |
|---|---|
| `1` + "Matched command: ..." | You said one of the 9 commands ✅ |
| `0` | Not a known command ❌ |
| `Transcript: "..."` | Exactly what it heard (for checking) |
| `Transcription time: X s` | Speed measurement for benchmarking |
