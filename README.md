# Jarvis - Intelligent Real-Time Voice Assistant

A low-latency, modular Windows personal voice assistant engineered for natural, phone-call-like back-and-forth conversation. Powered by **Gemini Live API** native speech-to-speech streaming, gated by **on-device neural wake-word detection**, **owner voice biometrics**, **long-term & episodic memory**, **live screen vision**, and a **floating animated 2D desktop avatar**.

---

## Architecture

```text
[ Microphone Input (16 kHz PCM) ]
         │
         ▼
[ 4th-Order Butterworth Filter (220 Hz) ]  <── Immune to room fan / acoustic drone
         │
         ├──► [ openWakeWord Engine ]       <── On-device "Hey Jarvis" standby
         │
         ├──► [ SpeechBrain ECAPA-TDNN ]    <── Per-Turn 192-dim Owner Voice Lock
         │       (Buffers ~0.42s onset; drops non-owners & speaker echo locally)
         ▼
[ Gemini Live API (WebSocket) ]             <── Native Speech-to-Speech (w/ Auto Model Fallback)
         │       ├── Live Audio Input/Output
         │       ├── Long-Term & Conversation Memory (core/memory.py)
         │       ├── Live Screen Vision (look_at_screen)
         │       └── Native Function Calling (Windows Desktop Tools)
         ▼
[ 24 kHz Streaming PCM Player ]             <── Drives Real-Time Lip-Sync + Instant Barge-In
         │
         ▼
[ Floating 2D Animated Avatar ]             <── Multi-pose PySide6 UI + Manga Speech Balloon
```

---

## Why These Changes Were Made (Latest Updates)

### 1. Long-Term Personal Memory & Automatic Conversation Memory (`core/memory.py`)
* **Why**: Previously, every time Jarvis slept or restarted, the Gemini Live WebSocket reset with a blank slate and forgot your preferences and past chats.
* **What Changed**:
  * **Fact Memory (`jarvis_memory.json`)**: `remember_fact`, `recall_memories`, and `forget_fact` tools save personal preferences, schedules, and notes permanently with smart deduplication.
  * **Episodic Conversation Memory (`jarvis_conversations.json`)**: Automatically summarizes finished sessions into concise notes on sleep/exit and injects recent history into `system_instruction` at the next wake.

### 2. Live Screen Vision (`look_at_screen`)
* **Why**: Needed Jarvis to see errors, code, or documents on your monitor on demand without streaming your screen 24/7.
* **What Changed**: Added `look_at_screen()` with a double-grab display buffer flush so Gemini Live always receives the latest desktop screenshot via `send_realtime_input(video=...)`.

### 3. Floating Animated 2D Desktop Avatar (`core/avatar_ui.py`)
* **Why**: Replaced the plain black console window with a lightweight, console-free (`pythonw.exe`) desktop companion.
* **What Changed**:
  * **Multi-Pose 2D Sprites (`assets/poses/`)**: Smooth cross-fading between *Idle*, *Thinking (hand on chin)*, *Speaking*, *Wave*, and *Pointing*, with subtle breathing scale and micro-sway.
  * **Real-Time 24 kHz Lip-Sync**: Reads live audio RMS from `PCMAudioPlayer` via an `asyncio` poll loop (off the PortAudio C thread to keep the UI 100% responsive).
  * **Manga-Style Speech Balloon**: Pops up above her with live streaming captions (`You:` / `Jarvis:`) while speaking and auto-hides when idle.

### 4. Automatic Multi-Model Fallback
* **Why**: Free-tier Gemini models can hit per-minute or daily quota limits (`429` / `1011`).
* **What Changed**: Added automatic fallback across `gemini-3.1-flash-live-preview` -> `gemini-3.8-live` -> `gemini-2.5-flash-native-audio-latest` -> `gemini-4-live` for Live sessions, and `gemini-3.5-flash-lite` -> `gemini-3.8-flash` -> `gemini-2.5-flash` for session summarization.

---

## Directory Structure

```text
Jarvis project/
├── assets/
│   └── poses/                 # Transparent 2D character poses (idle, thinking, speaking, wave, point)
├── config/
│   ├── settings.py            # Central configuration, thresholds & Live API settings
│   └── __init__.py
├── core/
│   ├── avatar_ui.py           # PySide6 floating animated avatar + manga speech balloon
│   ├── live_session.py        # Gemini Live WebSocket + Option 1 Owner Voice Lock + Vision
│   ├── memory.py              # Long-term fact memory + automatic session summaries
│   ├── ai_provider.py         # Legacy stateless Gemini / OpenAI / Groq LLM client
│   ├── desktop_tools.py       # Safe Windows desktop automation controller
│   ├── listener.py            # Legacy Groq Whisper STT + DSP filter + barge-in
│   ├── speaker_id.py          # SpeechBrain ECAPA-TDNN voice biometrics engine
│   ├── speech.py              # Edge-TTS playback & soundbite caching
│   ├── wake_word.py           # On-device openWakeWord engine
│   └── __init__.py
├── enroll_voice.py            # Interactive CLI tool to calibrate owner voice bank
├── main.py                    # Main GUI + background voice worker orchestration
├── Run_Jarvis.bat             # 1-click console-free desktop launcher (pythonw.exe)
├── requirements.txt           # Project dependencies
├── .env.example               # Configuration template
└── .gitignore                 # Excludes credentials, venv, memories, and biometric data
```

---

## Quick Start

### 1. Prerequisites
* **Python 3.10 – 3.12** on Windows
* Microphone & speaker/headset input

### 2. Setup Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure Credentials
Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/).

### 4. Enroll Your Voice Profile (Biometrics)
```powershell
python enroll_voice.py
```

### 5. Launch Jarvis
Double-click **`Run_Jarvis.bat`** (or run `python main.py`):
* Say **"Hey Jarvis"** to wake her up.
* Speak naturally back-and-forth, or ask *"Look at my screen"*.
* Say **"go to sleep"** or **"goodbye"** to pause (or auto-sleep after 5 minutes idle).
* Say **"quit"** or **"exit"** (or right-click her -> **Quit Jarvis**) to close.

---

## License
MIT License
