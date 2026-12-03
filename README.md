# Jarvis - Intelligent Real-Time Voice Assistant

A low-latency, modular Windows personal voice assistant engineered for natural, phone-call-like back-and-forth conversation. Powered by **Gemini Live API** native speech-to-speech streaming, gated by **on-device neural wake-word detection**, **owner voice biometrics**, **acoustic noise filtering**, and **safe Windows desktop automation**.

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
[ Gemini Live API (WebSocket) ]             <── Native Speech-to-Speech (gemini-3.1-flash-live-preview)
         │       ├── Live Audio Input/Output
         │       ├── Native Function Calling (Windows Desktop Tools)
         │       └── Live Input/Output Transcripts
         ▼
[ 24 kHz Streaming PCM Player ]             <── Instant barge-in clear on owner speech
```

*(Legacy 3-stage pipeline: `Groq Whisper Large-v3` -> `Gemini 3.5 Flash Lite` -> `Edge-TTS` remains available as an optional mode by setting `USE_GEMINI_LIVE=false` in `.env`.)*

---

## Why These Changes Were Made (Architecture Evolution)

### 1. Upgrading from Cascaded STT -> LLM -> TTS to Gemini Live API
* **The Problem**: Previously, every conversational turn had to wait sequentially through 3 separate network/compute steps: wait for pause detection -> upload audio to **Groq Whisper** -> send text to **Gemini** -> synthesize **Edge-TTS** MP3 -> play audio. Even with fast models, the combined turnaround took **2.5s – 3.5s** per reply and lost vocal tone/nuance during transcription.
* **The Solution**: Switched to **Gemini Live API (`gemini-3.1-flash-live-preview`)** over a persistent bidirectional WebSocket (`core/live_session.py`). Gemini hears your raw voice directly and streams 24 kHz audio back in real time, cutting turnaround latency down to **~0.8s – 1.2s** with natural expressive speech and native tool calling.

### 2. Building Option 1: Per-Turn Owner Voice Lock
* **The Problem**: Gemini Live API has no built-in speaker recognition—streaming raw mic audio directly into the WebSocket would let anyone in the room, TV audio, or Jarvis's own speaker output trigger and interrupt the assistant.
* **The Solution**: Implemented a **local ECAPA-TDNN security gate** in front of the WebSocket. For each turn, Jarvis buffers only the first ~0.42s of active speech (or ~0.18s for short commands), verifies it against your `owner_voice_bank.npy`, and **only then** flushes the pre-roll + streams the rest of the sentence live to Gemini. Unauthorized voices and speaker echo are dropped locally before a single byte reaches the cloud.

### 3. Stability Hardening for Daily Use
* **Pre-loaded Biometrics & Parallel Greeting**: ECAPA-TDNN now loads once at startup alongside `openWakeWord`, and `"Yes?"` plays in parallel with the WebSocket handshake—eliminating first-wake lag.
* **5-Minute Idle Auto-Sleep (`LIVE_IDLE_TIMEOUT_SECONDS=300`)**: Automatically closes the Live WebSocket and returns to `"Hey Jarvis"` standby after 5 minutes of inactivity so idle connections don't stay open indefinitely.
* **WebSocket Auto-Reconnect**: Silently reconnects (up to 3 attempts) if the connection drops mid-conversation due to brief Wi-Fi hiccups.
* **Bounded Audio Queues & Safe Shutdown**: Guards `sounddevice` callbacks against full queues and closed event loops, and handles `PortAudioError` gracefully.
* **Tuned Pause Detection**: Adjusted the verification pause window (~0.33s) so natural mid-sentence hesitations aren't split into separate turns while single-word commands (`confirm`, `yes`, `stop`) still fire fast.

---

## Key Engineering Features

### 1. Neural Voice Biometrics (Speaker Verification)
* Powered by **SpeechBrain ECAPA-TDNN** (`192-dimensional` speaker embeddings).
* Compares incoming speech against a multi-prototype owner voice bank (`owner_voice_bank.npy`) to reject background conversations, guests, TV audio, and speaker echo.

### 2. Real-Time Conversational Barge-In
* Verified owner speech immediately clears the 24 kHz `PCMAudioPlayer` buffer and interrupts Gemini mid-sentence so you can redirect the conversation naturally.

### 3. Fan Noise & Environmental Acoustic Immunity
* Pre-processes microphone input with a continuous-state **4th-order Butterworth high-pass digital filter** at 220 Hz, eliminating low-frequency fan rumble and desk vibration.

### 4. Safe Windows Desktop Automation
* Integrated directly into Gemini Live via **native Function Calling** (`run_desktop_action`).
* Launch/close apps (Chrome, VS Code, Notepad, etc.), open websites, search the web, control volume/mute, take screenshots, lock the PC, and schedule/cancel shutdowns.
* Destructive actions enforce a two-stage voice confirmation (`confirm` / `cancel`).

---

## Directory Structure

```text
Jarvis project/
├── config/
│   ├── settings.py            # Central configuration, thresholds & Live API settings
│   └── __init__.py
├── core/
│   ├── live_session.py        # Gemini Live WebSocket + Option 1 Owner Voice Lock
│   ├── ai_provider.py         # Legacy stateless Gemini / OpenAI / Groq LLM client
│   ├── desktop_tools.py       # Safe Windows desktop automation controller
│   ├── listener.py            # Legacy Groq Whisper STT + DSP filter + barge-in
│   ├── speaker_id.py          # SpeechBrain ECAPA-TDNN voice biometrics engine
│   ├── speech.py              # Edge-TTS playback & soundbite caching
│   ├── wake_word.py           # On-device openWakeWord engine
│   └── __init__.py
├── enroll_voice.py            # Interactive CLI tool to calibrate owner voice bank
├── main.py                    # Main assistant orchestration loop
├── Run_Jarvis.bat             # 1-click desktop launcher
├── requirements.txt           # Project dependencies
├── .env.example               # Configuration template
└── .gitignore                 # Excludes credentials, venv, and biometric data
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
Copy `.env.example` to `.env`:
```powershell
copy .env.example .env
```
Add your API key:
* **GEMINI_API_KEY**: From [Google AI Studio](https://aistudio.google.com/)
* **GROQ_API_KEY** *(optional, for legacy STT fallback mode)*: From [Groq Console](https://console.groq.com/)

### 4. Enroll Your Voice Profile (Biometrics)
Run the enrollment tool to record and calibrate your voice prototypes:
```powershell
python enroll_voice.py
```
This saves your local `owner_voice_bank.npy` in `config/` (excluded from Git via `.gitignore`).

### 5. Launch Jarvis
```powershell
.\Run_Jarvis.bat
```
or
```powershell
python main.py
```
* Say **"Hey Jarvis"** to wake the assistant.
* Continue speaking back-and-forth naturally.
* Say **"go to sleep"** or **"goodbye"** to pause (or let it auto-sleep after 5 minutes idle).
* Say **"quit"** or **"exit"** to shut down.

---

## License
MIT License
