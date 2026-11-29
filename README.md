# Jarvis - Intelligent Real-Time Voice Assistant

A low-latency, modular Windows personal voice assistant engineered for natural back-and-forth conversation. Features on-device neural wake word detection, owner voice biometrics, dual-layer barge-in interruption, acoustic noise filtering, and hybrid cloud/local speech intelligence.

---

## Architecture

```
[ Microphone Input ]
         ¦
         ?
[ 4th-Order Butterworth Filter (220Hz) ]  <-- Immune to room fan / acoustic drone
         ¦
         +--? [ openWakeWord Engine ]      <-- On-device "Hey Jarvis" (ONNX/TFLite)
         ¦
         +--? [ SpeechBrain ECAPA-TDNN ]   <-- 192-dim Voice Biometrics (Owner-only)
         ¦
         ?
[ Groq Whisper Large-v3 (1.55B) ]         <-- Sub-second cloud STT (w/ local fallback)
         ¦
         ?
[ Gemini 3.5 Flash Lite / OpenAI ]        <-- Stateless multi-turn LLM (~0.8s latency)
         ¦
         ?
[ Edge-TTS + Pygame Streaming ]           <-- High-fidelity voice output
         ¦
         +--? [ Conversational Barge-in ] <-- Instant interrupt on owner speech
```

---

## Key Engineering Features

### 1. Neural Voice Biometrics (Speaker Verification)
* Powered by **SpeechBrain ECAPA-TDNN** neural speaker recognition.
* Generates 192-dimensional voice embeddings from raw audio.
* Compares incoming speech against a multi-prototype owner voice bank to reject background conversations, guests, TV audio, and ambient noise.
* Includes dynamic acoustic zero-padding for single-word command immunity (`confirm`, `cancel`, `yes`, `no`).

### 2. Dual-Layer Conversational Barge-In
* **Wake-word Interruption**: Cuts off TTS playback immediately if you say *"Hey Jarvis"*.
* **Natural Conversational Interruption**: Verified owner speech immediately halts active audio playback without needing to wait for Jarvis to finish speaking.
* Self-echo suppression ensures Jarvis never responds to its own speaker output.

### 3. Fan Noise & Environmental Acoustic Immunity
* Pre-processes microphone input using a **4th-order Butterworth high-pass digital filter** calibrated at 220 Hz.
* Completely eliminates low-frequency room fan rumble, air conditioner hum, and mic desk vibration without altering human speech clarity.

### 4. Hybrid Speech-to-Text Pipeline
* **Primary**: **Groq Whisper Large-v3** (1.55 billion parameters) running on dedicated LPUs for near-instantaneous transcription with contextual command biasing.
* **Fallback**: Seamless offline failover to **Faster-Whisper (local int8)** and Google STT if internet connectivity drops.

### 5. Sub-Second Conversational AI
* Powered by **Google Gemini 3.5 Flash Lite** (with plug-and-play support for Groq Llama 3.3, OpenAI GPT-4o-mini, or local offline Ollama).
* Uses stateless atomic multi-turn context generation, ensuring consistent response turnarounds of **0.7s – 1.0s**.

### 6. Safe Windows Desktop Automation
* Control system volume, mute, display brightness, screen lock, and screenshots.
* Launch and manage applications (Chrome, VS Code, Notepad, Windows Settings, Alarms).
* Two-stage confirmation dialogs for destructive actions (closing windows, shutdown).

---

## Directory Structure

```
Jarvis project/
+-- config/
¦   +-- settings.py            # Central configuration & DSP calibration
¦   +-- __init__.py
+-- core/
¦   +-- ai_provider.py         # Sub-second Gemini / OpenAI / Groq LLM integration
¦   +-- desktop_tools.py       # Safe Windows desktop automation controller
¦   +-- listener.py            # Whisper STT, DSP filter, and barge-in handling
¦   +-- speaker_id.py          # SpeechBrain ECAPA-TDNN voice biometrics engine
¦   +-- speech.py              # Edge-TTS playback & soundbite caching
¦   +-- wake_word.py           # On-device openWakeWord engine
¦   +-- __init__.py
+-- enroll_voice.py            # Interactive CLI tool to calibrate owner voice bank
+-- main.py                    # Main assistant orchestration loop
+-- Run_Jarvis.bat             # 1-click desktop launcher
+-- requirements.txt           # Project dependencies
+-- .env.example               # Configuration template
+-- .gitignore                 # Excludes credentials, venv, and biometric data
```

---

## Quick Start

### 1. Prerequisites
* **Python 3.10 – 3.12** on Windows
* Virtual audio / microphone input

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
Add your free API keys:
* **GEMINI_API_KEY**: From [Google AI Studio](https://aistudio.google.com/)
* **GROQ_API_KEY**: From [Groq Console](https://console.groq.com/)

### 4. Enroll Your Voice Profile (Biometrics)
Run the enrollment tool to record and calibrate your voice prototypes:
```powershell
python enroll_voice.py
```
This saves an encrypted `owner_voice_bank.npy` in `config/` (kept strictly local via `.gitignore`).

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
* Say **"go to sleep"** or **"goodbye"** to pause.
* Say **"quit"** or **"exit"** to shut down.

---

## License
MIT License
