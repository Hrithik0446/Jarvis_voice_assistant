"""Configuration settings for Jarvis Voice Assistant."""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Wake Word Configuration (openWakeWord)
WAKE_WORD = "hey_jarvis"
# Calibrated wake threshold: 0.20 provides responsive pickup for natural/soft speech
# while remaining 100x above room fan noise (max score 0.0021)
WAKE_THRESHOLD = float(os.getenv("WAKE_THRESHOLD", "0.20"))
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280

# Speech Recognition Configuration
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en-IN")
# High-accuracy Whisper model with Google STT fallback
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
# Fixed stable energy threshold immune to fan noise
STT_ENERGY_THRESHOLD = int(os.getenv("STT_ENERGY_THRESHOLD", "300"))
STT_DYNAMIC_ENERGY = False

# Conversational Interruption / Barge-in threshold
BARGE_IN_ENERGY_THRESHOLD = int(os.getenv("BARGE_IN_ENERGY_THRESHOLD", "400"))

# Natural Conversational Pauses (waits for full thoughts without cutting off words)
STT_PAUSE_THRESHOLD = float(os.getenv("STT_PAUSE_THRESHOLD", "1.20"))
STT_NON_SPEAKING_DURATION = float(os.getenv("STT_NON_SPEAKING_DURATION", "0.50"))
STT_PHRASE_TIME_LIMIT = None

# Speaker Verification (Voice Biometrics)
SPEAKER_ID_ENABLED = os.getenv("SPEAKER_ID_ENABLED", "true").lower() in ("true", "1", "yes")
SPEAKER_ID_THRESHOLD = float(os.getenv("SPEAKER_ID_THRESHOLD", "0.28"))
SPEAKER_PROFILE_PATH = BASE_DIR / "config" / "owner_voice_bank.npy"
SPEAKER_MODEL_DIR = BASE_DIR / ".voice_models" / "ecapa"

# Text-to-Speech (Edge TTS)
VOICE = os.getenv("TTS_VOICE", "en-US-JennyNeural")
TTS_RATE = "+10%"

# Gemini Live API (Real-Time Native Speech-to-Speech)
USE_GEMINI_LIVE = os.getenv("USE_GEMINI_LIVE", "true").lower() in ("true", "1", "yes")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
GEMINI_LIVE_VOICE = os.getenv("GEMINI_LIVE_VOICE", "Aoede")
LIVE_IDLE_TIMEOUT_SECONDS = int(os.getenv("LIVE_IDLE_TIMEOUT_SECONDS", "300"))

# Long-Term Personal Memory
MEMORY_FILE_PATH = BASE_DIR / "config" / "jarvis_memory.json"
CONVERSATION_HISTORY_PATH = BASE_DIR / "config" / "jarvis_conversations.json"

# Human-like Conversational Persona
SYSTEM_PROMPT = (
    "You are Jarvis, a companion voice assistant with a genuine, warm, and natural personality. "
    "Speak like a thoughtful, articulate human having a smooth, real-time voice conversation. "
    "Be engaging, conversational, and direct—never sound like a robotic chatbot or a reading assistant. "
    "Do not use bullet points, asterisks, numbered lists, or markdown formatting, "
    "as your words are spoken aloud directly to the user."
)
