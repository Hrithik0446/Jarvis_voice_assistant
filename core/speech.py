"""Text-to-Speech synthesis and audio playback."""

import os
import re
import asyncio
import tempfile
import time
import shutil
import threading
from pathlib import Path
import edge_tts
import pygame

from config.settings import VOICE, TTS_RATE, BASE_DIR

pygame.mixer.init()
pygame.mixer.music.set_volume(0.75)

interruption_event = threading.Event()

# Cache directory for recurring system sound bites
CACHE_DIR = BASE_DIR / ".audio_cache"
try:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass


def clean_for_speech(text: str) -> str:
    """Strip markdown formatting and special characters for natural voice output."""
    if not text:
        return ""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*]\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


async def _generate_speech_file(text: str, filename: str) -> None:
    communicate = edge_tts.Communicate(text, VOICE, rate=TTS_RATE)
    await communicate.save(filename)


def stop_speaking() -> None:
    """Instantly stop ongoing speech playback (for barge-in / interruptions)."""
    interruption_event.set()
    try:
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
    except Exception:
        pass


def speak(text: str) -> None:
    """Synthesize and play speech aloud with caching for instant latency."""
    cleaned = clean_for_speech(text)
    if not cleaned:
        return

    interruption_event.clear()

    # Check local cache for short recurring system prompts
    cache_key = re.sub(r"[^a-zA-Z0-9]", "", cleaned.lower())
    cached_file = CACHE_DIR / f"{cache_key}.mp3" if len(cleaned) < 40 else None

    if cached_file and cached_file.exists():
        try:
            pygame.mixer.music.set_volume(0.75)
            pygame.mixer.music.load(str(cached_file))
            interruption_event.clear()
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy() and not interruption_event.is_set():
                time.sleep(0.02)
            if interruption_event.is_set():
                pygame.mixer.music.stop()
            return
        except Exception:
            pass

    # Synthesize dynamically
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_file:
        audio_file = temp_file.name

    try:
        asyncio.run(_generate_speech_file(cleaned, audio_file))

        if cached_file and not cached_file.exists():
            try:
                shutil.copy(audio_file, str(cached_file))
            except Exception:
                pass

        pygame.mixer.music.set_volume(0.75)
        pygame.mixer.music.load(audio_file)
        interruption_event.clear()
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy() and not interruption_event.is_set():
            time.sleep(0.02)

        if interruption_event.is_set():
            pygame.mixer.music.stop()

    finally:
        try:
            os.remove(audio_file)
        except (OSError, Exception):
            pass
