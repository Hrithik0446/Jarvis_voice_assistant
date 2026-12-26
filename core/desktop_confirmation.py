"""Independent confirmation of sensitive desktop actions from completed audio."""

import asyncio
from functools import lru_cache
import re
import time

import numpy as np

from config.settings import WHISPER_MODEL_SIZE


@lru_cache(maxsize=1)
def _local_model():
    from faster_whisper import WhisperModel

    # Never initiate a download while a user is waiting for a confirmation.
    return WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8", local_files_only=True)


def transcribe_confirmation(pcm_bytes):
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = _local_model().transcribe(audio, language="en", beam_size=1, temperature=0)
    return " ".join(segment.text.strip() for segment in segments).strip()


class DesktopConfirmation:
    """Bind a pending action to the next completed, owner-verified utterance."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._generation = 0
        self.clear()

    def clear(self):
        self._generation += 1
        if hasattr(self, "_done"):
            self._done.set()
        self._action = None
        self._armed = False
        self._recording = False
        self._audio = bytearray()
        self._invalid = False
        self._expires = 0
        self._done = asyncio.Event()

    @property
    def pending(self):
        return self._action is not None and self._clock() < self._expires

    def request(self, action):
        self.clear()
        self._action = action
        self._expires = self._clock() + 60

    def on_turn_complete(self):
        if self._action is None:
            return
        if self._armed or self._clock() >= self._expires:
            self.clear()
        else:
            self._armed = True

    def begin_audio(self, data):
        if self._action is None or not self._armed or self._clock() >= self._expires:
            return
        # Never replace a cancellation or an in-flight answer with later speech.
        if self._recording or self._done.is_set():
            self.clear()
            return
        self._recording = True
        self._audio = bytearray()
        self._invalid = False
        self._done.clear()
        self.append_audio(data)

    def append_audio(self, data):
        if not self._recording:
            return
        if len(self._audio) + len(data) > 16_000 * 2 * 10:
            self._invalid = True
        elif not self._invalid:
            self._audio.extend(data)

    def finish_audio(self):
        if self._recording:
            self._recording = False
            self._done.set()

    async def verify(self, action, transcribe=transcribe_confirmation):
        if self._action != action or not self._armed or self._clock() >= self._expires:
            return False
        generation = self._generation
        try:
            await asyncio.wait_for(self._done.wait(), timeout=4)
            if self._invalid or not self._audio or self._generation != generation:
                return False
            audio = bytes(self._audio)
            text = await asyncio.wait_for(asyncio.to_thread(transcribe, audio), timeout=20)
        except Exception as error:
            print(f"[Desktop confirmation] Verification unavailable: {error}")
            return False
        if self._generation != generation or self._clock() >= self._expires:
            return False
        self.clear()
        return re.fullmatch(r"confirm[.!?]?", text.strip().lower()) is not None
