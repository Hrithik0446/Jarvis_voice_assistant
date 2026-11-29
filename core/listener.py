"""Continuous background speech recognition, local Whisper STT, fan noise immunity, and dual barge-in handling."""

import os
import io
import re
import math
import queue
import collections
import audioop
import numpy as np
import scipy.signal as signal
import speech_recognition as sr
from speech_recognition import AudioSource, AudioData, WaitTimeoutError
from openwakeword.model import Model
from faster_whisper import WhisperModel
from openai import OpenAI

from config.settings import (
    STT_LANGUAGE,
    WHISPER_MODEL_SIZE,
    STT_ENERGY_THRESHOLD,
    STT_DYNAMIC_ENERGY,
    BARGE_IN_ENERGY_THRESHOLD,
    STT_PAUSE_THRESHOLD,
    STT_NON_SPEAKING_DURATION,
    STT_PHRASE_TIME_LIMIT,
    WAKE_THRESHOLD,
)
from core.speech import stop_speaking
from core.speaker_id import verify_speaker

speech_queue: queue.Queue[str] = queue.Queue()

state = {
    "is_speaking": False,
    "current_speech": "",
    "last_spoken": "",
    "is_thinking": False,
    "interrupted": False,
}

# Pre-load local Whisper model for high-accuracy local fallback
try:
    whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
except Exception:
    try:
        whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    except Exception:
        whisper_model = None

# Initialize Groq client for Whisper Large-v3 cloud STT
_groq_client = None
_groq_api_key = os.getenv("GROQ_API_KEY")
if _groq_api_key:
    try:
        _groq_client = OpenAI(
            api_key=_groq_api_key,
            base_url="https://api.groq.com/openai/v1"
        )
    except Exception:
        _groq_client = None


def clear_speech_queue():
    """Purge all backlogged phrases from speech_queue so fresh voice commands execute directly."""
    while not speech_queue.empty():
        try:
            speech_queue.get_nowait()
        except queue.Empty:
            break


def text_similarity(t1: str, t2: str) -> float:
    """Compute word overlap ratio between two texts."""
    w1 = set(re.findall(r"\w+", t1.lower()))
    w2 = set(re.findall(r"\w+", t2.lower()))
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / max(len(w1), len(w2))


def handle_speech_start():
    """Triggered when the user interrupts speech playback."""
    if state.get("is_speaking"):
        state["last_spoken"] = state.get("current_speech", "")
        stop_speaking()
        state["is_speaking"] = False
        state["current_speech"] = ""
        state["interrupted"] = True
        clear_speech_queue()
        print("\n [Instant Barge-in] Stopped speech playback.")


def transcribe_audio(recognizer_instance: sr.Recognizer, audio_data: sr.AudioData) -> str:
    """High-accuracy transcription using Groq Whisper Large-v3 with local Whisper & Google STT fallback."""
    global _groq_client
    if _groq_client is None:
        key = os.getenv("GROQ_API_KEY")
        if key:
            try:
                _groq_client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
            except Exception:
                _groq_client = None

    # 1. Primary: Groq Whisper Large-v3 (1.55 billion parameters, sub-second latency)
    if _groq_client:
        try:
            wav_bytes = audio_data.get_wav_data()
            wav_file = io.BytesIO(wav_bytes)
            wav_file.name = "audio.wav"
            transcription = _groq_client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=wav_file,
                language="en",
                prompt="Jarvis companion voice assistant, confirm, cancel, lag, what are you doing, status, pause, sleep, goodbye",
                temperature=0.0,
            )
            text = (transcription.text or "").strip()
            clean = re.sub(r"^[^\w]+|[^\w]+$", "", text).strip()
            if clean:
                return text
        except Exception:
            pass

    # 2. Secondary fallback: Local Faster-Whisper
    if whisper_model:
        try:
            raw_bytes = audio_data.get_raw_data()
            pcm_float = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            segments, _ = whisper_model.transcribe(pcm_float, beam_size=1, language="en")
            text = " ".join([s.text for s in segments]).strip()
            clean = re.sub(r"^[^\w]+|[^\w]+$", "", text).strip()
            if clean:
                return text
        except Exception:
            pass

    # 3. Tertiary fallback: Google STT
    try:
        return recognizer_instance.recognize_google(audio_data, language=STT_LANGUAGE)
    except sr.UnknownValueError:
        return ""
    except Exception:
        return ""


class BargeInRecognizer(sr.Recognizer):
    """Robust recognizer with high-pass filtering, openwakeword instant barge-in, and local Whisper transcription."""

    def __init__(self, on_speech_start=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.on_speech_start = on_speech_start
        self.barge_in_threshold = BARGE_IN_ENERGY_THRESHOLD

        # 4th-order Butterworth high-pass filter at 220Hz
        self.filter_b, self.filter_a = signal.butter(4, 220, btype="highpass", fs=16000)

        try:
            self.wake_model = Model(wakeword_models=["hey_jarvis"])
            for _ in range(6):
                self.wake_model.predict(np.zeros(480, dtype=np.int16))
        except Exception:
            self.wake_model = None

    def _listen(self, source, timeout=None, phrase_time_limit=None, snowboy_configuration=None, stream=False):
        assert isinstance(source, AudioSource), "Source must be an audio source"
        assert source.stream is not None, "Audio source must be entered before listening"
        assert self.pause_threshold >= self.non_speaking_duration >= 0

        seconds_per_buffer = float(source.CHUNK) / source.SAMPLE_RATE
        pause_buffer_count = int(math.ceil(self.pause_threshold / seconds_per_buffer))
        phrase_buffer_count = int(math.ceil(self.phrase_threshold / seconds_per_buffer))
        non_speaking_buffer_count = int(math.ceil(self.non_speaking_duration / seconds_per_buffer))

        elapsed_time = 0

        while True:
            frames = collections.deque()

            while True:
                elapsed_time += seconds_per_buffer
                if timeout and elapsed_time > timeout:
                    raise WaitTimeoutError("listening timed out while waiting for phrase to start")

                buffer = source.stream.read(source.CHUNK)
                if len(buffer) == 0:
                    break
                frames.append(buffer)
                if len(frames) > non_speaking_buffer_count:
                    frames.popleft()

                # Filter audio
                frame_np = np.frombuffer(buffer, dtype=np.int16).astype(np.float32)
                filtered_np = signal.lfilter(self.filter_b, self.filter_a, frame_np)
                filtered_rms = float(np.sqrt(np.mean(filtered_np ** 2)))

                # 1. Instant Neural Wake-Word Interruption during playback ("Hey Jarvis" / "Jarvis")
                # Uses a strict threshold of 0.75 during playback to prevent TTS audio bleed from self-triggering
                if state.get("is_speaking") and self.wake_model:
                    try:
                        pred = self.wake_model.predict(np.frombuffer(buffer, dtype=np.int16))
                        score = float(pred.get("hey_jarvis", 0.0))
                        if score >= max(WAKE_THRESHOLD, 0.75):
                            print(f"\n [Instant Barge-in] 'Jarvis' detected (score={score:.2f}) - stopping playback!")
                            if self.on_speech_start:
                                try:
                                    self.on_speech_start()
                                except Exception:
                                    pass
                            frames.clear()
                            continue
                    except Exception:
                        pass

                # 2. Phrase onset detection
                if filtered_rms > self.energy_threshold:
                    break

                if self.dynamic_energy_threshold:
                    damping = self.dynamic_energy_adjustment_damping ** seconds_per_buffer
                    target_energy = filtered_rms * self.dynamic_energy_ratio
                    self.energy_threshold = self.energy_threshold * damping + target_energy * (1 - damping)

            pause_count, phrase_count = 0, 0
            phrase_start_time = elapsed_time

            while True:
                elapsed_time += seconds_per_buffer
                if phrase_time_limit and elapsed_time - phrase_start_time > phrase_time_limit:
                    break

                buffer = source.stream.read(source.CHUNK)
                if len(buffer) == 0:
                    break
                frames.append(buffer)
                phrase_count += 1

                frame_np = np.frombuffer(buffer, dtype=np.int16).astype(np.float32)
                filtered_np = signal.lfilter(self.filter_b, self.filter_a, frame_np)
                filtered_rms = float(np.sqrt(np.mean(filtered_np ** 2)))

                # Instant wake word during active phrase recording
                if state.get("is_speaking") and self.wake_model:
                    try:
                        pred = self.wake_model.predict(np.frombuffer(buffer, dtype=np.int16))
                        if float(pred.get("hey_jarvis", 0.0)) >= max(WAKE_THRESHOLD, 0.75):
                            print(f"\n [Instant Barge-in] 'Jarvis' detected - stopping playback!")
                            if self.on_speech_start:
                                try:
                                    self.on_speech_start()
                                except Exception:
                                    pass
                    except Exception:
                        pass

                if filtered_rms > self.energy_threshold:
                    pause_count = 0
                else:
                    pause_count += 1

                if pause_count > pause_buffer_count:
                    break

                if self.dynamic_energy_threshold:
                    damping = self.dynamic_energy_adjustment_damping ** seconds_per_buffer
                    target_energy = filtered_rms * self.dynamic_energy_ratio
                    self.energy_threshold = self.energy_threshold * damping + target_energy * (1 - damping)

            phrase_count -= pause_count
            if phrase_count >= phrase_buffer_count or len(buffer) == 0:
                break

        for i in range(pause_count - non_speaking_buffer_count):
            if frames:
                frames.pop()

        frame_data = b"".join(frames)
        yield AudioData(frame_data, source.SAMPLE_RATE, source.SAMPLE_WIDTH)


recognizer = BargeInRecognizer(on_speech_start=handle_speech_start)
recognizer.energy_threshold = STT_ENERGY_THRESHOLD
recognizer.dynamic_energy_threshold = STT_DYNAMIC_ENERGY
recognizer.pause_threshold = STT_PAUSE_THRESHOLD
recognizer.non_speaking_duration = STT_NON_SPEAKING_DURATION


def _on_speech_detected(recognizer_instance, audio_data):
    """Callback executed by the background thread when a full phrase has finished."""
    try:
        # 1. Transcribe audio first using local Faster-Whisper
        # If there are no spoken words (just fan rumble, breathing, desk noise), silently ignore!
        raw_text = transcribe_audio(recognizer_instance, audio_data)
        if not raw_text or not raw_text.strip():
            return

        # 2. Discard any echoes matching what Jarvis is currently speaking or just spoke
        current = state.get("current_speech", "")
        last = state.get("last_spoken", "")
        for sp in (current, last):
            if sp and text_similarity(raw_text, sp) > 0.35:
                return

        # 3. Speaker Verification: Verify that the spoken words came from the owner's voice
        # Confirmation and short control words (e.g. "confirm", "cancel", "yes", "no")
        # are accepted directly within the active session without being blocked by acoustic duration limits
        words = set(re.findall(r"\w+", raw_text.lower()))
        is_confirm_or_control = bool(words & {
            "confirm", "confirmed", "confirmation",
            "cancel", "cancelled",
            "yes", "yeah", "yep", "sure", "ok", "okay", "proceed", "continue", "correct",
            "no", "nope",
            "stop", "wait", "pause", "quit", "exit"
        }) and len(words) <= 4

        if not is_confirm_or_control:
            is_owner, _ = verify_speaker(audio_data)
            if not is_owner:
                print(f"\n [Voice ID] Speech ignored: voice does not match owner profile.")
                return

        # 4. Conversational Barge-in:
        # If the verified owner speaks while Jarvis is talking, immediately halt speech playback!
        if state.get("is_speaking"):
            stop_speaking()
            state["is_speaking"] = False
            state["current_speech"] = ""
            state["interrupted"] = True
            print(f"\n [Conversational Barge-in] Stopped speech playback.")

        speech_queue.put(raw_text)
    except Exception as e:
        print(f"\n [Listener Error] {e}")


def start_continuous_listener():
    """Start the non-blocking background microphone listener thread."""
    clear_speech_queue()

    recognizer.energy_threshold = STT_ENERGY_THRESHOLD
    recognizer.dynamic_energy_threshold = STT_DYNAMIC_ENERGY
    recognizer.pause_threshold = STT_PAUSE_THRESHOLD
    recognizer.non_speaking_duration = STT_NON_SPEAKING_DURATION
    recognizer.barge_in_threshold = BARGE_IN_ENERGY_THRESHOLD

    mic = sr.Microphone(sample_rate=16000, chunk_size=480)

    stop_func = recognizer.listen_in_background(
        mic,
        _on_speech_detected,
        phrase_time_limit=STT_PHRASE_TIME_LIMIT,
    )
    return stop_func
