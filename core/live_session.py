"""Gemini Live API real-time speech-to-speech session with per-turn ECAPA-TDNN voice lock."""

from __future__ import annotations

import asyncio
import collections
import io
import os
import re
import threading
import time
from typing import Callable
import numpy as np
import scipy.signal as signal
import sounddevice as sd
from PIL import ImageGrab
from google import genai
from google.genai import types

from config.settings import (
    BARGE_IN_ENERGY_THRESHOLD,
    CHUNK_SIZE,
    GEMINI_LIVE_MODEL,
    GEMINI_LIVE_VOICE,
    LIVE_IDLE_TIMEOUT_SECONDS,
    SAMPLE_RATE,
    STT_ENERGY_THRESHOLD,
    STT_PAUSE_THRESHOLD,
    SYSTEM_PROMPT,
)
from core.desktop_tools import DesktopController
from core.desktop_confirmation import DesktopConfirmation
from core.memory import (
    forget_fact as _forget_fact,
    get_memory_context,
    get_recent_conversations_context,
    recall_memories as _recall_memories,
    remember_fact as _remember_fact,
    save_conversation_summary,
)
from core.speaker_id import _init_speaker_model, verify_speaker

FRAME_SAMPLES = 480  # 30 ms at 16 kHz
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE
OUTPUT_SAMPLE_RATE = 24000
MAX_RECONNECT_ATTEMPTS = 3
MIC_STALL_SECONDS = 3.0
MIC_FLOOR_FRAMES = round(6 / FRAME_SECONDS)


class PCMAudioPlayer:
    """Lock-free/thread-safe 24 kHz PCM streaming audio player with instant barge-in clear."""

    def __init__(
        self,
        samplerate: int = OUTPUT_SAMPLE_RATE,
        on_mouth_level: Callable[[float], None] | None = None,
        on_playing_changed: Callable[[bool], None] | None = None,
    ):
        self._lock = threading.Lock()
        self._buf = bytearray()
        self.is_playing = False
        self.current_mouth_level = 0.0
        self._was_playing = False
        self._on_mouth_level = on_mouth_level
        self._on_playing_changed = on_playing_changed
        self._stream = sd.RawOutputStream(
            samplerate=samplerate,
            channels=1,
            dtype="int16",
            blocksize=1024,
            callback=self._callback,
        )

    def _callback(self, outdata, frames, time_info, status):
        bytes_needed = frames * 2  # int16 mono
        chunk_bytes = None
        with self._lock:
            buf_len = len(self._buf)
            if buf_len >= bytes_needed:
                chunk_bytes = bytes(self._buf[:bytes_needed])
                outdata[:] = chunk_bytes
                del self._buf[:bytes_needed]
                self.is_playing = True
            elif buf_len > 0:
                chunk_bytes = bytes(self._buf)
                outdata[:buf_len] = chunk_bytes
                outdata[buf_len:] = b"\x00" * (bytes_needed - buf_len)
                self._buf.clear()
                self.is_playing = True
            else:
                outdata[:] = b"\x00" * bytes_needed
                self.is_playing = False

            playing_now = self.is_playing
            state_flipped = playing_now != self._was_playing
            self._was_playing = playing_now

        if chunk_bytes:
            try:
                samples = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(samples ** 2))) / 32768.0
                self.current_mouth_level = min(1.0, rms * 6.0)
            except Exception:
                self.current_mouth_level = 0.0
        else:
            self.current_mouth_level = 0.0

        if state_flipped and self._on_playing_changed:
            try:
                self._on_playing_changed(playing_now)
            except Exception:
                pass

    def start(self):
        self._stream.start()

    def stop(self):
        self.clear()
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass

    def enqueue(self, pcm_bytes: bytes):
        with self._lock:
            self._buf.extend(pcm_bytes)
            self.is_playing = True

    def clear(self):
        with self._lock:
            self._buf.clear()
            self.is_playing = False
            self.current_mouth_level = 0.0


def _is_sleep_phrase(text: str) -> bool:
    if not text:
        return False
    cmd = re.sub(r"[^\w\s]", "", text.lower()).strip()
    sleep_phrases = {
        "goodbye", "good bye", "go to sleep", "go sleep", "sleep now",
        "you can sleep", "stop listening", "that is all", "thats all",
        "that is it", "thats it", "bye jarvis", "goodbye jarvis", "bye",
    }
    return cmd in sleep_phrases or cmd.startswith(
        ("go to sleep", "sleep now", "stop listening", "you can sleep")
    )


def _is_exit_phrase(text: str) -> bool:
    if not text:
        return False
    cmd = re.sub(r"[^\w\s]", "", text.lower()).strip()
    return cmd in {
        "quit", "exit", "quit jarvis", "exit jarvis", "close jarvis", "shutdown jarvis"
    }


def _capture_screen_jpeg(max_width: int = 1280) -> bytes | None:
    """Capture the current Windows desktop as a compressed JPEG byte buffer."""
    try:
        try:
            import mss
            from PIL import Image

            with mss.mss() as sct:
                raw = sct.grab(sct.monitors[0])
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        except Exception:
            try:
                ImageGrab.grab(all_screens=True)
                time.sleep(0.03)
                img = ImageGrab.grab(all_screens=True)
            except Exception:
                img = ImageGrab.grab()
        if img.width > max_width:
            ratio = max_width / img.width
            img = img.resize((max_width, int(img.height * ratio)))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=80)
        return buf.getvalue()
    except Exception:
        return None


def _safe_enqueue_frame(in_queue: asyncio.Queue[bytes], frame_bytes: bytes):
    """Put a mic frame into the bounded queue, dropping the oldest frame if full."""
    if in_queue.full():
        try:
            in_queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        in_queue.put_nowait(frame_bytes)
    except asyncio.QueueFull:
        pass


class LiveMicrophone:
    """Keep recording while wake detection hands off to the live session."""

    def __init__(self):
        self.stream = None
        self.started = False
        self.tail = b""

    def open(self):
        loop = asyncio.get_running_loop()
        frames = self.frames = asyncio.Queue(maxsize=250)

        def callback(indata, count, timing, status):
            try:
                loop.call_soon_threadsafe(_safe_enqueue_frame, frames, bytes(indata))
            except RuntimeError:
                pass  # Event loop already closed.

        self.stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            blocksize=FRAME_SAMPLES, callback=callback,
        )
        return self.stream


async def listen_and_run(controller, detect, on_ready, **options):
    microphone = LiveMicrophone()
    stream = microphone.open()
    try:
        stream.start()
        microphone.started = True
        on_ready()
        print("\n[Wake Word] Waiting for 'Hey Jarvis'...")
        pending = bytearray()
        while True:
            pending.extend(await asyncio.wait_for(microphone.frames.get(), MIC_STALL_SECONDS))
            if len(pending) < CHUNK_SIZE * 2:
                continue
            block = np.frombuffer(bytes(pending[:CHUNK_SIZE * 2]), dtype=np.int16)
            del pending[:CHUNK_SIZE * 2]
            if detect(block):
                break
        # Wake blocks are 80 ms, live frames 30 ms. Keep the unconsumed
        # samples in the boundary frame without replaying the wake word.
        if pending:
            microphone.tail = bytes(pending).rjust(FRAME_SAMPLES * 2, b"\x00")
        if options.get("on_state"):
            options["on_state"]("LISTENING")
        return await run_live_conversation(controller, microphone=microphone, **options)
    finally:
        if not stream.closed:
            stream.close()


async def run_live_conversation(
    desktop_controller: DesktopController,
    play_greeting: Callable[[], None] | None = None,
    on_state: Callable[[str], None] | None = None,
    on_mouth_level: Callable[[float], None] | None = None,
    on_transcript: Callable[[str, str], None] | None = None,
    on_transcript_chunk: Callable[[str], None] | None = None,
    microphone: LiveMicrophone | None = None,
) -> str:
    """Run one active wake-word conversation using Gemini Live + Option 1 Voice Lock.

    Returns:
        "sleep" if user asked to pause/sleep (or idle timeout), or "exit" if user asked to quit.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("AI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _init_speaker_model)

    # Start the greeting after the microphone is recording, so speech during
    # connection setup can be retained for owner verification.
    greeting_future = None

    session_outcome = {"action": None}  # "sleep" | "exit"
    desktop_confirmation = DesktopConfirmation()

    def run_desktop_action(command: str, confirmed: bool = False) -> str:
        """Execute a Windows desktop action (open/close apps, websites, volume, screenshot, lock, shutdown).

        Args:
            command: Natural-language desktop command, e.g. 'open chrome', 'volume up', 'close notepad', 'take screenshot'.
            confirmed: Set to True ONLY after the user explicitly says 'confirm' for a destructive action.
        """
        return "Desktop action is handled by the application."

    async def handle_desktop_action(command: str, confirmed: bool) -> str:
        action = desktop_controller.parse(command)
        if not action:
            return f"No matching desktop action found for '{command}'."
        if action.needs_confirmation:
            if not confirmed:
                desktop_confirmation.request(action)
                return (
                    "CONFIRMATION_REQUIRED: This action can close work or change computer state. "
                    "Ask the user to say exactly 'confirm' to continue or 'cancel' to stop."
                )
            if not await desktop_confirmation.verify(action):
                desktop_confirmation.clear()
                return (
                    "Confirmation could not be independently verified. The action was not performed. "
                    "Ask the user to request the action again."
                )
        else:
            desktop_confirmation.clear()
        return await loop.run_in_executor(None, desktop_controller.execute, action)

    def pause_assistant() -> str:
        """Pause Jarvis and return to wake-word standby when the user says goodbye or go to sleep."""
        session_outcome["action"] = "sleep"
        return "Conversation paused. Say a brief goodbye."

    def exit_assistant() -> str:
        """Shut down Jarvis completely when the user says quit or exit."""
        session_outcome["action"] = "exit"
        return "Shutting down. Say a brief goodbye."

    def remember_fact(fact: str, category: str = "general") -> str:
        """Save an important personal fact, preference, reminder, or routine into long-term memory.

        Args:
            fact: Clear self-contained statement to remember (e.g., 'User favorite color is blue').
            category: One of 'profile', 'preference', 'schedule', 'project', 'note', or 'general'.
        """
        return _remember_fact(fact, category)

    def recall_memories(query: str = "") -> str:
        """Search saved long-term memories by topic or keywords (leave empty for recent memories).

        Args:
            query: Topic or keywords to search for.
        """
        return _recall_memories(query)

    session_filters: set[str] = set()

    def forget_fact(query: str) -> str:
        """Delete saved memory entries matching the given keywords.

        Args:
            query: Keywords describing what to forget.
        """
        result = _forget_fact(query, session_filters=session_filters)
        if session_filters:
            # Reconnects reuse this configuration, including the original memory snapshot.
            config.system_instruction = live_instructions.replace(
                memory_section, build_memory_section(), 1
            ) if memory_section else live_instructions
        return result

    def look_at_screen(question: str = "Describe what is currently on the screen.") -> str:
        """Capture and analyze the user's current screen right now.

        Args:
            question: What the user wants to know about the current screen.
        """
        jpeg_bytes = _capture_screen_jpeg()
        if not jpeg_bytes:
            return "Could not capture screen right now (display may be locked or unavailable)."

        vision_client = genai.Client(api_key=api_key)
        prompt = f"Look at this fresh desktop screenshot and answer concisely in 1-3 spoken sentences: {question}"
        for v_model in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"):
            try:
                resp = vision_client.models.generate_content(
                    model=v_model,
                    contents=[
                        types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        types.Part.from_text(text=prompt),
                    ],
                    config=types.GenerateContentConfig(max_output_tokens=160, temperature=0.2),
                )
                text = (resp.text or "").strip()
                if text:
                    return text
            except Exception as e:
                if any(k in str(e).lower() for k in ("429", "quota", "resource_exhausted", "not_found")):
                    continue
                break
        return "Screen captured, but vision analysis is temporarily unavailable."

    def build_memory_section():
        blocks = (get_memory_context(), get_recent_conversations_context())
        return "".join(f"\n\n{block}" for block in blocks if block)

    memory_section = build_memory_section()

    live_instructions = (
        f"{SYSTEM_PROMPT}{memory_section}\n\n"
        "You have long-term memory tools: remember_fact, recall_memories, and forget_fact. "
        "Whenever the user shares personal info, preferences, routines, ongoing work, or says 'remember...', "
        "call remember_fact immediately. Use recall_memories if they ask what you remember, and forget_fact if they ask to forget something.\n"
        "After forgetting, do not repeat or restore the deleted information from earlier context. "
        "Only save it again if explicitly requested.\n"
        "You also have Live Screen Vision via look_at_screen. Whenever the user asks you to look at their screen, "
        "read something on screen, explain an error, or asks 'what is on my screen', call look_at_screen first.\n"
        "You also have Windows desktop control tools via run_desktop_action. "
        "Whenever the user asks to open or close an app, open a website, search the web, "
        "take a screenshot, adjust volume, mute, lock the PC, or shut down, call run_desktop_action. "
        "If run_desktop_action returns CONFIRMATION_REQUIRED, ask the user to say confirm or cancel, "
        "and only call run_desktop_action again with confirmed=True if they confirm. "
        "If the user says goodbye or go to sleep, call pause_assistant. "
        "If the user says quit or exit, call exit_assistant."
    )

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=live_instructions,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=GEMINI_LIVE_VOICE)
            )
        ),
        tools=[
            run_desktop_action,
            remember_fact,
            recall_memories,
            forget_fact,
            look_at_screen,
            pause_assistant,
            exit_assistant,
        ],
    )

    def _emit_state(st: str):
        if on_state:
            try:
                on_state(st)
            except Exception:
                pass

    try:
        player = PCMAudioPlayer(
            samplerate=OUTPUT_SAMPLE_RATE,
            on_playing_changed=lambda playing: _emit_state("SPEAKING" if playing else "LISTENING"),
        )
        player.start()
    except sd.PortAudioError as e:
        print(f"\n [Audio Error] Could not open speaker output device: {e}")
        return "sleep"

    if microphone is None:
        microphone = LiveMicrophone()
    try:
        mic_stream = microphone.stream
        if mic_stream is None:
            mic_stream = microphone.open()
        in_queue = microphone.frames
    except sd.PortAudioError as e:
        print(f"\n [Audio Error] Could not open microphone input device: {e}")
        player.stop()
        return "sleep"

    # 4th-order Butterworth high-pass filter at 220 Hz (fan noise immunity)
    filter_b, filter_a = signal.butter(4, 220, btype="highpass", fs=SAMPLE_RATE)
    filter_zi = signal.lfilter_zi(filter_b, filter_a) * 0.0

    live_models = list(
        dict.fromkeys(
            [
                GEMINI_LIVE_MODEL,
                "gemini-3.8-live",
                "gemini-2.5-flash-native-audio-latest",
                "gemini-4-live",
            ]
        )
    )
    model_idx = 0
    reconnect_attempts = 0
    first_connection = True
    last_activity = time.monotonic()
    session_turns: list[tuple[str, str]] = []

    try:
        if not microphone.started:
            mic_stream.start()
        mic_restarts = 0
        floor_retry_used = False
        if play_greeting is not None:
            greeting_future = loop.run_in_executor(None, play_greeting)

        while session_outcome["action"] is None and reconnect_attempts <= MAX_RECONNECT_ATTEMPTS:
            stop_event = asyncio.Event()
            model_responding = {"active": False}
            active_live_model = live_models[min(model_idx, len(live_models) - 1)]

            try:
                async with client.aio.live.connect(model=active_live_model, config=config) as session:
                    if greeting_future is not None:
                        try:
                            await greeting_future
                        except Exception:
                            pass
                        greeting_future = None

                    # Preserve the first utterance captured while connecting.
                    # On reconnect, discard stale audio from the broken session.
                    if not first_connection:
                        while not in_queue.empty():
                            try:
                                in_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                    first_connection = False

                    reconnect_attempts = 0
                    last_activity = time.monotonic()
                    _emit_state("LISTENING")
                    print("\n [Gemini Live] Connected! Listening...")

                    async def mic_sender_loop():
                        nonlocal filter_zi, last_activity, mic_stream, mic_restarts, in_queue
                        nonlocal floor_retry_used
                        floor_frames = 0
                        last_frame = report_at = time.monotonic()
                        peak_rms = 0.0
                        healthy_frames = 0
                        state_name = "IDLE"
                        pre_roll: collections.deque[bytes] = collections.deque(maxlen=12)  # 360 ms
                        flush_frames: list[bytes] = []
                        speech_only_frames: list[bytes] = []
                        silence_count = 0
                        stream_batch: list[bytes] = []
                        pause_frames_limit = max(
                            15, int(min(STT_PAUSE_THRESHOLD, 0.90) / FRAME_SECONDS)
                        )

                        while not stop_event.is_set():
                            # Check 5-minute idle auto-sleep timer when neither user nor model is active
                            if (
                                state_name == "IDLE"
                                and not player.is_playing
                                and not model_responding["active"]
                                and (time.monotonic() - last_activity) >= LIVE_IDLE_TIMEOUT_SECONDS
                            ):
                                print(
                                    f"\n [Idle Timeout] {LIVE_IDLE_TIMEOUT_SECONDS // 60} minutes of "
                                    "inactivity — returning to wake-word standby."
                                )
                                session_outcome["action"] = "sleep"
                                stop_event.set()
                                break

                            restart_reason = None
                            try:
                                if microphone.tail:
                                    frame_bytes, microphone.tail = microphone.tail, b""
                                else:
                                    frame_bytes = await asyncio.wait_for(in_queue.get(), timeout=0.2)
                            except asyncio.TimeoutError:
                                if time.monotonic() - last_frame < MIC_STALL_SECONDS:
                                    continue
                                restart_reason = "No input frames"
                            else:
                                frame_np = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
                                # Check raw PCM before filtering. Never restart just because
                                # normal room noise is below the speech threshold.
                                if (not floor_retry_used and state_name == "IDLE"
                                        and not player.is_playing and not model_responding["active"]
                                        and not desktop_confirmation.pending
                                        and np.max(np.abs(frame_np)) <= 3):
                                    floor_frames += 1
                                    if floor_frames >= MIC_FLOOR_FRAMES and in_queue.empty():
                                        restart_reason = "Sustained near-zero microphone input"
                                        floor_retry_used = True
                                else:
                                    floor_frames = 0

                            if restart_reason:
                                floor_frames = 0
                                desktop_confirmation.clear()
                                if mic_restarts >= 2:
                                    print("[Mic] No frames after two restarts. Returning to standby.")
                                    session_outcome["action"] = "sleep"
                                    return
                                mic_restarts += 1
                                print(f"[Mic] {restart_reason}. Reopening microphone ({mic_restarts}/2).")
                                # Never carry an approved audio stream across a device change.
                                if state_name == "STREAMING":
                                    await session.send_realtime_input(audio_stream_end=True)
                                try:
                                    mic_stream.close()
                                    mic_stream = microphone.open()
                                    in_queue = microphone.frames
                                    mic_stream.start()
                                except sd.PortAudioError as error:
                                    print(f"[Mic] Reopen failed: {error}")
                                    session_outcome["action"] = "sleep"
                                    return
                                state_name = "IDLE"
                                pre_roll.clear()
                                flush_frames.clear()
                                speech_only_frames.clear()
                                stream_batch.clear()
                                silence_count = healthy_frames = 0
                                filter_zi.fill(0)
                                last_frame = time.monotonic()
                                continue

                            last_frame = time.monotonic()
                            healthy_frames += 1
                            if healthy_frames >= 100:
                                mic_restarts = 0
                            filtered_np, filter_zi = signal.lfilter(
                                filter_b, filter_a, frame_np, zi=filter_zi
                            )
                            filtered_rms = float(np.sqrt(np.mean(filtered_np ** 2)))

                            active_thresh = (
                                BARGE_IN_ENERGY_THRESHOLD if player.is_playing else STT_ENERGY_THRESHOLD
                            )
                            is_loud = filtered_rms > active_thresh
                            peak_rms = max(peak_rms, filtered_rms)
                            if last_frame - report_at >= 10:
                                print(f"[Mic] {state_name}, peak RMS {peak_rms:.0f}, threshold {active_thresh}")
                                report_at = last_frame
                                peak_rms = 0.0

                            if state_name == "IDLE":
                                pre_roll.append(frame_bytes)
                                if is_loud:
                                    state_name = "VERIFYING"
                                    flush_frames = list(pre_roll)
                                    speech_only_frames = [frame_bytes]
                                    silence_count = 0

                            elif state_name == "VERIFYING":
                                flush_frames.append(frame_bytes)
                                speech_only_frames.append(frame_bytes)
                                if is_loud:
                                    silence_count = 0
                                else:
                                    silence_count += 1

                                enough_speech = len(speech_only_frames) >= 14  # ~420 ms
                                # 11 frames (~330 ms) pause avoids splitting mid-sentence hesitations
                                short_utterance_ended = (
                                    silence_count >= 11 and len(speech_only_frames) >= 6
                                )

                                if silence_count >= 8 and len(speech_only_frames) < 6:
                                    # Brief click/pop (< 180 ms), ignore
                                    state_name = "IDLE"
                                    flush_frames.clear()
                                    speech_only_frames.clear()
                                    continue

                                if enough_speech or short_utterance_ended:
                                    pcm_check = np.frombuffer(
                                        b"".join(speech_only_frames), dtype=np.int16
                                    )
                                    is_owner, score = await loop.run_in_executor(
                                        None, verify_speaker, pcm_check
                                    )

                                    if is_owner:
                                        floor_retry_used = False
                                        # Include frames captured during verification only
                                        # after approval. A rejected sound must not discard
                                        # the next speaker's queued audio.
                                        drained = []
                                        while not in_queue.empty():
                                            try:
                                                drained.append(in_queue.get_nowait())
                                            except asyncio.QueueEmpty:
                                                break
                                        last_activity = time.monotonic()
                                        flush_frames.extend(drained)
                                        if player.is_playing or model_responding["active"]:
                                            player.clear()
                                            print(
                                                f"\n [Conversational Barge-in] Owner verified "
                                                f"(similarity: {score:.2f}) - stopped playback!"
                                            )
                                        else:
                                            print(
                                                f"\n [Voice ID] Owner verified (similarity: {score:.2f})"
                                            )

                                        payload = b"".join(flush_frames)
                                        desktop_confirmation.begin_audio(payload)
                                        await session.send_realtime_input(
                                            audio=types.Blob(
                                                data=payload, mime_type="audio/pcm;rate=16000"
                                            )
                                        )
                                        flush_frames.clear()
                                        speech_only_frames.clear()

                                        if short_utterance_ended:
                                            await session.send_realtime_input(audio_stream_end=True)
                                            desktop_confirmation.finish_audio()
                                            state_name = "IDLE"
                                        else:
                                            state_name = "STREAMING"
                                            silence_count = 0
                                            stream_batch.clear()
                                    else:
                                        if not player.is_playing:
                                            print(
                                                f"\n [Voice ID] Speech ignored (similarity: {score:.2f})"
                                            )
                                        flush_frames.clear()
                                        speech_only_frames.clear()
                                        state_name = "IDLE"

                            elif state_name == "STREAMING":
                                last_activity = time.monotonic()
                                stream_batch.append(frame_bytes)
                                desktop_confirmation.append_audio(frame_bytes)
                                if is_loud:
                                    silence_count = 0
                                else:
                                    silence_count += 1

                                if len(stream_batch) >= 3 or silence_count >= pause_frames_limit:
                                    await session.send_realtime_input(
                                        audio=types.Blob(
                                            data=b"".join(stream_batch),
                                            mime_type="audio/pcm;rate=16000",
                                        )
                                    )
                                    stream_batch.clear()

                                if silence_count >= pause_frames_limit:
                                    await session.send_realtime_input(audio_stream_end=True)
                                    desktop_confirmation.finish_audio()
                                    state_name = "IDLE"
                                    silence_count = 0

                    async def receiver_loop():
                        nonlocal last_activity
                        user_buf: list[str] = []
                        model_buf: list[str] = []
                        pending_user_text = ""
                        turn_start: float | None = None
                        first_audio_logged = False

                        while not stop_event.is_set():
                            async for resp in session.receive():
                                if stop_event.is_set():
                                    break

                                if resp.tool_call:
                                    last_activity = time.monotonic()
                                    _emit_state("THINKING")
                                    responses = []
                                    for fc in resp.tool_call.function_calls:
                                        args = fc.args or {}
                                        print(f"\n [Tool] {fc.name}({args})")
                                        if fc.name == "run_desktop_action":
                                            res = await handle_desktop_action(
                                                args.get("command", ""),
                                                args.get("confirmed") is True,
                                            )
                                        elif fc.name == "remember_fact":
                                            res = await loop.run_in_executor(
                                                None,
                                                lambda a=args: remember_fact(
                                                    a.get("fact", ""),
                                                    a.get("category", "general"),
                                                ),
                                            )
                                        elif fc.name == "recall_memories":
                                            res = await loop.run_in_executor(
                                                None,
                                                lambda a=args: recall_memories(
                                                    a.get("query", ""),
                                                ),
                                            )
                                        elif fc.name == "forget_fact":
                                            res = await loop.run_in_executor(
                                                None,
                                                lambda a=args: forget_fact(
                                                    a.get("query", ""),
                                                ),
                                            )
                                        elif fc.name == "look_at_screen":
                                            q = args.get("question") or "".join(user_buf).strip() or pending_user_text or "Describe what is currently on the screen."
                                            res = await loop.run_in_executor(
                                                None, lambda query=q: look_at_screen(query)
                                            )
                                        elif fc.name == "pause_assistant":
                                            res = pause_assistant()
                                        elif fc.name == "exit_assistant":
                                            res = exit_assistant()
                                        else:
                                            res = "Unknown tool."
                                        responses.append(
                                            types.FunctionResponse(
                                                name=fc.name, id=fc.id, response={"result": res}
                                            )
                                        )
                                    await session.send_tool_response(function_responses=responses)
                                    continue

                                sc = resp.server_content
                                if not sc:
                                    continue

                                if sc.interrupted:
                                    player.clear()
                                    model_responding["active"] = False
                                    model_buf.clear()

                                if sc.input_transcription and sc.input_transcription.text:
                                    last_activity = time.monotonic()
                                    user_buf.append(sc.input_transcription.text)
                                    if turn_start is None:
                                        turn_start = time.time()
                                        first_audio_logged = False

                                if sc.output_transcription and sc.output_transcription.text:
                                    last_activity = time.monotonic()
                                    if user_buf:
                                        full_user = "".join(user_buf).strip()
                                        user_buf.clear()
                                        if full_user:
                                            pending_user_text = full_user
                                            print(f"\n You: {full_user}")
                                            if on_transcript:
                                                on_transcript("You", full_user)
                                            if _is_exit_phrase(full_user):
                                                session_outcome["action"] = "exit"
                                            elif _is_sleep_phrase(full_user):
                                                session_outcome["action"] = "sleep"
                                            if _is_exit_phrase(full_user):
                                                session_outcome["action"] = "exit"
                                            elif _is_sleep_phrase(full_user):
                                                session_outcome["action"] = "sleep"
                                    chunk = sc.output_transcription.text
                                    model_buf.append(chunk)
                                    if on_transcript_chunk:
                                        on_transcript_chunk(chunk)

                                if sc.model_turn:
                                    last_activity = time.monotonic()
                                    model_responding["active"] = True
                                    for part in sc.model_turn.parts:
                                        if part.inline_data and part.inline_data.data:
                                            if not first_audio_logged and turn_start is not None:
                                                print(
                                                    f" [Live Latency] {time.time() - turn_start:.2f}s"
                                                )
                                                first_audio_logged = True
                                            player.enqueue(part.inline_data.data)

                                if sc.turn_complete:
                                    last_activity = time.monotonic()
                                    desktop_confirmation.on_turn_complete()
                                    if user_buf:
                                        full_user = "".join(user_buf).strip()
                                        user_buf.clear()
                                        if full_user:
                                            pending_user_text = full_user
                                            print(f"\n You: {full_user}")
                                            if on_transcript:
                                                on_transcript("You", full_user)
                                            if _is_exit_phrase(full_user):
                                                session_outcome["action"] = "exit"
                                            elif _is_sleep_phrase(full_user):
                                                session_outcome["action"] = "sleep"
                                    full_model = ""
                                    if model_buf:
                                        full_model = "".join(model_buf).strip()
                                        model_buf.clear()
                                        if full_model:
                                            print(f"\n Jarvis: {full_model}\n")
                                            if on_transcript and not on_transcript_chunk:
                                                on_transcript("Jarvis", full_model)
                                    if pending_user_text or full_model:
                                        session_turns.append((pending_user_text, full_model))
                                        pending_user_text = ""
                                    model_responding["active"] = False
                                    turn_start = None
                                    first_audio_logged = False

                                    if session_outcome["action"] in ("sleep", "exit"):
                                        while player.is_playing:
                                            await asyncio.sleep(0.05)
                                        stop_event.set()
                                        break

                            if not stop_event.is_set():
                                print("\n Listening... (Mic is active)")

                    async def mouth_poll_loop():
                        was_zero = True
                        while not stop_event.is_set():
                            if player.is_playing and on_mouth_level:
                                on_mouth_level(player.current_mouth_level)
                                was_zero = False
                            elif not was_zero and on_mouth_level:
                                on_mouth_level(0.0)
                                was_zero = True
                            await asyncio.sleep(0.04)

                    sender_task = asyncio.create_task(mic_sender_loop())
                    receiver_task = asyncio.create_task(receiver_loop())
                    mouth_task = asyncio.create_task(mouth_poll_loop())

                    done, pending = await asyncio.wait(
                        [sender_task, receiver_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    stop_event.set()
                    mouth_task.cancel()
                    for task in pending:
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

                    # Propagate any unexpected exception from completed task to trigger reconnect
                    for task in done:
                        if not task.cancelled():
                            exc = task.exception()
                            if exc is not None:
                                raise exc

            except asyncio.CancelledError:
                raise
            except Exception as e:
                desktop_confirmation.clear()
                if session_outcome["action"] is not None:
                    break
                err_str = str(e).lower()
                is_quota_or_missing = any(
                    k in err_str
                    for k in ("quota", "429", "1011", "resource_exhausted", "not_found", "not found")
                )
                if is_quota_or_missing and model_idx + 1 < len(live_models):
                    old_model = live_models[model_idx]
                    model_idx += 1
                    new_model = live_models[model_idx]
                    print(
                        f"\n [Gemini Live] Quota/limit hit on {old_model}. "
                        f"Switching to {new_model}..."
                    )
                    reconnect_attempts = 0
                    await asyncio.sleep(0.5)
                    continue

                reconnect_attempts += 1
                if reconnect_attempts <= MAX_RECONNECT_ATTEMPTS:
                    print(
                        f"\n [Gemini Live] Connection interrupted ({e}). "
                        f"Reconnecting ({reconnect_attempts}/{MAX_RECONNECT_ATTEMPTS})..."
                    )
                    await asyncio.sleep(1.0)
                else:
                    print(
                        f"\n [Gemini Live] Could not reconnect after {MAX_RECONNECT_ATTEMPTS} "
                        f"attempts ({e}). Returning to wake-word standby."
                    )
                    break

    finally:
        try:
            mic_stream.stop()
            mic_stream.close()
        except Exception:
            pass
        player.stop()
        if session_turns:
            try:
                save_conversation_summary(session_turns, session_filters=session_filters)
            except Exception:
                pass

    return session_outcome["action"] or "sleep"
