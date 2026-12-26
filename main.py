"""Jarvis Personal Voice Assistant - Entry Point."""

if __name__ == "__main__":
    from core.single_instance import acquire_instance_lock

    _instance_lock = acquire_instance_lock()
    if _instance_lock is None:
        print("Jarvis is already running.")
        raise SystemExit(0)

import asyncio
import os
import re
import queue
import time
from dotenv import load_dotenv

from config.settings import (
    GEMINI_LIVE_MODEL,
    GEMINI_LIVE_VOICE,
    SYSTEM_PROMPT,
    USE_GEMINI_LIVE,
    VOICE,
    WAKE_WORD,
)
load_dotenv()

if not USE_GEMINI_LIVE:
    from core.ai_provider import AssistantAI, AIConfigurationError
    from core.desktop_tools import DesktopController
    from core.speech import speak

    try:
        assistant_ai = AssistantAI.from_environment()
    except AIConfigurationError as error:
        raise RuntimeError(f"AI configuration error: {error}") from error
    MODEL = assistant_ai.model
    desktop_controller = DesktopController()
elif not (os.getenv("GEMINI_API_KEY") or os.getenv("AI_API_KEY")):
    raise RuntimeError("GEMINI_API_KEY is missing in .env")

messages = [
    {"role": "system", "content": SYSTEM_PROMPT}
]


def ask_ai(user_text: str) -> str | None:
    """Send message to AI provider and return the response."""
    messages.append({"role": "user", "content": user_text})
    try:
        start = time.time()
        answer = assistant_ai.reply(messages)
        print(f" Assistant API: {time.time() - start:.2f}s")
        if not answer:
            messages.pop()
            return None
        messages.append({"role": "assistant", "content": answer})
        return answer.strip()
    except Exception as e:
        print(f" Assistant error: {e}")
        if messages and messages[-1]["role"] == "user":
            messages.pop()
        return None


def should_sleep(text: str) -> bool:
    """Check if the user wants to pause/sleep the conversation."""
    if not text:
        return False
    command = re.sub(r"[^\w\s]", "", text.lower()).strip()
    sleep_phrases = {
        "goodbye", "good bye", "go to sleep", "go sleep", "sleep now",
        "you can sleep", "stop listening", "that is all", "thats all",
        "that is it", "thats it", "bye jarvis", "goodbye jarvis", "bye",
    }
    if command in sleep_phrases:
        return True
    return command.startswith(("go to sleep", "sleep now", "stop listening", "you can sleep"))


def should_exit(text: str) -> bool:
    """Check if the user wants to completely terminate Jarvis."""
    if not text:
        return False
    command = text.lower().strip()
    exit_commands = {
        "quit", "exit", "quit jarvis", "exit jarvis", "close jarvis", "shutdown jarvis"
    }
    return command in exit_commands


def main():
    global desktop_controller, speak
    print("=" * 60)
    print(" JARVIS PERSONAL VOICE ASSISTANT")
    print("=" * 60)
    if USE_GEMINI_LIVE:
        print("Mode:      GEMINI LIVE (Native Speech-to-Speech)")
        print(f"Model:     {GEMINI_LIVE_MODEL}")
        print(f"Voice:     {GEMINI_LIVE_VOICE}")
    else:
        print(f"Provider:  {assistant_ai.provider.upper()}")
        print(f"Model:     {MODEL}")
        print(f"Voice:     {VOICE}")
    print("Wake word: Hey Jarvis")
    print("\nSay 'Hey Jarvis' once to start a conversation.")
    print("Continue speaking normally back-and-forth.")
    print("Say 'go to sleep' or 'goodbye' to pause.")
    print("Say 'quit' or 'exit' to close Jarvis.")
    print("=" * 60)

    if USE_GEMINI_LIVE:
        import sys
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from importlib import import_module
        def load_live_session():
            module = import_module("core.live_session")
            module._init_speaker_model()
            return module

        def load_desktop_controller():
            return import_module("core.desktop_tools").DesktopController()

        # Prepare all required components before showing the avatar.
        with ThreadPoolExecutor(max_workers=4) as pool:
            wake_future = pool.submit(import_module, "core.wake_word")
            live_future = pool.submit(load_live_session)
            speech_future = pool.submit(import_module, "core.speech")
            desktop_future = pool.submit(load_desktop_controller)

            # Qt remains on the main thread while the other components load.
            from PySide6.QtWidgets import QApplication
            from core.avatar_ui import AvatarBridge, JarvisAvatar

            wait_for_wake_word = wake_future.result().wait_for_wake_word
            live_module = live_future.result()
            speak = speech_future.result().speak
            desktop_controller = desktop_future.result()
        run_live_conversation = live_module.run_live_conversation

        # Open the microphone before showing the avatar.
        app = QApplication(sys.argv)
        from core.speaker_id import voice_lock_error
        error = voice_lock_error()
        if error:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(None, "Jarvis — Voice lock unavailable", error)
            return
        avatar = JarvisAvatar()
        bridge = AvatarBridge()
        bridge.state_changed.connect(avatar.set_state)
        bridge.mouth_changed.connect(avatar.set_mouth_level)
        bridge.transcript_added.connect(avatar.add_transcript)
        bridge.transcript_chunk.connect(avatar.append_jarvis_chunk)
        ready = threading.Event()
        startup_error = []

        def jarvis_worker():
            while True:
                try:
                    bridge.state_changed.emit("STANDBY")
                    wait_for_wake_word(on_ready=ready.set)
                    bridge.state_changed.emit("LISTENING")
                    outcome = asyncio.run(
                        run_live_conversation(
                            desktop_controller,
                            play_greeting=lambda: speak("Yes?"),
                            on_state=bridge.state_changed.emit,
                            on_mouth_level=bridge.mouth_changed.emit,
                            on_transcript=bridge.transcript_added.emit,
                            on_transcript_chunk=bridge.transcript_chunk.emit,
                        )
                    )
                    if outcome == "exit":
                        print("\n Goodbye!")
                        app.quit()
                        return
                    print("\n Conversation paused. Waiting for 'Hey Jarvis'...")
                except Exception as e:
                    print(f"\n Unexpected error: {e}")
                    if not ready.is_set():
                        startup_error.append(e)
                        ready.set()
                        return
                    print("Returning to wake-word standby...")

        worker = threading.Thread(target=jarvis_worker, daemon=True)
        worker.start()
        ready.wait()
        if startup_error:
            raise RuntimeError("Could not start the wake-word listener") from startup_error[0]
        avatar.show()
        sys.exit(app.exec())

    from core.wake_word import wait_for_wake_word
    from core.listener import start_continuous_listener, speech_queue, state, clear_speech_queue

    while True:
        try:
            wait_for_wake_word()

            speak("Yes?")

            stop_listening = start_continuous_listener()
            pending_desktop_action = None

            try:
                while True:
                    print("\n Listening... (Mic is active)")
                    try:
                        user_text = speech_queue.get(timeout=25)
                    except queue.Empty:
                        continue

                    # Strip wake word if repeated in sentence
                    clean = re.sub(r"^(hey\s+jarvis|jarvis)\s*[,.:;?!-]?\s*", "", user_text, flags=re.IGNORECASE).strip()
                    if clean:
                        user_text = clean

                    print(f"\n You: {user_text}")

                    # If user just called out the wake word to get attention
                    raw_clean = re.sub(r"[^\w\s]", "", user_text.lower()).strip()
                    if raw_clean in ("hey jarvis", "jarvis"):
                        print("\n Jarvis: Yes?")
                        speak("Yes?")
                        continue

                    if should_exit(user_text):
                        print("\n Goodbye!")
                        stop_listening(wait_for_stop=False)
                        speak("Alright. Goodbye.")
                        return

                    if should_sleep(user_text):
                        print("\n Conversation paused (Context and history retained).")
                        stop_listening(wait_for_stop=False)
                        speak("Alright. I'll wait for you.")
                        break

                    # Quick stop / pause commands
                    if user_text.lower().strip() in ("stop", "pause", "wait", "hold on", "be quiet", "shut up", "silence"):
                        print("\n Jarvis paused.")
                        speak("Alright.")
                        continue

                    # Explicit memory clear
                    if user_text.lower().strip() in ("clear memory", "forget everything", "reset chat", "clear history"):
                        messages.clear()
                        messages.append({"role": "system", "content": SYSTEM_PROMPT})
                        assistant_ai.reset()
                        print("\n [Memory] Conversation history cleared.")
                        speak("I have cleared our conversation history. We can start fresh.")
                        continue

                    # Desktop tools
                    desktop_action = desktop_controller.parse(user_text)

                    if pending_desktop_action:
                        if desktop_controller.is_confirmation(user_text):
                            desktop_response = desktop_controller.execute(pending_desktop_action)
                            pending_desktop_action = None
                        elif desktop_controller.is_cancellation(user_text):
                            desktop_response = "Cancelled."
                            pending_desktop_action = None
                        elif desktop_action:
                            pending_desktop_action = None
                            if desktop_action.needs_confirmation:
                                pending_desktop_action = desktop_action
                                desktop_response = "That action needs confirmation. Say confirm to continue or cancel to stop."
                            else:
                                desktop_response = desktop_controller.execute(desktop_action)
                        else:
                            desktop_response = "I'm waiting for confirm or cancel for the pending action."

                    elif desktop_action:
                        if desktop_action.needs_confirmation:
                            pending_desktop_action = desktop_action
                            desktop_response = "That can close work or change your computer state. Say confirm to continue or cancel to stop."
                        else:
                            desktop_response = desktop_controller.execute(desktop_action)
                    else:
                        desktop_response = None

                    if desktop_response:
                        print(f"\n Jarvis: {desktop_response}\n")
                        # Preserve desktop interaction in conversation memory
                        messages.append({"role": "user", "content": user_text})
                        messages.append({"role": "assistant", "content": desktop_response})
                        assistant_ai.reset()
                        state["last_spoken"] = desktop_response
                        state["is_speaking"] = True
                        state["current_speech"] = desktop_response
                        state["interrupted"] = False
                        speak(desktop_response)
                        state["last_spoken"] = desktop_response
                        state["is_speaking"] = False
                        state["current_speech"] = ""
                        if state.get("interrupted"):
                            state["interrupted"] = False
                            print("\n [Barge-in] Speech interrupted; executing your new input directly.")
                        continue

                    # Assistant AI reply
                    print("\n Jarvis is thinking...")
                    state["is_thinking"] = True
                    answer = ask_ai(user_text)
                    state["is_thinking"] = False

                    if not answer:
                        print(" Jarvis did not return a response.")
                        continue

                    print(f"\n Jarvis: {answer}\n")
                    state["last_spoken"] = answer
                    state["is_speaking"] = True
                    state["current_speech"] = answer
                    state["interrupted"] = False
                    speak(answer)
                    state["last_spoken"] = answer
                    state["is_speaking"] = False
                    state["current_speech"] = ""
                    if state.get("interrupted"):
                        state["interrupted"] = False
                        print("\n [Barge-in] Speech interrupted; executing your new input directly.")

            finally:
                try:
                    stop_listening(wait_for_stop=False)
                except Exception:
                    pass

        except KeyboardInterrupt:
            print("\n\n Jarvis stopped.")
            break
        except Exception as e:
            print(f"\n Unexpected error: {e}")
            print("Restarting listener...")


if __name__ == "__main__":
    main()
