import asyncio
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.desktop_tools import DesktopAction
import core.desktop_confirmation as confirmation
import core.live_session as live


class LiveConfirmationTests(unittest.IsolatedAsyncioTestCase):
    async def test_pending_action_waits_for_separate_completed_confirmation(self):
        executed = []
        finished = asyncio.Event()
        streams = []
        loud = np.tile(np.array([5000, -5000], dtype=np.int16), live.FRAME_SAMPLES // 2).tobytes()
        silent = bytes(live.FRAME_SAMPLES * 2)
        action = DesktopAction("close_app", "notepad", needs_confirmation=True)

        class Controller:
            def parse(self, command):
                return action if command == "close notepad" else None

            def execute(self, requested):
                executed.append(requested)
                return "Closed."

        class Player:
            is_playing = False
            current_mouth_level = 0
            def __init__(self, **kwargs): pass
            def start(self): pass
            def stop(self): pass
            def clear(self): pass

        class Mic:
            def __init__(self, **kwargs):
                self.callback = kwargs["callback"]
                streams.append(self)
            def start(self): pass
            def stop(self): pass
            def close(self): pass
            def emit(self, data):
                self.callback(data, live.FRAME_SAMPLES, None, None)

        def call(confirmed):
            fc = SimpleNamespace(name="run_desktop_action", id=str(confirmed),
                                 args={"command": "close notepad", "confirmed": confirmed})
            return SimpleNamespace(tool_call=SimpleNamespace(function_calls=[fc]))

        turn = SimpleNamespace(interrupted=False, input_transcription=None,
                               output_transcription=None, model_turn=None, turn_complete=True)

        class Session:
            async def send_tool_response(self, function_responses):
                if function_responses[0].id == "True":
                    finished.set()
            async def send_realtime_input(self, **kwargs): pass
            async def receive(self):
                yield call(False)
                yield SimpleNamespace(tool_call=None, server_content=turn)
                for _ in range(18):
                    streams[0].emit(loud)
                await asyncio.sleep(0.1)
                yield call(True)
                await asyncio.Event().wait()

        class Context:
            async def __aenter__(self): return Session()
            async def __aexit__(self, *args): pass

        class Client:
            def __init__(self, **kwargs):
                self.aio = SimpleNamespace(live=SimpleNamespace(connect=lambda **kw: Context()))

        class Model:
            def transcribe(self, *args, **kwargs):
                return iter([SimpleNamespace(text="confirm")]), None

        async def feed_silence():
            await asyncio.sleep(0.3)
            for _ in range(35):
                streams[0].emit(silent)
                await asyncio.sleep(0.002)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}), \
             patch.object(live, "_init_speaker_model", lambda: None), \
             patch.object(live, "PCMAudioPlayer", Player), \
             patch.object(live.sd, "RawInputStream", Mic), \
             patch.object(live.genai, "Client", Client), \
             patch.object(live, "verify_speaker", lambda _: (True, 0.9)), \
             patch.object(live, "get_memory_context", lambda: ""), \
             patch.object(live, "get_recent_conversations_context", lambda: ""), \
             patch.object(confirmation, "_local_model", lambda: Model()):
            task = asyncio.create_task(live.run_live_conversation(Controller()))
            feeder = asyncio.create_task(feed_silence())
            try:
                await asyncio.wait_for(finished.wait(), 8)
                self.assertEqual(executed, [action])
            finally:
                task.cancel()
                feeder.cancel()
                for item in (task, feeder):
                    try: await item
                    except asyncio.CancelledError: pass


if __name__ == "__main__":
    unittest.main()
