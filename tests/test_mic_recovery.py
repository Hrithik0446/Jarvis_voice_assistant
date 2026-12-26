import asyncio
import os
import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import core.live_session as live


class MicRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_stalled_mic_reopens_and_requires_fresh_verification(self):
        streams = []
        loud = b"\x88\x13\x78\xec" * (live.FRAME_SAMPLES // 2)

        def open_input(**kwargs):
            if streams:
                streams[-1].close.assert_called_once()
            stream = MagicMock()
            streams.append(stream)
            def start():
                for _ in range(18):
                    kwargs["callback"](loud, live.FRAME_SAMPLES, None, None)
            stream.start.side_effect = start
            return stream

        async def receive():
            await asyncio.Event().wait()
            yield None

        session = MagicMock()
        session.receive = receive
        session.send_realtime_input = AsyncMock()

        @asynccontextmanager
        async def connect(**kwargs):
            yield session

        client = MagicMock()
        client.aio.live.connect = connect
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "test"}))
        self.enterContext(patch.object(live.genai, "Client", return_value=client))
        self.enterContext(patch.object(live.sd, "RawInputStream", open_input))
        self.enterContext(patch.object(live, "MIC_STALL_SECONDS", 0.1))
        for name in ("_init_speaker_model", "PCMAudioPlayer", "get_memory_context",
                     "get_recent_conversations_context"):
            self.enterContext(patch.object(live, name, return_value=MagicMock() if name == "PCMAudioPlayer" else ""))
        verify = self.enterContext(patch.object(live, "verify_speaker",
            side_effect=[(True, .6), (False, .1), (True, .5)]))
        result = await asyncio.wait_for(live.run_live_conversation(None), 5)
        self.assertEqual(result, "sleep")
        self.assertEqual(len(streams), 3)
        self.assertEqual(verify.call_count, 3)
        calls = session.send_realtime_input.await_args_list
        self.assertEqual(sum("audio" in c.kwargs for c in calls), 2)
        self.assertTrue(calls[1].kwargs.get("audio_stream_end"))
        streams[-1].close.assert_called_once()
