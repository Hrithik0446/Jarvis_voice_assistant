import asyncio
import os
import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import core.live_session as live


class MicRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_wake_handoff_preserves_boundary_and_setup_speech(self):
        wake = b"\x01\x00" * live.CHUNK_SIZE
        speech = b"\x02\x00" * (3 * live.FRAME_SAMPLES - live.CHUNK_SIZE)
        following = b"\x03\x00" * live.FRAME_SAMPLES
        stream = MagicMock(closed=False)
        ready = asyncio.Event()

        def open_input(**kwargs):
            def feed(data):
                kwargs["callback"](data, live.FRAME_SAMPLES, None, None)
            def start():
                for offset in range(0, len(wake), 2 * live.FRAME_SAMPLES):
                    feed((wake + speech)[offset:offset + 2 * live.FRAME_SAMPLES])
            stream.start.side_effect = start
            stream.feed = feed
            return stream

        def detect(block):
            self.assertTrue(ready.is_set())
            self.assertEqual(block.tobytes(), wake)
            stream.feed(following)
            return True

        async def connect(controller, microphone):
            stream.close.assert_not_called()
            self.assertEqual(microphone.tail.lstrip(b"\x00"), speech)
            self.assertEqual(await asyncio.wait_for(microphone.frames.get(), 1), following)
            return "sleep"

        with patch.object(live.sd, "RawInputStream", side_effect=open_input) as opened, \
             patch.object(live, "run_live_conversation", connect):
            await live.listen_and_run(None, detect, ready.set)
        opened.assert_called_once()
        stream.start.assert_called_once()
        stream.close.assert_called_once()

    async def test_near_zero_input_retries_once_but_normal_quiet_does_not(self):
        @asynccontextmanager
        async def connect(**kwargs):
            async def receive():
                await asyncio.Event().wait()
                yield None
            yield MagicMock(receive=receive)

        client = MagicMock()
        client.aio.live.connect = connect
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "test"}))
        self.enterContext(patch.object(live.genai, "Client", return_value=client))
        self.enterContext(patch.object(live, "MIC_FLOOR_FRAMES", 5))
        self.enterContext(patch.object(live, "LIVE_IDLE_TIMEOUT_SECONDS", .5))
        self.enterContext(patch.object(live, "_init_speaker_model"))
        self.enterContext(patch.object(live, "get_memory_context", return_value=""))
        self.enterContext(patch.object(live, "get_recent_conversations_context", return_value=""))
        self.enterContext(patch.object(live, "PCMAudioPlayer", return_value=MagicMock(is_playing=False)))
        for level, expected in ((1, 2), (35, 1)):
            def open_input(**kwargs):
                stream = MagicMock()
                def start():
                    frame = bytes([level, 0, 0, 0]) * (live.FRAME_SAMPLES // 2)
                    for _ in range(12):
                        kwargs["callback"](frame, live.FRAME_SAMPLES, None, None)
                stream.start.side_effect = start
                return stream
            with patch.object(live.sd, "RawInputStream", side_effect=open_input) as opened:
                await asyncio.wait_for(live.run_live_conversation(None), 3)
                self.assertEqual(opened.call_count, expected)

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
