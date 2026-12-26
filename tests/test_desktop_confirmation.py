import asyncio
import unittest

from core.desktop_confirmation import DesktopConfirmation
from core.desktop_tools import DesktopAction


class ConfirmationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 100.0
        self.gate = DesktopConfirmation(clock=lambda: self.now)
        self.action = DesktopAction("close_app", "notepad", needs_confirmation=True)
        self.other = DesktopAction("shutdown", needs_confirmation=True)

    def ready_audio(self, text_bytes=b"verified owner audio"):
        self.gate.request(self.action)
        self.gate.on_turn_complete()
        self.gate.begin_audio(text_bytes)
        self.gate.finish_audio()

    async def test_requires_pending_action_prompt_and_completed_audio(self):
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))
        self.gate.request(self.action)
        self.gate.begin_audio(b"before prompt")
        self.gate.finish_audio()
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))
        self.gate.on_turn_complete()
        self.gate.begin_audio(b"confirm audio")
        self.gate.finish_audio()
        self.assertFalse(await self.gate.verify(self.other, lambda _: "confirm"))
        self.assertTrue(await self.gate.verify(self.action, lambda _: "Confirm."))
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))

    async def test_cancellation_and_other_words_cannot_confirm(self):
        for text in ("cancel", "confirm later", "do not confirm", "yes", "confirm 2"):
            self.ready_audio()
            self.assertFalse(await self.gate.verify(self.action, lambda _, t=text: t))
        self.gate.on_turn_complete()
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))

    async def test_expiry_replacement_and_failed_transcription(self):
        self.ready_audio()
        self.now += 60
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))
        self.ready_audio()
        self.gate.request(self.other)
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))
        self.ready_audio()
        def fail(_):
            raise RuntimeError("offline model unavailable")
        self.assertFalse(await self.gate.verify(self.action, fail))

    async def test_waits_for_end_of_audio(self):
        self.gate.request(self.action)
        self.gate.on_turn_complete()
        self.gate.begin_audio(b"first")
        captured = []
        task = asyncio.create_task(self.gate.verify(self.action, lambda audio: captured.append(audio) or "confirm"))
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.gate.append_audio(b" second")
        self.gate.finish_audio()
        self.assertTrue(await task)
        self.assertEqual(captured, [b"first second"])

    async def test_later_audio_cannot_replace_a_cancellation(self):
        self.ready_audio(b"cancel")
        self.gate.begin_audio(b"confirm")
        self.gate.finish_audio()
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))

    async def test_long_audio_fails_closed(self):
        self.ready_audio(b"a" * (16_000 * 2 * 10 + 1))
        self.assertFalse(await self.gate.verify(self.action, lambda _: "confirm"))


if __name__ == "__main__":
    unittest.main()
