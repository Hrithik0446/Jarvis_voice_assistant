import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import memory


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "store.json"
        self.enterContext(patch.object(memory, "_summarize_turns_with_gemini", return_value=None))

    def test_invalid_facts_are_preserved(self):
        for raw in (b"", b"\xff", b'{"memories":', b'{}', b'{"memories":[null]}',
                    b'{"memories":[{"fact":"old","id":"bad"}]}'):
            with self.subTest(raw=raw), self.assertLogs(level="WARNING"):
                self.path.write_bytes(raw)
                self.assertIn("unavailable", memory.remember_fact("new", path=self.path))
                self.assertIn("unavailable", memory.forget_fact("old", self.path))
                self.assertIn("unavailable", memory.recall_memories(path=self.path))
                self.assertEqual(memory.get_memory_context(path=self.path), "")
                self.assertEqual(self.path.read_bytes(), raw)

    def test_invalid_history_is_preserved(self):
        for raw in (b"{", b'{"sessions":{}}', b'{"sessions":[{"summary":null}]}'):
            with self.subTest(raw=raw), self.assertLogs(level="WARNING"):
                self.path.write_bytes(raw)
                memory.save_conversation_summary([("hello", "hi")], self.path)
                self.assertEqual(memory.get_recent_conversations_context(path=self.path), "")
                self.assertEqual(self.path.read_bytes(), raw)

    def test_read_errors_block_writes_and_recover(self):
        memory.remember_fact("blue", path=self.path)
        original = self.path.read_bytes()
        with patch.object(Path, "open", side_effect=PermissionError), self.assertLogs(level="WARNING"):
            with patch.object(memory, "_save_data") as save:
                memory.remember_fact("red", path=self.path)
                memory.save_conversation_summary([("hello", "hi")], self.path)
                save.assert_not_called()
        self.assertEqual(self.path.read_bytes(), original)
        memory.remember_fact("red", path=self.path)
        memory.remember_fact("red", path=self.path)
        self.assertEqual(memory.recall_memories(path=self.path).count("red"), 1)
        memory.forget_fact("red", self.path)
        self.assertIn("blue", memory.get_memory_context(path=self.path))
        self.assertNotIn("red", memory.get_memory_context(path=self.path))

    def test_failed_replace_keeps_original(self):
        memory.remember_fact("blue", path=self.path)
        original = self.path.read_bytes()
        with patch.object(memory.os, "replace", side_effect=PermissionError), self.assertLogs(level="WARNING"):
            self.assertIn("unavailable", memory.remember_fact("red", path=self.path))
        self.assertEqual(self.path.read_bytes(), original)

    def test_history_creation_and_retention(self):
        for i in range(21):
            memory.save_conversation_summary([(str(i), "hello")], self.path)
        sessions = json.loads(self.path.read_text())["sessions"]
        self.assertEqual(len(sessions), 20)
        self.assertIn("User: 1 ", sessions[0]["summary"])
        self.assertIn("User: 20 ", memory.get_recent_conversations_context(path=self.path))
