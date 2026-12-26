import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import memory


class MemoryTests(unittest.TestCase):
    def test_forget_preserves_unrelated_facts_and_mixed_history(self):
        history = self.path.with_name("history.json")
        memory.remember_fact("Code word is Zucchini", path=self.path)
        memory.remember_fact("Code wordsmith event in Canberra", path=self.path)
        memory.save_conversation_summary([("ZUCCHINI was the code-word. Canberra is lovely.", "OK")], history)
        filters = set()
        memory.forget_fact("code word", self.path, history_path=history, session_filters=filters)
        self.assertIn("wordsmith", memory.recall_memories(path=self.path))
        self.assertNotIn("Zucchini", self.path.read_text())
        self.assertNotIn("zucchini", history.read_text().lower())
        self.assertIn("Canberra is lovely.", history.read_text())
        turns = [("Forget Zucchini", "Done. Tokyo is in Japan.")]
        memory.save_conversation_summary(turns, history, session_filters=filters)
        with patch.object(memory, "_summarize_turns_with_gemini",
                          return_value="Zucchini was forgotten. Tokyo is in Japan.") as model:
            memory.save_conversation_summary(turns, history, session_filters=filters)
            self.assertNotIn("Zucchini", str(model.call_args))
        self.assertNotIn("zucchini", history.read_text().lower())
        self.assertEqual(history.read_text().count("Tokyo is in Japan."), 2)

    def test_history_only_and_repeated_forget(self):
        history = self.path.with_name("history.json")
        memory.save_conversation_summary([("art cart", "artist")], history)
        memory.forget_fact("art", self.path, history_path=history)
        saved = history.read_bytes()
        self.assertIn(b"[removed] cart", saved)
        self.assertIn(b"artist", saved)
        self.assertFalse(self.path.exists())
        memory.forget_fact("art", self.path, history_path=history)
        self.assertEqual(history.read_bytes(), saved)

    def test_invalid_history_blocks_partial_deletion(self):
        history = self.path.with_name("history.json")
        history.write_bytes(b"{")
        memory.remember_fact("Zucchini", path=self.path)
        with self.assertLogs(level="WARNING"):
            result = memory.forget_fact("Zucchini", self.path, history_path=history)
        self.assertIn("unavailable", result)
        self.assertIn("Zucchini", self.path.read_text())
        self.assertEqual(history.read_bytes(), b"{")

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
