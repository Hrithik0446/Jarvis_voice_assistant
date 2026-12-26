import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core import speaker_id as voice


class VoiceLockTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "voice.npy"
        self.owner, self.other = np.eye(192, dtype=np.float32)[:2]
        self.enterContext(patch.multiple(
            voice, SPEAKER_ID_ENABLED=True, _initialized=True, _classifier=object(),
            _owner_profile=None, _owner_prototypes=None, SPEAKER_PROFILE_PATH=self.path,
            SPEAKER_MODEL_DIR=folder.name,
        ))

    def test_model_failure_with_valid_profile(self):
        np.save(self.path, self.owner)
        voice._initialized = False
        with patch.object(voice.EncoderClassifier, "from_hparams", side_effect=OSError):
            self.assertEqual(voice.verify_speaker(b""), (False, 0.0))
        self.assertIn("model", voice.voice_lock_error())

    def test_missing_or_broken_profile_cannot_reuse_old_identity(self):
        np.save(self.path, self.owner)
        voice.load_owner_profile()
        self.path.unlink()
        voice.load_owner_profile()
        self.assertEqual(voice.verify_speaker(b""), (False, 0.0))
        for bad in ([], [self.owner[:10]], [self.owner * 0], [self.owner * np.nan]):
            np.save(self.path, {"prototypes": bad})
            voice.load_owner_profile()
            self.assertIsNotNone(voice.voice_lock_error())
            self.assertEqual(voice.verify_speaker(b""), (False, 0.0))

    def test_enrollment_and_bank_formats(self):
        for profile in (self.owner, {"prototypes": [-self.other, self.owner]}):
            np.save(self.path, profile)
            voice.load_owner_profile()
            self.assertIsNone(voice.voice_lock_error())
            with patch.object(voice, "extract_embedding_from_audio",
                              side_effect=[self.owner, self.other, None]):
                self.assertTrue(voice.verify_speaker(b"")[0])
                self.assertFalse(voice.verify_speaker(b"")[0])
                self.assertFalse(voice.verify_speaker(b"")[0])

    def test_explicitly_disabled(self):
        voice.SPEAKER_ID_ENABLED = False
        voice._classifier = None
        self.assertIsNone(voice.voice_lock_error())
        self.assertEqual(voice.verify_speaker(b""), (True, 1.0))
