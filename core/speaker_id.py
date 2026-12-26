"""Speaker verification module using SpeechBrain ECAPA-TDNN neural voice biometrics."""

import os
import threading
from pathlib import Path
import numpy as np
import torch
import speech_recognition as sr
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

from config.settings import (
    SPEAKER_ID_ENABLED,
    SPEAKER_ID_THRESHOLD,
    SPEAKER_PROFILE_PATH,
    SPEAKER_MODEL_DIR,
)

_lock = threading.Lock()
_classifier = None
_owner_profile = None
_owner_prototypes = None
_initialized = False


def _init_speaker_model():
    """Lazy initialize the ECAPA-TDNN classifier and load owner voice profile."""
    global _classifier, _owner_profile, _initialized
    if _initialized:
        return

    with _lock:
        if _initialized:
            return

        model_dir = str(SPEAKER_MODEL_DIR)
        try:
            os.makedirs(model_dir, exist_ok=True)
            print(f"[Voice Biometrics] Loading ECAPA-TDNN speaker encoder from {model_dir}...")
            _classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=model_dir,
                run_opts={"device": "cpu"},
                local_strategy=LocalStrategy.COPY
            )
            print("[Voice Biometrics] ECAPA-TDNN model loaded successfully.")
        except Exception as e:
            print(f"[Voice Biometrics] Warning: Failed to load ECAPA-TDNN classifier: {e}")
            _classifier = None

        load_owner_profile()
        _initialized = True


def load_owner_profile(profile_path=None):
    """Load or reload the owner voice profile or prototype bank from disk."""
    global _owner_profile, _owner_prototypes
    
    _owner_profile = _owner_prototypes = None
    path = Path(profile_path) if profile_path is not None else Path(SPEAKER_PROFILE_PATH)
    try:
        data = np.load(path, allow_pickle=True)
        if data.shape == () and data.dtype == object:
            vectors = np.asarray(data.item()["prototypes"])
        elif data.shape == (192,):
            vectors = data[None, :]
        else:
            raise ValueError("unexpected voice profile format")
        if (vectors.ndim != 2 or vectors.shape[1] != 192 or not len(vectors)
                or vectors.dtype.kind != "f" or not np.isfinite(vectors).all()):
            raise ValueError("invalid speaker embeddings")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("invalid speaker embedding length")
        _owner_prototypes = vectors / norms
        _owner_profile = _owner_prototypes.mean(axis=0)
        print(f"[Voice Biometrics] Loaded {len(vectors)} owner voice samples.")
    except Exception as error:
        print(f"[Voice Biometrics] Cannot load owner voice profile: {error}")


def voice_lock_error():
    """Return the startup problem, if verification is required but unavailable."""
    if SPEAKER_ID_ENABLED:
        if _classifier is None:
            return "The speaker model could not load. Check the model files and restart Jarvis."
        if _owner_prototypes is None or not len(_owner_prototypes):
            return "Owner voice profile missing or invalid. Restore it or run enroll_voice.py, then restart Jarvis."
    return None


def extract_embedding_from_audio(audio_data: sr.AudioData | np.ndarray | bytes) -> np.ndarray | None:
    """Extract a 192-dimensional normalized embedding vector from audio data."""
    _init_speaker_model()
    if _classifier is None:
        return None

    try:
        # Convert audio input to 16kHz float32 numpy array
        if isinstance(audio_data, sr.AudioData):
            raw_bytes = audio_data.get_raw_data()
            pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if audio_data.sample_rate != 16000:
                import librosa
                pcm = librosa.resample(pcm, orig_sr=audio_data.sample_rate, target_sr=16000)
        elif isinstance(audio_data, bytes):
            pcm = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        elif isinstance(audio_data, np.ndarray):
            if audio_data.dtype == np.int16:
                pcm = audio_data.astype(np.float32) / 32768.0
            else:
                pcm = audio_data.astype(np.float32)
        else:
            return None

        # Minimum duration check (at least 0.15s = 2400 samples at 16kHz)
        if len(pcm) < 2400:
            return None

        # Pad to 6400 samples if short so neural model can process full receptive field
        if len(pcm) < 6400:
            pcm = np.pad(pcm, (0, 6400 - len(pcm)))

        tensor = torch.tensor(pcm, dtype=torch.float32).unsqueeze(0)
        with _lock:
            emb = _classifier.encode_batch(tensor).squeeze().detach().cpu().numpy()

        norm = np.linalg.norm(emb)
        if norm > 0:
            return emb / norm
        return None
    except Exception as e:
        print(f"[Voice Biometrics] Embedding extraction error: {e}")
        return None


def verify_speaker(audio_data: sr.AudioData | np.ndarray | bytes, threshold: float | None = None) -> tuple[bool, float]:
    """Verify if the audio belongs to the registered owner.

    Returns:
        (is_owner: bool, match_score: float)
    """
    if not SPEAKER_ID_ENABLED:
        return True, 1.0

    _init_speaker_model()
    if voice_lock_error():
        return False, 0.0

    emb = extract_embedding_from_audio(audio_data)
    if emb is None or emb.shape != (192,) or not np.isfinite(emb).all():
        return False, 0.0

    best_match = max(float(np.dot(emb, p)) for p in _owner_prototypes)

    active_threshold = threshold if threshold is not None else SPEAKER_ID_THRESHOLD
    is_owner = best_match >= active_threshold

    return is_owner, best_match
