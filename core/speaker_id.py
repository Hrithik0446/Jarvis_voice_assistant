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
        os.makedirs(model_dir, exist_ok=True)

        try:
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
    
    # 1. Try owner_voice_bank.npy (Multi-prototype voice bank)
    bank_path = Path(profile_path) if profile_path else (Path(SPEAKER_PROFILE_PATH).parent / "owner_voice_bank.npy")
    if bank_path.exists():
        try:
            data = np.load(str(bank_path), allow_pickle=True).item()
            _owner_prototypes = data.get("prototypes")
            _owner_profile = data.get("mean_profile")
            print(f"[Voice Biometrics] Loaded owner voice bank ({len(_owner_prototypes)} prototypes).")
            return
        except Exception as e:
            print(f"[Voice Biometrics] Error loading voice bank {bank_path}: {e}")

    # 2. Fallback to owner_voice_profile.npy (Single average vector)
    path = Path(profile_path) if profile_path else Path(SPEAKER_PROFILE_PATH)
    if path.exists():
        try:
            profile = np.load(str(path), allow_pickle=True)
            if isinstance(profile, np.ndarray):
                norm = np.linalg.norm(profile)
                if norm > 0:
                    _owner_profile = profile / norm
                    _owner_prototypes = np.expand_dims(_owner_profile, axis=0)
                    print(f"[Voice Biometrics] Loaded owner voice profile from {path.name}.")
                    return
        except Exception as e:
            print(f"[Voice Biometrics] Error loading voice profile {path}: {e}")

    _owner_profile = None
    _owner_prototypes = None
    print(f"[Voice Biometrics] Notice: Owner voice profile not found.")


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
    if _classifier is None or (_owner_profile is None and _owner_prototypes is None):
        return True, 1.0

    emb = extract_embedding_from_audio(audio_data)
    if emb is None:
        return False, 0.0

    if _owner_prototypes is not None and len(_owner_prototypes) > 0:
        sims = [float(np.dot(emb, p)) for p in _owner_prototypes]
        best_match = max(sims)
    else:
        best_match = float(np.dot(emb, _owner_profile))

    active_threshold = threshold if threshold is not None else SPEAKER_ID_THRESHOLD
    is_owner = best_match >= active_threshold

    return is_owner, best_match
