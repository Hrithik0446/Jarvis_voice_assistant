"""Interactive Voice Enrollment CLI for Jarvis Voice Assistant.

Allows the owner to enroll or update their voice biometric profile
either interactively through their microphone or from existing audio recordings.
"""

import os
import sys
import argparse
import sounddevice as sd
import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

from config.settings import (
    BASE_DIR,
    SPEAKER_MODEL_DIR,
    SPEAKER_PROFILE_PATH,
    SAMPLE_RATE,
)

PHRASES = [
    "Hey Jarvis, I am your owner. Please recognize my voice.",
    "Jarvis, check the weather and open my browser.",
    "This is my personal voice profile for voice authentication.",
]


def record_phrase(phrase_idx: int, phrase_text: str, duration: float = 4.5) -> np.ndarray:
    print(f"\n--- Phrase {phrase_idx + 1} of {len(PHRASES)} ---")
    print(f"Please read the following phrase aloud clearly:")
    print(f"  \"{phrase_text}\"")
    input("\nPress ENTER when you are ready to speak...")
    print(f" Recording for {duration} seconds... Speak now!")

    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    print(" Recording captured.")
    return np.squeeze(audio)


def main():
    parser = argparse.ArgumentParser(description="Enroll owner voice profile for Jarvis.")
    parser.add_argument(
        "--from-dir",
        type=str,
        default=None,
        help="Enroll from a folder of .wav files instead of microphone.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print(" JARVIS VOICE BIOMETRIC ENROLLMENT")
    print("=" * 60)

    model_dir = str(SPEAKER_MODEL_DIR)
    os.makedirs(model_dir, exist_ok=True)

    print(f"Loading ECAPA-TDNN neural voice encoder...")
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=model_dir,
        run_opts={"device": "cpu"},
        local_strategy=LocalStrategy.COPY
    )
    print("Neural encoder ready.")

    embeddings = []

    if args.from_dir and os.path.exists(args.from_dir):
        import glob
        wav_files = glob.glob(os.path.join(args.from_dir, "*.wav"))
        print(f"Found {len(wav_files)} wav files in {args.from_dir}...")
        for p in wav_files:
            sig, fs = sf.read(p)
            if fs != SAMPLE_RATE:
                import librosa
                sig = librosa.resample(sig, orig_sr=fs, target_sr=SAMPLE_RATE)
            tensor = torch.tensor(sig, dtype=torch.float32).unsqueeze(0)
            emb = classifier.encode_batch(tensor).squeeze().detach().cpu().numpy()
            norm = np.linalg.norm(emb)
            if norm > 0:
                embeddings.append(emb / norm)
    else:
        print("\nWe will record 3 short phrases to capture your vocal resonance.")
        for idx, phrase in enumerate(PHRASES):
            audio = record_phrase(idx, phrase)
            tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
            emb = classifier.encode_batch(tensor).squeeze().detach().cpu().numpy()
            norm = np.linalg.norm(emb)
            if norm > 0:
                embeddings.append(emb / norm)

    if not embeddings:
        print("Error: No valid audio embeddings could be created.")
        sys.exit(1)

    profile = np.mean(embeddings, axis=0)
    profile = profile / np.linalg.norm(profile)

    # Save to primary config and sync target
    target_paths = [
        SPEAKER_PROFILE_PATH,
        BASE_DIR.parent / "RIBYAssistant" / "config" / "owner_voice_profile.npy",
    ]

    for p in target_paths:
        try:
            os.makedirs(p.parent, exist_ok=True)
            np.save(str(p), profile)
            print(f" Saved owner voice profile to: {p}")
        except Exception as e:
            print(f" Warning: could not write to {p}: {e}")

    print("\n Voice enrollment completed successfully!")
    print("Jarvis will now respond exclusively to your voice.")


if __name__ == "__main__":
    main()
