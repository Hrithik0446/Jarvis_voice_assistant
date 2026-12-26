"""Local Wake Word Detection using openWakeWord (Hey Jarvis)."""

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

from config.settings import WAKE_WORD, WAKE_THRESHOLD, SAMPLE_RATE, CHUNK_SIZE

print("\n[Init] Preloading openWakeWord model ('Hey Jarvis')...")
_wake_model = Model(wakeword_models=[WAKE_WORD])

# Pre-warm model buffer so initial syllables are not dropped by warm-up filter
for _ in range(6):
    _wake_model.predict(np.zeros(CHUNK_SIZE, dtype=np.int16))


def wait_for_wake_word(on_ready=None) -> bool:
    """Block until 'Hey Jarvis' is spoken."""
    print(f"\n[Wake Word] Waiting for 'Hey Jarvis'...")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE
    ) as stream:
        if on_ready is not None:
            on_ready()
        while True:
            audio_data, _ = stream.read(CHUNK_SIZE)
            audio_frame = np.squeeze(audio_data)

            if detect_wake_word(audio_frame):
                return True


def detect_wake_word(audio_frame):
    """Process one CHUNK_SIZE block for either microphone mode."""
    prediction = _wake_model.predict(audio_frame)
    score = float(prediction.get(WAKE_WORD, 0.0))
    if score < WAKE_THRESHOLD:
        return False
    print(f"\n[Wake Word] Triggered! (confidence: {score:.3f})")
    _wake_model.reset()
    for _ in range(6):
        _wake_model.predict(np.zeros(CHUNK_SIZE, dtype=np.int16))
    return True
