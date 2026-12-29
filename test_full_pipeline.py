import os
import sys

# Usage: python test_full_pipeline.py path/to/recording.wav
audio_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_audio/sample_fixed.wav"
if not os.path.exists(audio_path):
    sys.exit(f"No recording at {audio_path}. Usage: python test_full_pipeline.py path/to/recording.wav")

from inference.asr import transcribe_audio
from inference.emotion import detect_emotion
from inference.intent import detect_intent

print("🎙 Transcribing audio...")
text = transcribe_audio(audio_path)
print("📝 Transcript:", text)

print("\n😄 Emotion detection...")
emotion = detect_emotion(text)
print("Emotion:", emotion)

print("\n🎯 Intent detection...")
intent = detect_intent(text)
print("Intent:", intent)
