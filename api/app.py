from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
import uuid
import soundfile as sf

from inference.asr import transcribe_audio
from inference.emotion import detect_emotion
from inference.intent import detect_intent
from inference.translate import translate_to_english

app = FastAPI(
    title="Audio Emotion + Intent Detection API",
    version="1.0"
)

UPLOAD_DIR = "temp_audio"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# A plain `def` runs in a worker thread, so a long transcription
# does not block other requests.
@app.post("/analyze")
def analyze_audio(file: UploadFile = File(...)):
    # Save under a random name; keep only the extension of the uploaded one
    suffix = os.path.splitext(os.path.basename(file.filename or ""))[1]
    file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}{suffix}")

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # -------- PIPELINE --------
        # 1️⃣ ASR
        try:
            text = transcribe_audio(file_path)
        except sf.SoundFileError:
            raise HTTPException(
                status_code=400,
                detail="Could not read this audio. Send a WAV, FLAC, OGG or MP3 file."
            )
    finally:
        # 🧹 Cleanup, also when something above fails
        if os.path.exists(file_path):
            os.remove(file_path)

    # 2️⃣ Translate Hindi -> English (safe for English too)
    translated_text = translate_to_english(text)

    # 3️⃣ Emotion + Intent
    # 🔥 Force English text for emotion model
    emotion_input = (
        translated_text
        if translated_text and translated_text.strip() != text.strip()
        else translated_text
    )

    if emotion_input:
        emotion = detect_emotion(emotion_input)
    else:
        emotion = {
            "label": "unknown",
            "score": 0.0
        }

    intent = detect_intent(translated_text)

    return {
        "transcript": text,
        "translated_text": translated_text,
        "emotion": emotion,
        "intent": intent
    }
