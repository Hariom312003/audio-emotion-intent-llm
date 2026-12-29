import os

from transformers import pipeline

MODEL_DIR = "models/intent"
if not os.path.isdir(MODEL_DIR):
    raise RuntimeError("Intent model not found. Train it once: python training/train_intent.py")

intent_classifier = pipeline(
    "text-classification",
    model=MODEL_DIR
)

def detect_intent(text: str):
    return intent_classifier(text)[0]
