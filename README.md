# Audio Emotion and Intent Detection

A FastAPI service that takes a short speech recording, in Hindi or English, and returns the transcript, an English translation, the speaker's emotion and the intent of the request.

## The problem

Customer messages often arrive as audio, and in India often in Hindi. To route them, a system needs to know what was said, how the person sounds about it and what they want. This project chains four models to answer that in one API call.

## How it works

```mermaid
flowchart LR
    A[Audio file] --> B["Speech to text<br/>Whisper small"]
    B --> C["Translation to English<br/>NLLB-200 distilled 600M"]
    C --> D["Emotion<br/>DistilRoBERTa"]
    C --> E["Intent<br/>fine-tuned DistilBERT"]
    D --> F[JSON response]
    E --> F
```

| Stage | Model | Output |
| --- | --- | --- |
| Speech to text | `openai/whisper-small` | Transcript in the spoken language |
| Translation | `facebook/nllb-200-distilled-600M` | English text |
| Emotion | `j-hartmann/emotion-english-distilroberta-base` | anger, disgust, fear, joy, neutral, sadness or surprise |
| Intent | `distilbert-base-uncased`, fine-tuned here | complaint, feedback, query or request |

Emotion is predicted from the translated text, not from the sound of the voice.

## Project structure

```
api/app.py                     FastAPI service with the /analyze route
inference/asr.py               Speech to text
inference/translate.py         Hindi to English translation
inference/emotion.py           Emotion classifier
inference/intent.py            Intent classifier (loads models/intent)
training/train_intent.py       Fine-tunes the intent model
data/intent_dataset/           Intent data and the script that generates it
test_intent.py                 Prints intent predictions for sample sentences
test_full_pipeline.py          Runs transcription, emotion and intent on a WAV file you pass in
```

## Setup

You need Python 3 and a few gigabytes of disk space. The models download from Hugging Face on first use. No API key is needed.

```bash
git clone https://github.com/Hariom312003/audio-emotion-intent-llm.git
cd audio-emotion-intent-llm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the intent model

Do this once before starting the API. The trained model is saved to `models/intent`, which is not committed, and the API fails to start without it. Training takes a few minutes on a CPU.

```bash
python training/train_intent.py
```

## Run

```bash
uvicorn api.app:app --reload
```

Interactive API docs are at <http://127.0.0.1:8000/docs>.

## API

`POST /analyze` takes a multipart form with one field, `file`. WAV, FLAC, OGG and MP3 files work.

```bash
curl -F "file=@sample.flac" http://127.0.0.1:8000/analyze
```

A real response, for an English clip from the LibriSpeech test set:

```json
{
  "transcript": " Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.",
  "translated_text": "Mr. Quilter is the apostle of the middle classes, and we are pleased to welcome his gospel.",
  "emotion": { "label": "joy", "score": 0.9777693748474121 },
  "intent": { "label": "feedback", "score": 0.9930939674377441 }
}
```

## Limitations

This is a learning prototype, not a production classifier.

- **The intent data is synthetic and very small.** `intent_large.csv` has 1,000 rows but only 20 different sentences, five per label. Scores will look confident even for sentences unlike anything in it, and no accuracy figure from this data would be meaningful.
- **Only the first 30 seconds** of a recording are transcribed.
- **The translator always assumes Hindi input.** English passes through it, but it can be reworded (in the example above, "glad" became "pleased").
- **Emotion comes from words only.** Tone of voice is ignored.
- There are no automated tests or speed measurements yet.

## Future work

- Collect real, varied intent examples and report accuracy on a held-out set.
- Detect the spoken language and pass it to the translator.
- Split long recordings into chunks.
- Add an emotion model that listens to the audio itself.

## Tech stack

Python, PyTorch, Hugging Face Transformers and Datasets, FastAPI, librosa, soundfile.

## Author

[Hariom Gupta](https://github.com/Hariom312003). Released under the [MIT License](LICENSE).
