
import os
import hmac

import numpy as np
import deepl
from fastapi import FastAPI, Request, Header, HTTPException
from faster_whisper import WhisperModel

app = FastAPI()

# Configure credentials as environment variables
os.environ["TRANSLATION_TOKEN"] = "translate_the_token"
TOKEN = os.environ["TRANSLATION_TOKEN"]
translator = deepl.DeepLClient(os.environ["DEEPL_API_KEY"])

# Load Whisper once when the server starts
print("Loading Whisper...")
model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)
print("Whisper ready!")

@app.post("/translate")
async def translate_audio(
    request: Request,
    target_lang: str = "ES",
    source_lang: str = None,
    x_api_token: str = Header(default="")
):
    if not hmac.compare_digest(x_api_token, TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Receive 16 kHz mono PCM audio (signed 16-bit)
    raw = await request.body()
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    if len(audio) == 0:
        raise HTTPException(status_code=400, detail="Empty audio")

    # Normalize audio
    audio -= audio.mean()
    peak = np.max(np.abs(audio))

    if peak < 0.001:
        raise HTTPException(status_code=400, detail="Silent audio")

    audio = audio / peak * 0.7

    # Whisper transcription
    segments, info = model.transcribe(
        audio,
        language=source_lang,
        beam_size=1,
        vad_filter=True
    )

    text = " ".join(s.text.strip() for s in segments).strip()

    if not text:
        return {
            "text": "",
            "translation": "",
            "language": info.language
        }

    # DeepL translation
    result = translator.translate_text(
        text,
        target_lang=target_lang
    )

    return {
        "text": text,
        "translation": result.text,
        "language": info.language
    }
