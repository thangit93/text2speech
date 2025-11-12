from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Body, BackgroundTasks
from fastapi.responses import FileResponse
from TTS.api import TTS
import tempfile, uuid, os, re
from config.app import config
from pydub import AudioSegment

app = FastAPI(
    title="A lightweight text-to-speech (TTS) API",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================
# Model Initialization
# ======================================
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# Preload the TTS model
tts = TTS(model_name=MODEL_NAME, progress_bar=False).to(config.DEVICE)

# ======================================
# Voice Dictionary
# ======================================
VOICE_MAP = {
    "hutuu": "voices/SampleVoice_1_hutuu.wav",
    "kirakira": "voices/SampleVoice_2_kirakira.wav",
    "sayaka": "voices/SampleVoice_3_sayaka.wav",
}


def split_japanese_text(text: str, limit: int = 70):
    """Split Japanese text into smaller chunks (<= `limit` characters per segment)."""
    sentences = re.split(r"(?<=[。！？\n])", text)
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > limit:
            chunks.append(current.strip())
            current = s
        else:
            current += s
    if current:
        chunks.append(current.strip())
    return [c for c in chunks if c]


@app.post("/tts")
def text_to_speech(
    background_tasks: BackgroundTasks,
    text: str = Body(..., embed=True),
    lang: str = Body("ja", embed=True),
):
    """
    Convert text into speech.
    - Automatically splits long Japanese text into shorter sentences.
    - Combines all generated audio segments into a single WAV file.
    """
    file_id = uuid.uuid4().hex[:8]
    chunks = split_japanese_text(text)
    output_files = []

    # Generate temporary WAV files for each text segment
    for i, chunk in enumerate(chunks):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            temp_path = tmp.name
        tts.tts_to_file(
            text=chunk,
            file_path=temp_path,
            speaker_wav=VOICE_MAP[config.VOICE_SPEAKER],
            language=lang,
        )
        output_files.append(temp_path)

    # Merge all audio segments into one file
    combined = AudioSegment.empty()
    for path in output_files:
        combined += AudioSegment.from_wav(path)
        os.remove(path)

    final_path = f"/tmp/{file_id}_speech.wav"
    combined.export(final_path, format="wav")

    # Schedule temporary file cleanup
    background_tasks.add_task(os.remove, final_path)

    return FileResponse(
        final_path,
        media_type="audio/wav",
        filename=f"{file_id}_speech.wav",
    )


@app.get("/")
def root():
    """Health check endpoint."""
    return {"message": "Mozilla TTS API is running!"}
