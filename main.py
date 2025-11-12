from fastapi import FastAPI, Body, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from multiprocessing import Pool
from pydub import AudioSegment
import uuid, os, re, atexit
from config.app import config
from tts_worker import synthesize_chunk

# ==========================================
# Global FastAPI App
# ==========================================
app = FastAPI(title="XTTS Multiprocessing API (Optimized)", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# Global Pool (re-used between requests)
# ==========================================
VOICE_MAP = {
    "hutuu": "voices/SampleVoice_1_hutuu.wav",
    "kirakira": "voices/SampleVoice_2_kirakira.wav",
    "sayaka": "voices/SampleVoice_3_sayaka.wav",
}

POOL_SIZE = 2  # adjust based on CPU/GPU capacity
global_pool = Pool(processes=POOL_SIZE)
print(f"[Main] Initialized multiprocessing pool with {POOL_SIZE} workers")

def cleanup_pool():
    print("[Main] Shutting down pool...")
    global_pool.close()
    global_pool.join()

atexit.register(cleanup_pool)  # ensures clean exit when app stops


# ==========================================
# Helper
# ==========================================
def split_japanese_text(text: str, limit: int = 70):
    """Split long Japanese text into manageable chunks."""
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


# ==========================================
# TTS Endpoint
# ==========================================
@app.post("/tts")
def text_to_speech(
    background_tasks: BackgroundTasks,
    text: str = Body(..., embed=True),
    lang: str = Body("ja", embed=True),
):
    """Convert text to speech using preloaded multiprocessing pool."""
    file_id = uuid.uuid4().hex[:8]
    chunks = split_japanese_text(text)
    speaker_wav = VOICE_MAP[config.VOICE_SPEAKER]
    device = config.DEVICE

    print(f"[Request] Processing {len(chunks)} chunks...")

    args = [(chunk, lang, speaker_wav, device) for chunk in chunks]
    output_files = global_pool.map(synthesize_chunk, args)

    # Combine all generated WAV files
    combined = AudioSegment.empty()
    for path in output_files:
        combined += AudioSegment.from_wav(path)
        os.remove(path)

    final_path = f"/tmp/{file_id}_speech.wav"
    combined.export(final_path, format="wav")

    background_tasks.add_task(os.remove, final_path)

    print(f"[Request] Completed synthesis: {final_path}")

    return FileResponse(
        final_path,
        media_type="audio/wav",
        filename=f"{file_id}_speech.wav",
    )


@app.get("/")
def root():
    return {"message": "XTTS multiprocessing API (reused pool) is running!"}
