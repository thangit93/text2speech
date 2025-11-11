from fastapi import FastAPI, Body, BackgroundTasks
from fastapi.responses import FileResponse
from TTS.api import TTS
import tempfile, uuid, os, torch

app = FastAPI()

# Preload the model (you can switch to another model)
# JP: tts_models/ja/kokoro/tacotron2-DDC
# EN: tts_models/en/ljspeech/tacotron2-DDC
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")
if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

@app.post("/tts")
def text_to_speech(background_tasks: BackgroundTasks, text: str = Body(..., embed=True)):
    file_id = str(uuid.uuid4())[:8]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tts.tts_to_file(text=text, file_path=tmp.name, speaker_wav="voices/SampleVoice_3_sayaka.wav", language="ja")
        path = tmp.name

    background_tasks.add_task(os.remove, path)

    response = FileResponse(path, media_type="audio/wav", filename=f"{file_id}_speech.wav")
    return response

@app.get("/")
def root():
    return {"message": "Mozilla TTS API is running!"}
