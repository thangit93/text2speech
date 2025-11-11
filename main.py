from fastapi import FastAPI, Body, BackgroundTasks
from fastapi.responses import FileResponse
from TTS.api import TTS
import tempfile, uuid, os, torch, collections
from TTS.utils import radam

app = FastAPI()

torch.serialization.add_safe_globals([
    dict,
    collections.defaultdict,
    radam.RAdam
])
# Preload the model (you can switch to another model)
# JP: tts_models/ja/kokoro/tacotron2-DDC
# EN: tts_models/en/ljspeech/tacotron2-DDC
tts = TTS(model_name="tts_models/ja/kokoro/tacotron2-DDC", progress_bar=False, gpu=False)

@app.post("/tts")
def text_to_speech(background_tasks: BackgroundTasks, text: str = Body(..., embed=True)):
    file_id = str(uuid.uuid4())[:8]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tts.tts_to_file(text=text, file_path=tmp.name)
        path = tmp.name

    background_tasks.add_task(os.remove, path)

    response = FileResponse(path, media_type="audio/wav", filename=f"{file_id}_speech.wav")
    return response

@app.get("/")
def root():
    return {"message": "Mozilla TTS API is running!"}
