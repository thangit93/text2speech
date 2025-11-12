from TTS.api import TTS
import tempfile, os

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
tts = None


def init_model(device="cuda"):
    """Initialize the XTTS model once per process."""
    global tts
    if tts is None:
        print(f"[Worker] Loading XTTS model on {device} ...")
        tts = TTS(model_name=MODEL_NAME, progress_bar=False).to(device)


def synthesize_chunk(args):
    """Run TTS for a single text chunk inside a separate process."""
    text, lang, speaker_wav, device = args
    init_model(device)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        temp_path = tmp.name

    tts.tts_to_file(
        text=text,
        file_path=temp_path,
        speaker_wav=speaker_wav,
        language=lang,
    )
    return temp_path
