import os
import sys
import torch
import torchaudio
import tempfile
from huggingface_hub import snapshot_download
sys.path.append("TTS")
from TTS.tts.models.xtts import Xtts
from TTS.tts.configs.xtts_config import XttsConfig

# Model repo và thư mục local
REPO_ID = "jimmyvu/xtts"
CHECKPOINT_DIR = "./checkpoint"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

xtts_model = None

def init_model(device="cuda"):
    """Load XTTS model (jimmyvu/xtts) once per process."""
    global xtts_model

    if xtts_model is None:
        print(f"[Worker] Downloading and loading jimmyvu/xtts model on {device} ...")

        # Tải model (checkpoint + config)
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=CHECKPOINT_DIR,
            allow_patterns=["*.safetensors", "*.json"],
        )

        # Load config và model
        config_path = os.path.join(CHECKPOINT_DIR, "config.json")
        config = XttsConfig()
        config.load_json(config_path)

        xtts_model = Xtts.init_from_config(config)
        xtts_model.load_safetensors_checkpoint(config, checkpoint_dir=CHECKPOINT_DIR)

        # Move sang GPU/CPU
        xtts_model = xtts_model.to(device)
        xtts_model.eval()

        print("[Worker] XTTS model loaded successfully.")


def synthesize_chunk(args):
    """
    Run TTS for a single text chunk inside a separate process.
    args = (text, lang, speaker_wav, device)
    """
    os.environ["MECABRC"] = "/opt/homebrew/etc/mecabrc"
    text, lang, speaker_wav, device = args
    init_model(device)

    # synthesize speech
    out = xtts_model.synthesize(
        text=text,
        config=xtts_model.config,
        speaker_wav=speaker_wav,  # có thể là None hoặc đường dẫn file .wav mẫu
        language=lang,
        speaker_id=None,  # hoặc đặt speaker_id nếu bạn muốn chọn giọng có sẵn
    )

    # save tạm ra file .wav
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        temp_path = tmp.name

    wav_tensor = torch.tensor(out["wav"]).unsqueeze(0)
    torchaudio.save(temp_path, wav_tensor, 24000)

    return temp_path
