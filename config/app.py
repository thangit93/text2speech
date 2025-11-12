import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    VOICE_SPEAKER = os.environ.get("VOICE_SPEAKER", "sayaka")
    DEVICE = os.environ.get("DEVICE", "cuda")

config = Config()