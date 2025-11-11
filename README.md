# 🗣️ Text2Voice AI — Multilingual Text-to-Speech API

A lightweight, open-source **text-to-speech (TTS) API** built with **Mozilla / Coqui TTS**.  
It supports multiple languages (English / Japanese / Vietnamese), temporary audio streaming,  
and custom voice training.

---

## ⚙️ 1. Requirements

- **Python:** 3.8 – 3.11  
- **Pip:** ≥ 25  
- **Optional GPU:** CUDA 8 GB + (for faster synthesis or training)  
- Works on **macOS / Linux / Windows**

---

## 📦 2. Installation

### Create a virtual environment
```bash
python3.10 -m venv venv
source venv/bin/activate       # macOS / Linux
venv\Scripts\activate          # Windows
```

Install dependencies

```bash
pip install -r requirements.txt
or 
poetry install
```

Japanese language support
### MacOs
```bash
brew install mecab mecab-ipadic
```

### Linux
```bash
sudo apt update
sudo apt install -y mecab libmecab-dev mecab-ipadic-utf8
```

### Windows
```bash
choco install mecab
```

## 3. Project Structure
```
text2voice_ai/
├── app.py
├── requirements.txt
├── dataset/
├── venv/
└── README.md
```

## 4. Run the API
```
uvicorn main:app --host 0.0.0.0 --port 8000
or
poetry run uvicorn main:app --reload --host 0.0.0.0 --port 8000  
```

## 5. Use docker
(Doing)

## 6. Custom Voice Training (Optional)
### 1. Prepare your dataset
```
dataset/
├── audio_0001.wav
├── audio_0002.wav
└── metadata.csv
```

`metadata.csv` format
```
audio_0001.wav|こんにちは、これはサンプルボイスです。
audio_0002.wav|これは別の文です。
```

### 2. Fine-tune or continue training
```
tts --continue_path path/to/base_model \
    --config_path path/to/config.json \
    --dataset_path ./dataset
```

`base_model` should be `tts_models/ja/kokoro/tacotron2-DDC`  
[Japanese Male TTS Model](https://aimodels.org/ai-models/text-to-speech-synthesis/japanese-male-tts-model-tacotron2-ddc-encoding-trained-on-kokoro-dataset-at-22050hz)

### 3. Use your trained model
```
tts = TTS(model_path="path/to/your_trained_model.pth")
```

### NOTE
```
tts.to("cuda")   # If you want to use GPU
```
or
```
tts.to("cpu")    # If you want to use CPU
```
