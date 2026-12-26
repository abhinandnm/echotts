# EchoTTS

Self-hosted, commercial-friendly TTS API powered by **Piper (`en_US-ljspeech-medium`)**.
Built as a private backup for **CV Dost** (Edge TTS → EchoTTS → subtitles).

- **Voice model:** `en_US-ljspeech-medium` (trained on LJ Speech dataset — Public Domain / CC0)
- **Engine:** Piper (`GPL-3.0`) running behind an isolated HTTP API (no temp files, in-memory WAV output)

---

## 1. Quick EC2 Setup (Ubuntu `t8i.small`)

```bash
git clone <your-echotts-repo-url> /home/ubuntu/echotts
cd /home/ubuntu/echotts

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

chmod +x scripts/download_model.sh
./scripts/download_model.sh en_US-ljspeech-medium

cp .env.example .env
# Edit .env and set a strong ECHOTTS_API_KEY
nano .env
```

Test it:
```bash
python app.py
# In another terminal:
curl http://127.0.0.1:8001/health
```

## 2. Run as a Background Service (`systemd`)

```bash
sudo cp deploy/echotts.service /etc/systemd/system/echotts.service
sudo systemctl daemon-reload
sudo systemctl enable --now echotts
sudo systemctl status echotts --no-pager
```

*(Note: `--workers 1 --threads 4` keeps only **one** copy of the Piper model in RAM, and `MAX_CONCURRENT_TTS=2` caps parallel CPU synthesis.)*

## 3. EC2 Security Group Lockdown

In AWS Console → EC2 → Security Groups (for the **EchoTTS** instance):
- Add **Inbound Rule**: Custom TCP, Port **`8001`**, Source = **CV Dost EC2's private IP (`/32`)** or Security Group ID.
- **Do NOT** open port `8001` to `0.0.0.0/0`.

## 4. API Endpoints

- `GET /health` — status, default voice, loaded & available voices
- `GET /voices` — list `.onnx` models in `models/`
- `POST /tts` — header `X-API-Key: <ECHOTTS_API_KEY>`
  - Raw WAV response (default):
    ```bash
    curl -X POST http://<PIPER_PRIVATE_IP>:8001/tts \
      -H "Content-Type: application/json" \
      -H "X-API-Key: YOUR_KEY" \
      -d '{"text": "Hello from EchoTTS!", "speed": 1.0}' \
      --output test.wav
    ```
  - Base64 JSON response (easy for CV Dost):
    ```json
    {"text": "Hello from EchoTTS!", "format": "base64"}
    ```
    Returns:
    ```json
    {"audio": "<base64>", "audio_mime": "audio/wav", "voice": "en_US-ljspeech-medium"}
    ```
