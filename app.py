import base64
import hmac
import io
import os
import threading
import wave
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory

try:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
except ImportError:
    from piper import PiperVoice
    SynthesisConfig = None

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = (BASE_DIR / os.environ.get("MODELS_DIR", "models")).resolve()
DEFAULT_VOICE = os.environ.get("DEFAULT_VOICE", "en_US-ljspeech-medium").strip()
API_KEY = os.environ.get("ECHOTTS_API_KEY", "").strip()
MAX_TEXT_CHARS = int(os.environ.get("MAX_TEXT_CHARS", "1500"))
MAX_CONCURRENT_TTS = max(1, int(os.environ.get("MAX_CONCURRENT_TTS", "2")))

_tts_semaphore = threading.Semaphore(MAX_CONCURRENT_TTS)
_voices_lock = threading.Lock()
_loaded_voices = {}


def _list_available_voices():
    if not MODELS_DIR.is_dir():
        return []
    return sorted(p.stem for p in MODELS_DIR.glob("*.onnx") if p.is_file())


def _get_voice(voice_name):
    name = (voice_name or DEFAULT_VOICE).strip()
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError("Invalid voice name")
    with _voices_lock:
        if name in _loaded_voices:
            return _loaded_voices[name]
        model_path = MODELS_DIR / f"{name}.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(f"Voice model '{name}' not found in {MODELS_DIR}")
        voice = PiperVoice.load(str(model_path))
        _loaded_voices[name] = voice
        return voice


def _synthesize_wav_bytes(text, voice_name=None, speed=1.0):
    voice = _get_voice(voice_name)
    length_scale = 1.0 / max(0.5, min(2.0, float(speed or 1.0)))

    buf = io.BytesIO()
    with _tts_semaphore:
        with wave.open(buf, "wb") as wav_file:
            if SynthesisConfig is not None:
                syn_config = SynthesisConfig(length_scale=length_scale)
                voice.synthesize_wav(text, wav_file, syn_config=syn_config)
            else:
                voice.synthesize(text, wav_file, length_scale=length_scale)
    buf.seek(0)
    return buf.getvalue()


def _is_authorized(req):
    if not API_KEY:
        return True
    provided = (
        req.headers.get("X-API-Key")
        or req.headers.get("X-TTS-Key")
        or ""
    ).strip()
    if not provided:
        auth = req.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    return hmac.compare_digest(provided, API_KEY)


def create_app():
    app = Flask(__name__, static_folder=str(BASE_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024

    # Pre-warm default voice once at startup if model file exists
    try:
        if (MODELS_DIR / f"{DEFAULT_VOICE}.onnx").is_file():
            _get_voice(DEFAULT_VOICE)
    except Exception as e:
        print(f"[EchoTTS] Warning: failed to preload '{DEFAULT_VOICE}': {e}")

    @app.route("/", methods=["GET"])
    def index():
        return send_from_directory(str(BASE_DIR / "static"), "index.html")

    @app.route("/health", methods=["GET"])
    def health():
        available = _list_available_voices()
        return jsonify({
            "status": "ok",
            "service": "EchoTTS",
            "default_voice": DEFAULT_VOICE,
            "loaded_voices": sorted(_loaded_voices.keys()),
            "available_voices": available,
        }), 200

    @app.route("/voices", methods=["GET"])
    def voices():
        return jsonify({
            "default_voice": DEFAULT_VOICE,
            "voices": _list_available_voices(),
        }), 200

    @app.route("/tts", methods=["POST"])
    def tts():
        if not _is_authorized(request):
            return jsonify({"error": "Unauthorized"}), 401

        data = request.get_json(silent=True) or {}
        text = str(data.get("text") or "").strip()
        if not text:
            return jsonify({"error": "text is required"}), 400
        if len(text) > MAX_TEXT_CHARS:
            return jsonify({"error": f"text too long (max {MAX_TEXT_CHARS} chars)"}), 413

        voice_name = str(data.get("voice") or DEFAULT_VOICE).strip()
        resp_format = str(data.get("format") or "wav").strip().lower()
        try:
            speed = float(data.get("speed") or 1.0)
        except (ValueError, TypeError):
            return jsonify({"error": "speed must be a number"}), 400

        try:
            wav_bytes = _synthesize_wav_bytes(text, voice_name=voice_name, speed=speed)
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            print(f"[EchoTTS Error] {e}")
            return jsonify({"error": "TTS synthesis failed"}), 500

        if resp_format == "base64":
            return jsonify({
                "audio": base64.b64encode(wav_bytes).decode("utf-8"),
                "audio_mime": "audio/wav",
                "voice": voice_name,
            }), 200

        return Response(
            wav_bytes,
            mimetype="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", "8001"))
    app.run(host="0.0.0.0", port=port, debug=False)
