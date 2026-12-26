import base64
import hmac
import io
import json
import os
import threading
import urllib.error
import urllib.request
import wave
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory

try:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
except ImportError:
    try:
        from piper import PiperVoice
        SynthesisConfig = None
    except ImportError:
        PiperVoice = None
        SynthesisConfig = None

try:
    import soundfile as sf
    from kokoro_onnx import Kokoro
except ImportError:
    Kokoro = None
    sf = None

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = (BASE_DIR / os.environ.get("MODELS_DIR", "models")).resolve()
DEFAULT_VOICE = os.environ.get("DEFAULT_VOICE", "af_heart").strip()
API_KEY = os.environ.get("ECHOTTS_API_KEY", "").strip()
MAX_TEXT_CHARS = int(os.environ.get("MAX_TEXT_CHARS", "1500"))
MAX_CONCURRENT_TTS = max(1, int(os.environ.get("MAX_CONCURRENT_TTS", "2")))

KOKORO_MODEL_ENV = os.environ.get("KOKORO_MODEL", "").strip()
KOKORO_VOICES_ENV = os.environ.get("KOKORO_VOICES", "voices-v1.0.bin").strip()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()
_GEMINI_VOICES = [
    "gemini:Kore",
    "gemini:Aoede",
    "gemini:Leda",
    "gemini:Zephyr",
    "gemini:Puck",
    "gemini:Charon",
    "gemini:Fenrir",
    "gemini:Orus",
]

_KOKORO_DEFAULT_VOICES = [
    "af_heart",
    "af_bella",
    "af_sarah",
    "af_nicole",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
]

_tts_semaphore = threading.Semaphore(MAX_CONCURRENT_TTS)
_voices_lock = threading.Lock()
_loaded_voices = {}
_kokoro_instance = None


def _find_kokoro_paths():
    if KOKORO_MODEL_ENV:
        model_path = (BASE_DIR / KOKORO_MODEL_ENV).resolve()
    else:
        fp32 = MODELS_DIR / "kokoro-v1.0.onnx"
        int8 = MODELS_DIR / "kokoro-v1.0.int8.onnx"
        model_path = fp32 if fp32.is_file() else int8
    voices_path = MODELS_DIR / KOKORO_VOICES_ENV
    if not voices_path.is_file():
        voices_path = (BASE_DIR / KOKORO_VOICES_ENV).resolve()
    if model_path.is_file() and voices_path.is_file():
        return model_path, voices_path
    return None, None


def _kokoro_available():
    model_path, voices_path = _find_kokoro_paths()
    return Kokoro is not None and sf is not None and model_path is not None and voices_path is not None


def _get_kokoro():
    global _kokoro_instance
    with _voices_lock:
        if _kokoro_instance is not None:
            return _kokoro_instance
        if Kokoro is None or sf is None:
            raise RuntimeError("kokoro-onnx and soundfile are not installed")
        model_path, voices_path = _find_kokoro_paths()
        if not model_path or not voices_path:
            raise FileNotFoundError(
                f"Kokoro model files not found in {MODELS_DIR} "
                "(run scripts/download_kokoro.sh)"
            )
        _kokoro_instance = Kokoro(str(model_path), str(voices_path))
        return _kokoro_instance


def _list_piper_voices():
    if not MODELS_DIR.is_dir():
        return []
    return sorted(
        p.stem for p in MODELS_DIR.glob("*.onnx")
        if p.is_file() and not p.name.startswith("kokoro-")
    )


def _list_kokoro_voices():
    if not _kokoro_available():
        return []
    if _kokoro_instance is not None:
        try:
            return sorted(_kokoro_instance.get_voices())
        except Exception:
            pass
    return list(_KOKORO_DEFAULT_VOICES)


def _list_gemini_voices():
    return list(_GEMINI_VOICES) if GEMINI_API_KEY else []


def _is_gemini_voice(voice_name):
    return voice_name.startswith("gemini:")


def _synthesize_gemini_wav_bytes(text, voice_name):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")
    gemini_voice = voice_name.split(":", 1)[1].strip() or "Kore"
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_TTS_MODEL}:generateContent"
    )
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": gemini_voice,
                    }
                }
            },
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_detail = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Gemini TTS HTTP {e.code}: {err_detail}") from e

    candidates = body.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    inline = next((p.get("inlineData") for p in parts if p.get("inlineData")), None)
    if not inline or not inline.get("data"):
        raise RuntimeError("Gemini TTS returned no audio data")

    raw_bytes = base64.b64decode(inline["data"])
    mime = (inline.get("mimeType") or "").lower()
    if "wav" in mime:
        return raw_bytes

    # Wrap raw 24kHz 16-bit mono PCM in a WAV header
    sample_rate = 24000
    if "rate=" in mime:
        try:
            sample_rate = int(mime.split("rate=", 1)[1].split(";", 1)[0].strip())
        except ValueError:
            pass
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(raw_bytes)
    buf.seek(0)
    return buf.getvalue()


def _list_available_voices():
    return _list_gemini_voices() + _list_kokoro_voices() + _list_piper_voices()


def _is_kokoro_voice(voice_name):
    if not _kokoro_available():
        return False
    if voice_name in _list_kokoro_voices():
        return True
    # Common Kokoro voice naming: <lang><gender>_<name>, e.g. af_heart, am_michael
    return len(voice_name) > 3 and voice_name[2] == "_" and not (MODELS_DIR / f"{voice_name}.onnx").is_file()


def _kokoro_lang_for_voice(voice_name):
    if voice_name.startswith(("bf_", "bm_")):
        return "en-gb"
    return "en-us"


def _get_piper_voice(voice_name):
    if PiperVoice is None:
        raise RuntimeError("piper-tts is not installed")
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
    name = (voice_name or DEFAULT_VOICE).strip()
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError("Invalid voice name")

    if _is_gemini_voice(name):
        return _synthesize_gemini_wav_bytes(text, name)

    clamped_speed = max(0.5, min(2.0, float(speed or 1.0)))

    if _is_kokoro_voice(name):
        kokoro = _get_kokoro()
        lang = _kokoro_lang_for_voice(name)
        with _tts_semaphore:
            samples, sample_rate = kokoro.create(
                text,
                voice=name,
                speed=clamped_speed,
                lang=lang,
            )
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV")
        buf.seek(0)
        return buf.getvalue()

    voice = _get_piper_voice(name)
    length_scale = 1.0 / clamped_speed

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
        if _is_gemini_voice(DEFAULT_VOICE):
            pass
        elif _is_kokoro_voice(DEFAULT_VOICE):
            _get_kokoro()
        elif (MODELS_DIR / f"{DEFAULT_VOICE}.onnx").is_file():
            _get_piper_voice(DEFAULT_VOICE)
    except Exception as e:
        print(f"[EchoTTS] Warning: failed to preload '{DEFAULT_VOICE}': {e}")

    @app.route("/", methods=["GET"])
    def index():
        return send_from_directory(str(BASE_DIR / "static"), "index.html")

    @app.route("/health", methods=["GET"])
    def health():
        available = _list_available_voices()
        loaded = sorted(_loaded_voices.keys())
        if _kokoro_instance is not None:
            loaded = ["kokoro"] + loaded
        return jsonify({
            "status": "ok",
            "service": "EchoTTS",
            "gemini_available": bool(GEMINI_API_KEY),
            "gemini_model": GEMINI_TTS_MODEL if GEMINI_API_KEY else None,
            "kokoro_available": _kokoro_available(),
            "default_voice": DEFAULT_VOICE,
            "loaded_voices": loaded,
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
