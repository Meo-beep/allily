import asyncio
import io
import os
import secrets
import unicodedata
import wave

import edge_tts
import httpx
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Lili Vietnamese TTS & Voice", version="1.1.0")

TOKEN = os.getenv("TTS_API_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

VOICE_DEFAULT = "vi-VN-NamMinhNeural"
CHAT_VOICE_DEFAULT = "vi-VN-HoaiMyNeural"
ALLOWED_VOICES = {"vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural"}
GEMINI_MODEL = "gemini-3.5-flash-lite"

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
audio_lock = asyncio.Lock()


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = Field(default=VOICE_DEFAULT, max_length=80)


def verify_token(x_tts_token: str) -> None:
    if not TOKEN:
        raise HTTPException(status_code=503, detail="TTS_API_TOKEN is not configured")
    if not secrets.compare_digest(x_tts_token, TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")


def pcm16_mono_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


async def ask_gemini_from_wav(wav_bytes: bytes) -> str:
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    def _call_gemini() -> str:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                "Nghe đoạn ghi âm của người dùng và trả lời tự nhiên bằng tiếng Việt. "
                "Trả lời ngắn gọn, rõ ràng, thân thiện như trợ lý tên là Lili. "
                "Không dùng markdown, dấu sao, ký tự đặc biệt hay emoji vì văn bản sẽ được đọc thành tiếng.",
            ],
        )
        return (resp.text or "").strip()

    reply_text = await asyncio.to_thread(_call_gemini)
    return reply_text or "Mình chưa nghe rõ, bạn nói lại giúp mình nhé."


def split_first_sentence(text: str) -> list[str]:
    """Tách câu đầu (khoảng 60-250 ký tự) để có tiếng sớm; phần còn lại đọc một lượt."""
    for i in range(60, min(len(text) - 1, 250)):
        if text[i] in ".!?\n" and text[i + 1].isspace():
            rest = text[i + 1:].strip()
            if rest:
                return [text[: i + 1], rest]
    return [text]


# Edge-TTS: serialize all requests and retry rate limits with exponential backoff.
MAX_EDGE_ATTEMPTS = 5
FIRST_AUDIO_TIMEOUT = 8.0
EDGE_RETRY_BASE = 1.5
EDGE_RETRY_MAX = 12.0
edge_tts_lock = asyncio.Lock()


def is_rate_limited(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg or "rate limit" in msg


async def stream_tts_pcm(text: str, voice: str):
