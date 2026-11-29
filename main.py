import os
import io
import asyncio
import subprocess

import edge_tts
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import Response

app = FastAPI(title="Lili Vietnamese TTS", version="1.0.0")
TOKEN = os.getenv("TTS_API_TOKEN", "")
VOICE_DEFAULT = "vi-VN-NamMinhNeural"

class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    voice: str = Field(default=VOICE_DEFAULT, max_length=80)

@app.get("/health")
def health():
    return {"ok": True, "service": "lili-tts"}


@app.post("/tts")
async def tts(req: TTSRequest, x_tts_token: str = Header(default="")):
    if not TOKEN:
        raise HTTPException(status_code=503, detail="TTS_API_TOKEN is not configured")
    if x_tts_token != TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")
    if req.voice not in ("vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural"):
        raise HTTPException(status_code=400, detail="Unsupported voice")
    try:
        communicate = edge_tts.Communicate(text, req.voice)
        mp3_buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buf.write(chunk["data"])
        mp3_bytes = mp3_buf.getvalue()
        if not mp3_bytes:
            raise RuntimeError("No audio data received from TTS")
        # Convert MP3 to raw PCM: signed 16-bit, mono, 16 kHz for ESP32 I2S.
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
            input=mp3_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore") or "ffmpeg conversion failed")
        return Response(content=proc.stdout, media_type="application/octet-stream",
                      headers={"X-Audio-Format": "pcm_s16le", "X-Sample-Rate": "16000", "X-Channels": "1"})
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="TTS timeout")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Audio conversion timeout")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TTS failed: {str(exc)[:200]}")
