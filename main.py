import asyncio
import io
import os
import secrets
import time
import wave
from contextlib import asynccontextmanager

import edge_tts
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

@asynccontextmanager
async def lifespan(_app):
    spawn(warm_tts("startup"))  # chạy thử TTS một lần ngay khi máy chủ bật, để lần gọi thật không bị nguội
    yield


app = FastAPI(title="Lili Vietnamese TTS & Voice", version="1.2.0", lifespan=lifespan)

TOKEN = os.getenv("TTS_API_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

VOICE_DEFAULT = "vi-VN-NamMinhNeural"
CHAT_VOICE_DEFAULT = "vi-VN-HoaiMyNeural"
ALLOWED_VOICES = {"vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural"}
GEMINI_MODEL = "gemini-3.5-flash-lite"

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
audio_lock = asyncio.Lock()

FIRST_SENTENCE_MIN = 40   # câu đầu tối thiểu bao nhiêu ký tự (nhỏ hơn thì có tiếng sớm hơn)
WARM_IDLE_S = 180         # im lặng quá bấy nhiêu giây thì /health làm nóng lại đường TTS

_last_tts = 0.0           # lần cuối đường TTS được dùng (hoặc làm nóng)
_warming = False
_bg_tasks = set()


def spawn(coro):
    """Chạy nền, giữ tham chiếu để tác vụ không bị dọn mất."""
    task = asyncio.create_task(coro)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    return task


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
    """Tách câu đầu (khoảng 40-250 ký tự) để có tiếng sớm; phần còn lại đọc một lượt."""
    for i in range(FIRST_SENTENCE_MIN, min(len(text) - 1, 250)):
        if text[i] in ".!?\n" and text[i + 1].isspace():
            rest = text[i + 1:].strip()
            if rest:
                return [text[: i + 1], rest]
    return [text]


async def stream_tts_pcm(text: str, voice: str, label: str = "TTS"):
    t0 = time.monotonic()
    tm = {}  # các mốc thời gian, in ra log của Render để biết chậm ở bước nào
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-probesize", "1024", "-analyzeduration", "0",
        "-f", "mp3", "-i", "pipe:0",
        "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
        "-flush_packets", "1", "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    tm["spawn"] = time.monotonic() - t0
    queue = asyncio.Queue()  # edge-tts không bị chặn bởi tốc độ phát của ESP32

    async def feed():
        try:
            for part in split_first_sentence(text):
                for attempt in range(3):
                    got_audio = False
                    try:
                        async for event in edge_tts.Communicate(part, voice).stream():
                            if event["type"] == "audio":
                                got_audio = True
                                tm.setdefault("edge_first", time.monotonic() - t0)
                                process.stdin.write(event["data"])
                                await process.stdin.drain()
                        break
                    except Exception as exc:
                        print(f"edge-tts attempt {attempt + 1}: {str(exc)[:80]}", flush=True)
                        # đã có tiếng thì không đọc lại, tránh lặp câu
                        if got_audio or attempt == 2:
                            raise
                        await asyncio.sleep(0.7 * (attempt + 1))
        finally:
            process.stdin.close()

    async def drain():
        try:
            while chunk := await process.stdout.read(4096):
                queue.put_nowait(chunk)
        finally:
            queue.put_nowait(None)

    feeder = asyncio.create_task(feed())
    drainer = asyncio.create_task(drain())
    try:
        sent = False
        total = 0
        while (chunk := await queue.get()) is not None:
            if not sent:
                sent = True
                tm["first_pcm"] = time.monotonic() - t0
                print(f"[{label}] chars={len(text)} spawn={tm.get('spawn', 0):.2f}s "
                      f"edge_first={tm.get('edge_first', 0):.2f}s first_pcm={tm['first_pcm']:.2f}s", flush=True)
            total += len(chunk)
            yield chunk
        await feeder  # lỗi edge-tts thì báo lỗi, không giả vờ đã xong
        if not sent:
            raise RuntimeError("No audio data received from TTS")
        print(f"[{label}] done total={time.monotonic() - t0:.2f}s pcm={total / 32000:.1f}s of audio", flush=True)
    finally:
        feeder.cancel()
        drainer.cancel()
        if process.returncode is None:
            process.kill()
        await process.wait()


async def warm_tts(reason: str):
    """Đọc thử một câu rất ngắn rồi bỏ âm thanh: làm nóng ffmpeg, kết nối mạng, thư viện."""
    global _warming, _last_tts
    if _warming:
        return
    _warming = True
    t0 = time.monotonic()
    try:
        async for _ in stream_tts_pcm("Xin chào", VOICE_DEFAULT, label="WARM"):
            pass
        print(f"[WARM] {reason} xong sau {time.monotonic() - t0:.2f}s", flush=True)
    except Exception as exc:
        print(f"[WARM] {reason} lỗi: {str(exc)[:80]}", flush=True)
    finally:
        _warming = False
        _last_tts = time.monotonic()


@app.get("/health")
async def health():
    # Lili gọi /health lúc bắt đầu ghi âm. Nếu đường TTS đã nguội thì làm nóng trong lúc bạn đang nói.
    if _last_tts == 0.0 or time.monotonic() - _last_tts > WARM_IDLE_S:
        spawn(warm_tts("health"))
    return {"ok": True, "service": "lili-tts"}


@app.post("/tts")
async def tts(req: TTSRequest, x_tts_token: str = Header(default="")):
    global _last_tts
    verify_token(x_tts_token)
    _last_tts = time.monotonic()

    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")
    if req.voice not in ALLOWED_VOICES:
        raise HTTPException(status_code=400, detail="Unsupported voice")

    # Gửi PCM ngay trong lúc edge-tts đang tạo, không đợi xong cả câu trả lời
    stream = stream_tts_pcm(text, req.voice)
    try:
        # Chờ mẩu đầu tiên rồi mới trả 200, để lỗi TTS vẫn thành 502/504
        first = await asyncio.wait_for(anext(stream), timeout=20)
    except asyncio.TimeoutError:
        await stream.aclose()
        raise HTTPException(status_code=504, detail="TTS timeout")
    except StopAsyncIteration:
        raise HTTPException(status_code=502, detail="TTS failed: no audio")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TTS failed: {str(exc)[:200]}")

    async def body():
        try:
            yield first
            async for pcm in stream:
                yield pcm
        finally:
            await stream.aclose()

    return StreamingResponse(
        body(),
        media_type="application/octet-stream",
        headers={
            "X-Audio-Format": "pcm_s16le",
            "X-Sample-Rate": "16000",
            "X-Channels": "1",
            "Cache-Control": "no-cache, no-transform",
        },
    )


@app.post("/chat")
async def chat(
    audio: UploadFile = File(...),
    x_tts_token: str = Header(default=""),
    x_sample_rate: int = Header(default=16000),
):
    verify_token(x_tts_token)

    raw_pcm = await audio.read()
    if len(raw_pcm) < 1600:
        raise HTTPException(status_code=400, detail="Audio too short")

    sample_rate = x_sample_rate if x_sample_rate in (8000, 16000, 24000, 48000) else 16000
    wav_bytes = pcm16_mono_to_wav(raw_pcm, sample_rate=sample_rate)

    try:
        reply_text = await ask_gemini_from_wav(wav_bytes)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini failed: {str(exc)[:200]}")

    async def generate_pcm():
        async with audio_lock:
            process = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "mp3",
                "-i", "pipe:0",
                "-f", "s16le",
                "-acodec", "pcm_s16le",
                "-ac", "1",
                "-ar", "16000",
                "pipe:1",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )

            async def feed_mp3():
                try:
                    communicate = edge_tts.Communicate(reply_text, CHAT_VOICE_DEFAULT)
                    async for event in communicate.stream():
                        if event["type"] == "audio" and event["data"]:
                            process.stdin.write(event["data"])
                            await process.stdin.drain()
                finally:
                    if process.stdin:
                        process.stdin.close()

            producer = asyncio.create_task(feed_mp3())
            try:
                while True:
                    pcm_chunk = await process.stdout.read(4096)
                    if not pcm_chunk:
                        break
                    yield pcm_chunk
                await producer
                await process.wait()
            finally:
                if not producer.done():
                    producer.cancel()
                if process.returncode is None:
                    process.kill()
                    await process.wait()

    return StreamingResponse(
        generate_pcm(),
        media_type="application/octet-stream",
        headers={
            "X-Audio-Format": "pcm_s16le",
            "X-Sample-Rate": "16000",
            "X-Channels": "1",
            "Cache-Control": "no-cache",
        },
    )
