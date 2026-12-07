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


MAX_EDGE_ATTEMPTS = 4
FIRST_AUDIO_TIMEOUT = 4.0  # edge-tts bình thường trả tiếng đầu trong 1-2 giây


async def stream_tts_pcm(text: str, voice: str):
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
    queue = asyncio.Queue()  # edge-tts không bị chặn bởi tốc độ phát của ESP32

    async def feed():
        try:
            for part in split_first_sentence(text):
                for attempt in range(MAX_EDGE_ATTEMPTS):
                    got_audio = False
                    stream = edge_tts.Communicate(part, voice).stream()
                    try:
                        # Chưa có tiếng đầu mà quá FIRST_AUDIO_TIMEOUT giây thì bỏ, thử lại ngay
                        while True:
                            try:
                                event = await asyncio.wait_for(
                                    stream.__anext__(),
                                    timeout=None if got_audio else FIRST_AUDIO_TIMEOUT,
                                )
                            except StopAsyncIteration:
                                break
                            if event["type"] == "audio":
                                got_audio = True
                                process.stdin.write(event["data"])
                                await process.stdin.drain()
                        if not got_audio:
                            raise RuntimeError("No audio was received.")
                        break
                    except Exception as exc:
                        print(f"edge-tts attempt {attempt + 1}: {type(exc).__name__} {str(exc)[:80]}", flush=True)
                        # đã có tiếng thì không đọc lại, tránh lặp câu
                        if got_audio or attempt == MAX_EDGE_ATTEMPTS - 1:
                            raise
                        # 429: Microsoft đang giới hạn tốc độ, chờ lâu hơn mới thử lại
                        rate_limited = "429" in str(exc)
                        await asyncio.sleep(0.6 * (attempt + 1) if rate_limited else 0.15)
                    finally:
                        try:
                            await stream.aclose()
                        except Exception:
                            pass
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
        while (chunk := await queue.get()) is not None:
            sent = True
            yield chunk
        await feeder  # lỗi edge-tts thì báo lỗi, không giả vờ đã xong
        if not sent:
            raise RuntimeError("No audio data received from TTS")
    finally:
        feeder.cancel()
        drainer.cancel()
        if process.returncode is None:
            process.kill()
        await process.wait()


def strip_accents(text: str) -> str:
    text = text.lower().replace("đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)


@app.post("/search")
async def search(req: SearchRequest, x_tts_token: str = Header(default="")):
    """Tra cứu web cho Lili qua Tavily, trả về đoạn chữ ngắn để Gemini dựa vào trả lời."""
    verify_token(x_tts_token)
    if not TAVILY_API_KEY:
        raise HTTPException(status_code=503, detail="TAVILY_API_KEY is not configured")
    q = strip_accents(req.query)  # câu không dấu hay có dấu đều nhận ra
    if any(w in q for w in ("ty gia", "chung khoan", "bitcoin", "usd", "vn-index", "vnindex")):
        topic = "finance"
    elif any(w in q for w in ("tin tuc", "thoi su", "moi nhat", "vua xay ra", "hom nay co tin")):
        topic = "news"
    else:
        topic = "general"
    body = {
        "query": req.query,
        "search_depth": "basic",
        "max_results": 4,
        "include_answer": "basic",
        "topic": topic,
    }
    if topic == "news":
        body["time_range"] = "week"
    elif topic == "general":
        body["country"] = "vietnam"  # ưu tiên nguồn Việt Nam (giá vàng, xăng, tin trong nước)
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            headers = {"Authorization": f"Bearer {TAVILY_API_KEY}"}
            resp = await client.post("https://api.tavily.com/search", json=body, headers=headers)
            if resp.status_code in (400, 422) and "country" in body:
                body.pop("country")  # giá trị quốc gia không được nhận thì tìm lại không lọc
                resp = await client.post("https://api.tavily.com/search", json=body, headers=headers)
    except Exception as exc:
        print(f"search error: {type(exc).__name__} {str(exc)[:80]}", flush=True)
        raise HTTPException(status_code=504, detail="Search timeout")
    if resp.status_code != 200:
        print(f"search HTTP {resp.status_code}: {resp.text[:120]}", flush=True)
        raise HTTPException(status_code=502, detail="Search failed")
    data = resp.json()
    parts = []
    if data.get("answer"):
        parts.append("Tóm tắt: " + str(data["answer"]).strip())
    for item in (data.get("results") or [])[:3]:
        title = str(item.get("title", "")).strip()
        content = str(item.get("content", "")).strip().replace("\n", " ")[:350]
        if content:
            parts.append(f"- {title}: {content}")
    text = "\n".join(parts)[:1800]
    print(f"search [{topic}] '{req.query[:60]}' -> {len(parts)} parts", flush=True)
    print(f"search result: {text[:300]!r}", flush=True)
    return {"text": text}


@app.get("/health")
def health():
    return {"ok": True, "service": "lili-tts"}


@app.post("/tts")
async def tts(req: TTSRequest, x_tts_token: str = Header(default="")):
    verify_token(x_tts_token)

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
