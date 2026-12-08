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
        first = await asyncio.wait_for(anext(stream), timeout=75)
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

    pcm_stream = stream_tts_pcm(reply_text, CHAT_VOICE_DEFAULT)
    try:
        first_pcm = await asyncio.wait_for(anext(pcm_stream), timeout=75)
    except asyncio.TimeoutError:
        await pcm_stream.aclose()
        raise HTTPException(status_code=504, detail="TTS timeout")
    except StopAsyncIteration:
        raise HTTPException(status_code=502, detail="TTS failed: no audio")
    except Exception as exc:
        await pcm_stream.aclose()
        raise HTTPException(status_code=502, detail=f"TTS failed: {str(exc)[:200]}")

    async def generate_pcm():
        try:
            yield first_pcm
            async for pcm_chunk in pcm_stream:
                yield pcm_chunk
        finally:
            await pcm_stream.aclose()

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
