# Lili Vietnamese TTS (Render)

A small FastAPI service that accepts Vietnamese text and returns raw PCM audio for ESP32 playback.

## Endpoints
- `GET /health` — health check
- `POST /tts` — authenticated TTS request

## Deploy
1. Push these files to a GitHub repository.
2. On Render, create a **Web Service** and connect the repository.
3. Select **Docker** runtime.
4. Add environment variable `TTS_API_TOKEN` with a long random secret.
5. Deploy.

## Test
`POST https://YOUR-SERVICE.onrender.com/tts` with headers:
`Content-Type: application/json` and `X-TTS-Token: YOUR_TOKEN`

JSON body:
```json
{"text":"Xin chào, mình là Lili.","voice":"vi-VN-NamMinhNeural"}
```
The response body is raw PCM: signed 16-bit little-endian, mono, 16 kHz.
Supported voices: `vi-VN-NamMinhNeural`, `vi-VN-HoaiMyNeural`.
