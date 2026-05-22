"""
main.py — FastAPI application entry point.

Endpoints:
  GET  /            → Health check
  WS   /ws/call     → WebSocket voice call (send audio bytes, receive audio bytes)
  POST /api/call/text → Text-mode testing (send text, receive text — no audio)
  GET  /api/doctors → List doctors
  GET  /api/latency → Latency stats for submission
  POST /twilio/voice → Twilio webhook (if telephony enabled)
"""
import uuid
import json
import base64
import asyncio
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from db import init_db, get_db
from db.models import Patient
from agent.core import VoiceAgent, detect_language
from agent.memory.manager import (
    create_session, get_session, end_session,
    CrossSessionMemory
)
from agent.latency import LatencyTracker, load_latency_summary
from voice.stt.transcriber import get_stt_provider
from voice.tts.synthesizer import get_tts_provider


# ── App lifespan (startup / shutdown) ───────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting Voice Health Agent...")
    await init_db()
    app.state.agent = VoiceAgent()
    app.state.stt = get_stt_provider()
    app.state.tts = get_tts_provider()
    print(f"✅ App ready on http://{settings.app_host}:{settings.app_port}")
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title="Voice Health Agent",
    description="Real-time multilingual voice AI for clinical appointment booking",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "status": "running",
        "service": "Voice Health Agent",
        "supported_languages": settings.supported_languages_list,
        "stt_provider": settings.stt_provider,
        "tts_provider": settings.tts_provider,
    }


# ── WebSocket voice call ─────────────────────────────────────────────────────────
@app.websocket("/ws/call")
async def websocket_voice_call(ws: WebSocket):
    """
    Full voice call over WebSocket.

    Client sends:  JSON {"type": "audio", "data": "<base64 WAV>", "patient_id": "PAT-001"}
                   JSON {"type": "end"}
    Server sends:  JSON {"type": "transcript", "text": "...", "language": "en"}
                   JSON {"type": "response_text", "text": "..."}
                   JSON {"type": "audio", "data": "<base64 MP3>"}
                   JSON {"type": "latency", ...}
    """
    await ws.accept()
    session_id = str(uuid.uuid4())
    session = create_session(session_id)

    agent: VoiceAgent = ws.app.state.agent
    stt = ws.app.state.stt
    tts = ws.app.state.tts

    cross_session: Optional[CrossSessionMemory] = None

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)

            if msg.get("type") == "end":
                break

            if msg.get("type") == "audio":
                # --- Decode audio ---
                audio_bytes = base64.b64decode(msg["data"])
                patient_id = msg.get("patient_id")

                # Load cross-session memory once per call
                if patient_id and cross_session is None:
                    cross_session = await CrossSessionMemory.load(patient_id)
                    session.patient_id = patient_id
                    session.language = cross_session.language_preference

                # --- Track latency ---
                tracker = LatencyTracker(
                    session_id=session_id,
                    turn_number=session.turn_count + 1,
                    language=session.language,
                )

                # --- STT ---
                with tracker.measure("stt"):
                    transcript = await stt.transcribe(
                        audio_bytes,
                        language_hint=session.language if session.language != "en" else None,
                    )

                # Detect language from transcript
                detected_lang = detect_language(transcript.text)
                if detected_lang != session.language:
                    session.language = detected_lang
                    if patient_id:
                        await cross_session.save_language_preference(patient_id, detected_lang)

                await ws.send_text(json.dumps({
                    "type": "transcript",
                    "text": transcript.text,
                    "language": session.language,
                }))

                # --- LLM + TTS (streamed, interleaved) ---
                response_text_full = ""
                tts_tasks = []

                tracker.start_stage("llm_ttft")

                async def stream_llm_and_tts():
                    nonlocal response_text_full
                    sentence_buf = ""
                    first_tts_done = False

                    async for chunk in agent.respond(
                        user_text=transcript.text,
                        session=session,
                        cross_session=cross_session,
                        tracker=tracker,
                    ):
                        response_text_full += chunk
                        sentence_buf += chunk

                        # Stream first sentence to TTS as soon as it's complete
                        if any(sentence_buf.endswith(p) for p in [".", "?", "!", "।"]):
                            if sentence_buf.strip():
                                await ws.send_text(json.dumps({
                                    "type": "response_text",
                                    "text": sentence_buf.strip(),
                                    "partial": True,
                                }))
                                # TTS
                                with tracker.measure("tts"):
                                    tts_result = await tts.synthesize(
                                        sentence_buf.strip(), session.language
                                    )
                                await ws.send_text(json.dumps({
                                    "type": "audio",
                                    "data": base64.b64encode(tts_result.audio_bytes).decode(),
                                    "format": tts_result.format,
                                }))
                                if not first_tts_done:
                                    first_tts_done = True
                                sentence_buf = ""

                    # Flush remaining
                    if sentence_buf.strip():
                        await ws.send_text(json.dumps({
                            "type": "response_text",
                            "text": sentence_buf.strip(),
                            "partial": False,
                        }))
                        with tracker.measure("tts"):
                            tts_result = await tts.synthesize(sentence_buf.strip(), session.language)
                        await ws.send_text(json.dumps({
                            "type": "audio",
                            "data": base64.b64encode(tts_result.audio_bytes).decode(),
                            "format": tts_result.format,
                        }))

                await stream_llm_and_tts()

                # --- Log latency ---
                record = tracker.finish()
                tracker.log()

                await ws.send_text(json.dumps({
                    "type": "latency",
                    "stt_ms": round(record.stt_ms),
                    "llm_ms": round(record.llm_total_ms),
                    "tts_ms": round(record.tts_ms),
                    "total_ms": round(record.total_ms),
                    "under_target": record.under_target,
                    "tools_called": record.tools_called,
                }))

    except WebSocketDisconnect:
        pass
    finally:
        end_session(session_id)


# ── Text-mode API (for testing without audio) ────────────────────────────────────
class TextCallRequest(BaseModel):
    text: str
    patient_id: Optional[str] = "PAT-001"
    session_id: Optional[str] = None
    language: Optional[str] = None


@app.post("/api/call/text")
async def text_call(req: TextCallRequest):
    """
    Test the agent without audio. Send text, get text back.
    Great for testing booking logic and memory without needing a mic.
    """
    sid = req.session_id or str(uuid.uuid4())
    session = get_session(sid) or create_session(sid, req.patient_id)

    # Load cross-session memory
    cross_session = None
    if req.patient_id:
        cross_session = await CrossSessionMemory.load(req.patient_id)
        if req.language:
            session.language = req.language
        else:
            session.language = cross_session.language_preference

    detected_lang = detect_language(req.text)
    if detected_lang != "en":
        session.language = detected_lang

    tracker = LatencyTracker(session_id=sid, turn_number=session.turn_count + 1)
    tracker.start_stage("llm_ttft")

    response_parts = []
    async for chunk in app.state.agent.respond(
        user_text=req.text,
        session=session,
        cross_session=cross_session,
        tracker=tracker,
    ):
        response_parts.append(chunk)

    record = tracker.finish()
    tracker.log()

    return {
        "session_id": sid,
        "response": "".join(response_parts),
        "language": session.language,
        "latency": {
            "llm_ms": round(record.llm_total_ms),
            "total_ms": round(record.total_ms),
            "under_target": record.under_target,
        },
        "tools_called": record.tools_called,
        "tool_trace": session.tool_trace[-5:],  # last 5 tool calls
    }


# ── REST: doctors ────────────────────────────────────────────────────────────────
@app.get("/api/doctors")
async def list_doctors(specialisation: Optional[str] = None):
    from agent.tools.booking import get_doctors
    return await get_doctors(specialisation)


# ── REST: availability ───────────────────────────────────────────────────────────
@app.get("/api/availability")
async def check_availability(doctor_id: str, date: str):
    from agent.tools.booking import check_availability as _check
    return await _check(doctor_id, date)


# ── REST: latency stats (for submission) ─────────────────────────────────────────
@app.get("/api/latency")
async def latency_stats():
    return load_latency_summary()


# ── Twilio webhook (optional) ────────────────────────────────────────────────────
if not settings.skip_telephony:
    @app.post("/twilio/voice")
    async def twilio_voice():
        """
        Twilio calls this when someone dials your number.
        Returns TwiML that connects the call to our WebSocket.
        """
        from fastapi.responses import Response
        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="wss://{settings.app_host}:{settings.app_port}/ws/call" />
  </Connect>
</Response>"""
        return Response(content=twiml, media_type="text/xml")


# ── Run ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )
