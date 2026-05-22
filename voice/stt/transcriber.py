"""
voice/stt/transcriber.py — Speech-to-Text

Provider options (set STT_PROVIDER in .env):
  "local"   → faster-whisper (runs on your CPU, no API key)
  "openai"  → OpenAI Whisper API ($0.006/min)
  "deepgram"→ Deepgram Nova-2 (best for Hindi/Tamil, free 200hr/month)

All providers return the same dict: {text, language, confidence, duration_ms}
"""
from __future__ import annotations
import time
import io
from typing import Optional
from config import settings


class TranscriptionResult:
    def __init__(self, text: str, language: str = "en",
                 confidence: float = 1.0, duration_ms: float = 0.0):
        self.text = text.strip()
        self.language = language
        self.confidence = confidence
        self.duration_ms = duration_ms

    def __repr__(self):
        return f"TranscriptionResult(text={self.text!r}, lang={self.language}, {self.duration_ms:.0f}ms)"


class LocalWhisperSTT:
    """
    Uses faster-whisper (open-source, runs locally).
    First run downloads the model (~150MB for 'base').
    Good enough for demos. For production use Deepgram.
    """
    _model = None

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            print(f"⬇️  Loading Whisper '{settings.whisper_model_size}' model (first run only)...")
            self._model = WhisperModel(
                settings.whisper_model_size,
                device="cpu",
                compute_type="int8",  # fastest on CPU
            )
            print("✅ Whisper model loaded.")
        return self._model

    async def transcribe(self, audio_bytes: bytes, language_hint: Optional[str] = None) -> TranscriptionResult:
        import asyncio
        import functools

        def _sync_transcribe():
            t0 = time.perf_counter()
            model = self._load_model()
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                tmp_path = f.name

            try:
                segments, info = model.transcribe(
                    tmp_path,
                    language=language_hint,   # None = auto-detect
                    vad_filter=True,          # remove silence
                    beam_size=1,              # faster (less accurate) for low latency
                )
                text = " ".join(s.text for s in segments)
                duration_ms = (time.perf_counter() - t0) * 1000
                return TranscriptionResult(
                    text=text,
                    language=info.language,
                    confidence=info.language_probability,
                    duration_ms=duration_ms,
                )
            finally:
                os.unlink(tmp_path)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_transcribe)


class OpenAIWhisperSTT:
    """Uses OpenAI Whisper API. Requires OPENAI_API_KEY."""
    def __init__(self):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def transcribe(self, audio_bytes: bytes, language_hint: Optional[str] = None) -> TranscriptionResult:
        t0 = time.perf_counter()
        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = "audio.wav"

        response = await self.client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language=language_hint,
            response_format="verbose_json",
        )
        duration_ms = (time.perf_counter() - t0) * 1000

        return TranscriptionResult(
            text=response.text,
            language=getattr(response, "language", "en"),
            duration_ms=duration_ms,
        )


class DeepgramSTT:
    """
    Uses Deepgram Nova-2 — best latency for streaming (30–60ms TTFT).
    Free tier: 200 hours/month. Requires DEEPGRAM_API_KEY.
    """
    def __init__(self):
        if not settings.deepgram_api_key:
            raise RuntimeError("DEEPGRAM_API_KEY not set in .env")
        self.api_key = settings.deepgram_api_key

    async def transcribe(self, audio_bytes: bytes, language_hint: Optional[str] = None) -> TranscriptionResult:
        import httpx
        t0 = time.perf_counter()

        lang_param = language_hint or "multi"  # Deepgram multi = auto-detect
        url = f"https://api.deepgram.com/v1/listen?model=nova-2&language={lang_param}&punctuate=true"

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url,
                headers={
                    "Authorization": f"Token {self.api_key}",
                    "Content-Type": "audio/wav",
                },
                content=audio_bytes,
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()

        duration_ms = (time.perf_counter() - t0) * 1000
        transcript = (
            data.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
            .get("transcript", "")
        )
        confidence = (
            data.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
            .get("confidence", 1.0)
        )
        return TranscriptionResult(
            text=transcript,
            language=language_hint or "en",
            confidence=confidence,
            duration_ms=duration_ms,
        )


def get_stt_provider():
    """Factory: return the right STT provider based on settings."""
    provider = settings.stt_provider.lower()
    if provider == "deepgram" and settings.deepgram_api_key:
        print("🎙️  Using Deepgram STT")
        return DeepgramSTT()
    elif provider == "openai" and settings.has_openai:
        print("🎙️  Using OpenAI Whisper API")
        return OpenAIWhisperSTT()
    else:
        print("🎙️  Using local faster-whisper (CPU)")
        return LocalWhisperSTT()
