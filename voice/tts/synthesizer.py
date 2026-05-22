"""
voice/tts/synthesizer.py — Text-to-Speech

Provider options (set TTS_PROVIDER in .env):
  "gtts"       → Google Translate TTS (FREE, no key, Hindi+Tamil support)
  "openai"     → OpenAI TTS ($0.015/1k chars)
  "elevenlabs" → ElevenLabs (10k chars/month free, best quality)

All providers: synthesize(text, language) → bytes (WAV/MP3 audio)
"""
from __future__ import annotations
import io
import time
from typing import Optional
from config import settings


class TTSResult:
    def __init__(self, audio_bytes: bytes, format: str = "mp3", duration_ms: float = 0.0):
        self.audio_bytes = audio_bytes
        self.format = format
        self.duration_ms = duration_ms


# Language code mappings
GTTS_LANG_MAP = {
    "en": "en",
    "hi": "hi",    # Hindi
    "ta": "ta",    # Tamil
}

OPENAI_VOICE_MAP = {
    "en": "nova",
    "hi": "nova",  # OpenAI doesn't have dedicated Hindi/Tamil voices yet
    "ta": "nova",
}


class GttsTTS:
    """
    Google Text-to-Speech via gTTS library.
    COMPLETELY FREE — no API key.
    Supports Hindi and Tamil natively.
    Latency: ~200ms (network call to Google).
    """

    async def synthesize(self, text: str, language: str = "en") -> TTSResult:
        import asyncio

        def _sync():
            t0 = time.perf_counter()
            from gtts import gTTS
            lang_code = GTTS_LANG_MAP.get(language, "en")
            tts = gTTS(text=text, lang=lang_code, slow=False)
            buffer = io.BytesIO()
            tts.write_to_fp(buffer)
            duration_ms = (time.perf_counter() - t0) * 1000
            return TTSResult(
                audio_bytes=buffer.getvalue(),
                format="mp3",
                duration_ms=duration_ms,
            )

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync)

    async def synthesize_stream(self, text_chunks, language: str = "en"):
        """
        Low-latency streaming: synthesize as soon as we have a sentence.
        text_chunks is an async generator yielding text.
        """
        sentence_buffer = ""
        async for chunk in text_chunks:
            sentence_buffer += chunk
            # Yield audio when we have a complete sentence
            if any(sentence_buffer.endswith(p) for p in [".", "?", "!", "।", "."]):
                if sentence_buffer.strip():
                    result = await self.synthesize(sentence_buffer.strip(), language)
                    yield result
                    sentence_buffer = ""

        # Flush any remaining text
        if sentence_buffer.strip():
            result = await self.synthesize(sentence_buffer.strip(), language)
            yield result


class OpenAITTS:
    """Uses OpenAI TTS-1 model. Requires OPENAI_API_KEY."""

    def __init__(self):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def synthesize(self, text: str, language: str = "en") -> TTSResult:
        t0 = time.perf_counter()
        voice = OPENAI_VOICE_MAP.get(language, "nova")

        response = await self.client.audio.speech.create(
            model="tts-1",      # tts-1-hd for higher quality (slower)
            voice=voice,
            input=text,
            response_format="mp3",
        )
        duration_ms = (time.perf_counter() - t0) * 1000
        return TTSResult(
            audio_bytes=response.content,
            format="mp3",
            duration_ms=duration_ms,
        )

    async def synthesize_stream(self, text_chunks, language: str = "en"):
        sentence_buffer = ""
        async for chunk in text_chunks:
            sentence_buffer += chunk
            if any(sentence_buffer.endswith(p) for p in [".", "?", "!", "।"]):
                if sentence_buffer.strip():
                    yield await self.synthesize(sentence_buffer.strip(), language)
                    sentence_buffer = ""
        if sentence_buffer.strip():
            yield await self.synthesize(sentence_buffer.strip(), language)


class ElevenLabsTTS:
    """
    ElevenLabs TTS — best voice quality.
    Free tier: 10,000 chars/month.
    Requires ELEVENLABS_API_KEY.
    """

    VOICE_IDS = {
        "en": "21m00Tcm4TlvDq8ikWAM",   # Rachel
        "hi": "21m00Tcm4TlvDq8ikWAM",   # Use same for demo; ElevenLabs has Hindi voices
        "ta": "21m00Tcm4TlvDq8ikWAM",
    }

    def __init__(self):
        if not settings.elevenlabs_api_key:
            raise RuntimeError("ELEVENLABS_API_KEY not set.")
        self.api_key = settings.elevenlabs_api_key

    async def synthesize(self, text: str, language: str = "en") -> TTSResult:
        import httpx
        t0 = time.perf_counter()
        voice_id = self.VOICE_IDS.get(language, self.VOICE_IDS["en"])

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream",
                headers={
                    "xi-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "model_id": "eleven_multilingual_v2",
                    "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            audio_bytes = resp.content

        return TTSResult(
            audio_bytes=audio_bytes,
            format="mp3",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    async def synthesize_stream(self, text_chunks, language: str = "en"):
        sentence_buffer = ""
        async for chunk in text_chunks:
            sentence_buffer += chunk
            if any(sentence_buffer.endswith(p) for p in [".", "?", "!", "।"]):
                if sentence_buffer.strip():
                    yield await self.synthesize(sentence_buffer.strip(), language)
                    sentence_buffer = ""
        if sentence_buffer.strip():
            yield await self.synthesize(sentence_buffer.strip(), language)


def get_tts_provider():
    """Factory: return the right TTS provider based on settings."""
    provider = settings.tts_provider.lower()
    if provider == "elevenlabs" and settings.elevenlabs_api_key:
        print("🔊 Using ElevenLabs TTS")
        return ElevenLabsTTS()
    elif provider == "openai" and settings.has_openai:
        print("🔊 Using OpenAI TTS")
        return OpenAITTS()
    else:
        print("🔊 Using gTTS (free Google TTS)")
        return GttsTTS()
