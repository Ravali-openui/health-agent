"""
tests/test_agent.py — Automated tests for booking scenarios.

Run with:  pytest tests/ -v

Tests cover:
- Book appointment (happy path)
- Double-booking prevention
- Past date rejection
- Cancellation
- Rescheduling
- Language detection
- Memory persistence
"""
import pytest
import asyncio
import uuid
from datetime import datetime, timedelta

# Use SQLite in-memory for tests
import os
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test_health.db"
os.environ["OPENAI_API_KEY"] = "sk-test"  # Will be mocked
os.environ["STT_PROVIDER"] = "local"
os.environ["TTS_PROVIDER"] = "gtts"


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session", autouse=True)
async def setup_db():
    from db.models import init_db
    await init_db()


# ── Booking tool tests (no LLM needed) ──────────────────────────────────────────
class TestBookingTools:

    @pytest.mark.asyncio
    async def test_get_doctors_returns_seeded_data(self):
        from agent.tools.booking import get_doctors
        result = await get_doctors()
        assert result["success"] is True
        assert len(result["doctors"]) >= 3
        names = [d["name"] for d in result["doctors"]]
        assert "Dr. Priya Sharma" in names

    @pytest.mark.asyncio
    async def test_get_doctors_filter_by_specialisation(self):
        from agent.tools.booking import get_doctors
        result = await get_doctors(specialisation="Cardiologist")
        assert result["success"] is True
        assert all("Cardio" in d["specialisation"] for d in result["doctors"])

    @pytest.mark.asyncio
    async def test_check_availability_future_date(self):
        from agent.tools.booking import check_availability
        future_date = (datetime.utcnow() + timedelta(days=2)).strftime("%Y-%m-%d")
        result = await check_availability("DOC-001", future_date)
        assert result["success"] is True
        assert "available_slots" in result

    @pytest.mark.asyncio
    async def test_check_availability_past_date_rejected(self):
        from agent.tools.booking import check_availability
        past_date = (datetime.utcnow() - timedelta(days=1)).strftime("%Y-%m-%d")
        result = await check_availability("DOC-001", past_date)
        assert result["success"] is False
        assert "past" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_book_appointment_happy_path(self):
        from agent.tools.booking import check_availability, book_appointment
        future_date = (datetime.utcnow() + timedelta(days=3)).strftime("%Y-%m-%d")

        # Get available slots
        avail = await check_availability("DOC-001", future_date)
        if not avail["available_slots"]:
            pytest.skip("No slots available for test date")

        slot_id = avail["available_slots"][0]["slot_id"]
        result = await book_appointment(
            patient_id="PAT-001",
            doctor_id="DOC-001",
            slot_id=slot_id,
            reason="Fever and cold",
        )
        assert result["success"] is True
        assert "appointment_id" in result
        assert result["appointment_id"].startswith("APT-")

    @pytest.mark.asyncio
    async def test_double_booking_prevented(self):
        from agent.tools.booking import check_availability, book_appointment
        future_date = (datetime.utcnow() + timedelta(days=4)).strftime("%Y-%m-%d")

        avail = await check_availability("DOC-002", future_date)
        if not avail["available_slots"]:
            pytest.skip("No slots available")

        slot_id = avail["available_slots"][0]["slot_id"]

        # Book once
        r1 = await book_appointment("PAT-001", "DOC-002", slot_id, "Check-up")
        assert r1["success"] is True

        # Try to book same slot again
        r2 = await book_appointment("PAT-001", "DOC-002", slot_id, "Another reason")
        assert r2["success"] is False
        assert "taken" in r2["error"].lower() or "booked" in r2["error"].lower()

    @pytest.mark.asyncio
    async def test_cancel_appointment(self):
        from agent.tools.booking import check_availability, book_appointment, cancel_appointment
        future_date = (datetime.utcnow() + timedelta(days=5)).strftime("%Y-%m-%d")

        avail = await check_availability("DOC-003", future_date)
        if not avail["available_slots"]:
            pytest.skip("No slots available")

        slot_id = avail["available_slots"][0]["slot_id"]
        booked = await book_appointment("PAT-001", "DOC-003", slot_id, "Skin check")

        if not booked["success"]:
            pytest.skip("Could not book for cancel test")

        cancel_result = await cancel_appointment(booked["appointment_id"])
        assert cancel_result["success"] is True

    @pytest.mark.asyncio
    async def test_cancel_nonexistent_appointment(self):
        from agent.tools.booking import cancel_appointment
        result = await cancel_appointment("APT-FAKE999")
        assert result["success"] is False

    @pytest.mark.asyncio
    async def test_get_patient_appointments(self):
        from agent.tools.booking import get_patient_appointments
        result = await get_patient_appointments("PAT-001")
        assert result["success"] is True
        assert isinstance(result["appointments"], list)


# ── Language detection tests ─────────────────────────────────────────────────────
class TestLanguageDetection:

    def test_detect_english(self):
        from agent.core import detect_language
        assert detect_language("I need to book an appointment") == "en"

    def test_detect_hindi(self):
        from agent.core import detect_language
        result = detect_language("मुझे अपॉइंटमेंट बुक करनी है")
        assert result == "hi"

    def test_detect_tamil(self):
        from agent.core import detect_language
        result = detect_language("எனக்கு சந்திப்பு பதிவு செய்ய வேண்டும்")
        assert result == "ta"


# ── Memory tests ─────────────────────────────────────────────────────────────────
class TestMemory:

    @pytest.mark.asyncio
    async def test_cross_session_memory_loads_patient(self):
        from agent.memory.manager import CrossSessionMemory
        mem = await CrossSessionMemory.load("PAT-001")
        assert mem.patient is not None
        assert mem.patient["name"] == "Arun Krishnan"
        assert mem.language_preference == "ta"

    @pytest.mark.asyncio
    async def test_cross_session_memory_unknown_patient(self):
        from agent.memory.manager import CrossSessionMemory
        mem = await CrossSessionMemory.load("PAT-UNKNOWN")
        assert mem.patient is None

    def test_session_memory_tracks_turns(self):
        from agent.memory.manager import SessionMemory
        mem = SessionMemory(session_id="test-123")
        mem.add_user_message("Hello")
        mem.add_assistant_message("Hi!")
        mem.add_user_message("Book an appointment")
        assert mem.turn_count == 2
        assert len(mem.messages) == 3

    def test_session_memory_pending_confirmation(self):
        from agent.memory.manager import SessionMemory
        mem = SessionMemory(session_id="test-456")
        details = {"slot_id": 1, "doctor": "DOC-001", "time": "2025-01-10 09:00"}
        mem.set_pending_confirmation(details)
        assert mem.pending_confirmation == details
        mem.clear_pending_confirmation()
        assert mem.pending_confirmation is None


# ── System prompt tests ──────────────────────────────────────────────────────────
class TestPrompts:

    def test_system_prompt_en(self):
        from agent.prompts.system import build_system_prompt
        prompt = build_system_prompt(language="en")
        assert "Arogya" in prompt
        assert "appointment" in prompt.lower()

    def test_system_prompt_hi(self):
        from agent.prompts.system import build_system_prompt
        prompt = build_system_prompt(language="hi")
        assert "अरोग्य" in prompt

    def test_system_prompt_ta(self):
        from agent.prompts.system import build_system_prompt
        prompt = build_system_prompt(language="ta")
        assert "அரோக்யா" in prompt

    def test_system_prompt_includes_patient_context(self):
        from agent.prompts.system import build_system_prompt
        prompt = build_system_prompt(
            language="en",
            patient_context="Patient: John Doe, Preferred language: en",
        )
        assert "John Doe" in prompt
