"""
agent/memory/manager.py — Two-level memory system

LEVEL 1 — Session memory (in-RAM dict)
  Stores: current intent, pending confirmations, conversation history for this call.
  Cleared when the call ends.

LEVEL 2 — Cross-session memory (SQLite / Postgres + optional Redis)
  Stores: patient language preference, past appointments, prior interaction summary.
  Loaded at call start, saved at call end.

The LLM receives both levels merged into its system prompt.
"""
from __future__ import annotations
import json
from datetime import datetime
from typing import Optional
from sqlalchemy import select, desc
from db.models import AsyncSessionLocal, Patient, Appointment, ConversationSession


# ── Session memory (per-call, in RAM) ───────────────────────────────────────────
class SessionMemory:
    """
    Holds everything about the CURRENT call.
    One instance per active WebSocket / Twilio call.
    """

    def __init__(self, session_id: str, patient_id: Optional[str] = None):
        self.session_id = session_id
        self.patient_id = patient_id
        self.language = "en"
        self.turn_count = 0

        # Conversation history in OpenAI message format
        self.messages: list[dict] = []

        # What the agent is currently working on
        self.current_intent: Optional[str] = None   # "book" | "cancel" | "reschedule" | "info"
        self.pending_confirmation: Optional[dict] = None  # slot details awaiting "yes/no"

        # Slots collected so far this call
        self.collected_info: dict = {}

        # Tool call trace (for submission — reasoning must be visible)
        self.tool_trace: list[dict] = []

    def add_user_message(self, text: str):
        self.messages.append({"role": "user", "content": text})
        self.turn_count += 1

    def add_assistant_message(self, text: str):
        self.messages.append({"role": "assistant", "content": text})

    def add_tool_result(self, tool_name: str, result: dict):
        self.tool_trace.append({
            "turn": self.turn_count,
            "tool": tool_name,
            "result": result,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def set_pending_confirmation(self, details: dict):
        """Called when agent proposes a slot and waits for patient yes/no."""
        self.pending_confirmation = details

    def clear_pending_confirmation(self):
        self.pending_confirmation = None

    def recent_history(self, last_n: int = 10) -> list[dict]:
        """Return last N messages to keep context window small → faster LLM."""
        return self.messages[-last_n:]

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "patient_id": self.patient_id,
            "language": self.language,
            "turn_count": self.turn_count,
            "current_intent": self.current_intent,
            "pending_confirmation": self.pending_confirmation,
            "collected_info": self.collected_info,
        }


# ── Cross-session memory (persistent) ───────────────────────────────────────────
class CrossSessionMemory:
    """
    Loads patient history from the database.
    Injected into the system prompt so the LLM knows the patient.
    """

    def __init__(self):
        self.patient: Optional[dict] = None
        self.past_appointments: list[dict] = []
        self.language_preference: str = "en"
        self.interaction_count: int = 0

    @classmethod
    async def load(cls, patient_id: str) -> "CrossSessionMemory":
        mem = cls()
        async with AsyncSessionLocal() as db:
            # Patient record
            result = await db.execute(
                select(Patient).where(Patient.id == patient_id)
            )
            patient = result.scalar_one_or_none()
            if patient:
                mem.patient = {
                    "id": patient.id,
                    "name": patient.name,
                    "phone": patient.phone,
                    "medical_notes": patient.medical_notes,
                }
                mem.language_preference = patient.preferred_language

            # Past appointments (last 5)
            result = await db.execute(
                select(Appointment)
                .where(Appointment.patient_id == patient_id)
                .order_by(desc(Appointment.booked_at))
                .limit(5)
            )
            appts = result.scalars().all()
            mem.past_appointments = [
                {
                    "id": a.id,
                    "doctor_id": a.doctor_id,
                    "status": a.status,
                    "reason": a.reason,
                }
                for a in appts
            ]

            # How many sessions has this patient had?
            result = await db.execute(
                select(ConversationSession)
                .where(ConversationSession.patient_id == patient_id)
            )
            mem.interaction_count = len(result.scalars().all())

        return mem

    def to_prompt_context(self) -> str:
        """
        Returns a compact string injected into the system prompt.
        Keeps it short to stay within token budget.
        """
        if not self.patient:
            return "This is a new patient — no history available."

        lines = [
            f"Patient: {self.patient['name']} (ID: {self.patient['id']})",
            f"Preferred language: {self.language_preference}",
            f"Previous sessions: {self.interaction_count}",
        ]
        if self.patient.get("medical_notes"):
            lines.append(f"Medical notes: {self.patient['medical_notes']}")
        if self.past_appointments:
            last = self.past_appointments[0]
            lines.append(
                f"Last appointment: {last['id']} with {last['doctor_id']} "
                f"— status: {last['status']}"
            )
        return "\n".join(lines)

    async def save_language_preference(self, patient_id: str, language: str):
        """Persist detected language back to DB after the call."""
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Patient).where(Patient.id == patient_id)
            )
            patient = result.scalar_one_or_none()
            if patient:
                patient.preferred_language = language
                await db.commit()


# ── Memory registry (maps session_id → SessionMemory) ───────────────────────────
_active_sessions: dict[str, SessionMemory] = {}


def create_session(session_id: str, patient_id: Optional[str] = None) -> SessionMemory:
    mem = SessionMemory(session_id=session_id, patient_id=patient_id)
    _active_sessions[session_id] = mem
    return mem


def get_session(session_id: str) -> Optional[SessionMemory]:
    return _active_sessions.get(session_id)


def end_session(session_id: str):
    _active_sessions.pop(session_id, None)
