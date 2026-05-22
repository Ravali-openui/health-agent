"""
db/models.py — SQLAlchemy ORM models for patients, doctors, appointments
Uses SQLite locally (zero setup). Switch DATABASE_URL to Postgres for production.
"""
from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, DateTime, Boolean,
    ForeignKey, Text, Float, Enum as SAEnum
)
from sqlalchemy.orm import DeclarativeBase, relationship
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
import enum

from config import settings


# ── Engine & session ────────────────────────────────────────────────────────────
engine = create_async_engine(
    settings.database_url,
    echo=False,
    connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


# ── Enums ───────────────────────────────────────────────────────────────────────
class AppointmentStatus(str, enum.Enum):
    scheduled = "scheduled"
    cancelled = "cancelled"
    completed = "completed"
    rescheduled = "rescheduled"


class Language(str, enum.Enum):
    en = "en"
    hi = "hi"
    ta = "ta"


# ── Models ──────────────────────────────────────────────────────────────────────
class Patient(Base):
    __tablename__ = "patients"

    id = Column(String, primary_key=True)           # e.g. "PAT-001"
    name = Column(String, nullable=False)
    phone = Column(String, unique=True, nullable=False)
    preferred_language = Column(String, default="en")
    date_of_birth = Column(String, nullable=True)
    medical_notes = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    appointments = relationship("Appointment", back_populates="patient")
    sessions = relationship("ConversationSession", back_populates="patient")


class Doctor(Base):
    __tablename__ = "doctors"

    id = Column(String, primary_key=True)           # e.g. "DOC-001"
    name = Column(String, nullable=False)
    specialisation = Column(String, nullable=False)
    available_days = Column(String, default="Mon,Tue,Wed,Thu,Fri")  # comma-separated
    slot_duration_mins = Column(Integer, default=30)
    is_active = Column(Boolean, default=True)

    appointments = relationship("Appointment", back_populates="doctor")
    slots = relationship("DoctorSlot", back_populates="doctor")


class DoctorSlot(Base):
    """Represents one bookable time slot for a doctor."""
    __tablename__ = "doctor_slots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doctor_id = Column(String, ForeignKey("doctors.id"), nullable=False)
    slot_datetime = Column(DateTime, nullable=False)
    is_booked = Column(Boolean, default=False)

    doctor = relationship("Doctor", back_populates="slots")
    appointment = relationship("Appointment", back_populates="slot", uselist=False)


class Appointment(Base):
    __tablename__ = "appointments"

    id = Column(String, primary_key=True)           # e.g. "APT-001"
    patient_id = Column(String, ForeignKey("patients.id"), nullable=False)
    doctor_id = Column(String, ForeignKey("doctors.id"), nullable=False)
    slot_id = Column(Integer, ForeignKey("doctor_slots.id"), nullable=False)
    status = Column(String, default=AppointmentStatus.scheduled)
    reason = Column(Text, default="")
    booked_at = Column(DateTime, default=datetime.utcnow)
    notes = Column(Text, default="")

    patient = relationship("Patient", back_populates="appointments")
    doctor = relationship("Doctor", back_populates="appointments")
    slot = relationship("DoctorSlot", back_populates="appointment")


class ConversationSession(Base):
    """One phone call / WebSocket session with a patient."""
    __tablename__ = "conversation_sessions"

    id = Column(String, primary_key=True)
    patient_id = Column(String, ForeignKey("patients.id"), nullable=True)
    channel = Column(String, default="websocket")   # "twilio" | "websocket"
    language_detected = Column(String, default="en")
    started_at = Column(DateTime, default=datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)
    transcript = Column(Text, default="")           # full conversation log
    outcome = Column(String, default="")            # "booked" | "cancelled" | "info" | "dropped"

    # Latency stats (required for submission)
    avg_stt_ms = Column(Float, nullable=True)
    avg_llm_ms = Column(Float, nullable=True)
    avg_tts_ms = Column(Float, nullable=True)
    avg_total_ms = Column(Float, nullable=True)

    patient = relationship("Patient", back_populates="sessions")


class CampaignJob(Base):
    """Outbound campaign tasks (reminders, follow-ups)."""
    __tablename__ = "campaign_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(String, ForeignKey("patients.id"), nullable=False)
    job_type = Column(String, default="reminder")   # "reminder" | "followup" | "checkin"
    scheduled_at = Column(DateTime, nullable=False)
    executed_at = Column(DateTime, nullable=True)
    status = Column(String, default="pending")      # "pending" | "done" | "failed"
    message_template = Column(Text, default="")


async def init_db():
    """Create all tables and seed sample data."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await _seed_sample_data()


async def _seed_sample_data():
    """Insert sample doctors and a patient so the demo works immediately."""
    from datetime import timedelta
    import uuid

    async with AsyncSessionLocal() as session:
        # Skip if already seeded
        from sqlalchemy import select
        result = await session.execute(select(Doctor).limit(1))
        if result.scalar_one_or_none():
            return

        # Doctors
        doctors = [
            Doctor(id="DOC-001", name="Dr. Priya Sharma",
                   specialisation="General Physician", available_days="Mon,Tue,Wed,Thu,Fri"),
            Doctor(id="DOC-002", name="Dr. Ramesh Kumar",
                   specialisation="Cardiologist", available_days="Mon,Wed,Fri"),
            Doctor(id="DOC-003", name="Dr. Anitha Rajan",
                   specialisation="Dermatologist", available_days="Tue,Thu"),
        ]
        session.add_all(doctors)

        # Generate slots for the next 7 days
        slots = []
        base = datetime.utcnow().replace(hour=9, minute=0, second=0, microsecond=0)
        for doc in doctors:
            for day_offset in range(7):
                slot_day = base + timedelta(days=day_offset)
                day_name = slot_day.strftime("%a")
                if day_name not in doc.available_days.split(","):
                    continue
                for hour in [9, 10, 11, 14, 15, 16]:
                    slots.append(DoctorSlot(
                        doctor_id=doc.id,
                        slot_datetime=slot_day.replace(hour=hour),
                        is_booked=False,
                    ))
        session.add_all(slots)

        # Sample patient
        patient = Patient(
            id="PAT-001",
            name="Arun Krishnan",
            phone="+919876543210",
            preferred_language="ta",
            medical_notes="Hypertension, regular check-ups required.",
        )
        session.add(patient)
        await session.commit()
        print("✅ Database seeded with sample data.")


async def get_db():
    """FastAPI dependency — yields an async DB session."""
    async with AsyncSessionLocal() as session:
        yield session
