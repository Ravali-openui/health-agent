"""
agent/tools/booking.py — Real tool implementations for appointment management.

These are NOT hardcoded responses. Each function hits the database.
The LLM calls these via function-calling / tool-use.
"""
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy import select, and_
from db.models import (
    AsyncSessionLocal, Patient, Doctor, DoctorSlot,
    Appointment, AppointmentStatus
)
import uuid


# ── Tool: Get available doctors ─────────────────────────────────────────────────
async def get_doctors(specialisation: Optional[str] = None) -> dict:
    """
    Returns a list of active doctors, optionally filtered by specialisation.
    Called when patient says "I need a cardiologist" or "who is available?"
    """
    async with AsyncSessionLocal() as db:
        query = select(Doctor).where(Doctor.is_active == True)
        if specialisation:
            query = query.where(
                Doctor.specialisation.ilike(f"%{specialisation}%")
            )
        result = await db.execute(query)
        doctors = result.scalars().all()

        return {
            "success": True,
            "doctors": [
                {
                    "id": d.id,
                    "name": d.name,
                    "specialisation": d.specialisation,
                    "available_days": d.available_days,
                }
                for d in doctors
            ],
        }


# ── Tool: Check availability ─────────────────────────────────────────────────────
async def check_availability(
    doctor_id: str,
    date: str,  # "YYYY-MM-DD"
) -> dict:
    """
    Returns free slots for a doctor on a given date.
    Prevents double-booking (only is_booked=False slots are returned).
    Prevents past-time selection (slots before now are excluded).
    """
    try:
        target_date = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return {"success": False, "error": f"Invalid date format: {date}. Use YYYY-MM-DD."}

    # Reject past dates
    if target_date.date() < datetime.utcnow().date():
        return {
            "success": False,
            "error": "Cannot check availability for past dates.",
        }

    async with AsyncSessionLocal() as db:
        day_start = target_date.replace(hour=0, minute=0, second=0)
        day_end = target_date.replace(hour=23, minute=59, second=59)

        result = await db.execute(
            select(DoctorSlot).where(
                and_(
                    DoctorSlot.doctor_id == doctor_id,
                    DoctorSlot.slot_datetime >= max(day_start, datetime.utcnow()),
                    DoctorSlot.slot_datetime <= day_end,
                    DoctorSlot.is_booked == False,
                )
            ).order_by(DoctorSlot.slot_datetime)
        )
        slots = result.scalars().all()

        return {
            "success": True,
            "doctor_id": doctor_id,
            "date": date,
            "available_slots": [
                {
                    "slot_id": s.id,
                    "datetime": s.slot_datetime.strftime("%Y-%m-%d %H:%M"),
                    "time_display": s.slot_datetime.strftime("%I:%M %p"),
                }
                for s in slots
            ],
        }


# ── Tool: Book appointment ───────────────────────────────────────────────────────
async def book_appointment(
    patient_id: str,
    doctor_id: str,
    slot_id: int,
    reason: str = "",
) -> dict:
    """
    Books a specific slot for a patient.
    Handles: slot already taken (conflict), patient not found, doctor not found.
    """
    async with AsyncSessionLocal() as db:
        # Check patient exists
        patient = await db.get(Patient, patient_id)
        if not patient:
            return {"success": False, "error": f"Patient {patient_id} not found."}

        # Check doctor exists
        doctor = await db.get(Doctor, doctor_id)
        if not doctor:
            return {"success": False, "error": f"Doctor {doctor_id} not found."}

        # Check slot exists and is free
        slot = await db.get(DoctorSlot, slot_id)
        if not slot:
            return {"success": False, "error": "Slot not found."}
        if slot.is_booked:
            return {
                "success": False,
                "error": "This slot was just taken. Please choose another.",
                "suggest_alternatives": True,
            }
        if slot.slot_datetime < datetime.utcnow():
            return {"success": False, "error": "Cannot book a slot in the past."}

        # Check patient doesn't already have an appointment at this time
        existing = await db.execute(
            select(Appointment).where(
                and_(
                    Appointment.patient_id == patient_id,
                    Appointment.status == AppointmentStatus.scheduled,
                )
            )
        )
        for appt in existing.scalars().all():
            existing_slot = await db.get(DoctorSlot, appt.slot_id)
            if existing_slot and existing_slot.slot_datetime == slot.slot_datetime:
                return {
                    "success": False,
                    "error": "You already have an appointment at this time.",
                }

        # All good — book it
        slot.is_booked = True
        appt_id = f"APT-{uuid.uuid4().hex[:6].upper()}"
        appointment = Appointment(
            id=appt_id,
            patient_id=patient_id,
            doctor_id=doctor_id,
            slot_id=slot_id,
            status=AppointmentStatus.scheduled,
            reason=reason,
        )
        db.add(appointment)
        await db.commit()

        return {
            "success": True,
            "appointment_id": appt_id,
            "patient_name": patient.name,
            "doctor_name": doctor.name,
            "specialisation": doctor.specialisation,
            "datetime": slot.slot_datetime.strftime("%A, %B %d at %I:%M %p"),
            "reason": reason,
        }


# ── Tool: Cancel appointment ─────────────────────────────────────────────────────
async def cancel_appointment(appointment_id: str) -> dict:
    """Cancels an existing appointment and frees the slot."""
    async with AsyncSessionLocal() as db:
        appt = await db.get(Appointment, appointment_id)
        if not appt:
            return {"success": False, "error": f"Appointment {appointment_id} not found."}
        if appt.status == AppointmentStatus.cancelled:
            return {"success": False, "error": "This appointment is already cancelled."}

        # Free the slot
        slot = await db.get(DoctorSlot, appt.slot_id)
        if slot:
            slot.is_booked = False

        appt.status = AppointmentStatus.cancelled
        await db.commit()

        return {
            "success": True,
            "appointment_id": appointment_id,
            "message": "Appointment successfully cancelled.",
        }


# ── Tool: Reschedule appointment ─────────────────────────────────────────────────
async def reschedule_appointment(
    appointment_id: str,
    new_slot_id: int,
) -> dict:
    """
    Moves an appointment to a new slot.
    Frees the old slot, books the new one.
    """
    async with AsyncSessionLocal() as db:
        appt = await db.get(Appointment, appointment_id)
        if not appt:
            return {"success": False, "error": f"Appointment {appointment_id} not found."}

        new_slot = await db.get(DoctorSlot, new_slot_id)
        if not new_slot:
            return {"success": False, "error": "New slot not found."}
        if new_slot.is_booked:
            return {
                "success": False,
                "error": "New slot is already taken.",
                "suggest_alternatives": True,
            }
        if new_slot.slot_datetime < datetime.utcnow():
            return {"success": False, "error": "Cannot reschedule to a past slot."}

        # Free old slot
        old_slot = await db.get(DoctorSlot, appt.slot_id)
        if old_slot:
            old_slot.is_booked = False

        # Book new slot
        new_slot.is_booked = True
        appt.slot_id = new_slot_id
        appt.status = AppointmentStatus.rescheduled

        doctor = await db.get(Doctor, appt.doctor_id)
        await db.commit()

        return {
            "success": True,
            "appointment_id": appointment_id,
            "new_datetime": new_slot.slot_datetime.strftime("%A, %B %d at %I:%M %p"),
            "doctor_name": doctor.name if doctor else appt.doctor_id,
        }


# ── Tool: Get patient appointments ───────────────────────────────────────────────
async def get_patient_appointments(patient_id: str) -> dict:
    """Returns upcoming appointments for a patient."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Appointment).where(
                and_(
                    Appointment.patient_id == patient_id,
                    Appointment.status == AppointmentStatus.scheduled,
                )
            )
        )
        appts = result.scalars().all()

        output = []
        for a in appts:
            slot = await db.get(DoctorSlot, a.slot_id)
            doctor = await db.get(Doctor, a.doctor_id)
            if slot and slot.slot_datetime > datetime.utcnow():
                output.append({
                    "appointment_id": a.id,
                    "doctor_name": doctor.name if doctor else a.doctor_id,
                    "specialisation": doctor.specialisation if doctor else "",
                    "datetime": slot.slot_datetime.strftime("%A, %B %d at %I:%M %p"),
                    "reason": a.reason,
                })

        return {
            "success": True,
            "appointments": output,
            "count": len(output),
        }


# ── Tool definitions for OpenAI function-calling ─────────────────────────────────
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_doctors",
            "description": "Get list of available doctors, optionally filtered by specialisation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialisation": {
                        "type": "string",
                        "description": "e.g. 'cardiologist', 'dermatologist'. Leave empty for all.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": "Check free appointment slots for a doctor on a specific date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {"type": "string", "description": "Doctor ID e.g. DOC-001"},
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                },
                "required": ["doctor_id", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book an appointment for a patient at a specific slot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_id": {"type": "string"},
                    "doctor_id": {"type": "string"},
                    "slot_id": {"type": "integer"},
                    "reason": {"type": "string", "description": "Reason for visit"},
                },
                "required": ["patient_id", "doctor_id", "slot_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_appointment",
            "description": "Cancel an existing appointment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "appointment_id": {"type": "string"},
                },
                "required": ["appointment_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_appointment",
            "description": "Move an appointment to a new slot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "appointment_id": {"type": "string"},
                    "new_slot_id": {"type": "integer"},
                },
                "required": ["appointment_id", "new_slot_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_patient_appointments",
            "description": "Get upcoming appointments for a patient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_id": {"type": "string"},
                },
                "required": ["patient_id"],
            },
        },
    },
]

# Map tool name → function (used by the agent dispatcher)
TOOL_REGISTRY = {
    "get_doctors": get_doctors,
    "check_availability": check_availability,
    "book_appointment": book_appointment,
    "cancel_appointment": cancel_appointment,
    "reschedule_appointment": reschedule_appointment,
    "get_patient_appointments": get_patient_appointments,
}
