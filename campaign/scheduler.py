"""
campaign/scheduler.py — Outbound campaign mode (BONUS feature)

Handles:
- Appointment reminders (24h before)
- Follow-up check-ins
- Missed appointment callbacks

Runs as a background task alongside the main FastAPI app.
Uses the same agent + TTS stack as inbound calls.
"""
import asyncio
from datetime import datetime, timedelta
from sqlalchemy import select, and_
from db.models import (
    AsyncSessionLocal, CampaignJob, Patient,
    Appointment, AppointmentStatus, DoctorSlot
)


REMINDER_TEMPLATES = {
    "en": "Hello {name}, this is a reminder from HealthFirst Clinic. You have an appointment with {doctor} tomorrow at {time}. Reply YES to confirm or call us to reschedule.",
    "hi": "नमस्ते {name}, HealthFirst क्लिनिक से याद दिलाना चाहते हैं। आपकी {doctor} के साथ कल {time} बजे अपॉइंटमेंट है। पुष्टि के लिए YES जवाब दें।",
    "ta": "வணக்கம் {name}, HealthFirst கிளினிக்கிலிருந்து நினைவூட்டல். நாளை {time} மணிக்கு {doctor} உடன் சந்திப்பு உள்ளது. உறுதிப்படுத்த YES என்று பதிலளிக்கவும்.",
}

FOLLOWUP_TEMPLATES = {
    "en": "Hello {name}, we're following up after your recent appointment. How are you feeling? Call us if you need anything.",
    "hi": "नमस्ते {name}, आपकी हाल की अपॉइंटमेंट के बाद follow-up के लिए call कर रहे हैं। आप कैसा महसूस कर रहे हैं?",
    "ta": "வணக்கம் {name}, சமீபத்திய சந்திப்பிற்குப் பின் பின்தொடர்கிறோம். நீங்கள் எப்படி இருக்கிறீர்கள்?",
}


async def schedule_reminders():
    """
    Finds appointments happening in the next 24 hours and creates reminder jobs.
    Run this every hour.
    """
    async with AsyncSessionLocal() as db:
        now = datetime.utcnow()
        window_start = now + timedelta(hours=20)
        window_end = now + timedelta(hours=28)

        # Find upcoming appointments in the 24h window
        result = await db.execute(
            select(Appointment).where(
                and_(
                    Appointment.status == AppointmentStatus.scheduled,
                )
            )
        )
        appointments = result.scalars().all()

        for appt in appointments:
            slot = await db.get(DoctorSlot, appt.slot_id)
            if not slot:
                continue
            if not (window_start <= slot.slot_datetime <= window_end):
                continue

            # Check if reminder already scheduled
            existing = await db.execute(
                select(CampaignJob).where(
                    and_(
                        CampaignJob.patient_id == appt.patient_id,
                        CampaignJob.job_type == "reminder",
                        CampaignJob.status == "pending",
                    )
                )
            )
            if existing.scalar_one_or_none():
                continue

            patient = await db.get(Patient, appt.patient_id)
            if not patient:
                continue

            lang = patient.preferred_language or "en"
            template = REMINDER_TEMPLATES.get(lang, REMINDER_TEMPLATES["en"])
            message = template.format(
                name=patient.name,
                doctor=appt.doctor_id,
                time=slot.slot_datetime.strftime("%I:%M %p"),
            )

            job = CampaignJob(
                patient_id=appt.patient_id,
                job_type="reminder",
                scheduled_at=now,
                message_template=message,
                status="pending",
            )
            db.add(job)

        await db.commit()


async def execute_pending_jobs():
    """
    Executes pending campaign jobs.
    In production: makes outbound calls via Twilio.
    In demo: logs the message and marks as done.
    """
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(CampaignJob).where(
                and_(
                    CampaignJob.status == "pending",
                    CampaignJob.scheduled_at <= datetime.utcnow(),
                )
            )
        )
        jobs = result.scalars().all()

        for job in jobs:
            try:
                await _execute_job(job)
                job.status = "done"
                job.executed_at = datetime.utcnow()
                print(f"✅ Campaign job {job.id} ({job.job_type}) executed.")
            except Exception as e:
                job.status = "failed"
                print(f"❌ Campaign job {job.id} failed: {e}")

        await db.commit()


async def _execute_job(job: CampaignJob):
    """
    Execute one campaign job.
    In demo mode: just print. In production: use Twilio to call.
    """
    from config import settings
    print(f"📞 [CAMPAIGN] {job.job_type.upper()} → patient {job.patient_id}")
    print(f"   Message: {job.message_template}")

    if not settings.skip_telephony:
        from telephony.twilio_handler import make_outbound_call
        await make_outbound_call(
            patient_id=job.patient_id,
            message=job.message_template,
        )


async def campaign_loop():
    """Background loop — runs every 10 minutes."""
    while True:
        try:
            await schedule_reminders()
            await execute_pending_jobs()
        except Exception as e:
            print(f"[Campaign] Error: {e}")
        await asyncio.sleep(600)  # 10 minutes
