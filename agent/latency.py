"""
agent/latency.py — Per-call latency tracker

Every voice turn records:
  - stt_ms   : time from audio received → transcript ready
  - llm_ms   : time from transcript → first LLM token (TTFT)
  - tts_ms   : time from first text chunk → first audio byte
  - total_ms : end-to-end (target < 450ms)

Results are written to logs/latency.jsonl (one JSON line per turn).
This file is REQUIRED to be discussed in your README submission.
"""
import time
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from config import settings


@dataclass
class TurnLatency:
    session_id: str
    turn_number: int
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    language: str = "en"

    # Stage timings (milliseconds)
    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0   # Time to first token
    llm_total_ms: float = 0.0  # Full LLM response time
    tts_ms: float = 0.0
    total_ms: float = 0.0

    # Tool calls made this turn
    tools_called: list = field(default_factory=list)
    tool_ms: float = 0.0

    # Status
    success: bool = True
    error: str = ""

    @property
    def under_target(self) -> bool:
        return self.total_ms < 450


class LatencyTracker:
    """
    Usage:
        tracker = LatencyTracker(session_id="abc", turn=1)

        with tracker.measure("stt"):
            transcript = await stt.transcribe(audio)

        with tracker.measure("llm"):
            response = await llm.chat(transcript)

        tracker.log()   # writes to JSONL file
    """

    def __init__(self, session_id: str, turn_number: int = 1, language: str = "en"):
        self.record = TurnLatency(
            session_id=session_id,
            turn_number=turn_number,
            language=language,
        )
        self._stage_start: float = 0.0
        self._wall_start: float = time.perf_counter()

    def start_stage(self, stage: str):
        self._stage_start = time.perf_counter()
        self._current_stage = stage

    def end_stage(self, stage: str):
        elapsed_ms = (time.perf_counter() - self._stage_start) * 1000
        if stage == "stt":
            self.record.stt_ms = elapsed_ms
        elif stage == "llm":
            self.record.llm_total_ms = elapsed_ms
        elif stage == "llm_ttft":
            self.record.llm_ttft_ms = elapsed_ms
        elif stage == "tts":
            self.record.tts_ms = elapsed_ms
        elif stage == "tool":
            self.record.tool_ms += elapsed_ms

    def add_tool(self, tool_name: str):
        self.record.tools_called.append(tool_name)

    def finish(self, success: bool = True, error: str = ""):
        self.record.total_ms = (time.perf_counter() - self._wall_start) * 1000
        self.record.success = success
        self.record.error = error

    def log(self):
        """Append this turn's latency record to the JSONL file."""
        os.makedirs(os.path.dirname(settings.latency_log_file), exist_ok=True)
        with open(settings.latency_log_file, "a") as f:
            f.write(json.dumps(asdict(self.record)) + "\n")

        # Console summary
        target = "✅" if self.record.under_target else "❌ OVER TARGET"
        print(
            f"[LATENCY] turn={self.record.turn_number} "
            f"stt={self.record.stt_ms:.0f}ms "
            f"llm={self.record.llm_ttft_ms:.0f}ms(ttft) "
            f"tts={self.record.tts_ms:.0f}ms "
            f"total={self.record.total_ms:.0f}ms {target}"
        )
        return self.record


class _StageContext:
    def __init__(self, tracker: LatencyTracker, stage: str):
        self.tracker = tracker
        self.stage = stage

    def __enter__(self):
        self.tracker.start_stage(self.stage)
        return self

    def __exit__(self, *_):
        self.tracker.end_stage(self.stage)


# Monkey-patch measure() onto LatencyTracker
def _measure(self, stage: str) -> _StageContext:
    return _StageContext(self, stage)

LatencyTracker.measure = _measure


def load_latency_summary() -> dict:
    """Read the JSONL file and return aggregate stats — use in README."""
    if not os.path.exists(settings.latency_log_file):
        return {}

    records = []
    with open(settings.latency_log_file) as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return {}

    def avg(key):
        vals = [r[key] for r in records if r.get(key, 0) > 0]
        return round(sum(vals) / len(vals), 1) if vals else 0

    return {
        "total_turns": len(records),
        "avg_stt_ms": avg("stt_ms"),
        "avg_llm_ttft_ms": avg("llm_ttft_ms"),
        "avg_tts_ms": avg("tts_ms"),
        "avg_total_ms": avg("total_ms"),
        "pct_under_450ms": round(
            sum(1 for r in records if r.get("total_ms", 999) < 450) / len(records) * 100, 1
        ),
    }
