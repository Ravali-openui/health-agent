"""
agent/core.py — The LLM agent that drives every conversation turn.

Flow per turn:
  1. Build system prompt (with patient + session context)
  2. Send to LLM with tool definitions
  3. If LLM calls a tool → execute it → feed result back → continue
  4. Stream first sentence to TTS as soon as it arrives (latency trick)
  5. Log latency
"""
from __future__ import annotations
import json
import time
from typing import AsyncGenerator, Optional
from openai import AsyncOpenAI

from config import settings
from agent.prompts.system import build_system_prompt
from agent.memory.manager import SessionMemory, CrossSessionMemory
from agent.tools.booking import TOOL_DEFINITIONS, TOOL_REGISTRY
from agent.latency import LatencyTracker


class VoiceAgent:
    """One instance per active call."""

    def __init__(self):
        if settings.has_openai:
            self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        else:
            raise RuntimeError(
                "No LLM API key found. Add OPENAI_API_KEY or ANTHROPIC_API_KEY to .env"
            )

    async def respond(
        self,
        user_text: str,
        session: SessionMemory,
        cross_session: Optional[CrossSessionMemory] = None,
        tracker: Optional[LatencyTracker] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Core method: given user speech text, yield response text chunks.
        Chunks arrive fast enough to start TTS before the full response is ready.
        """
        # 1. Add user turn to session memory
        session.add_user_message(user_text)

        # 2. Build prompt
        patient_ctx = cross_session.to_prompt_context() if cross_session else ""
        session_ctx = self._session_context(session)
        system_prompt = build_system_prompt(
            language=session.language,
            patient_context=patient_ctx,
            session_context=session_ctx,
        )

        messages = [{"role": "system", "content": system_prompt}]
        messages += session.recent_history(last_n=10)

        # 3. Call LLM (with tool use, streaming)
        response_text = ""
        first_token_logged = False

        if tracker:
            tracker.start_stage("llm")

        try:
            # Agentic loop: keep going until LLM stops calling tools
            for _ in range(5):  # max 5 tool calls per turn (prevents infinite loops)
                stream = await self.client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="auto",
                    stream=True,
                    temperature=0.3,   # low temp for factual booking tasks
                    max_tokens=200,    # short voice responses
                )

                current_tool_calls = []
                current_tool_call = None
                chunk_text = ""

                async for chunk in stream:
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if not delta:
                        continue

                    # Log TTFT on first content token
                    if delta.content and not first_token_logged:
                        if tracker:
                            tracker.end_stage("llm_ttft")
                            tracker.start_stage("llm")
                        first_token_logged = True

                    # Accumulate text
                    if delta.content:
                        chunk_text += delta.content
                        response_text += delta.content
                        yield delta.content  # ← stream to TTS immediately

                    # Handle tool calls
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            if tc.index is not None:
                                while len(current_tool_calls) <= tc.index:
                                    current_tool_calls.append(
                                        {"id": "", "name": "", "arguments": ""}
                                    )
                                if tc.id:
                                    current_tool_calls[tc.index]["id"] = tc.id
                                if tc.function and tc.function.name:
                                    current_tool_calls[tc.index]["name"] = tc.function.name
                                if tc.function and tc.function.arguments:
                                    current_tool_calls[tc.index]["arguments"] += tc.function.arguments

                if tracker:
                    tracker.end_stage("llm")

                # No tool calls → we're done
                if not current_tool_calls:
                    break

                # Execute tool calls
                tool_results_messages = []
                for tc in current_tool_calls:
                    if not tc["name"]:
                        continue

                    tool_fn = TOOL_REGISTRY.get(tc["name"])
                    if not tool_fn:
                        result = {"error": f"Unknown tool: {tc['name']}"}
                    else:
                        try:
                            args = json.loads(tc["arguments"] or "{}")
                            if tracker:
                                tracker.start_stage("tool")
                            result = await tool_fn(**args)
                            if tracker:
                                tracker.end_stage("tool")
                                tracker.add_tool(tc["name"])
                        except Exception as e:
                            result = {"error": str(e)}

                    session.add_tool_result(tc["name"], result)
                    tool_results_messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result),
                    })

                # Add assistant's tool call + results to message history, loop again
                messages.append({
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for tc in current_tool_calls if tc["name"]
                    ],
                })
                messages.extend(tool_results_messages)

        except Exception as e:
            yield f"I'm sorry, I encountered an error. Please try again. ({e})"
            return

        # 4. Save assistant response to session memory
        session.add_assistant_message(response_text)

    def _session_context(self, session: SessionMemory) -> str:
        parts = []
        if session.current_intent:
            parts.append(f"Current intent: {session.current_intent}")
        if session.pending_confirmation:
            parts.append(f"Awaiting confirmation: {json.dumps(session.pending_confirmation)}")
        if session.collected_info:
            parts.append(f"Collected info: {json.dumps(session.collected_info)}")
        return "\n".join(parts)


# ── Language detection ──────────────────────────────────────────────────────────
def detect_language(text: str) -> str:
    """
    Detect if text is English, Hindi, or Tamil.
    Uses langdetect library (no API key needed).
    Falls back to "en" on any error.
    """
    try:
        from langdetect import detect
        lang = detect(text)
        # Map langdetect codes to our supported codes
        mapping = {"hi": "hi", "ta": "ta", "en": "en"}
        return mapping.get(lang, "en")
    except Exception:
        return "en"
