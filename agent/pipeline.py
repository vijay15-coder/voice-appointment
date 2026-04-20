"""Streaming Pipeline - Wires STT → Language Detection → LLM → Tool Orchestration → TTS.

Orchestrates the full audio processing pipeline with per-component latency
measurement and streaming between stages.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import AsyncIterator, Optional

from agent.language_detector import LanguageDetector
from agent.llm_agent import LLMAgent, LLMResponse
from agent.models import (
    ConversationTurn,
    Intent,
    LatencyBreakdown,
    SessionContext,
)
from agent.stt_engine import STTEngine
from agent.websocket_gateway import LATENCY_WARNING_THRESHOLD_MS
from memory.session_memory import SessionMemory
from services.language_state import SessionLanguageState
from services.tool_orchestrator import ToolOrchestrator, ToolResult
from services.tts_engine import TTSEngine

logger = logging.getLogger(__name__)


class StreamingPipeline:
    """Orchestrates the full audio-in to audio-out pipeline.

    Pipeline stages:
    1. STT: audio bytes → transcribed text
    2. Language Detection: text → detected language
    3. LLM Agent: text + context → intent + entities + response
    4. Tool Orchestration: intent + entities → operation result
    5. TTS: response text → audio stream

    Each stage is timed for latency tracking.
    """

    def __init__(
        self,
        stt_engine: STTEngine,
        language_detector: LanguageDetector,
        llm_agent: LLMAgent,
        tool_orchestrator: ToolOrchestrator,
        tts_engine: TTSEngine,
        session_memory: SessionMemory,
    ):
        self._stt = stt_engine
        self._lang_detector = language_detector
        self._llm = llm_agent
        self._tool_orchestrator = tool_orchestrator
        self._tts = tts_engine
        self._session_memory = session_memory
        # Per-session language state tracking
        self._language_states: dict[str, SessionLanguageState] = {}

    async def process_audio(
        self, session_id: str, audio_stream: AsyncIterator[bytes]
    ) -> tuple[AsyncIterator[bytes], LatencyBreakdown]:
        """Process an audio stream through the full pipeline.

        Args:
            session_id: The session identifier.
            audio_stream: Async iterator of audio bytes from the client.

        Returns:
            A tuple of (audio_response_stream, latency_breakdown).
        """
        timings: dict[str, float] = {}

        # --- Stage 1: STT ---
        t0 = time.monotonic()
        transcription = await self._stt.transcribe(audio_stream)
        timings["stt_ms"] = (time.monotonic() - t0) * 1000

        if transcription.is_empty:
            logger.info("Empty transcription for session %s", session_id)
            breakdown = self._build_breakdown(timings)
            return _empty_audio_stream(), breakdown

        text = transcription.text

        # --- Stage 2: Language Detection ---
        t0 = time.monotonic()
        lang_result = self._lang_detector.detect(text)
        timings["language_detection_ms"] = (time.monotonic() - t0) * 1000

        # Update session language state
        lang_state = self._language_states.get(session_id)
        if lang_state is None:
            lang_state = SessionLanguageState(lang_result.language)
            self._language_states[session_id] = lang_state
        else:
            lang_state.update(lang_result.language)

        language = lang_state.current_language.value

        # --- Stage 3: LLM Agent ---
        t0 = time.monotonic()
        session_ctx = await self._session_memory.get_context(session_id)
        if session_ctx is None:
            # Session expired or not found — create minimal context
            from agent.models import Language, SessionContext

            session_ctx = SessionContext(
                session_id=session_id,
                patient_id="",
                language=lang_state.current_language,
                turns=[],
                extracted_entities={},
            )

        llm_response = await self._llm.process(
            text=text,
            language=language,
            session_context=session_ctx,
        )
        timings["llm_ms"] = (time.monotonic() - t0) * 1000

        # --- Stage 4: Tool Orchestration ---
        t0 = time.monotonic()
        tool_result: Optional[ToolResult] = None
        if llm_response.intent not in (
            Intent.GENERAL_INQUIRY,
        ) and not llm_response.needs_clarification:
            tool_result = await self._tool_orchestrator.execute(
                llm_response.intent, llm_response.entities
            )
        timings["tool_orchestration_ms"] = (time.monotonic() - t0) * 1000

        # Determine final response text
        response_text = llm_response.response_text

        # Store conversation turn
        now = datetime.now(timezone.utc).isoformat()
        patient_turn = ConversationTurn(
            role="patient",
            text=text,
            intent=llm_response.intent,
            entities=llm_response.entities,
            timestamp=now,
        )
        agent_turn = ConversationTurn(
            role="agent",
            text=response_text,
            intent=llm_response.intent,
            entities=llm_response.entities,
            timestamp=now,
        )
        try:
            await self._session_memory.add_turn(session_id, patient_turn)
            await self._session_memory.add_turn(session_id, agent_turn)
        except KeyError:
            logger.warning("Session %s not found when adding turns", session_id)

        # --- Stage 5: TTS ---
        t0 = time.monotonic()
        audio_response = await self._tts.synthesize(response_text, language)
        timings["tts_ms"] = (time.monotonic() - t0) * 1000

        breakdown = self._build_breakdown(timings)
        return audio_response, breakdown

    def cleanup_session(self, session_id: str) -> None:
        """Remove language state for a disconnected session."""
        self._language_states.pop(session_id, None)

    @staticmethod
    def _build_breakdown(timings: dict[str, float]) -> LatencyBreakdown:
        """Build a LatencyBreakdown from collected timings."""
        stt = timings.get("stt_ms", 0.0)
        lang = timings.get("language_detection_ms", 0.0)
        llm = timings.get("llm_ms", 0.0)
        tool = timings.get("tool_orchestration_ms", 0.0)
        tts = timings.get("tts_ms", 0.0)
        total = stt + lang + llm + tool + tts
        return LatencyBreakdown(
            stt_ms=stt,
            language_detection_ms=lang,
            llm_ms=llm,
            tool_orchestration_ms=tool,
            tts_ms=tts,
            total_ms=total,
        )


async def _empty_audio_stream() -> AsyncIterator[bytes]:
    """Yield nothing — used when there's no audio to return."""
    return
    yield  # pragma: no cover — makes this an async generator
