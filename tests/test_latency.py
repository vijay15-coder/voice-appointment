"""Latency integration tests for the Voice AI Clinical Booking pipeline.

Task 10.5: Measure end-to-end response time with per-component breakdown.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Optional

import pytest

from agent.language_detector import LanguageDetector
from agent.llm_agent import LLMAgent
from agent.models import (
    Intent,
    Language,
    LatencyBreakdown,
    SessionContext,
    TranscriptionResult,
)
from agent.pipeline import StreamingPipeline
from memory.session_memory import SessionMemory
from services.tool_orchestrator import ToolOrchestrator
from services.tts_engine import TTSEngine


# ---------------------------------------------------------------------------
# Stubs with configurable latency
# ---------------------------------------------------------------------------


class FakeRedis:
    """In-memory Redis stub."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> Optional[str]:
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> Any:
        self._store[key] = value

    async def delete(self, key: str) -> Any:
        self._store.pop(key, None)

    async def expire(self, key: str, time: int) -> Any:
        pass


class LatencySTTEngine:
    """STT stub with configurable delay to simulate real latency."""

    def __init__(self, text: str, delay_s: float = 0.01) -> None:
        self._text = text
        self._delay = delay_s

    async def transcribe(self, audio_stream: AsyncIterator[bytes]):
        async for _ in audio_stream:
            pass
        await asyncio.sleep(self._delay)
        return TranscriptionResult(
            text=self._text, confidence=0.95, is_empty=not self._text.strip()
        )


class LatencyLLMClient:
    """LLM client stub with configurable delay."""

    def __init__(self, response_json: dict, delay_s: float = 0.02) -> None:
        self._response = json.dumps(response_json)
        self._delay = delay_s

    async def chat(self, prompt: str) -> str:
        await asyncio.sleep(self._delay)
        return self._response


class LatencyAppointmentClient:
    """Appointment client stub with configurable delay."""

    def __init__(self, delay_s: float = 0.01) -> None:
        self._delay = delay_s

    async def book_appointment(self, entities: dict) -> dict:
        await asyncio.sleep(self._delay)
        return {"id": str(uuid.uuid4()), "status": "confirmed"}

    async def reschedule_appointment(self, entities: dict) -> dict:
        await asyncio.sleep(self._delay)
        return {"id": entities.get("appointment_id", ""), "status": "rescheduled"}

    async def cancel_appointment(self, entities: dict) -> dict:
        await asyncio.sleep(self._delay)
        return {"success": True, "appointmentId": entities.get("appointment_id", "")}

    async def check_availability(self, entities: dict) -> dict:
        await asyncio.sleep(self._delay)
        return {"slots": []}


class LatencyTTSProvider:
    """TTS provider stub with configurable delay."""

    def __init__(self, delay_s: float = 0.01) -> None:
        self._delay = delay_s

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        await asyncio.sleep(self._delay)

        async def _gen():
            yield f"[audio:{language}]".encode()

        return _gen()


async def _audio_stream(data: bytes = b"fake-audio") -> AsyncIterator[bytes]:
    yield data


def _build_latency_pipeline(
    stt_delay: float = 0.01,
    llm_delay: float = 0.02,
    tool_delay: float = 0.01,
    tts_delay: float = 0.01,
) -> tuple[StreamingPipeline, SessionMemory, FakeRedis]:
    """Build a pipeline with configurable per-component delays."""
    redis = FakeRedis()
    session_mem = SessionMemory(redis=redis)

    stt = LatencySTTEngine("Book appointment with Dr. Smith on 2025-09-01 at 10:00", stt_delay)
    llm_client = LatencyLLMClient(
        {
            "intent": "book_appointment",
            "entities": {
                "doctor_name": "Dr. Smith",
                "date": "2025-09-01",
                "time": "10:00",
            },
            "response_text": "Booked with Dr. Smith.",
        },
        llm_delay,
    )
    appt_client = LatencyAppointmentClient(tool_delay)
    tts_provider = LatencyTTSProvider(tts_delay)

    pipeline = StreamingPipeline(
        stt_engine=stt,
        language_detector=LanguageDetector(),
        llm_agent=LLMAgent(client=llm_client),
        tool_orchestrator=ToolOrchestrator(client=appt_client),
        tts_engine=TTSEngine(provider=tts_provider),
        session_memory=session_mem,
    )
    return pipeline, session_mem, redis


# ============================================================================
# Task 10.5 — Latency integration tests
# ============================================================================


class TestLatencyMeasurement:
    """Verify end-to-end latency measurement and per-component breakdown."""

    @pytest.mark.asyncio
    async def test_end_to_end_latency_is_measured(self):
        pipeline, session_mem, _ = _build_latency_pipeline()
        session_id = "lat-1"
        await session_mem.create_session(session_id, "patient-lat")

        wall_start = time.monotonic()
        audio_out, breakdown = await pipeline.process_audio(
            session_id, _audio_stream()
        )
        # Consume audio to complete the pipeline
        async for _ in audio_out:
            pass
        wall_elapsed_ms = (time.monotonic() - wall_start) * 1000

        # The reported total should be positive and reasonable
        assert breakdown.total_ms > 0
        # Wall-clock time should be at least as large as reported total
        # (with some tolerance for measurement overhead)
        assert wall_elapsed_ms >= breakdown.total_ms * 0.5

    @pytest.mark.asyncio
    async def test_per_component_breakdown_present(self):
        pipeline, session_mem, _ = _build_latency_pipeline()
        session_id = "lat-2"
        await session_mem.create_session(session_id, "patient-lat")

        _, breakdown = await pipeline.process_audio(session_id, _audio_stream())

        # Every component should have a non-negative timing
        assert breakdown.stt_ms >= 0
        assert breakdown.language_detection_ms >= 0
        assert breakdown.llm_ms >= 0
        assert breakdown.tool_orchestration_ms >= 0
        assert breakdown.tts_ms >= 0

    @pytest.mark.asyncio
    async def test_total_is_sum_of_components(self):
        pipeline, session_mem, _ = _build_latency_pipeline()
        session_id = "lat-3"
        await session_mem.create_session(session_id, "patient-lat")

        _, breakdown = await pipeline.process_audio(session_id, _audio_stream())

        component_sum = (
            breakdown.stt_ms
            + breakdown.language_detection_ms
            + breakdown.llm_ms
            + breakdown.tool_orchestration_ms
            + breakdown.tts_ms
        )
        # Total should equal the sum of components (within floating-point tolerance)
        assert abs(breakdown.total_ms - component_sum) < 0.01

    @pytest.mark.asyncio
    async def test_stt_latency_reflects_delay(self):
        """STT component latency should reflect the injected delay."""
        stt_delay = 0.03  # 30ms
        pipeline, session_mem, _ = _build_latency_pipeline(stt_delay=stt_delay)
        session_id = "lat-4"
        await session_mem.create_session(session_id, "patient-lat")

        _, breakdown = await pipeline.process_audio(session_id, _audio_stream())

        # STT timing should be at least the injected delay (in ms)
        assert breakdown.stt_ms >= stt_delay * 1000 * 0.8

    @pytest.mark.asyncio
    async def test_llm_latency_reflects_delay(self):
        """LLM component latency should reflect the injected delay."""
        llm_delay = 0.04  # 40ms
        pipeline, session_mem, _ = _build_latency_pipeline(llm_delay=llm_delay)
        session_id = "lat-5"
        await session_mem.create_session(session_id, "patient-lat")

        _, breakdown = await pipeline.process_audio(session_id, _audio_stream())

        assert breakdown.llm_ms >= llm_delay * 1000 * 0.8

    @pytest.mark.asyncio
    async def test_tts_latency_reflects_delay(self):
        """TTS component latency should reflect the injected delay."""
        tts_delay = 0.025  # 25ms
        pipeline, session_mem, _ = _build_latency_pipeline(tts_delay=tts_delay)
        session_id = "lat-6"
        await session_mem.create_session(session_id, "patient-lat")

        _, breakdown = await pipeline.process_audio(session_id, _audio_stream())

        assert breakdown.tts_ms >= tts_delay * 1000 * 0.8

    @pytest.mark.asyncio
    async def test_higher_delays_produce_higher_total(self):
        """Pipeline with larger delays should report higher total latency."""
        pipeline_fast, mem_fast, _ = _build_latency_pipeline(
            stt_delay=0.005, llm_delay=0.005, tool_delay=0.005, tts_delay=0.005
        )
        pipeline_slow, mem_slow, _ = _build_latency_pipeline(
            stt_delay=0.03, llm_delay=0.03, tool_delay=0.03, tts_delay=0.03
        )

        await mem_fast.create_session("fast", "p")
        await mem_slow.create_session("slow", "p")

        _, bd_fast = await pipeline_fast.process_audio("fast", _audio_stream())
        _, bd_slow = await pipeline_slow.process_audio("slow", _audio_stream())

        assert bd_slow.total_ms > bd_fast.total_ms
