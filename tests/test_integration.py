"""Integration tests for the Voice AI Clinical Booking pipeline.

Task 10.2: End-to-end pipeline tests (booking, rescheduling, cancellation).
Task 10.3: Session-to-persistent memory transfer and patient history loading.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

import pytest

from agent.language_detector import LanguageDetector
from agent.llm_agent import LLMAgent, LLMClient, LLMResponse
from agent.models import (
    ConversationTurn,
    Intent,
    Language,
    LatencyBreakdown,
    PatientHistory,
    SessionContext,
    SessionSummary,
)
from agent.pipeline import StreamingPipeline
from agent.stt_engine import STTEngine
from memory.persistent_memory import AsyncDBLike, PersistentMemory
from memory.session_memory import AsyncRedisLike, SessionMemory
from services.tool_orchestrator import AppointmentClient, ToolOrchestrator, ToolResult
from services.tts_engine import TTSEngine, TTSProvider


# ---------------------------------------------------------------------------
# Shared in-memory mocks / stubs
# ---------------------------------------------------------------------------


class FakeRedis:
    """In-memory Redis stub implementing AsyncRedisLike."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> Optional[str]:
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> Any:
        self._store[key] = value

    async def delete(self, key: str) -> Any:
        self._store.pop(key, None)

    async def expire(self, key: str, time: int) -> Any:
        pass  # TTL not enforced in tests


class FakeDB:
    """In-memory PostgreSQL stub implementing AsyncDBLike."""

    def __init__(self) -> None:
        self._tables: dict[str, list[dict]] = {
            "patients": [],
            "appointments": [],
            "interaction_history": [],
        }

    async def fetch_one(self, query: str, params: dict) -> Optional[dict]:
        if "patients" in query:
            for row in self._tables["patients"]:
                if row["id"] == params.get("id"):
                    return row
        return None

    async def fetch_all(self, query: str, params: dict) -> list[dict]:
        if "appointments" in query:
            return [
                a
                for a in self._tables["appointments"]
                if a.get("patient_id") == params.get("pid")
            ]
        if "interaction_history" in query:
            return [
                h
                for h in self._tables["interaction_history"]
                if h.get("patient_id") == params.get("pid")
            ]
        return []

    async def execute(self, query: str, params: dict) -> Any:
        if "INSERT INTO interaction_history" in query:
            self._tables["interaction_history"].append(dict(params))
        elif "UPDATE patients" in query:
            for row in self._tables["patients"]:
                if row["id"] == params.get("pid"):
                    if "lang" in params:
                        row["preferred_language"] = params["lang"]

    # Helper to seed data
    def add_patient(self, patient_id: str, name: str, lang: str = "en") -> None:
        self._tables["patients"].append(
            {"id": patient_id, "name": name, "preferred_language": lang}
        )

    def add_appointment(self, patient_id: str, doctor_id: str, date: str) -> None:
        self._tables["appointments"].append(
            {
                "patient_id": patient_id,
                "doctor_id": doctor_id,
                "date": date,
                "start_time": "10:00",
                "status": "confirmed",
                "id": str(uuid.uuid4()),
            }
        )


class FakeSTTEngine:
    """STT stub that returns a predetermined transcription."""

    def __init__(self, text: str = "", confidence: float = 0.95) -> None:
        self._text = text
        self._confidence = confidence

    async def transcribe(self, audio_stream: AsyncIterator[bytes]):
        from agent.models import TranscriptionResult

        # Consume the stream
        async for _ in audio_stream:
            pass
        is_empty = not self._text.strip()
        return TranscriptionResult(
            text=self._text, confidence=self._confidence, is_empty=is_empty
        )

    def set_text(self, text: str) -> None:
        self._text = text


class FakeLLMClient:
    """LLM client stub that returns canned JSON responses based on keywords."""

    def __init__(self) -> None:
        self._responses: dict[str, str] = {}

    def set_response(self, keyword: str, response_json: dict) -> None:
        self._responses[keyword] = json.dumps(response_json)

    async def chat(self, prompt: str) -> str:
        for keyword, resp in self._responses.items():
            if keyword.lower() in prompt.lower():
                return resp
        # Default: general inquiry
        return json.dumps(
            {
                "intent": "general_inquiry",
                "entities": {},
                "response_text": "How can I help you?",
            }
        )


class FakeAppointmentClient:
    """Appointment Service stub returning canned results."""

    def __init__(self) -> None:
        self._booked: list[dict] = []
        self._rescheduled: list[dict] = []
        self._cancelled: list[str] = []

    async def book_appointment(self, entities: dict) -> dict:
        appt_id = str(uuid.uuid4())
        self._booked.append({**entities, "id": appt_id})
        return {
            "id": appt_id,
            "doctorId": entities.get("doctor_name", ""),
            "date": entities.get("date", ""),
            "startTime": entities.get("time", ""),
            "status": "confirmed",
        }

    async def reschedule_appointment(self, entities: dict) -> dict:
        self._rescheduled.append(entities)
        return {
            "id": entities.get("appointment_id", ""),
            "date": entities.get("date", ""),
            "startTime": entities.get("time", ""),
            "status": "rescheduled",
        }

    async def cancel_appointment(self, entities: dict) -> dict:
        appt_id = entities.get("appointment_id", "")
        self._cancelled.append(appt_id)
        return {
            "success": True,
            "appointmentId": appt_id,
            "message": "Appointment cancelled",
        }

    async def check_availability(self, entities: dict) -> dict:
        return {"slots": [{"startTime": "10:00", "endTime": "10:30"}]}


class FakeTTSProvider:
    """TTS provider stub that returns dummy audio bytes."""

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        async def _gen():
            yield f"[audio:{language}] {text}".encode()

        return _gen()


# ---------------------------------------------------------------------------
# Helper: build a full pipeline with mocked externals
# ---------------------------------------------------------------------------


def _build_pipeline(
    fake_stt: FakeSTTEngine,
    fake_llm_client: FakeLLMClient,
    fake_appt_client: FakeAppointmentClient,
    fake_tts_provider: FakeTTSProvider,
    fake_redis: FakeRedis,
) -> StreamingPipeline:
    lang_detector = LanguageDetector()
    llm_agent = LLMAgent(client=fake_llm_client)
    tool_orch = ToolOrchestrator(client=fake_appt_client)
    tts_engine = TTSEngine(provider=fake_tts_provider)
    session_memory = SessionMemory(redis=fake_redis)
    return StreamingPipeline(
        stt_engine=fake_stt,
        language_detector=lang_detector,
        llm_agent=llm_agent,
        tool_orchestrator=tool_orch,
        tts_engine=tts_engine,
        session_memory=session_memory,
    )


async def _audio_stream(data: bytes = b"fake-audio") -> AsyncIterator[bytes]:
    """Produce a single-chunk audio stream."""
    yield data


# ============================================================================
# Task 10.2 — End-to-end pipeline integration tests
# ============================================================================


class TestEndToEndBooking:
    """Test 1: Full booking flow through the pipeline."""

    @pytest.fixture()
    def setup(self):
        stt = FakeSTTEngine("Book appointment with Dr. Smith tomorrow at 10am")
        llm = FakeLLMClient()
        llm.set_response(
            "book appointment with dr. smith",
            {
                "intent": "book_appointment",
                "entities": {
                    "doctor_name": "Dr. Smith",
                    "date": "2025-08-15",
                    "time": "10:00",
                },
                "response_text": "Your appointment with Dr. Smith is booked for 2025-08-15 at 10:00.",
            },
        )
        appt = FakeAppointmentClient()
        tts = FakeTTSProvider()
        redis = FakeRedis()
        pipeline = _build_pipeline(stt, llm, appt, tts, redis)
        return pipeline, redis, appt

    @pytest.mark.asyncio
    async def test_booking_produces_audio_response(self, setup):
        pipeline, redis, appt = setup
        session_id = "sess-book-1"
        session_mem = SessionMemory(redis=redis)
        await session_mem.create_session(session_id, "patient-1")

        audio_out, breakdown = await pipeline.process_audio(
            session_id, _audio_stream()
        )

        # Collect audio output
        chunks = []
        async for chunk in audio_out:
            chunks.append(chunk)

        assert len(chunks) > 0, "Pipeline should produce audio output"
        audio_text = b"".join(chunks).decode()
        assert "Dr. Smith" in audio_text or "booked" in audio_text.lower()

    @pytest.mark.asyncio
    async def test_booking_invokes_appointment_service(self, setup):
        pipeline, redis, appt = setup
        session_id = "sess-book-2"
        session_mem = SessionMemory(redis=redis)
        await session_mem.create_session(session_id, "patient-1")

        await pipeline.process_audio(session_id, _audio_stream())

        assert len(appt._booked) == 1, "Appointment service should be called once"
        assert appt._booked[0]["doctor_name"] == "Dr. Smith"

    @pytest.mark.asyncio
    async def test_booking_records_latency_breakdown(self, setup):
        pipeline, redis, _ = setup
        session_id = "sess-book-3"
        session_mem = SessionMemory(redis=redis)
        await session_mem.create_session(session_id, "patient-1")

        _, breakdown = await pipeline.process_audio(session_id, _audio_stream())

        # All component timings should be non-negative
        assert breakdown.stt_ms >= 0
        assert breakdown.language_detection_ms >= 0
        assert breakdown.llm_ms >= 0
        assert breakdown.tool_orchestration_ms >= 0
        assert breakdown.tts_ms >= 0
        # Total should equal the sum of components
        expected_total = (
            breakdown.stt_ms
            + breakdown.language_detection_ms
            + breakdown.llm_ms
            + breakdown.tool_orchestration_ms
            + breakdown.tts_ms
        )
        assert abs(breakdown.total_ms - expected_total) < 0.01


class TestEndToEndRescheduling:
    """Test 2: Rescheduling flow through the pipeline."""

    @pytest.fixture()
    def setup(self):
        appt_id = str(uuid.uuid4())
        stt = FakeSTTEngine(f"Reschedule my appointment {appt_id} to next Friday at 2pm")
        llm = FakeLLMClient()
        llm.set_response(
            "reschedule",
            {
                "intent": "reschedule_appointment",
                "entities": {
                    "appointment_id": appt_id,
                    "date": "2025-08-22",
                    "time": "14:00",
                },
                "response_text": "Your appointment has been rescheduled to 2025-08-22 at 14:00.",
            },
        )
        appt = FakeAppointmentClient()
        tts = FakeTTSProvider()
        redis = FakeRedis()
        pipeline = _build_pipeline(stt, llm, appt, tts, redis)
        return pipeline, redis, appt, appt_id

    @pytest.mark.asyncio
    async def test_rescheduling_produces_audio(self, setup):
        pipeline, redis, appt, appt_id = setup
        session_id = "sess-resched-1"
        await SessionMemory(redis=redis).create_session(session_id, "patient-2")

        audio_out, breakdown = await pipeline.process_audio(
            session_id, _audio_stream()
        )
        chunks = [c async for c in audio_out]
        assert len(chunks) > 0

    @pytest.mark.asyncio
    async def test_rescheduling_calls_service(self, setup):
        pipeline, redis, appt, appt_id = setup
        session_id = "sess-resched-2"
        await SessionMemory(redis=redis).create_session(session_id, "patient-2")

        await pipeline.process_audio(session_id, _audio_stream())

        assert len(appt._rescheduled) == 1
        assert appt._rescheduled[0]["appointment_id"] == appt_id


class TestEndToEndCancellation:
    """Test 3: Cancellation flow through the pipeline."""

    @pytest.fixture()
    def setup(self):
        appt_id = str(uuid.uuid4())
        stt = FakeSTTEngine(f"Cancel my appointment {appt_id}")
        llm = FakeLLMClient()
        llm.set_response(
            "cancel",
            {
                "intent": "cancel_appointment",
                "entities": {"appointment_id": appt_id},
                "response_text": "Your appointment has been cancelled.",
            },
        )
        appt = FakeAppointmentClient()
        tts = FakeTTSProvider()
        redis = FakeRedis()
        pipeline = _build_pipeline(stt, llm, appt, tts, redis)
        return pipeline, redis, appt, appt_id

    @pytest.mark.asyncio
    async def test_cancellation_produces_audio(self, setup):
        pipeline, redis, appt, appt_id = setup
        session_id = "sess-cancel-1"
        await SessionMemory(redis=redis).create_session(session_id, "patient-3")

        audio_out, _ = await pipeline.process_audio(session_id, _audio_stream())
        chunks = [c async for c in audio_out]
        assert len(chunks) > 0

    @pytest.mark.asyncio
    async def test_cancellation_calls_service(self, setup):
        pipeline, redis, appt, appt_id = setup
        session_id = "sess-cancel-2"
        await SessionMemory(redis=redis).create_session(session_id, "patient-3")

        await pipeline.process_audio(session_id, _audio_stream())

        assert appt_id in appt._cancelled


# ============================================================================
# Task 10.3 — Session-to-persistent memory transfer & patient history loading
# ============================================================================


class TestSessionToPersistentMemoryTransfer:
    """Verify that ending a session persists the summary to PostgreSQL."""

    @pytest.fixture()
    def setup(self):
        redis = FakeRedis()
        db = FakeDB()
        db.add_patient("patient-100", "Alice", "en")
        session_mem = SessionMemory(redis=redis)
        persistent_mem = PersistentMemory(db=db)
        return session_mem, persistent_mem, db

    @pytest.mark.asyncio
    async def test_session_end_persists_summary(self, setup):
        session_mem, persistent_mem, db = setup
        session_id = "sess-persist-1"
        patient_id = "patient-100"

        # Create session and add turns
        await session_mem.create_session(session_id, patient_id)
        now = datetime.now(timezone.utc).isoformat()
        await session_mem.add_turn(
            session_id,
            ConversationTurn(
                role="patient",
                text="Book an appointment",
                intent=Intent.BOOK,
                entities={"doctor_name": "Dr. Smith"},
                timestamp=now,
            ),
        )
        await session_mem.add_turn(
            session_id,
            ConversationTurn(
                role="agent",
                text="Booked for you.",
                intent=Intent.BOOK,
                entities={},
                timestamp=now,
            ),
        )

        # End session → produces summary
        summary = await session_mem.end_session(session_id)
        assert summary.session_id == session_id
        assert summary.patient_id == patient_id
        assert summary.turns_count == 2

        # Persist summary to PostgreSQL via PersistentMemory
        await persistent_mem.store_session_summary(patient_id, summary)

        # Verify it landed in the DB
        rows = db._tables["interaction_history"]
        assert len(rows) == 1
        assert rows[0]["patient_id"] == patient_id
        assert rows[0]["session_id"] == session_id

    @pytest.mark.asyncio
    async def test_session_deleted_from_redis_after_end(self, setup):
        session_mem, _, _ = setup
        session_id = "sess-persist-2"
        await session_mem.create_session(session_id, "patient-100")
        await session_mem.end_session(session_id)

        ctx = await session_mem.get_context(session_id)
        assert ctx is None, "Session should be removed from Redis after end"


class TestPatientHistoryLoading:
    """Verify that a new session can load patient history from PersistentMemory."""

    @pytest.fixture()
    def setup(self):
        db = FakeDB()
        patient_id = "patient-200"
        db.add_patient(patient_id, "Bob", "hi")
        db.add_appointment(patient_id, "dr-jones", "2025-07-01")
        db.add_appointment(patient_id, "dr-jones", "2025-06-15")
        persistent_mem = PersistentMemory(db=db)
        return persistent_mem, patient_id

    @pytest.mark.asyncio
    async def test_load_patient_history(self, setup):
        persistent_mem, patient_id = setup

        history = await persistent_mem.get_patient_history(patient_id)

        assert history is not None
        assert history.patient_id == patient_id
        assert history.name == "Bob"
        assert history.preferred_language == Language.HI
        assert len(history.past_appointments) == 2
        assert "dr-jones" in history.preferred_doctors

    @pytest.mark.asyncio
    async def test_new_session_uses_patient_history(self, setup):
        """Simulate a new session that loads history and feeds it to the LLM."""
        persistent_mem, patient_id = setup

        history = await persistent_mem.get_patient_history(patient_id)
        assert history is not None

        # Build a pipeline with the history available
        fake_llm = FakeLLMClient()
        fake_llm.set_response(
            "book",
            {
                "intent": "book_appointment",
                "entities": {
                    "doctor_name": "Dr. Jones",
                    "date": "2025-09-01",
                    "time": "09:00",
                },
                "response_text": "Booked with Dr. Jones.",
            },
        )
        llm_agent = LLMAgent(client=fake_llm)

        # Process with patient history context
        session_ctx = SessionContext(
            session_id="new-sess",
            patient_id=patient_id,
            language=Language.HI,
            turns=[],
            extracted_entities={},
        )
        response = await llm_agent.process(
            text="Book with Dr. Jones",
            language="hi",
            session_context=session_ctx,
            patient_history=history,
        )

        assert response.intent == Intent.BOOK
        assert response.entities.get("doctor_name") == "Dr. Jones"

    @pytest.mark.asyncio
    async def test_no_history_for_unknown_patient(self, setup):
        persistent_mem, _ = setup
        history = await persistent_mem.get_patient_history("unknown-patient")
        assert history is None
