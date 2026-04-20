"""Smoke tests for Voice AI Clinical Booking system components.

Task 10.4: TTS in all 3 languages, Redis/PostgreSQL connectivity,
WebSocket ping, campaign queue.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

import pytest

from agent.models import (
    ConversationTurn,
    Intent,
    Language,
    SessionContext,
    SessionSummary,
)
from memory.persistent_memory import PersistentMemory
from memory.session_memory import SessionMemory
from scheduler.campaign_scheduler import (
    CallOutcome,
    Campaign,
    CampaignScheduler,
    CampaignType,
)
from services.tts_engine import TTSEngine


# ---------------------------------------------------------------------------
# Shared stubs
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


class FakeDB:
    """In-memory PostgreSQL stub."""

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
        elif "INSERT INTO appointments" in query:
            self._tables["appointments"].append(dict(params))
        elif "UPDATE patients" in query:
            for row in self._tables["patients"]:
                if row["id"] == params.get("pid"):
                    if "lang" in params:
                        row["preferred_language"] = params["lang"]

    def add_patient(self, pid: str, name: str, lang: str = "en") -> None:
        self._tables["patients"].append(
            {"id": pid, "name": name, "preferred_language": lang}
        )


class FakeTTSProvider:
    """TTS provider stub returning dummy audio."""

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        async def _gen():
            yield f"[audio:{language}] {text}".encode()

        return _gen()


# ---------------------------------------------------------------------------
# Campaign scheduler stubs
# ---------------------------------------------------------------------------


class FakeTelephony:
    async def place_call(
        self, patient_id: str, message: str, language: str
    ) -> CallOutcome:
        return CallOutcome.ANSWERED


class FakeTaskQueue:
    def __init__(self) -> None:
        self.tasks: list[dict] = []

    async def enqueue(
        self, task_name: str, kwargs: dict, eta: Optional[str] = None
    ) -> str:
        task_id = str(uuid.uuid4())
        self.tasks.append(
            {"id": task_id, "task_name": task_name, "kwargs": kwargs, "eta": eta}
        )
        return task_id


class FakeLanguageLookup:
    def __init__(self, lang: Language = Language.EN) -> None:
        self._lang = lang

    async def get_preferred_language(self, patient_id: str) -> Language:
        return self._lang


class FakeIntentProcessor:
    async def process_response(
        self, patient_id: str, text: str, language: str
    ) -> Optional[str]:
        return "general_inquiry"


class FakeCampaignStore:
    def __init__(self) -> None:
        self.records: dict[str, dict] = {}

    async def save(self, record: dict) -> None:
        self.records[record["campaign_id"]] = record

    async def update(self, campaign_id: str, fields: dict) -> None:
        if campaign_id in self.records:
            self.records[campaign_id].update(fields)

    async def get(self, campaign_id: str) -> Optional[dict]:
        return self.records.get(campaign_id)


# ============================================================================
# Smoke Test: TTS generates audio in EN, HI, TA
# ============================================================================


class TestTTSAllLanguages:
    """TTS engine should produce audio output for all three supported languages."""

    @pytest.mark.asyncio
    async def test_tts_english(self):
        engine = TTSEngine(provider=FakeTTSProvider())
        stream = await engine.synthesize("Hello, your appointment is confirmed.", "en")
        chunks = [c async for c in stream]
        assert len(chunks) > 0
        assert b"en" in chunks[0]

    @pytest.mark.asyncio
    async def test_tts_hindi(self):
        engine = TTSEngine(provider=FakeTTSProvider())
        stream = await engine.synthesize("आपकी अपॉइंटमेंट बुक हो गई है।", "hi")
        chunks = [c async for c in stream]
        assert len(chunks) > 0
        assert b"hi" in chunks[0]

    @pytest.mark.asyncio
    async def test_tts_tamil(self):
        engine = TTSEngine(provider=FakeTTSProvider())
        stream = await engine.synthesize("உங்கள் சந்திப்பு பதிவு செய்யப்பட்டது.", "ta")
        chunks = [c async for c in stream]
        assert len(chunks) > 0
        assert b"ta" in chunks[0]


# ============================================================================
# Smoke Test: Redis session CRUD
# ============================================================================


class TestRedisSessionCRUD:
    """Redis-backed session memory should support create, read, update, delete."""

    @pytest.fixture()
    def mem(self):
        return SessionMemory(redis=FakeRedis())

    @pytest.mark.asyncio
    async def test_create_and_read(self, mem):
        await mem.create_session("s1", "p1")
        ctx = await mem.get_context("s1")
        assert ctx is not None
        assert ctx.session_id == "s1"
        assert ctx.patient_id == "p1"
        assert ctx.turns == []

    @pytest.mark.asyncio
    async def test_add_turn_and_read(self, mem):
        await mem.create_session("s2", "p2")
        now = datetime.now(timezone.utc).isoformat()
        await mem.add_turn(
            "s2",
            ConversationTurn(
                role="patient",
                text="Hello",
                intent=Intent.GENERAL_INQUIRY,
                entities={},
                timestamp=now,
            ),
        )
        ctx = await mem.get_context("s2")
        assert ctx is not None
        assert len(ctx.turns) == 1
        assert ctx.turns[0].text == "Hello"

    @pytest.mark.asyncio
    async def test_end_session_deletes(self, mem):
        await mem.create_session("s3", "p3")
        await mem.end_session("s3")
        ctx = await mem.get_context("s3")
        assert ctx is None

    @pytest.mark.asyncio
    async def test_get_nonexistent_session(self, mem):
        ctx = await mem.get_context("nonexistent")
        assert ctx is None


# ============================================================================
# Smoke Test: PostgreSQL patient/appointment CRUD
# ============================================================================


class TestPostgreSQLCRUD:
    """PersistentMemory should read patients and store interaction history."""

    @pytest.fixture()
    def setup(self):
        db = FakeDB()
        db.add_patient("p-pg-1", "Charlie", "ta")
        return PersistentMemory(db=db), db

    @pytest.mark.asyncio
    async def test_get_patient_history(self, setup):
        pm, _ = setup
        history = await pm.get_patient_history("p-pg-1")
        assert history is not None
        assert history.name == "Charlie"
        assert history.preferred_language == Language.TA

    @pytest.mark.asyncio
    async def test_store_session_summary(self, setup):
        pm, db = setup
        summary = SessionSummary(
            session_id="sess-pg",
            patient_id="p-pg-1",
            language=Language.TA,
            turns_count=3,
            intents_used=["book_appointment"],
            extracted_entities={"doctor_name": "Dr. Ravi"},
            summary_text="Session with 3 turns",
            started_at=datetime.now(timezone.utc).isoformat(),
            ended_at=datetime.now(timezone.utc).isoformat(),
        )
        await pm.store_session_summary("p-pg-1", summary)
        rows = db._tables["interaction_history"]
        assert len(rows) == 1
        assert rows[0]["session_id"] == "sess-pg"

    @pytest.mark.asyncio
    async def test_unknown_patient_returns_none(self, setup):
        pm, _ = setup
        history = await pm.get_patient_history("unknown")
        assert history is None


# ============================================================================
# Smoke Test: WebSocket accepts connections and responds to ping
# ============================================================================


class FakeWebSocket:
    """Minimal WebSocket stub for smoke testing the gateway."""

    def __init__(self) -> None:
        self.accepted = False
        self._send_queue: list[bytes] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_bytes(self, data: bytes) -> None:
        self._send_queue.append(data)

    async def receive_bytes(self) -> bytes:
        raise Exception("No data")  # simulate immediate disconnect


class TestWebSocketPing:
    """WebSocket gateway should accept connections."""

    @pytest.mark.asyncio
    async def test_websocket_connect(self):
        from agent.websocket_gateway import WebSocketGateway

        redis = FakeRedis()
        session_mem = SessionMemory(redis=redis)
        gw = WebSocketGateway(session_memory=session_mem)

        ws = FakeWebSocket()
        session_id = await gw.connect(ws, "ws-smoke-1", "patient-ws")

        assert session_id == "ws-smoke-1"
        assert ws.accepted is True
        assert gw.is_connected("ws-smoke-1")

    @pytest.mark.asyncio
    async def test_websocket_disconnect(self):
        from agent.websocket_gateway import WebSocketGateway

        redis = FakeRedis()
        session_mem = SessionMemory(redis=redis)
        gw = WebSocketGateway(session_memory=session_mem)

        ws = FakeWebSocket()
        await gw.connect(ws, "ws-smoke-2", "patient-ws")
        await gw.disconnect("ws-smoke-2")

        assert not gw.is_connected("ws-smoke-2")


# ============================================================================
# Smoke Test: Campaign scheduler enqueue and dequeue
# ============================================================================


class TestCampaignQueue:
    """Campaign scheduler should enqueue campaigns and initiate calls."""

    @pytest.fixture()
    def scheduler(self):
        telephony = FakeTelephony()
        queue = FakeTaskQueue()
        lang_lookup = FakeLanguageLookup(Language.EN)
        intent_proc = FakeIntentProcessor()
        store = FakeCampaignStore()
        sched = CampaignScheduler(
            telephony=telephony,
            task_queue=queue,
            language_lookup=lang_lookup,
            intent_processor=intent_proc,
            store=store,
        )
        return sched, queue, store

    @pytest.mark.asyncio
    async def test_enqueue_campaign(self, scheduler):
        sched, queue, store = scheduler
        campaign = Campaign(
            campaign_type=CampaignType.APPOINTMENT_REMINDER,
            patient_id="p-camp-1",
            message="Reminder: appointment tomorrow",
            scheduled_at=datetime.now(timezone.utc).isoformat(),
        )
        campaign_id = await sched.schedule_campaign(campaign)

        assert campaign_id is not None
        assert len(queue.tasks) == 1
        assert queue.tasks[0]["task_name"] == "initiate_call"
        assert campaign_id in store.records

    @pytest.mark.asyncio
    async def test_initiate_call(self, scheduler):
        sched, _, _ = scheduler
        result = await sched.initiate_call(
            patient_id="p-camp-2",
            campaign_type="appointment_reminder",
            message="Your appointment is tomorrow",
        )
        assert result.outcome == CallOutcome.ANSWERED
        assert result.language == Language.EN

    @pytest.mark.asyncio
    async def test_enqueue_all_campaign_types(self, scheduler):
        sched, queue, _ = scheduler
        for ct in CampaignType:
            campaign = Campaign(
                campaign_type=ct,
                patient_id="p-camp-all",
                message="Test message",
                scheduled_at=datetime.now(timezone.utc).isoformat(),
            )
            await sched.schedule_campaign(campaign)

        assert len(queue.tasks) == 3  # one per campaign type
