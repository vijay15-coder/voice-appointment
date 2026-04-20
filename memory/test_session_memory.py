"""Tests for SessionMemory — property-based and unit tests.

Property 13: Session Memory Round-Trip
  For any sequence of conversation turns added to a session, retrieving the
  session context SHALL return all turns in order, associated with the correct
  session_id and patient_id.

Unit tests:
  - Session TTL expiry (mock time advancement)
  - Session persistence on WebSocket disconnect (end_session triggers store)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.models import (
    ConversationTurn,
    Intent,
    Language,
    SessionSummary,
)
from memory.session_memory import SessionMemory


# ---------------------------------------------------------------------------
# In-memory Redis mock (fakeredis pattern)
# ---------------------------------------------------------------------------


class FakeRedis:
    """Minimal async Redis mock backed by a plain dict."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self._ttls: dict[str, int] = {}
        self._expired: set[str] = set()

    async def get(self, key: str) -> Optional[str]:
        if key in self._expired:
            self._store.pop(key, None)
            self._ttls.pop(key, None)
            return None
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> None:
        self._store[key] = value
        if ex is not None:
            self._ttls[key] = ex

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)
        self._ttls.pop(key, None)

    async def expire(self, key: str, time: int) -> None:
        self._ttls[key] = time

    # Test helpers
    def simulate_expiry(self, key: str) -> None:
        """Simulate TTL expiry by marking a key as expired."""
        self._expired.add(key)

    def get_ttl(self, key: str) -> Optional[int]:
        return self._ttls.get(key)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

_roles = st.sampled_from(["patient", "agent"])
_intents = st.one_of(st.none(), st.sampled_from(list(Intent)))
_timestamps = st.from_regex(
    r"2025-0[1-9]-[012][0-9]T[01][0-9]:[0-5][0-9]:[0-5][0-9]Z", fullmatch=True
)
_entity_keys = st.sampled_from(["doctor_name", "date", "time", "appointment_type"])
_entities = st.dictionaries(keys=_entity_keys, values=st.text(min_size=1, max_size=30), max_size=3)

_turn_strategy = st.builds(
    ConversationTurn,
    role=_roles,
    text=st.text(min_size=1, max_size=100),
    intent=_intents,
    entities=_entities,
    timestamp=_timestamps,
)


# ---------------------------------------------------------------------------
# Property 13: Session Memory Round-Trip
# ---------------------------------------------------------------------------


class TestProperty13SessionMemoryRoundTrip:
    """**Validates: Requirements 9.1, 9.2, 9.4**

    Property 13: For any sequence of conversation turns added to a session,
    retrieving the session context SHALL return all turns in order, associated
    with the correct session_id and patient_id.
    """

    @given(turns=st.lists(_turn_strategy, min_size=1, max_size=20))
    @settings(max_examples=100, deadline=None)
    async def test_all_turns_retrievable_in_order(
        self, turns: list[ConversationTurn]
    ) -> None:
        """Feature: voice-ai-clinical-booking, Property 13: Session Memory Round-Trip"""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        sid = "prop13-sess"
        pid = "prop13-patient"

        await mem.create_session(sid, pid)

        for turn in turns:
            await mem.add_turn(sid, turn)

        ctx = await mem.get_context(sid)
        assert ctx is not None
        assert ctx.session_id == sid
        assert ctx.patient_id == pid
        assert len(ctx.turns) == len(turns)

        for original, retrieved in zip(turns, ctx.turns):
            assert retrieved.role == original.role
            assert retrieved.text == original.text
            assert retrieved.intent == original.intent
            assert retrieved.timestamp == original.timestamp

    @given(turns=st.lists(_turn_strategy, min_size=1, max_size=10))
    @settings(max_examples=100, deadline=None)
    async def test_session_ids_match(
        self, turns: list[ConversationTurn]
    ) -> None:
        """Feature: voice-ai-clinical-booking, Property 13: Session Memory Round-Trip"""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        sid = "roundtrip-sess"
        pid = "roundtrip-patient"

        await mem.create_session(sid, pid)
        for turn in turns:
            await mem.add_turn(sid, turn)

        ctx = await mem.get_context(sid)
        assert ctx is not None
        assert ctx.session_id == sid
        assert ctx.patient_id == pid


# ---------------------------------------------------------------------------
# Unit tests — Task 6.5
# ---------------------------------------------------------------------------


class TestSessionTTLExpiry:
    """Unit tests for session TTL expiry behaviour."""

    async def test_session_returns_none_after_ttl_expiry(self) -> None:
        """After TTL expires, get_context should return None."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        sid = "ttl-sess"

        await mem.create_session(sid, "pat-1")
        ctx = await mem.get_context(sid)
        assert ctx is not None

        # Simulate TTL expiry
        redis.simulate_expiry("session:ttl-sess")
        ctx = await mem.get_context(sid)
        assert ctx is None

    async def test_add_turn_raises_after_ttl_expiry(self) -> None:
        """add_turn should raise KeyError if session has expired."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        sid = "ttl-sess-2"

        await mem.create_session(sid, "pat-2")
        redis.simulate_expiry("session:ttl-sess-2")

        turn = ConversationTurn(
            role="patient",
            text="Hello",
            intent=None,
            entities={},
            timestamp="2025-01-15T10:00:00Z",
        )
        with pytest.raises(KeyError):
            await mem.add_turn(sid, turn)

    async def test_ttl_is_set_on_create(self) -> None:
        """create_session should set the 1800s TTL."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        await mem.create_session("s1", "p1")
        assert redis.get_ttl("session:s1") == 1800

    async def test_ttl_refreshed_on_get_context(self) -> None:
        """get_context should refresh the TTL."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        await mem.create_session("s2", "p2")
        # Manually lower TTL to simulate time passing
        redis._ttls["session:s2"] = 500
        await mem.get_context("s2")
        assert redis.get_ttl("session:s2") == 1800

    async def test_ttl_refreshed_on_add_turn(self) -> None:
        """add_turn should refresh the TTL."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        await mem.create_session("s3", "p3")
        redis._ttls["session:s3"] = 100
        turn = ConversationTurn(
            role="agent", text="Hi", intent=None, entities={}, timestamp="2025-01-15T10:00:00Z"
        )
        await mem.add_turn("s3", turn)
        assert redis.get_ttl("session:s3") == 1800


class TestSessionPersistenceOnDisconnect:
    """Unit tests for session persistence when WebSocket disconnects (end_session)."""

    async def test_end_session_returns_summary(self) -> None:
        """end_session should return a SessionSummary with correct fields."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        sid = "disc-sess"
        pid = "disc-patient"

        await mem.create_session(sid, pid)
        turn = ConversationTurn(
            role="patient",
            text="Book appointment",
            intent=Intent.BOOK,
            entities={"doctor_name": "Dr. Smith"},
            timestamp="2025-01-15T10:00:00Z",
        )
        await mem.add_turn(sid, turn)

        summary = await mem.end_session(sid)
        assert isinstance(summary, SessionSummary)
        assert summary.session_id == sid
        assert summary.patient_id == pid
        assert summary.turns_count == 1
        assert "book_appointment" in summary.intents_used
        assert summary.extracted_entities.get("doctor_name") == "Dr. Smith"

    async def test_end_session_removes_from_redis(self) -> None:
        """After end_session, the session key should be gone from Redis."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        await mem.create_session("rm-sess", "rm-pat")
        await mem.end_session("rm-sess")
        ctx = await mem.get_context("rm-sess")
        assert ctx is None

    async def test_end_session_raises_for_missing_session(self) -> None:
        """end_session should raise KeyError for a non-existent session."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        with pytest.raises(KeyError):
            await mem.end_session("nonexistent")

    async def test_end_session_triggers_store_session_summary(self) -> None:
        """Simulates the WebSocket disconnect flow: end_session produces a
        summary that can be passed to PersistentMemory.store_session_summary."""
        redis = FakeRedis()
        mem = SessionMemory(redis)
        sid = "ws-disc"
        pid = "ws-pat"

        await mem.create_session(sid, pid)
        await mem.add_turn(
            sid,
            ConversationTurn(
                role="patient",
                text="Cancel my appointment",
                intent=Intent.CANCEL,
                entities={"appointment_id": "appt-123"},
                timestamp="2025-01-15T11:00:00Z",
            ),
        )

        summary = await mem.end_session(sid)

        # Verify the summary is suitable for PersistentMemory.store_session_summary
        assert summary.session_id == sid
        assert summary.patient_id == pid
        assert summary.language == Language.EN
        assert summary.turns_count == 1
        assert "cancel_appointment" in summary.intents_used
