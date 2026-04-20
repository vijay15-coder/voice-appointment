"""Tests for memory/redis_schema.py – key schema, TTL constants, and serialization."""

import json

from agent.models import ConversationTurn, Intent, Language, SessionContext
from memory.redis_schema import (
    RECONNECTION_TTL,
    SESSION_KEY_PREFIX,
    SESSION_TTL,
    deserialize_session,
    serialize_session,
    session_key,
)


# ---------------------------------------------------------------------------
# Key schema
# ---------------------------------------------------------------------------


def test_session_key_format():
    assert session_key("abc-123") == "session:abc-123"


def test_session_key_prefix_constant():
    assert SESSION_KEY_PREFIX == "session"


# ---------------------------------------------------------------------------
# TTL constants
# ---------------------------------------------------------------------------


def test_session_ttl_is_1800():
    assert SESSION_TTL == 1800


def test_reconnection_ttl_is_300():
    assert RECONNECTION_TTL == 300


# ---------------------------------------------------------------------------
# Round-trip serialization
# ---------------------------------------------------------------------------


def _make_session(
    session_id: str = "sess-1",
    patient_id: str = "pat-1",
    language: Language = Language.EN,
    turns: list | None = None,
    entities: dict | None = None,
) -> SessionContext:
    return SessionContext(
        session_id=session_id,
        patient_id=patient_id,
        language=language,
        turns=turns or [],
        extracted_entities=entities or {},
    )


def test_round_trip_empty_session():
    ctx = _make_session()
    restored = deserialize_session(serialize_session(ctx))
    assert restored.session_id == ctx.session_id
    assert restored.patient_id == ctx.patient_id
    assert restored.language == ctx.language
    assert restored.turns == []
    assert restored.extracted_entities == {}


def test_round_trip_with_turns():
    turn = ConversationTurn(
        role="patient",
        text="Book an appointment",
        intent=Intent.BOOK,
        entities={"doctor_name": "Dr. Smith"},
        timestamp="2025-01-15T10:00:00Z",
    )
    ctx = _make_session(turns=[turn])
    restored = deserialize_session(serialize_session(ctx))
    assert len(restored.turns) == 1
    rt = restored.turns[0]
    assert rt.role == "patient"
    assert rt.text == "Book an appointment"
    assert rt.intent == Intent.BOOK
    assert rt.entities == {"doctor_name": "Dr. Smith"}
    assert rt.timestamp == "2025-01-15T10:00:00Z"


def test_round_trip_with_null_intent():
    turn = ConversationTurn(
        role="agent",
        text="How can I help?",
        intent=None,
        entities={},
        timestamp="2025-01-15T10:00:01Z",
    )
    ctx = _make_session(turns=[turn])
    restored = deserialize_session(serialize_session(ctx))
    assert restored.turns[0].intent is None


def test_round_trip_preserves_extracted_entities():
    entities = {"doctor_name": "Dr. Smith", "date": "2025-01-15", "time": "10:00"}
    ctx = _make_session(entities=entities)
    restored = deserialize_session(serialize_session(ctx))
    assert restored.extracted_entities == entities


def test_round_trip_hindi_language():
    ctx = _make_session(language=Language.HI)
    restored = deserialize_session(serialize_session(ctx))
    assert restored.language == Language.HI


def test_round_trip_tamil_language():
    ctx = _make_session(language=Language.TA)
    restored = deserialize_session(serialize_session(ctx))
    assert restored.language == Language.TA


def test_serialized_json_contains_started_at():
    ctx = _make_session()
    raw = serialize_session(ctx)
    data = json.loads(raw)
    assert "started_at" in data


def test_round_trip_multiple_turns_preserves_order():
    turns = [
        ConversationTurn("patient", "Hi", None, {}, "2025-01-15T10:00:00Z"),
        ConversationTurn("agent", "Hello!", None, {}, "2025-01-15T10:00:01Z"),
        ConversationTurn("patient", "Book", Intent.BOOK, {}, "2025-01-15T10:00:02Z"),
    ]
    ctx = _make_session(turns=turns)
    restored = deserialize_session(serialize_session(ctx))
    assert [t.role for t in restored.turns] == ["patient", "agent", "patient"]
    assert [t.text for t in restored.turns] == ["Hi", "Hello!", "Book"]
