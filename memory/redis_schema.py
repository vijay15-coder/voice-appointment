"""Redis session structure, key schema, and TTL configuration.

Defines key patterns, TTL constants, and serialization helpers for
storing/retrieving SessionContext data in Redis as JSON.
"""

import json
from datetime import datetime, timezone
from typing import Optional

from agent.models import ConversationTurn, Intent, Language, SessionContext

# ---------------------------------------------------------------------------
# Key patterns
# ---------------------------------------------------------------------------

SESSION_KEY_PREFIX = "session"


def session_key(session_id: str) -> str:
    """Build the Redis key for a given session.

    Pattern: ``session:{session_id}``
    """
    return f"{SESSION_KEY_PREFIX}:{session_id}"


# ---------------------------------------------------------------------------
# TTL configuration (seconds)
# ---------------------------------------------------------------------------

SESSION_TTL: int = 1800  # 30 minutes – refreshed on each interaction
RECONNECTION_TTL: int = 300  # 5 minutes – for connection-drop recovery


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _serialize_turn(turn: ConversationTurn) -> dict:
    """Convert a ConversationTurn dataclass to a JSON-safe dict."""
    return {
        "role": turn.role,
        "text": turn.text,
        "intent": turn.intent.value if turn.intent is not None else None,
        "entities": turn.entities,
        "timestamp": turn.timestamp,
    }


def _deserialize_turn(data: dict) -> ConversationTurn:
    """Reconstruct a ConversationTurn from a dict."""
    raw_intent = data.get("intent")
    intent: Optional[Intent] = Intent(raw_intent) if raw_intent is not None else None
    return ConversationTurn(
        role=data["role"],
        text=data["text"],
        intent=intent,
        entities=data.get("entities", {}),
        timestamp=data["timestamp"],
    )


def serialize_session(ctx: SessionContext) -> str:
    """Serialize a SessionContext to a JSON string for Redis storage."""
    payload = {
        "session_id": ctx.session_id,
        "patient_id": ctx.patient_id,
        "language": ctx.language.value,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "turns": [_serialize_turn(t) for t in ctx.turns],
        "extracted_entities": ctx.extracted_entities,
    }
    return json.dumps(payload)


def deserialize_session(raw: str) -> SessionContext:
    """Deserialize a JSON string from Redis into a SessionContext."""
    data: dict = json.loads(raw)
    return SessionContext(
        session_id=data["session_id"],
        patient_id=data["patient_id"],
        language=Language(data["language"]),
        turns=[_deserialize_turn(t) for t in data.get("turns", [])],
        extracted_entities=data.get("extracted_entities", {}),
    )
