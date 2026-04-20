"""Session Memory - Redis-backed short-term conversation context with 30-minute TTL.

Uses an async Redis interface for storing session state. For testability,
accepts any object implementing the async Redis protocol (get/set/delete/expire).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from agent.models import (
    ConversationTurn,
    Intent,
    Language,
    SessionContext,
    SessionSummary,
)
from memory.redis_schema import (
    SESSION_TTL,
    deserialize_session,
    serialize_session,
    session_key,
)


class AsyncRedisLike(Protocol):
    """Minimal async Redis interface for dependency injection."""

    async def get(self, key: str) -> Optional[bytes | str]: ...
    async def set(self, key: str, value: str, ex: Optional[int] = None) -> Any: ...
    async def delete(self, key: str) -> Any: ...
    async def expire(self, key: str, time: int) -> Any: ...


class SessionMemory:
    """Redis-backed session context storage with 30-minute TTL.

    Each interaction refreshes the TTL so idle sessions expire automatically.
    """

    def __init__(self, redis: AsyncRedisLike) -> None:
        self._redis = redis

    async def create_session(self, session_id: str, patient_id: str) -> None:
        """Create a new empty session in Redis with the configured TTL."""
        ctx = SessionContext(
            session_id=session_id,
            patient_id=patient_id,
            language=Language.EN,
            turns=[],
            extracted_entities={},
        )
        key = session_key(session_id)
        await self._redis.set(key, serialize_session(ctx), ex=SESSION_TTL)

    async def get_context(self, session_id: str) -> Optional[SessionContext]:
        """Retrieve the current session context, refreshing the TTL."""
        key = session_key(session_id)
        raw = await self._redis.get(key)
        if raw is None:
            return None
        # Refresh TTL on every read (activity-based expiry)
        await self._redis.expire(key, SESSION_TTL)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return deserialize_session(raw)

    async def add_turn(self, session_id: str, turn: ConversationTurn) -> None:
        """Append a conversation turn to the session and refresh TTL."""
        key = session_key(session_id)
        raw = await self._redis.get(key)
        if raw is None:
            raise KeyError(f"Session {session_id} not found")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        ctx = deserialize_session(raw)
        ctx.turns.append(turn)
        # Merge any new entities from this turn
        if turn.entities:
            ctx.extracted_entities.update(turn.entities)
        await self._redis.set(key, serialize_session(ctx), ex=SESSION_TTL)

    async def end_session(self, session_id: str) -> SessionSummary:
        """End a session: build a summary, delete from Redis, and return the summary."""
        key = session_key(session_id)
        raw = await self._redis.get(key)
        if raw is None:
            raise KeyError(f"Session {session_id} not found")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        ctx = deserialize_session(raw)

        # Build summary
        intents_used = list(
            {t.intent.value for t in ctx.turns if t.intent is not None}
        )
        now = datetime.now(timezone.utc).isoformat()
        started_at = ctx.turns[0].timestamp if ctx.turns else now
        summary = SessionSummary(
            session_id=ctx.session_id,
            patient_id=ctx.patient_id,
            language=ctx.language,
            turns_count=len(ctx.turns),
            intents_used=intents_used,
            extracted_entities=ctx.extracted_entities,
            summary_text=f"Session with {len(ctx.turns)} turns",
            started_at=started_at,
            ended_at=now,
        )

        # Remove session from Redis
        await self._redis.delete(key)
        return summary
