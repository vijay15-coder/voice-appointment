"""WebSocket Gateway - Manages persistent WebSocket connections for real-time audio.

Handles WebSocket lifecycle: connect, receive_audio, send_audio, disconnect.
Initializes sessions on connect, persists state on disconnect with 5-minute
reconnection window, and supports barge-in (TTS interruption on new speech).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import AsyncIterator, Optional

from fastapi import WebSocket, WebSocketDisconnect

from agent.models import LatencyBreakdown
from memory.redis_schema import RECONNECTION_TTL, SESSION_TTL, session_key

logger = logging.getLogger(__name__)

# Latency warning threshold in milliseconds
LATENCY_WARNING_THRESHOLD_MS = 450.0


class WebSocketGateway:
    """Manages persistent WebSocket connections for real-time audio streaming.

    Responsibilities:
    - Accept WebSocket connections and initialize sessions
    - Route incoming audio to the streaming pipeline
    - Stream TTS audio back to the client
    - Handle disconnects with session state persistence
    - Support barge-in (stop TTS on new patient speech)
    """

    def __init__(self, session_memory, pipeline=None):
        """Initialize the gateway.

        Args:
            session_memory: SessionMemory instance for Redis-backed session storage.
            pipeline: Optional StreamingPipeline instance for processing audio.
        """
        self._session_memory = session_memory
        self._pipeline = pipeline
        # Active WebSocket connections: session_id -> WebSocket
        self._connections: dict[str, WebSocket] = {}
        # TTS cancellation events: session_id -> asyncio.Event
        self._tts_cancel_events: dict[str, asyncio.Event] = {}

    async def connect(
        self, websocket: WebSocket, session_id: str, patient_id: str
    ) -> str:
        """Accept a WebSocket connection and initialize or restore a session.

        Args:
            websocket: The FastAPI WebSocket instance.
            session_id: Session identifier (may be new or reconnecting).
            patient_id: Patient identifier to associate with the session.

        Returns:
            The session_id used for this connection.
        """
        await websocket.accept()
        self._connections[session_id] = websocket
        self._tts_cancel_events[session_id] = asyncio.Event()

        # Try to restore an existing session (reconnection within TTL)
        existing = await self._session_memory.get_context(session_id)
        if existing is not None:
            logger.info(
                "Restored session %s for patient %s", session_id, patient_id
            )
        else:
            # Create a new session
            await self._session_memory.create_session(session_id, patient_id)
            logger.info(
                "Created new session %s for patient %s", session_id, patient_id
            )

        return session_id

    async def receive_audio(self, session_id: str) -> AsyncIterator[bytes]:
        """Yield audio chunks received from the WebSocket for a given session.

        Args:
            session_id: The session to receive audio from.

        Yields:
            Raw audio bytes from the client.
        """
        ws = self._connections.get(session_id)
        if ws is None:
            return

        try:
            while True:
                data = await ws.receive_bytes()
                # Signal barge-in: if TTS is playing, cancel it
                cancel_event = self._tts_cancel_events.get(session_id)
                if cancel_event is not None:
                    cancel_event.set()
                yield data
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected for session %s", session_id)
        except Exception as exc:
            logger.error(
                "Error receiving audio for session %s: %s", session_id, exc
            )

    async def send_audio(
        self, session_id: str, audio_stream: AsyncIterator[bytes]
    ) -> None:
        """Stream TTS audio chunks back to the client via WebSocket.

        Supports barge-in: stops sending if the cancel event is set.

        Args:
            session_id: The session to send audio to.
            audio_stream: Async iterator of audio bytes from TTS.
        """
        ws = self._connections.get(session_id)
        if ws is None:
            return

        cancel_event = self._tts_cancel_events.get(session_id)

        try:
            async for chunk in audio_stream:
                # Check barge-in before sending each chunk
                if cancel_event is not None and cancel_event.is_set():
                    logger.info("Barge-in detected, stopping TTS for session %s", session_id)
                    break
                await ws.send_bytes(chunk)
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected during send for session %s", session_id)
        except Exception as exc:
            logger.error("Error sending audio for session %s: %s", session_id, exc)

        # Reset the cancel event for the next TTS cycle
        if cancel_event is not None:
            cancel_event.clear()

    async def disconnect(self, session_id: str) -> None:
        """Handle WebSocket disconnection.

        Persists session state with RECONNECTION_TTL (5 minutes) so the
        patient can reconnect and resume the conversation.

        Args:
            session_id: The session being disconnected.
        """
        # Persist session state with reconnection TTL
        try:
            key = session_key(session_id)
            redis = self._session_memory._redis
            await redis.expire(key, RECONNECTION_TTL)
            logger.info(
                "Session %s persisted with %ds reconnection window",
                session_id,
                RECONNECTION_TTL,
            )
        except Exception as exc:
            logger.error(
                "Failed to persist session %s on disconnect: %s",
                session_id,
                exc,
            )

        # Clean up connection state
        self._connections.pop(session_id, None)
        self._tts_cancel_events.pop(session_id, None)

    def trigger_barge_in(self, session_id: str) -> None:
        """Trigger barge-in for a session, stopping any active TTS stream.

        Args:
            session_id: The session to interrupt.
        """
        cancel_event = self._tts_cancel_events.get(session_id)
        if cancel_event is not None:
            cancel_event.set()
            logger.info("Barge-in triggered for session %s", session_id)

    def is_connected(self, session_id: str) -> bool:
        """Check if a session has an active WebSocket connection."""
        return session_id in self._connections

    @staticmethod
    def log_latency(breakdown: LatencyBreakdown) -> None:
        """Log per-component latency breakdown. Warn if total exceeds threshold.

        Args:
            breakdown: LatencyBreakdown with per-component timings.
        """
        logger.info(
            "Latency breakdown: STT=%.1fms, LangDetect=%.1fms, LLM=%.1fms, "
            "ToolOrch=%.1fms, TTS=%.1fms, Total=%.1fms",
            breakdown.stt_ms,
            breakdown.language_detection_ms,
            breakdown.llm_ms,
            breakdown.tool_orchestration_ms,
            breakdown.tts_ms,
            breakdown.total_ms,
        )
        if breakdown.total_ms > LATENCY_WARNING_THRESHOLD_MS:
            logger.warning(
                "Latency exceeded %.0fms threshold: total=%.1fms "
                "(STT=%.1fms, LLM=%.1fms, TTS=%.1fms)",
                LATENCY_WARNING_THRESHOLD_MS,
                breakdown.total_ms,
                breakdown.stt_ms,
                breakdown.llm_ms,
                breakdown.tts_ms,
            )
