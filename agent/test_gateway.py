"""Integration tests for WebSocket Gateway, streaming pipeline, and reconnection.

Tests cover:
- WebSocket lifecycle (connect, receive, send, disconnect)
- Pipeline end-to-end flow (STT → LangDetect → LLM → ToolOrch → TTS)
- Session initialization on connect with patient_id association
- Connection drop handling with 5-minute reconnection window
- Latency logging with per-component breakdown and >450ms warning
- Barge-in support (stop TTS on new speech detection)
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.language_detector import LanguageDetector
from agent.llm_agent import LLMAgent, LLMResponse
from agent.models import (
    ConversationTurn,
    Intent,
    Language,
    LanguageResult,
    LatencyBreakdown,
    SessionContext,
    TranscriptionResult,
)
from agent.pipeline import StreamingPipeline
from agent.stt_engine import STTEngine
from agent.websocket_gateway import (
    LATENCY_WARNING_THRESHOLD_MS,
    WebSocketGateway,
)
from memory.redis_schema import RECONNECTION_TTL, SESSION_TTL
from memory.session_memory import SessionMemory
from services.language_state import SessionLanguageState
from services.tool_orchestrator import ToolOrchestrator, ToolResult
from services.tts_engine import TTSEngine


# ---------------------------------------------------------------------------
# Fake Redis for testing
# ---------------------------------------------------------------------------


class FakeRedis:
    """In-memory async Redis-like store for testing."""

    def __init__(self):
        self._store: dict[str, str] = {}
        self._ttls: dict[str, int] = {}

    async def get(self, key: str) -> Optional[str]:
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> None:
        self._store[key] = value
        if ex is not None:
            self._ttls[key] = ex

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)
        self._ttls.pop(key, None)

    async def expire(self, key: str, time: int) -> None:
        if key in self._store:
            self._ttls[key] = time

    def get_ttl(self, key: str) -> Optional[int]:
        return self._ttls.get(key)


# ---------------------------------------------------------------------------
# Fake WebSocket for testing
# ---------------------------------------------------------------------------


class FakeWebSocket:
    """Simulates a FastAPI WebSocket for testing."""

    def __init__(self):
        self.accepted = False
        self.closed = False
        self.close_code = None
        self.sent_bytes: list[bytes] = []
        self._incoming: asyncio.Queue[bytes] = asyncio.Queue()
        self._disconnect_after: Optional[int] = None
        self._receive_count = 0

    async def accept(self):
        self.accepted = True

    async def close(self, code: int = 1000, reason: str = ""):
        self.closed = True
        self.close_code = code

    async def receive_bytes(self) -> bytes:
        if self._disconnect_after is not None:
            self._receive_count += 1
            if self._receive_count > self._disconnect_after:
                from fastapi import WebSocketDisconnect
                raise WebSocketDisconnect(code=1001)
        try:
            return self._incoming.get_nowait()
        except asyncio.QueueEmpty:
            from fastapi import WebSocketDisconnect
            raise WebSocketDisconnect(code=1000)

    async def send_bytes(self, data: bytes):
        self.sent_bytes.append(data)

    def enqueue_audio(self, data: bytes):
        self._incoming.put_nowait(data)

    def set_disconnect_after(self, n: int):
        """Disconnect after n receive_bytes calls."""
        self._disconnect_after = n


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_session_memory(redis=None) -> SessionMemory:
    return SessionMemory(redis or FakeRedis())


def make_gateway(session_memory=None, pipeline=None) -> WebSocketGateway:
    sm = session_memory or make_session_memory()
    return WebSocketGateway(sm, pipeline)


# ---------------------------------------------------------------------------
# Task 8.1: WebSocket Gateway lifecycle tests
# ---------------------------------------------------------------------------


class TestWebSocketGatewayLifecycle:
    """Tests for connect, receive_audio, send_audio, disconnect."""

    async def test_connect_accepts_websocket_and_creates_session(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        sid = await gw.connect(ws, "sess-1", "patient-1")

        assert sid == "sess-1"
        assert ws.accepted is True
        assert gw.is_connected("sess-1")
        # Session should exist in Redis
        ctx = await sm.get_context("sess-1")
        assert ctx is not None
        assert ctx.patient_id == "patient-1"

    async def test_receive_audio_yields_chunks(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()
        ws.enqueue_audio(b"chunk1")
        ws.enqueue_audio(b"chunk2")
        ws.set_disconnect_after(2)

        await gw.connect(ws, "sess-2", "patient-2")

        chunks = []
        async for chunk in gw.receive_audio("sess-2"):
            chunks.append(chunk)

        assert chunks == [b"chunk1", b"chunk2"]

    async def test_send_audio_streams_to_client(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        await gw.connect(ws, "sess-3", "patient-3")

        async def audio_gen():
            yield b"audio-a"
            yield b"audio-b"

        await gw.send_audio("sess-3", audio_gen())

        assert ws.sent_bytes == [b"audio-a", b"audio-b"]

    async def test_disconnect_cleans_up_connection(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        await gw.connect(ws, "sess-4", "patient-4")
        assert gw.is_connected("sess-4")

        await gw.disconnect("sess-4")
        assert not gw.is_connected("sess-4")

    async def test_receive_audio_no_connection_returns_empty(self):
        gw = make_gateway()
        chunks = []
        async for chunk in gw.receive_audio("nonexistent"):
            chunks.append(chunk)
        assert chunks == []

    async def test_send_audio_no_connection_is_noop(self):
        gw = make_gateway()

        async def audio_gen():
            yield b"data"

        # Should not raise
        await gw.send_audio("nonexistent", audio_gen())


# ---------------------------------------------------------------------------
# Task 8.3: Session initialization on connect
# ---------------------------------------------------------------------------


class TestSessionInitialization:
    """Tests for session creation and patient_id association on connect."""

    async def test_new_session_created_with_patient_id(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        await gw.connect(ws, "new-sess", "patient-abc")

        ctx = await sm.get_context("new-sess")
        assert ctx is not None
        assert ctx.session_id == "new-sess"
        assert ctx.patient_id == "patient-abc"
        assert ctx.language == Language.EN
        assert ctx.turns == []

    async def test_reconnect_restores_existing_session(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)

        # Create initial session with a turn
        await sm.create_session("recon-sess", "patient-xyz")
        turn = ConversationTurn(
            role="patient",
            text="Hello",
            intent=Intent.GENERAL_INQUIRY,
            entities={},
            timestamp="2025-01-01T00:00:00Z",
        )
        await sm.add_turn("recon-sess", turn)

        # Reconnect
        ws = FakeWebSocket()
        await gw.connect(ws, "recon-sess", "patient-xyz")

        ctx = await sm.get_context("recon-sess")
        assert ctx is not None
        assert len(ctx.turns) == 1
        assert ctx.turns[0].text == "Hello"


# ---------------------------------------------------------------------------
# Task 8.4: Connection drop handling with reconnection window
# ---------------------------------------------------------------------------


class TestConnectionDropHandling:
    """Tests for session persistence with 5-minute reconnection window."""

    async def test_disconnect_sets_reconnection_ttl(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        await gw.connect(ws, "drop-sess", "patient-drop")
        await gw.disconnect("drop-sess")

        # TTL should be set to RECONNECTION_TTL (300s)
        from memory.redis_schema import session_key
        ttl = redis.get_ttl(session_key("drop-sess"))
        assert ttl == RECONNECTION_TTL

    async def test_session_survives_disconnect_for_reconnection(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)

        # Connect and add data
        ws1 = FakeWebSocket()
        await gw.connect(ws1, "surv-sess", "patient-surv")
        turn = ConversationTurn(
            role="patient",
            text="Book appointment",
            intent=Intent.BOOK,
            entities={"doctor_name": "Dr. Smith"},
            timestamp="2025-01-01T00:00:00Z",
        )
        await sm.add_turn("surv-sess", turn)

        # Disconnect
        await gw.disconnect("surv-sess")

        # Session data should still be accessible
        ctx = await sm.get_context("surv-sess")
        assert ctx is not None
        assert len(ctx.turns) == 1
        assert ctx.turns[0].text == "Book appointment"

        # Reconnect with new WebSocket
        ws2 = FakeWebSocket()
        await gw.connect(ws2, "surv-sess", "patient-surv")
        assert gw.is_connected("surv-sess")

        # Data should still be there
        ctx2 = await sm.get_context("surv-sess")
        assert ctx2 is not None
        assert len(ctx2.turns) == 1


# ---------------------------------------------------------------------------
# Task 8.5: Latency logging
# ---------------------------------------------------------------------------


class TestLatencyLogging:
    """Tests for per-component latency breakdown and >450ms warning."""

    def test_log_latency_below_threshold_no_warning(self, caplog):
        breakdown = LatencyBreakdown(
            stt_ms=50.0,
            language_detection_ms=5.0,
            llm_ms=100.0,
            tool_orchestration_ms=20.0,
            tts_ms=80.0,
            total_ms=255.0,
        )
        with caplog.at_level(logging.INFO, logger="agent.websocket_gateway"):
            WebSocketGateway.log_latency(breakdown)

        assert any("Latency breakdown" in r.message for r in caplog.records)
        assert not any("exceeded" in r.message for r in caplog.records)

    def test_log_latency_above_threshold_warns(self, caplog):
        breakdown = LatencyBreakdown(
            stt_ms=150.0,
            language_detection_ms=10.0,
            llm_ms=200.0,
            tool_orchestration_ms=30.0,
            tts_ms=100.0,
            total_ms=490.0,
        )
        with caplog.at_level(logging.WARNING, logger="agent.websocket_gateway"):
            WebSocketGateway.log_latency(breakdown)

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) >= 1
        assert "exceeded" in warning_records[0].message or "Latency" in warning_records[0].message

    def test_latency_threshold_is_450ms(self):
        assert LATENCY_WARNING_THRESHOLD_MS == 450.0


# ---------------------------------------------------------------------------
# Task 8.6: Barge-in support
# ---------------------------------------------------------------------------


class TestBargeIn:
    """Tests for TTS interruption on new patient speech detection."""

    async def test_barge_in_stops_tts_stream(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        await gw.connect(ws, "barge-sess", "patient-barge")

        sent_chunks = []

        async def slow_audio_gen():
            for i in range(5):
                yield f"chunk-{i}".encode()
                await asyncio.sleep(0.01)

        # Trigger barge-in after a short delay
        async def trigger_barge():
            await asyncio.sleep(0.02)
            gw.trigger_barge_in("barge-sess")

        # Run send_audio and barge-in trigger concurrently
        await asyncio.gather(
            gw.send_audio("barge-sess", slow_audio_gen()),
            trigger_barge(),
        )

        # Should have sent fewer than all 5 chunks due to barge-in
        assert len(ws.sent_bytes) < 5

    async def test_barge_in_resets_after_tts_completes(self):
        redis = FakeRedis()
        sm = make_session_memory(redis)
        gw = make_gateway(sm)
        ws = FakeWebSocket()

        await gw.connect(ws, "reset-sess", "patient-reset")

        # First TTS with barge-in
        gw.trigger_barge_in("reset-sess")

        async def audio_gen1():
            yield b"chunk-1"

        await gw.send_audio("reset-sess", audio_gen1())

        # Second TTS should work normally (cancel event cleared)
        async def audio_gen2():
            yield b"chunk-a"
            yield b"chunk-b"

        await gw.send_audio("reset-sess", audio_gen2())
        # After first send, barge-in was active so chunk-1 may or may not send.
        # After second send, both chunks should send since event was cleared.
        assert b"chunk-a" in ws.sent_bytes
        assert b"chunk-b" in ws.sent_bytes


# ---------------------------------------------------------------------------
# Task 8.2: Streaming pipeline end-to-end
# ---------------------------------------------------------------------------


class TestStreamingPipeline:
    """Tests for the full STT → LangDetect → LLM → ToolOrch → TTS pipeline."""

    def _make_pipeline(self, redis=None):
        """Create a pipeline with mocked components."""
        fake_redis = redis or FakeRedis()
        sm = SessionMemory(fake_redis)

        # Mock STT
        stt = MagicMock(spec=STTEngine)
        stt.transcribe = AsyncMock(
            return_value=TranscriptionResult(
                text="Book appointment with Dr. Smith tomorrow at 10am",
                confidence=0.95,
                is_empty=False,
            )
        )

        # Real language detector
        lang_detector = LanguageDetector()

        # Mock LLM
        llm = MagicMock(spec=LLMAgent)
        llm.process = AsyncMock(
            return_value=LLMResponse(
                intent=Intent.BOOK,
                entities={"doctor_name": "Dr. Smith", "date": "2025-07-15", "time": "10:00"},
                response_text="Your appointment with Dr. Smith has been booked for July 15 at 10:00 AM.",
                needs_clarification=False,
                missing_entities=[],
            )
        )

        # Mock Tool Orchestrator
        tool_orch = MagicMock(spec=ToolOrchestrator)
        tool_orch.execute = AsyncMock(
            return_value=ToolResult(
                success=True,
                data={"appointment_id": "apt-123"},
            )
        )

        # Mock TTS
        tts = MagicMock(spec=TTSEngine)

        async def fake_synthesize(text, language):
            async def gen():
                yield b"tts-audio-response"
            return gen()

        tts.synthesize = AsyncMock(side_effect=fake_synthesize)

        pipeline = StreamingPipeline(
            stt_engine=stt,
            language_detector=lang_detector,
            llm_agent=llm,
            tool_orchestrator=tool_orch,
            tts_engine=tts,
            session_memory=sm,
        )
        return pipeline, sm, stt, llm, tool_orch, tts

    async def test_pipeline_end_to_end(self):
        pipeline, sm, stt, llm, tool_orch, tts = self._make_pipeline()

        # Create session
        await sm.create_session("pipe-sess", "patient-pipe")

        async def audio_input():
            yield b"raw-audio-data"

        audio_out, breakdown = await pipeline.process_audio("pipe-sess", audio_input())

        # Verify all stages were called
        stt.transcribe.assert_called_once()
        llm.process.assert_called_once()
        tool_orch.execute.assert_called_once()
        tts.synthesize.assert_called_once()

        # Verify latency breakdown has all components
        assert breakdown.stt_ms >= 0
        assert breakdown.language_detection_ms >= 0
        assert breakdown.llm_ms >= 0
        assert breakdown.tool_orchestration_ms >= 0
        assert breakdown.tts_ms >= 0
        assert breakdown.total_ms >= 0

        # Collect audio output
        chunks = []
        async for chunk in audio_out:
            chunks.append(chunk)
        assert len(chunks) > 0

    async def test_pipeline_empty_transcription_skips_downstream(self):
        pipeline, sm, stt, llm, tool_orch, tts = self._make_pipeline()

        # Override STT to return empty
        stt.transcribe = AsyncMock(
            return_value=TranscriptionResult(text="", confidence=0.0, is_empty=True)
        )

        await sm.create_session("empty-sess", "patient-empty")

        async def audio_input():
            yield b"silence"

        audio_out, breakdown = await pipeline.process_audio("empty-sess", audio_input())

        # LLM and downstream should NOT be called
        llm.process.assert_not_called()
        tool_orch.execute.assert_not_called()
        tts.synthesize.assert_not_called()

    async def test_pipeline_general_inquiry_skips_tool_orchestration(self):
        pipeline, sm, stt, llm, tool_orch, tts = self._make_pipeline()

        llm.process = AsyncMock(
            return_value=LLMResponse(
                intent=Intent.GENERAL_INQUIRY,
                entities={},
                response_text="How can I help you today?",
                needs_clarification=False,
                missing_entities=[],
            )
        )

        await sm.create_session("gen-sess", "patient-gen")

        async def audio_input():
            yield b"audio"

        await pipeline.process_audio("gen-sess", audio_input())

        # Tool orchestrator should NOT be called for general inquiry
        tool_orch.execute.assert_not_called()
        # TTS should still be called
        tts.synthesize.assert_called_once()

    async def test_pipeline_stores_conversation_turns(self):
        redis = FakeRedis()
        pipeline, sm, stt, llm, tool_orch, tts = self._make_pipeline(redis)

        await sm.create_session("turn-sess", "patient-turn")

        async def audio_input():
            yield b"audio"

        await pipeline.process_audio("turn-sess", audio_input())

        # Session should now have 2 turns (patient + agent)
        ctx = await sm.get_context("turn-sess")
        assert ctx is not None
        assert len(ctx.turns) == 2
        assert ctx.turns[0].role == "patient"
        assert ctx.turns[1].role == "agent"

    async def test_pipeline_latency_breakdown_structure(self):
        pipeline, sm, stt, llm, tool_orch, tts = self._make_pipeline()

        await sm.create_session("lat-sess", "patient-lat")

        async def audio_input():
            yield b"audio"

        _, breakdown = await pipeline.process_audio("lat-sess", audio_input())

        assert isinstance(breakdown, LatencyBreakdown)
        assert breakdown.total_ms == pytest.approx(
            breakdown.stt_ms
            + breakdown.language_detection_ms
            + breakdown.llm_ms
            + breakdown.tool_orchestration_ms
            + breakdown.tts_ms,
            abs=0.1,
        )

    async def test_pipeline_cleanup_session(self):
        pipeline, sm, *_ = self._make_pipeline()
        pipeline._language_states["cleanup-sess"] = SessionLanguageState()
        assert "cleanup-sess" in pipeline._language_states

        pipeline.cleanup_session("cleanup-sess")
        assert "cleanup-sess" not in pipeline._language_states


# ---------------------------------------------------------------------------
# Task 8.7: Integration test - WebSocket + Pipeline wired together
# ---------------------------------------------------------------------------


class TestWebSocketPipelineIntegration:
    """Integration tests wiring WebSocket Gateway with the streaming pipeline."""

    async def test_full_websocket_lifecycle(self):
        """Test connect → receive audio → process → send response → disconnect."""
        redis = FakeRedis()
        sm = SessionMemory(redis)

        # Build mocked pipeline components
        stt = MagicMock(spec=STTEngine)
        stt.transcribe = AsyncMock(
            return_value=TranscriptionResult(
                text="Hello doctor",
                confidence=0.9,
                is_empty=False,
            )
        )

        llm = MagicMock(spec=LLMAgent)
        llm.process = AsyncMock(
            return_value=LLMResponse(
                intent=Intent.GENERAL_INQUIRY,
                entities={},
                response_text="Hello! How can I help you?",
                needs_clarification=False,
                missing_entities=[],
            )
        )

        tool_orch = MagicMock(spec=ToolOrchestrator)
        tts = MagicMock(spec=TTSEngine)

        async def fake_synth(text, lang):
            async def gen():
                yield b"response-audio"
            return gen()

        tts.synthesize = AsyncMock(side_effect=fake_synth)

        pipeline = StreamingPipeline(
            stt_engine=stt,
            language_detector=LanguageDetector(),
            llm_agent=llm,
            tool_orchestrator=tool_orch,
            tts_engine=tts,
            session_memory=sm,
        )

        gw = WebSocketGateway(sm, pipeline)
        ws = FakeWebSocket()

        # 1. Connect
        sid = await gw.connect(ws, "integ-sess", "patient-integ")
        assert ws.accepted
        assert gw.is_connected(sid)

        # 2. Process audio through pipeline
        async def audio_in():
            yield b"patient-audio"

        audio_out, breakdown = await pipeline.process_audio(sid, audio_in())

        # 3. Send response
        await gw.send_audio(sid, audio_out)
        assert len(ws.sent_bytes) > 0

        # 4. Verify latency was measured
        assert breakdown.total_ms >= 0

        # 5. Disconnect
        await gw.disconnect(sid)
        assert not gw.is_connected(sid)

        # 6. Session should still be in Redis (reconnection window)
        ctx = await sm.get_context(sid)
        assert ctx is not None

    async def test_reconnection_preserves_context(self):
        """Test that reconnecting within 5 minutes restores session."""
        redis = FakeRedis()
        sm = SessionMemory(redis)
        gw = WebSocketGateway(sm)

        # First connection
        ws1 = FakeWebSocket()
        await gw.connect(ws1, "recon-integ", "patient-recon")

        # Add a turn
        turn = ConversationTurn(
            role="patient",
            text="I need to book",
            intent=Intent.BOOK,
            entities={},
            timestamp="2025-01-01T00:00:00Z",
        )
        await sm.add_turn("recon-integ", turn)

        # Disconnect (simulates connection drop)
        await gw.disconnect("recon-integ")

        # Reconnect with new WebSocket
        ws2 = FakeWebSocket()
        await gw.connect(ws2, "recon-integ", "patient-recon")

        # Context should be preserved
        ctx = await sm.get_context("recon-integ")
        assert ctx is not None
        assert len(ctx.turns) == 1
        assert ctx.turns[0].text == "I need to book"
