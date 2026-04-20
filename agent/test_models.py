"""Unit tests for agent/models.py data models and enums."""

import pytest
from dataclasses import fields, asdict
from agent.models import (
    Intent,
    Language,
    TranscriptionResult,
    LanguageResult,
    ConversationTurn,
    SessionContext,
    PatientHistory,
    LatencyBreakdown,
)


# --- Intent Enum ---


class TestIntent:
    def test_intent_values(self):
        assert Intent.BOOK == "book_appointment"
        assert Intent.RESCHEDULE == "reschedule_appointment"
        assert Intent.CANCEL == "cancel_appointment"
        assert Intent.CHECK_AVAILABILITY == "check_availability"
        assert Intent.GENERAL_INQUIRY == "general_inquiry"

    def test_intent_has_exactly_five_members(self):
        assert len(Intent) == 5

    def test_intent_is_str_enum(self):
        assert isinstance(Intent.BOOK, str)
        assert Intent.BOOK == "book_appointment"

    def test_intent_from_value(self):
        assert Intent("book_appointment") is Intent.BOOK
        assert Intent("cancel_appointment") is Intent.CANCEL

    def test_intent_invalid_value_raises(self):
        with pytest.raises(ValueError):
            Intent("invalid_intent")


# --- Language Enum ---


class TestLanguage:
    def test_language_values(self):
        assert Language.EN == "en"
        assert Language.HI == "hi"
        assert Language.TA == "ta"

    def test_language_has_exactly_three_members(self):
        assert len(Language) == 3

    def test_language_is_str_enum(self):
        assert isinstance(Language.EN, str)

    def test_language_from_value(self):
        assert Language("en") is Language.EN
        assert Language("hi") is Language.HI
        assert Language("ta") is Language.TA

    def test_language_invalid_value_raises(self):
        with pytest.raises(ValueError):
            Language("fr")


# --- TranscriptionResult ---


class TestTranscriptionResult:
    def test_creation(self):
        result = TranscriptionResult(text="hello", confidence=0.95, is_empty=False)
        assert result.text == "hello"
        assert result.confidence == 0.95
        assert result.is_empty is False

    def test_empty_transcription(self):
        result = TranscriptionResult(text="", confidence=0.0, is_empty=True)
        assert result.is_empty is True
        assert result.text == ""

    def test_field_names(self):
        names = {f.name for f in fields(TranscriptionResult)}
        assert names == {"text", "confidence", "is_empty"}


# --- LanguageResult ---


class TestLanguageResult:
    def test_creation(self):
        result = LanguageResult(language=Language.HI, confidence=0.88)
        assert result.language is Language.HI
        assert result.confidence == 0.88

    def test_field_names(self):
        names = {f.name for f in fields(LanguageResult)}
        assert names == {"language", "confidence"}


# --- ConversationTurn ---


class TestConversationTurn:
    def test_patient_turn(self):
        turn = ConversationTurn(
            role="patient",
            text="I want to book an appointment",
            intent=Intent.BOOK,
            entities={"doctor_name": "Dr. Smith"},
            timestamp="2025-01-15T10:00:00Z",
        )
        assert turn.role == "patient"
        assert turn.intent is Intent.BOOK
        assert turn.entities["doctor_name"] == "Dr. Smith"

    def test_agent_turn_no_intent(self):
        turn = ConversationTurn(
            role="agent",
            text="Sure, what date works for you?",
            intent=None,
            entities={},
            timestamp="2025-01-15T10:00:01Z",
        )
        assert turn.role == "agent"
        assert turn.intent is None

    def test_field_names(self):
        names = {f.name for f in fields(ConversationTurn)}
        assert names == {"role", "text", "intent", "entities", "timestamp"}


# --- SessionContext ---


class TestSessionContext:
    def test_creation(self):
        ctx = SessionContext(
            session_id="sess-001",
            patient_id="pat-001",
            language=Language.EN,
            turns=[],
            extracted_entities={},
        )
        assert ctx.session_id == "sess-001"
        assert ctx.language is Language.EN
        assert ctx.turns == []

    def test_with_turns(self):
        turn = ConversationTurn(
            role="patient",
            text="hello",
            intent=None,
            entities={},
            timestamp="2025-01-15T10:00:00Z",
        )
        ctx = SessionContext(
            session_id="sess-002",
            patient_id="pat-002",
            language=Language.TA,
            turns=[turn],
            extracted_entities={"doctor_name": "Dr. Raj"},
        )
        assert len(ctx.turns) == 1
        assert ctx.extracted_entities["doctor_name"] == "Dr. Raj"


# --- PatientHistory ---


class TestPatientHistory:
    def test_creation(self):
        history = PatientHistory(
            patient_id="pat-001",
            name="John Doe",
            preferred_language=Language.EN,
            past_appointments=[],
            preferred_doctors=[],
        )
        assert history.name == "John Doe"
        assert history.preferred_language is Language.EN

    def test_with_data(self):
        history = PatientHistory(
            patient_id="pat-002",
            name="Priya",
            preferred_language=Language.TA,
            past_appointments=[{"date": "2025-01-10", "doctor": "Dr. Raj"}],
            preferred_doctors=["Dr. Raj", "Dr. Kumar"],
        )
        assert len(history.past_appointments) == 1
        assert len(history.preferred_doctors) == 2


# --- LatencyBreakdown ---


class TestLatencyBreakdown:
    def test_creation(self):
        lb = LatencyBreakdown(
            stt_ms=50.0,
            language_detection_ms=10.0,
            llm_ms=200.0,
            tool_orchestration_ms=80.0,
            tts_ms=60.0,
            total_ms=400.0,
        )
        assert lb.total_ms == 400.0
        assert lb.stt_ms == 50.0

    def test_field_names(self):
        names = {f.name for f in fields(LatencyBreakdown)}
        assert names == {
            "stt_ms",
            "language_detection_ms",
            "llm_ms",
            "tool_orchestration_ms",
            "tts_ms",
            "total_ms",
        }

    def test_latency_exceeds_target(self):
        lb = LatencyBreakdown(
            stt_ms=100.0,
            language_detection_ms=20.0,
            llm_ms=250.0,
            tool_orchestration_ms=50.0,
            tts_ms=80.0,
            total_ms=500.0,
        )
        assert lb.total_ms > 450.0
