"""Shared data models for the Voice AI Clinical Booking agent pipeline.

Defines enums and dataclasses used across agent, services, memory, and scheduler packages.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class Intent(str, Enum):
    """Valid intents the LLM Agent can classify from patient speech."""

    BOOK = "book_appointment"
    RESCHEDULE = "reschedule_appointment"
    CANCEL = "cancel_appointment"
    CHECK_AVAILABILITY = "check_availability"
    GENERAL_INQUIRY = "general_inquiry"


class Language(str, Enum):
    """Supported languages for the voice AI system."""

    EN = "en"
    HI = "hi"
    TA = "ta"


@dataclass
class TranscriptionResult:
    """Result from the STT Engine after processing an audio stream."""

    text: str
    confidence: float
    is_empty: bool


@dataclass
class LanguageResult:
    """Result from the Language Detector identifying the spoken language."""

    language: Language
    confidence: float


@dataclass
class ConversationTurn:
    """A single turn in a conversation between patient and agent."""

    role: str  # "patient" | "agent"
    text: str
    intent: Optional[Intent]
    entities: dict
    timestamp: str


@dataclass
class SessionContext:
    """Current session state stored in Redis, providing conversation context to the LLM."""

    session_id: str
    patient_id: str
    language: Language
    turns: list[ConversationTurn]
    extracted_entities: dict


@dataclass
class PatientHistory:
    """Long-term patient data from persistent memory (PostgreSQL)."""

    patient_id: str
    name: str
    preferred_language: Language
    past_appointments: list[dict]
    preferred_doctors: list[str]


@dataclass
class SessionSummary:
    """Summary generated when a session ends, persisted to long-term storage."""

    session_id: str
    patient_id: str
    language: Language
    turns_count: int
    intents_used: list[str]
    extracted_entities: dict
    summary_text: str
    started_at: str
    ended_at: str


@dataclass
class PatientPreferences:
    """Patient preferences stored in persistent memory."""

    preferred_language: Optional[Language] = None
    preferred_doctors: Optional[list[str]] = None


@dataclass
class LatencyBreakdown:
    """Per-component latency measurements for a single interaction."""

    stt_ms: float
    language_detection_ms: float
    llm_ms: float
    tool_orchestration_ms: float
    tts_ms: float
    total_ms: float
