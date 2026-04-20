"""Campaign Scheduler - Manages outbound AI call campaigns with retry logic.

Supports three campaign types: appointment_reminder, follow_up, vaccination.
Uses dependency injection (protocol-based) for testability instead of actual
Celery tasks. Retrieves patient preferred language from PersistentMemory.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional, Protocol

from agent.models import Language

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & Data Models
# ---------------------------------------------------------------------------

class CampaignType(str, Enum):
    """Supported outbound campaign types."""

    APPOINTMENT_REMINDER = "appointment_reminder"
    FOLLOW_UP = "follow_up"
    VACCINATION = "vaccination"


class CampaignStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class CallOutcome(str, Enum):
    ANSWERED = "answered"
    UNANSWERED = "unanswered"
    FAILED = "failed"


@dataclass
class Campaign:
    """Represents an outbound campaign to be scheduled."""

    campaign_type: CampaignType
    patient_id: str
    message: str
    scheduled_at: str  # ISO 8601
    max_retries: int = 2
    retry_interval_minutes: int = 30


@dataclass
class CallResult:
    """Result of an outbound call attempt."""

    call_id: str
    outcome: CallOutcome
    attempt: int
    language: Language
    response_intent: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Protocols for dependency injection
# ---------------------------------------------------------------------------

class TelephonyProvider(Protocol):
    """Abstraction over the telephony service for outbound calls."""

    async def place_call(
        self, patient_id: str, message: str, language: str
    ) -> CallOutcome: ...


class TaskQueue(Protocol):
    """Abstraction over Celery / any task queue for scheduling."""

    async def enqueue(
        self, task_name: str, kwargs: dict, eta: Optional[str] = None
    ) -> str: ...


class PatientLanguageLookup(Protocol):
    """Looks up a patient's preferred language from PersistentMemory."""

    async def get_preferred_language(self, patient_id: str) -> Language: ...


class IntentProcessor(Protocol):
    """Routes patient responses through the standard LLM pipeline."""

    async def process_response(
        self, patient_id: str, text: str, language: str
    ) -> Optional[str]: ...


class CampaignStore(Protocol):
    """Persistence layer for campaign records."""

    async def save(self, record: dict) -> None: ...
    async def update(self, campaign_id: str, fields: dict) -> None: ...
    async def get(self, campaign_id: str) -> Optional[dict]: ...


# ---------------------------------------------------------------------------
# Campaign message templates per type and language
# ---------------------------------------------------------------------------

CAMPAIGN_MESSAGES: dict[CampaignType, dict[Language, str]] = {
    CampaignType.APPOINTMENT_REMINDER: {
        Language.EN: "This is a reminder for your upcoming appointment. {message}",
        Language.HI: "यह आपकी आगामी अपॉइंटमेंट के लिए एक रिमाइंडर है। {message}",
        Language.TA: "இது உங்கள் வரவிருக்கும் சந்திப்புக்கான நினைவூட்டல். {message}",
    },
    CampaignType.FOLLOW_UP: {
        Language.EN: "We are following up on your recent visit. {message}",
        Language.HI: "हम आपकी हाल की यात्रा के बारे में फॉलो-अप कर रहे हैं। {message}",
        Language.TA: "உங்கள் சமீபத்திய வருகை குறித்து தொடர்கிறோம். {message}",
    },
    CampaignType.VACCINATION: {
        Language.EN: "This is a vaccination reminder. {message}",
        Language.HI: "यह टीकाकरण रिमाइंडर है। {message}",
        Language.TA: "இது தடுப்பூசி நினைவூட்டல். {message}",
    },
}


def _localised_message(
    campaign_type: CampaignType, language: Language, raw_message: str
) -> str:
    """Return the campaign message rendered in the patient's language."""
    templates = CAMPAIGN_MESSAGES.get(campaign_type, {})
    template = templates.get(language, templates.get(Language.EN, "{message}"))
    return template.format(message=raw_message)


# ---------------------------------------------------------------------------
# CampaignScheduler
# ---------------------------------------------------------------------------

_VALID_CAMPAIGN_TYPES = {ct.value for ct in CampaignType}


class CampaignScheduler:
    """Manages outbound AI call campaigns with retry logic.

    All external dependencies are injected via protocols so the class
    can be tested without Celery, a real database, or telephony service.
    """

    def __init__(
        self,
        telephony: TelephonyProvider,
        task_queue: TaskQueue,
        language_lookup: PatientLanguageLookup,
        intent_processor: IntentProcessor,
        store: CampaignStore,
    ) -> None:
        self._telephony = telephony
        self._queue = task_queue
        self._language_lookup = language_lookup
        self._intent_processor = intent_processor
        self._store = store

    # ------------------------------------------------------------------
    # schedule_campaign
    # ------------------------------------------------------------------

    async def schedule_campaign(self, campaign: Campaign) -> str:
        """Validate and enqueue a campaign, returning a campaign_id.

        Raises ValueError for invalid campaign_type.
        """
        if campaign.campaign_type.value not in _VALID_CAMPAIGN_TYPES:
            raise ValueError(
                f"Invalid campaign type: {campaign.campaign_type}. "
                f"Must be one of {_VALID_CAMPAIGN_TYPES}"
            )

        campaign_id = str(uuid.uuid4())

        # Persist the campaign record
        await self._store.save(
            {
                "campaign_id": campaign_id,
                "campaign_type": campaign.campaign_type.value,
                "patient_id": campaign.patient_id,
                "message": campaign.message,
                "status": CampaignStatus.PENDING.value,
                "attempts": 0,
                "max_retries": campaign.max_retries,
                "retry_interval_minutes": campaign.retry_interval_minutes,
                "scheduled_at": campaign.scheduled_at,
                "last_attempted_at": None,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        # Enqueue the first call attempt
        await self._queue.enqueue(
            task_name="initiate_call",
            kwargs={
                "campaign_id": campaign_id,
                "patient_id": campaign.patient_id,
                "campaign_type": campaign.campaign_type.value,
                "message": campaign.message,
                "max_retries": campaign.max_retries,
                "retry_interval_minutes": campaign.retry_interval_minutes,
            },
            eta=campaign.scheduled_at,
        )

        logger.info("Scheduled campaign %s for patient %s", campaign_id, campaign.patient_id)
        return campaign_id

    # ------------------------------------------------------------------
    # initiate_call
    # ------------------------------------------------------------------

    async def initiate_call(
        self, patient_id: str, campaign_type: str, message: str
    ) -> CallResult:
        """Place an outbound call using the patient's preferred language.

        The message is localised before delivery. If the patient answers
        and responds with an intent, it is routed through the LLM pipeline.
        """
        language = await self._language_lookup.get_preferred_language(patient_id)
        ct = CampaignType(campaign_type)
        localised = _localised_message(ct, language, message)

        call_id = str(uuid.uuid4())
        outcome = await self._telephony.place_call(patient_id, localised, language.value)

        response_intent: Optional[str] = None
        if outcome == CallOutcome.ANSWERED:
            # Route any patient response through the standard LLM pipeline
            response_intent = await self._intent_processor.process_response(
                patient_id, localised, language.value
            )

        return CallResult(
            call_id=call_id,
            outcome=outcome,
            attempt=1,
            language=language,
            response_intent=response_intent,
        )

    # ------------------------------------------------------------------
    # retry_call
    # ------------------------------------------------------------------

    async def retry_call(self, call_id: str, attempt: int) -> CallResult:
        """Retry an unanswered call.

        If *attempt* exceeds max_retries (default 2), the call is marked
        as failed and no further retries are scheduled.

        Args:
            call_id: Identifier of the original call / campaign record.
            attempt: The retry attempt number (1-based). Must not exceed
                     the campaign's max_retries.

        Returns:
            CallResult with the outcome of this attempt.
        """
        record = await self._store.get(call_id)
        max_retries = 2
        patient_id = ""
        campaign_type_str = "appointment_reminder"
        message = ""

        if record is not None:
            max_retries = record.get("max_retries", 2)
            patient_id = record.get("patient_id", "")
            campaign_type_str = record.get("campaign_type", "appointment_reminder")
            message = record.get("message", "")

        # Enforce retry ceiling
        if attempt > max_retries:
            logger.warning(
                "Retry attempt %d exceeds max_retries %d for call %s — marking failed",
                attempt, max_retries, call_id,
            )
            await self._store.update(
                call_id,
                {
                    "status": CampaignStatus.FAILED.value,
                    "attempts": attempt,
                    "last_attempted_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            return CallResult(
                call_id=call_id,
                outcome=CallOutcome.FAILED,
                attempt=attempt,
                language=Language.EN,
                error="Max retries exceeded",
            )

        # Look up language and place the call
        language = Language.EN
        if patient_id:
            language = await self._language_lookup.get_preferred_language(patient_id)

        ct = CampaignType(campaign_type_str)
        localised = _localised_message(ct, language, message)
        outcome = await self._telephony.place_call(patient_id, localised, language.value)

        now = datetime.now(timezone.utc).isoformat()
        await self._store.update(
            call_id,
            {
                "attempts": attempt,
                "last_attempted_at": now,
                "status": (
                    CampaignStatus.COMPLETED.value
                    if outcome == CallOutcome.ANSWERED
                    else CampaignStatus.IN_PROGRESS.value
                ),
            },
        )

        response_intent: Optional[str] = None
        if outcome == CallOutcome.ANSWERED and patient_id:
            response_intent = await self._intent_processor.process_response(
                patient_id, localised, language.value
            )

        return CallResult(
            call_id=call_id,
            outcome=outcome,
            attempt=attempt,
            language=language,
            response_intent=response_intent,
        )
