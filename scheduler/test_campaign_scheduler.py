"""Tests for CampaignScheduler — unit tests and property-based tests.

Property 14: Campaign Language Selection
Property 15: Campaign Retry Limit
Unit tests: campaign type validation, retry exhaustion handling
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from agent.models import Language
from scheduler.campaign_scheduler import (
    CallOutcome,
    CallResult,
    Campaign,
    CampaignScheduler,
    CampaignStatus,
    CampaignType,
    CAMPAIGN_MESSAGES,
    _localised_message,
)


# ---------------------------------------------------------------------------
# In-memory stubs implementing the protocols
# ---------------------------------------------------------------------------


class StubTelephony:
    """Telephony stub that returns a configurable outcome."""

    def __init__(self, outcome: CallOutcome = CallOutcome.ANSWERED):
        self.outcome = outcome
        self.calls: list[dict] = []

    async def place_call(
        self, patient_id: str, message: str, language: str
    ) -> CallOutcome:
        self.calls.append(
            {"patient_id": patient_id, "message": message, "language": language}
        )
        return self.outcome


class StubTaskQueue:
    """Task queue stub that records enqueued tasks."""

    def __init__(self):
        self.tasks: list[dict] = []

    async def enqueue(
        self, task_name: str, kwargs: dict, eta: Optional[str] = None
    ) -> str:
        task_id = f"task-{len(self.tasks)}"
        self.tasks.append({"task_name": task_name, "kwargs": kwargs, "eta": eta})
        return task_id


class StubLanguageLookup:
    """Returns a pre-configured language for each patient."""

    def __init__(self, mapping: Optional[dict[str, Language]] = None):
        self._mapping = mapping or {}
        self._default = Language.EN

    async def get_preferred_language(self, patient_id: str) -> Language:
        return self._mapping.get(patient_id, self._default)


class StubIntentProcessor:
    """Records calls and returns a configurable intent string."""

    def __init__(self, intent: Optional[str] = None):
        self.intent = intent
        self.calls: list[dict] = []

    async def process_response(
        self, patient_id: str, text: str, language: str
    ) -> Optional[str]:
        self.calls.append(
            {"patient_id": patient_id, "text": text, "language": language}
        )
        return self.intent


class StubCampaignStore:
    """In-memory campaign store."""

    def __init__(self):
        self.records: dict[str, dict] = {}

    async def save(self, record: dict) -> None:
        cid = record.get("campaign_id", "unknown")
        self.records[cid] = record

    async def update(self, campaign_id: str, fields: dict) -> None:
        if campaign_id in self.records:
            self.records[campaign_id].update(fields)

    async def get(self, campaign_id: str) -> Optional[dict]:
        return self.records.get(campaign_id)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_scheduler(
    telephony_outcome: CallOutcome = CallOutcome.ANSWERED,
    language_map: Optional[dict[str, Language]] = None,
    intent: Optional[str] = None,
) -> tuple[CampaignScheduler, StubTelephony, StubTaskQueue, StubLanguageLookup, StubIntentProcessor, StubCampaignStore]:
    telephony = StubTelephony(outcome=telephony_outcome)
    queue = StubTaskQueue()
    lang_lookup = StubLanguageLookup(mapping=language_map)
    processor = StubIntentProcessor(intent=intent)
    store = StubCampaignStore()
    scheduler = CampaignScheduler(
        telephony=telephony,
        task_queue=queue,
        language_lookup=lang_lookup,
        intent_processor=processor,
        store=store,
    )
    return scheduler, telephony, queue, lang_lookup, processor, store


def _make_campaign(
    campaign_type: CampaignType = CampaignType.APPOINTMENT_REMINDER,
    patient_id: str = "patient-1",
    message: str = "Please confirm your appointment.",
    max_retries: int = 2,
    retry_interval_minutes: int = 30,
) -> Campaign:
    return Campaign(
        campaign_type=campaign_type,
        patient_id=patient_id,
        message=message,
        scheduled_at="2025-07-15T09:00:00Z",
        max_retries=max_retries,
        retry_interval_minutes=retry_interval_minutes,
    )


# ===================================================================
# Unit Tests — Task 9.8
# ===================================================================


class TestCampaignTypeValidation:
    """Unit tests for campaign type validation (Task 9.8)."""

    async def test_schedule_appointment_reminder(self):
        scheduler, *_ = _make_scheduler()
        cid = await scheduler.schedule_campaign(
            _make_campaign(CampaignType.APPOINTMENT_REMINDER)
        )
        assert cid  # non-empty UUID string

    async def test_schedule_follow_up(self):
        scheduler, *_ = _make_scheduler()
        cid = await scheduler.schedule_campaign(
            _make_campaign(CampaignType.FOLLOW_UP)
        )
        assert cid

    async def test_schedule_vaccination(self):
        scheduler, *_ = _make_scheduler()
        cid = await scheduler.schedule_campaign(
            _make_campaign(CampaignType.VACCINATION)
        )
        assert cid

    async def test_campaign_persisted_to_store(self):
        scheduler, _, queue, _, _, store = _make_scheduler()
        cid = await scheduler.schedule_campaign(
            _make_campaign(CampaignType.FOLLOW_UP, patient_id="p-42")
        )
        record = await store.get(cid)
        assert record is not None
        assert record["campaign_type"] == "follow_up"
        assert record["patient_id"] == "p-42"
        assert record["status"] == "pending"

    async def test_campaign_enqueued_to_task_queue(self):
        scheduler, _, queue, _, _, _ = _make_scheduler()
        await scheduler.schedule_campaign(_make_campaign())
        assert len(queue.tasks) == 1
        assert queue.tasks[0]["task_name"] == "initiate_call"


class TestRetryExhaustion:
    """Unit tests for retry exhaustion handling (Task 9.8)."""

    async def test_retry_within_limit_succeeds(self):
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.ANSWERED,
            language_map={"p-1": Language.EN},
        )
        # Seed a campaign record
        await store.save({
            "campaign_id": "c-1",
            "patient_id": "p-1",
            "campaign_type": "appointment_reminder",
            "message": "reminder",
            "max_retries": 2,
        })
        result = await scheduler.retry_call("c-1", attempt=1)
        assert result.outcome == CallOutcome.ANSWERED
        assert result.attempt == 1

    async def test_retry_at_max_limit(self):
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
            language_map={"p-1": Language.HI},
        )
        await store.save({
            "campaign_id": "c-2",
            "patient_id": "p-1",
            "campaign_type": "follow_up",
            "message": "follow up",
            "max_retries": 2,
        })
        result = await scheduler.retry_call("c-2", attempt=2)
        assert result.attempt == 2
        # Still within limit — should attempt the call
        assert result.outcome == CallOutcome.UNANSWERED

    async def test_retry_exceeds_max_retries_marks_failed(self):
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
            language_map={"p-1": Language.EN},
        )
        await store.save({
            "campaign_id": "c-3",
            "patient_id": "p-1",
            "campaign_type": "vaccination",
            "message": "vaccine",
            "max_retries": 2,
        })
        result = await scheduler.retry_call("c-3", attempt=3)
        assert result.outcome == CallOutcome.FAILED
        assert result.error == "Max retries exceeded"
        # Verify store updated to failed
        record = await store.get("c-3")
        assert record is not None
        assert record["status"] == "failed"

    async def test_retry_no_call_placed_when_exceeded(self):
        """When retries are exhausted, telephony should NOT be called."""
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
        )
        await store.save({
            "campaign_id": "c-4",
            "patient_id": "p-1",
            "campaign_type": "appointment_reminder",
            "message": "msg",
            "max_retries": 2,
        })
        await scheduler.retry_call("c-4", attempt=3)
        # No call should have been placed
        assert len(telephony.calls) == 0


class TestInitiateCall:
    """Unit tests for initiate_call behaviour."""

    async def test_initiate_call_uses_patient_language(self):
        scheduler, telephony, _, _, _, _ = _make_scheduler(
            language_map={"p-ta": Language.TA}
        )
        result = await scheduler.initiate_call(
            "p-ta", "appointment_reminder", "Your appointment is tomorrow."
        )
        assert result.language == Language.TA
        assert telephony.calls[0]["language"] == "ta"

    async def test_initiate_call_routes_intent_on_answer(self):
        scheduler, _, _, _, processor, _ = _make_scheduler(
            telephony_outcome=CallOutcome.ANSWERED,
            language_map={"p-1": Language.EN},
            intent="reschedule_appointment",
        )
        result = await scheduler.initiate_call(
            "p-1", "follow_up", "How are you feeling?"
        )
        assert result.response_intent == "reschedule_appointment"
        assert len(processor.calls) == 1

    async def test_initiate_call_no_intent_on_unanswered(self):
        scheduler, _, _, _, processor, _ = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
        )
        result = await scheduler.initiate_call(
            "p-1", "vaccination", "Vaccine due."
        )
        assert result.response_intent is None
        assert len(processor.calls) == 0


# ===================================================================
# Property-Based Tests
# ===================================================================

# Hypothesis strategies
language_strategy = st.sampled_from(list(Language))
campaign_type_strategy = st.sampled_from(list(CampaignType))
patient_id_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters="-_"),
    min_size=1,
    max_size=20,
)
message_strategy = st.text(min_size=1, max_size=100)


# -------------------------------------------------------------------
# Property 14: Campaign Language Selection
# -------------------------------------------------------------------

class TestProperty14CampaignLanguageSelection:
    """**Validates: Requirements 14.3**

    Property 14: For any patient with a stored preferred language in
    Persistent_Memory, outbound campaign messages delivered by the
    Voice_Agent SHALL use that patient's preferred language.
    """

    @given(
        patient_id=patient_id_strategy,
        language=language_strategy,
        campaign_type=campaign_type_strategy,
        message=message_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    async def test_campaign_uses_patient_preferred_language(
        self, patient_id: str, language: Language, campaign_type: CampaignType, message: str
    ):
        """The call must be placed in the patient's preferred language."""
        scheduler, telephony, _, _, _, _ = _make_scheduler(
            language_map={patient_id: language},
        )
        result = await scheduler.initiate_call(
            patient_id, campaign_type.value, message
        )
        # The CallResult language must match the patient's preferred language
        assert result.language == language
        # The telephony call must have been placed with the correct language code
        assert telephony.calls[-1]["language"] == language.value

    @given(
        patient_id=patient_id_strategy,
        language=language_strategy,
        campaign_type=campaign_type_strategy,
        message=message_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    async def test_localised_message_contains_original_content(
        self, patient_id: str, language: Language, campaign_type: CampaignType, message: str
    ):
        """The localised message delivered must contain the original message text."""
        scheduler, telephony, _, _, _, _ = _make_scheduler(
            language_map={patient_id: language},
        )
        await scheduler.initiate_call(patient_id, campaign_type.value, message)
        delivered = telephony.calls[-1]["message"]
        assert message in delivered


# -------------------------------------------------------------------
# Property 15: Campaign Retry Limit
# -------------------------------------------------------------------

class TestProperty15CampaignRetryLimit:
    """**Validates: Requirements 14.4**

    Property 15: For any outbound campaign call that is not answered,
    the Campaign_Scheduler SHALL retry at most 2 additional times,
    never exceeding the configured max_retries count.
    """

    @given(
        max_retries=st.integers(min_value=0, max_value=5),
        num_failures=st.integers(min_value=0, max_value=10),
        patient_id=patient_id_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    async def test_retry_count_never_exceeds_max_retries(
        self, max_retries: int, num_failures: int, patient_id: str
    ):
        """Simulate a sequence of failures and verify the retry count
        never exceeds max_retries."""
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
            language_map={patient_id: Language.EN},
        )
        campaign_id = "camp-test"
        await store.save({
            "campaign_id": campaign_id,
            "patient_id": patient_id,
            "campaign_type": "appointment_reminder",
            "message": "test",
            "max_retries": max_retries,
        })

        actual_attempts = 0
        for attempt in range(1, num_failures + 1):
            result = await scheduler.retry_call(campaign_id, attempt=attempt)
            if result.outcome == CallOutcome.FAILED and result.error == "Max retries exceeded":
                # Retry was rejected — no further attempts should be made
                break
            actual_attempts = attempt

        # The number of actual call attempts must never exceed max_retries
        assert actual_attempts <= max_retries

    @given(
        max_retries=st.integers(min_value=1, max_value=5),
        patient_id=patient_id_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    async def test_attempt_at_max_retries_is_allowed(
        self, max_retries: int, patient_id: str
    ):
        """An attempt exactly at max_retries should still be executed."""
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
            language_map={patient_id: Language.EN},
        )
        campaign_id = "camp-exact"
        await store.save({
            "campaign_id": campaign_id,
            "patient_id": patient_id,
            "campaign_type": "vaccination",
            "message": "test",
            "max_retries": max_retries,
        })
        result = await scheduler.retry_call(campaign_id, attempt=max_retries)
        # Should NOT be rejected — attempt == max_retries is within limit
        assert result.outcome != CallOutcome.FAILED or result.error != "Max retries exceeded"
        assert len(telephony.calls) == 1

    @given(
        max_retries=st.integers(min_value=0, max_value=5),
        patient_id=patient_id_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    async def test_attempt_beyond_max_retries_is_rejected(
        self, max_retries: int, patient_id: str
    ):
        """An attempt beyond max_retries must be rejected."""
        scheduler, telephony, _, _, _, store = _make_scheduler(
            telephony_outcome=CallOutcome.UNANSWERED,
            language_map={patient_id: Language.EN},
        )
        campaign_id = "camp-over"
        await store.save({
            "campaign_id": campaign_id,
            "patient_id": patient_id,
            "campaign_type": "follow_up",
            "message": "test",
            "max_retries": max_retries,
        })
        result = await scheduler.retry_call(campaign_id, attempt=max_retries + 1)
        assert result.outcome == CallOutcome.FAILED
        assert result.error == "Max retries exceeded"
        # No call should have been placed
        assert len(telephony.calls) == 0
