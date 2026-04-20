"""Tests for LLM Agent — property-based and unit tests.

Covers:
- Property 3: Intent Classification Validity
- Property 4: Entity Extraction Type Validity
- Property 5: Missing Entity Prompts Language
- Unit tests: fallback on LLM failure, clarifying question generation
"""

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from hypothesis import given, settings, strategies as st

from agent.models import (
    Intent,
    Language,
    SessionContext,
    ConversationTurn,
    PatientHistory,
)
from agent.llm_agent import (
    LLMAgent,
    LLMResponse,
    FALLBACK_MESSAGES,
    CLARIFYING_QUESTIONS,
    MISSING_ENTITY_PROMPTS,
    parse_intent,
    validate_entities,
    validate_date,
    validate_time,
    validate_uuid,
    validate_non_empty_string,
    generate_missing_entity_prompt,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_session_context(**overrides) -> SessionContext:
    defaults = dict(
        session_id="sess-001",
        patient_id="pat-001",
        language=Language.EN,
        turns=[],
        extracted_entities={},
    )
    defaults.update(overrides)
    return SessionContext(**defaults)


def _make_mock_client(response_text: str = "") -> AsyncMock:
    """Create a mock LLM client that returns *response_text*."""
    client = AsyncMock()
    client.chat = AsyncMock(return_value=response_text)
    return client


def _make_llm_json(
    intent: str = "book_appointment",
    entities: dict | None = None,
    response_text: str = "Sure, I can help.",
) -> str:
    return json.dumps({
        "intent": intent,
        "entities": entities or {},
        "response_text": response_text,
    })


# ===================================================================
# Property 3: Intent Classification Validity
# ===================================================================
# **Validates: Requirements 3.1**
#
# For any transcribed text input processed by the LLM_Agent, the
# classified intent SHALL be one of the valid Intent enum values.
# ===================================================================

# Strategy: generate random intent strings the LLM might return
_intent_strings = st.sampled_from([
    "book_appointment", "reschedule_appointment", "cancel_appointment",
    "check_availability", "general_inquiry",
    "book", "reschedule", "cancel", "availability", "general",
    "BOOK_APPOINTMENT", "Book_Appointment",
    # Garbage / unknown values that should fall back to general_inquiry
    "unknown", "foo_bar", "", "123", "delete_appointment",
])


@given(raw_intent=_intent_strings)
@settings(max_examples=150)
def test_property3_parse_intent_always_valid_enum(raw_intent: str):
    """Property 3 – parse_intent always returns a valid Intent enum member."""
    result = parse_intent(raw_intent)
    assert isinstance(result, Intent)
    assert result in list(Intent)


@given(text=st.text(min_size=0, max_size=200))
@settings(max_examples=150)
def test_property3_random_text_intent_always_valid(text: str):
    """Property 3 – For arbitrary text, the full process pipeline returns a valid intent."""
    # Build a JSON response with a random intent derived from the text
    # The agent should always normalise to a valid Intent
    mock_json = json.dumps({
        "intent": text,
        "entities": {},
        "response_text": "ok",
    })
    client = _make_mock_client(mock_json)
    agent = LLMAgent(client=client)
    ctx = _make_session_context()

    result = asyncio.get_event_loop().run_until_complete(
        agent.process(text="hello", language="en", session_context=ctx)
    )
    assert isinstance(result.intent, Intent)
    assert result.intent in list(Intent)


# ===================================================================
# Property 4: Entity Extraction Type Validity
# ===================================================================
# **Validates: Requirements 3.2**
#
# For any LLM_Agent response containing extracted entities, each entity
# SHALL conform to its expected type.
# ===================================================================

# Strategy: generate random entity dicts with mixed valid/invalid values
_entity_values = st.one_of(
    st.text(min_size=0, max_size=50),
    st.integers(),
    st.none(),
    st.booleans(),
    st.floats(allow_nan=False),
)

_entity_keys = st.sampled_from([
    "doctor_name", "date", "time", "appointment_type", "appointment_id",
])

_random_entity_dicts = st.dictionaries(
    keys=_entity_keys,
    values=_entity_values,
    min_size=0,
    max_size=5,
)


@given(entities=_random_entity_dicts)
@settings(max_examples=200)
def test_property4_validated_entities_conform_to_types(entities: dict):
    """Property 4 – validate_entities only keeps entities that pass type checks."""
    valid = validate_entities(entities)

    for key, value in valid.items():
        if key == "date":
            assert validate_date(value), f"Invalid date slipped through: {value}"
        elif key == "time":
            assert validate_time(value), f"Invalid time slipped through: {value}"
        elif key == "appointment_id":
            assert validate_uuid(value), f"Invalid UUID slipped through: {value}"
        elif key == "doctor_name":
            assert validate_non_empty_string(value), f"Invalid doctor_name: {value}"
        elif key == "appointment_type":
            assert validate_non_empty_string(value), f"Invalid appointment_type: {value}"


@given(entities=_random_entity_dicts)
@settings(max_examples=200)
def test_property4_full_pipeline_entities_valid(entities: dict):
    """Property 4 – Through the full process pipeline, returned entities are type-valid."""
    mock_json = json.dumps({
        "intent": "book_appointment",
        "entities": {k: v for k, v in entities.items() if isinstance(v, (str, int, float, bool))},
        "response_text": "ok",
    }, default=str)

    client = _make_mock_client(mock_json)
    agent = LLMAgent(client=client)
    ctx = _make_session_context()

    result = asyncio.get_event_loop().run_until_complete(
        agent.process(text="book", language="en", session_context=ctx)
    )

    for key, value in result.entities.items():
        if key == "date":
            assert validate_date(value)
        elif key == "time":
            assert validate_time(value)
        elif key == "appointment_id":
            assert validate_uuid(value)
        elif key == "doctor_name":
            assert validate_non_empty_string(value)
        elif key == "appointment_type":
            assert validate_non_empty_string(value)


# ===================================================================
# Property 5: Missing Entity Prompts Language
# ===================================================================
# **Validates: Requirements 3.4**
#
# For any combination of missing required entities and detected session
# language, the generated follow-up prompt SHALL be in the detected
# language.
# ===================================================================

_languages = st.sampled_from(["en", "hi", "ta"])
_missing_entity_lists = st.lists(
    st.sampled_from(["doctor_name", "date", "time", "appointment_type", "appointment_id"]),
    min_size=1,
    max_size=5,
    unique=True,
)


@given(missing=_missing_entity_lists, lang=_languages)
@settings(max_examples=150)
def test_property5_prompt_language_matches_detected(missing: list[str], lang: str):
    """Property 5 – generate_missing_entity_prompt returns text in the detected language."""
    prompt = generate_missing_entity_prompt(missing, lang)
    assert isinstance(prompt, str)
    assert len(prompt) > 0

    # The prompt must contain at least one fragment from the correct language's templates
    lang_prompts = MISSING_ENTITY_PROMPTS[lang]
    expected_fragments = [lang_prompts[e] for e in missing if e in lang_prompts]
    for fragment in expected_fragments:
        assert fragment in prompt, (
            f"Expected fragment '{fragment}' for lang={lang} not found in prompt: {prompt}"
        )


@given(missing=_missing_entity_lists, lang=_languages)
@settings(max_examples=150)
def test_property5_full_pipeline_prompt_language(missing: list[str], lang: str):
    """Property 5 – Through the full pipeline, missing entity prompts are in the detected language."""
    # Build a response with an intent that requires entities but provide none
    mock_json = json.dumps({
        "intent": "book_appointment",
        "entities": {},
        "response_text": "",
    })
    client = _make_mock_client(mock_json)
    agent = LLMAgent(client=client)
    ctx = _make_session_context()

    result = asyncio.get_event_loop().run_until_complete(
        agent.process(text="book", language=lang, session_context=ctx)
    )

    # The response should contain prompts in the correct language
    assert result.needs_clarification is True
    assert len(result.missing_entities) > 0

    lang_prompts = MISSING_ENTITY_PROMPTS[lang]
    for entity in result.missing_entities:
        if entity in lang_prompts:
            assert lang_prompts[entity] in result.response_text


# ===================================================================
# Unit Tests: Fallback on LLM failure & clarifying question generation
# ===================================================================
# Task 3.10 – Unit tests for:
#   - Fallback message on LLM failure (timeout / exception)
#   - Clarifying question generation when intent is unclear
# ===================================================================


class TestFallbackOnLLMFailure:
    """Verify safe fallback message is returned on LLM processing failure."""

    @pytest.mark.asyncio
    async def test_fallback_on_exception(self):
        """LLM client raises an exception → fallback message in English."""
        client = AsyncMock()
        client.chat = AsyncMock(side_effect=RuntimeError("LLM down"))
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("book appointment", "en", ctx)

        assert result.intent == Intent.GENERAL_INQUIRY
        assert result.response_text == FALLBACK_MESSAGES["en"]
        assert result.entities == {}
        assert result.needs_clarification is False

    @pytest.mark.asyncio
    async def test_fallback_on_timeout(self):
        """LLM client times out → fallback message."""
        client = AsyncMock()
        client.chat = AsyncMock(side_effect=asyncio.TimeoutError())
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("book appointment", "en", ctx)

        assert result.response_text == FALLBACK_MESSAGES["en"]
        assert result.intent == Intent.GENERAL_INQUIRY

    @pytest.mark.asyncio
    async def test_fallback_in_hindi(self):
        """Fallback message is in Hindi when language is 'hi'."""
        client = AsyncMock()
        client.chat = AsyncMock(side_effect=RuntimeError("fail"))
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("appointment", "hi", ctx)

        assert result.response_text == FALLBACK_MESSAGES["hi"]

    @pytest.mark.asyncio
    async def test_fallback_in_tamil(self):
        """Fallback message is in Tamil when language is 'ta'."""
        client = AsyncMock()
        client.chat = AsyncMock(side_effect=RuntimeError("fail"))
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("appointment", "ta", ctx)

        assert result.response_text == FALLBACK_MESSAGES["ta"]

    @pytest.mark.asyncio
    async def test_fallback_unknown_language_defaults_english(self):
        """Unknown language code → fallback defaults to English."""
        client = AsyncMock()
        client.chat = AsyncMock(side_effect=RuntimeError("fail"))
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("hello", "fr", ctx)

        assert result.response_text == FALLBACK_MESSAGES["en"]


class TestClarifyingQuestionGeneration:
    """Verify clarifying questions are generated when intent is unclear."""

    @pytest.mark.asyncio
    async def test_clarifying_on_unparseable_response(self):
        """Non-JSON LLM output → clarifying question."""
        client = _make_mock_client("I don't understand the format")
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("something", "en", ctx)

        assert result.intent == Intent.GENERAL_INQUIRY
        assert result.needs_clarification is True
        assert result.response_text == CLARIFYING_QUESTIONS["en"]

    @pytest.mark.asyncio
    async def test_clarifying_in_hindi(self):
        """Non-JSON LLM output with Hindi language → Hindi clarifying question."""
        client = _make_mock_client("random garbage")
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("something", "hi", ctx)

        assert result.response_text == CLARIFYING_QUESTIONS["hi"]

    @pytest.mark.asyncio
    async def test_clarifying_in_tamil(self):
        """Non-JSON LLM output with Tamil language → Tamil clarifying question."""
        client = _make_mock_client("random garbage")
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("something", "ta", ctx)

        assert result.response_text == CLARIFYING_QUESTIONS["ta"]

    @pytest.mark.asyncio
    async def test_missing_entities_triggers_followup(self):
        """Book intent with no entities → follow-up prompt for missing entities."""
        mock_json = _make_llm_json(
            intent="book_appointment",
            entities={},
            response_text="I'd like to help you book.",
        )
        client = _make_mock_client(mock_json)
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("I want to book", "en", ctx)

        assert result.intent == Intent.BOOK
        assert result.needs_clarification is True
        assert "doctor_name" in result.missing_entities
        assert "date" in result.missing_entities
        assert "time" in result.missing_entities

    @pytest.mark.asyncio
    async def test_complete_entities_no_clarification(self):
        """Book intent with all required entities → no clarification needed."""
        mock_json = _make_llm_json(
            intent="book_appointment",
            entities={
                "doctor_name": "Dr. Smith",
                "date": "2025-08-15",
                "time": "10:00",
            },
            response_text="Booking confirmed.",
        )
        client = _make_mock_client(mock_json)
        agent = LLMAgent(client=client)
        ctx = _make_session_context()

        result = await agent.process("book with Dr. Smith Aug 15 10am", "en", ctx)

        assert result.intent == Intent.BOOK
        assert result.needs_clarification is False
        assert result.missing_entities == []
