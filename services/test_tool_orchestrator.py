"""Property-based and unit tests for the Tool Orchestrator.

Tests cover:
- Property 6: Intent-to-Function Mapping
- Property 7: Parameter Validation
- Property 8: Error Propagation
"""

import asyncio
from dataclasses import dataclass
from typing import Optional

import pytest
from hypothesis import given, settings, strategies as st

from agent.models import Intent
from services.tool_orchestrator import (
    INTENT_FUNCTION_MAP,
    REQUIRED_PARAMS,
    ToolOrchestrator,
    ToolResult,
    ValidationResult,
)


# ---------------------------------------------------------------------------
# Mock Appointment Client that records calls
# ---------------------------------------------------------------------------

class MockAppointmentClient:
    """Records which function was called and with what arguments."""

    def __init__(self, response: Optional[dict] = None, error: Optional[Exception] = None):
        self.calls: list[tuple[str, dict]] = []
        self._response = response or {"id": "test-123", "status": "confirmed"}
        self._error = error

    async def _handle(self, func_name: str, entities: dict) -> dict:
        self.calls.append((func_name, entities))
        if self._error:
            raise self._error
        return self._response

    async def book_appointment(self, entities: dict) -> dict:
        return await self._handle("book_appointment", entities)

    async def reschedule_appointment(self, entities: dict) -> dict:
        return await self._handle("reschedule_appointment", entities)

    async def cancel_appointment(self, entities: dict) -> dict:
        return await self._handle("cancel_appointment", entities)

    async def check_availability(self, entities: dict) -> dict:
        return await self._handle("check_availability", entities)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Strategy: generate a random valid actionable intent (those with function mappings)
actionable_intents = st.sampled_from([
    Intent.BOOK,
    Intent.RESCHEDULE,
    Intent.CANCEL,
    Intent.CHECK_AVAILABILITY,
])

# Strategy: generate complete entity sets for a given intent
def complete_entities_for(intent: Intent) -> dict:
    """Return a minimal complete entity dict for the given intent."""
    base = {
        "doctor_name": "Dr. Smith",
        "doctor_id": "doc-001",
        "date": "2026-03-15",
        "time": "10:00",
        "appointment_id": "appt-001",
        "appointment_type": "general",
        "patient_id": "patient-001",
    }
    required = REQUIRED_PARAMS.get(intent, [])
    return {k: v for k, v in base.items() if k in required or k in ("patient_id", "appointment_type")}


# Strategy: generate incomplete entity sets (missing at least one required param)
def incomplete_entities_strategy(intent: Intent):
    """Strategy that generates entity dicts missing at least one required param."""
    required = REQUIRED_PARAMS.get(intent, [])
    if not required:
        return st.just({})

    # Pick a non-empty subset of required params to REMOVE
    subsets_to_remove = st.lists(
        st.sampled_from(required), min_size=1, max_size=len(required), unique=True
    )

    all_values = {
        "doctor_name": "Dr. Smith",
        "doctor_id": "doc-001",
        "date": "2026-03-15",
        "time": "10:00",
        "appointment_id": "appt-001",
    }

    def build_incomplete(params_to_remove):
        entities = {k: v for k, v in all_values.items() if k in required}
        for p in params_to_remove:
            entities.pop(p, None)
        return entities

    return subsets_to_remove.map(build_incomplete)


# Strategy: generate random error responses from the Appointment Service
error_codes = st.sampled_from(["SLOT_CONFLICT", "PAST_DATE", "DOCTOR_NOT_FOUND", "INVALID_PARAMS"])
error_messages = st.text(min_size=1, max_size=200)

error_response_strategy = st.fixed_dictionaries({
    "code": error_codes,
    "message": error_messages,
})


# ---------------------------------------------------------------------------
# Property 6: Intent-to-Function Mapping
# **Validates: Requirements 4.1, 5.1, 6.1, 8.1, 15.1**
# ---------------------------------------------------------------------------

class TestProperty6IntentToFunctionMapping:
    """Property 6: For any valid intent, the ToolOrchestrator SHALL invoke
    the corresponding Appointment_Service function."""

    @given(intent=actionable_intents)
    @settings(max_examples=100)
    def test_correct_function_invoked_for_each_intent(self, intent: Intent):
        """**Validates: Requirements 4.1, 5.1, 6.1, 8.1, 15.1**

        For any valid actionable intent, verify the correct Appointment Service
        function is called.
        """
        client = MockAppointmentClient()
        orchestrator = ToolOrchestrator(client=client)
        entities = complete_entities_for(intent)

        result = asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(intent, entities)
        )

        # The correct function should have been called exactly once
        assert len(client.calls) == 1, f"Expected 1 call, got {len(client.calls)}"

        called_func_name, called_entities = client.calls[0]
        expected_func_name = INTENT_FUNCTION_MAP[intent]
        assert called_func_name == expected_func_name, (
            f"Intent {intent.value} should map to {expected_func_name}, "
            f"but {called_func_name} was called"
        )

    @given(intent=actionable_intents)
    @settings(max_examples=100)
    def test_entities_passed_through_to_function(self, intent: Intent):
        """**Validates: Requirements 15.1**

        Verify entities are forwarded to the Appointment Service function.
        """
        client = MockAppointmentClient()
        orchestrator = ToolOrchestrator(client=client)
        entities = complete_entities_for(intent)

        asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(intent, entities)
        )

        _, called_entities = client.calls[0]
        assert called_entities == entities

    def test_general_inquiry_has_no_function_mapping(self):
        """GENERAL_INQUIRY should not invoke any Appointment Service function."""
        client = MockAppointmentClient()
        orchestrator = ToolOrchestrator(client=client)

        result = asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(Intent.GENERAL_INQUIRY, {})
        )

        assert result.success is False
        assert len(client.calls) == 0


# ---------------------------------------------------------------------------
# Property 7: Parameter Validation
# **Validates: Requirements 15.2, 15.3**
# ---------------------------------------------------------------------------

# Intents that have required params (exclude CHECK_AVAILABILITY which only needs doctor_name)
intents_with_required_params = st.sampled_from([
    Intent.BOOK,
    Intent.RESCHEDULE,
    Intent.CANCEL,
    Intent.CHECK_AVAILABILITY,
])


class TestProperty7ParameterValidation:
    """Property 7: For any intent with incomplete parameters, the ToolOrchestrator
    SHALL reject the invocation and return missing-parameters status."""

    @given(data=intents_with_required_params.flatmap(
        lambda i: st.tuples(st.just(i), incomplete_entities_strategy(i))
    ))
    @settings(max_examples=100)
    def test_incomplete_params_returns_missing_status(self, data):
        """**Validates: Requirements 15.2, 15.3**

        Generate incomplete parameter sets and verify the orchestrator returns
        a missing-parameters status listing exactly the missing fields.
        """
        intent, entities = data
        client = MockAppointmentClient()
        orchestrator = ToolOrchestrator(client=client)

        result = asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(intent, entities)
        )

        # Should NOT have called the Appointment Service
        assert len(client.calls) == 0, (
            f"Appointment Service should not be called with incomplete params, "
            f"but got {len(client.calls)} call(s)"
        )

        # Should return failure with missing_parameters error
        assert result.success is False
        assert result.error == "missing_parameters"
        assert result.data is not None
        assert "missing_params" in result.data

        # Verify the missing params are exactly the ones not provided
        required = REQUIRED_PARAMS[intent]
        expected_missing = [p for p in required if p not in entities or entities[p] is None or entities[p] == ""]
        assert sorted(result.data["missing_params"]) == sorted(expected_missing)

    @given(intent=actionable_intents)
    @settings(max_examples=100)
    def test_complete_params_passes_validation(self, intent: Intent):
        """**Validates: Requirements 15.2**

        Complete parameter sets should pass validation.
        """
        orchestrator = ToolOrchestrator(client=MockAppointmentClient())
        entities = complete_entities_for(intent)

        validation = orchestrator.validate_params(intent, entities)

        assert validation.valid is True
        assert validation.missing_params == []

    def test_empty_string_treated_as_missing(self):
        """Empty string values should be treated as missing parameters."""
        orchestrator = ToolOrchestrator(client=MockAppointmentClient())
        entities = {"doctor_name": "", "date": "2026-03-15", "time": "10:00"}

        validation = orchestrator.validate_params(Intent.BOOK, entities)

        assert validation.valid is False
        assert "doctor_name" in validation.missing_params

    def test_none_value_treated_as_missing(self):
        """None values should be treated as missing parameters."""
        orchestrator = ToolOrchestrator(client=MockAppointmentClient())
        entities = {"doctor_name": "Dr. Smith", "date": None, "time": "10:00"}

        validation = orchestrator.validate_params(Intent.BOOK, entities)

        assert validation.valid is False
        assert "date" in validation.missing_params


# ---------------------------------------------------------------------------
# Property 8: Error Propagation
# **Validates: Requirements 15.4**
# ---------------------------------------------------------------------------

class TestProperty8ErrorPropagation:
    """Property 8: For any error returned by the Appointment_Service, the
    ToolOrchestrator SHALL propagate the error to the LLM_Agent without
    modification or loss of information."""

    @given(
        intent=actionable_intents,
        error_response=error_response_strategy,
    )
    @settings(max_examples=100)
    def test_service_error_propagated_without_modification(
        self, intent: Intent, error_response: dict
    ):
        """**Validates: Requirements 15.4**

        Generate random error responses from the Appointment Service and verify
        they are propagated to the caller without modification.
        """
        client = MockAppointmentClient(response=error_response)
        orchestrator = ToolOrchestrator(client=client)
        entities = complete_entities_for(intent)

        result = asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(intent, entities)
        )

        # Error should be propagated
        assert result.success is False
        # The full error response data should be preserved
        assert result.data is not None
        assert result.data["code"] == error_response["code"]
        assert result.data["message"] == error_response["message"]
        # The error message field should match
        assert result.error == error_response["message"]

    @given(intent=actionable_intents)
    @settings(max_examples=100)
    def test_exception_propagated_as_error_string(self, intent: Intent):
        """**Validates: Requirements 15.4**

        When the Appointment Service raises an exception, the error message
        should be propagated without modification.
        """
        error_msg = "Connection refused: service unavailable"
        client = MockAppointmentClient(error=ConnectionError(error_msg))
        orchestrator = ToolOrchestrator(client=client)
        entities = complete_entities_for(intent)

        result = asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(intent, entities)
        )

        assert result.success is False
        assert result.error == error_msg

    def test_success_response_not_treated_as_error(self):
        """A successful response (no 'code' key) should be treated as success."""
        success_data = {"id": "appt-123", "status": "confirmed", "date": "2026-03-15"}
        client = MockAppointmentClient(response=success_data)
        orchestrator = ToolOrchestrator(client=client)
        entities = complete_entities_for(Intent.BOOK)

        result = asyncio.get_event_loop().run_until_complete(
            orchestrator.execute(Intent.BOOK, entities)
        )

        assert result.success is True
        assert result.data == success_data
