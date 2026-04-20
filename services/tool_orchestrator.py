"""Tool Orchestrator - Maps LLM intents to Appointment Service API calls.

Validates parameters before invocation and propagates errors without modification.
"""

from dataclasses import dataclass, field
from typing import Optional, Protocol

import httpx

from agent.models import Intent


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """Result of parameter validation before invoking the Appointment Service."""
    valid: bool
    missing_params: list[str] = field(default_factory=list)


@dataclass
class ToolResult:
    """Result from a Tool Orchestrator execution."""
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Required parameters per intent
# ---------------------------------------------------------------------------

REQUIRED_PARAMS: dict[Intent, list[str]] = {
    Intent.BOOK: ["doctor_name", "date", "time"],
    Intent.RESCHEDULE: ["appointment_id", "date", "time"],
    Intent.CANCEL: ["appointment_id"],
    Intent.CHECK_AVAILABILITY: ["doctor_name"],
}


# ---------------------------------------------------------------------------
# Appointment Service client protocol (for dependency injection / mocking)
# ---------------------------------------------------------------------------

class AppointmentClient(Protocol):
    """Protocol for the Appointment Service HTTP client."""

    async def book_appointment(self, entities: dict) -> dict: ...
    async def reschedule_appointment(self, entities: dict) -> dict: ...
    async def cancel_appointment(self, entities: dict) -> dict: ...
    async def check_availability(self, entities: dict) -> dict: ...


# ---------------------------------------------------------------------------
# Default HTTP-based Appointment Client
# ---------------------------------------------------------------------------

class HttpAppointmentClient:
    """HTTP client that calls the TypeScript Appointment Service REST API."""

    def __init__(self, base_url: str = "http://localhost:3000"):
        self._base_url = base_url

    async def book_appointment(self, entities: dict) -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self._base_url}/appointments/book",
                json={
                    "patientId": entities.get("patient_id", ""),
                    "doctorId": entities.get("doctor_id", entities.get("doctor_name", "")),
                    "date": entities.get("date", ""),
                    "time": entities.get("time", ""),
                    "appointmentType": entities.get("appointment_type", "general"),
                },
            )
            return resp.json()

    async def reschedule_appointment(self, entities: dict) -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.put(
                f"{self._base_url}/appointments/{entities.get('appointment_id', '')}/reschedule",
                json={
                    "newDate": entities.get("date", ""),
                    "newTime": entities.get("time", ""),
                },
            )
            return resp.json()

    async def cancel_appointment(self, entities: dict) -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.delete(
                f"{self._base_url}/appointments/{entities.get('appointment_id', '')}",
            )
            return resp.json()

    async def check_availability(self, entities: dict) -> dict:
        async with httpx.AsyncClient() as client:
            doctor_id = entities.get("doctor_id", entities.get("doctor_name", ""))
            date = entities.get("date", "")
            resp = await client.get(
                f"{self._base_url}/availability/{doctor_id}",
                params={"date": date} if date else {},
            )
            return resp.json()


# ---------------------------------------------------------------------------
# Intent-to-function mapping
# ---------------------------------------------------------------------------

INTENT_FUNCTION_MAP: dict[Intent, str] = {
    Intent.BOOK: "book_appointment",
    Intent.RESCHEDULE: "reschedule_appointment",
    Intent.CANCEL: "cancel_appointment",
    Intent.CHECK_AVAILABILITY: "check_availability",
}


# ---------------------------------------------------------------------------
# Tool Orchestrator
# ---------------------------------------------------------------------------

class ToolOrchestrator:
    """Maps LLM intents to Appointment Service API calls.

    Validates parameters before invocation and propagates errors from the
    Appointment Service to the LLM Agent without modification.
    """

    def __init__(self, client: AppointmentClient):
        self._client = client

    def validate_params(self, intent: Intent, entities: dict) -> ValidationResult:
        """Check that all required parameters are present for the given intent.

        Returns a ValidationResult indicating whether the parameters are valid,
        and listing any missing parameter names.
        """
        required = REQUIRED_PARAMS.get(intent, [])
        missing = [p for p in required if p not in entities or entities[p] is None or entities[p] == ""]
        return ValidationResult(valid=len(missing) == 0, missing_params=missing)

    async def execute(self, intent: Intent, entities: dict) -> ToolResult:
        """Execute the Appointment Service function corresponding to the intent.

        1. Validates parameters — returns missing-parameters status if incomplete.
        2. Invokes the correct Appointment Service function.
        3. Propagates any errors from the Appointment Service without modification.
        """
        # Intents without a mapped function (e.g. GENERAL_INQUIRY) are no-ops
        if intent not in INTENT_FUNCTION_MAP:
            return ToolResult(
                success=False,
                error=f"No function mapping for intent '{intent.value}'",
            )

        # Step 1: Validate parameters
        validation = self.validate_params(intent, entities)
        if not validation.valid:
            return ToolResult(
                success=False,
                error="missing_parameters",
                data={"missing_params": validation.missing_params},
            )

        # Step 2: Invoke the corresponding function
        try:
            func_name = INTENT_FUNCTION_MAP[intent]
            func = getattr(self._client, func_name)
            result = await func(entities)
        except Exception as exc:
            # Propagate the error without modification (task 5.3)
            return ToolResult(success=False, error=str(exc))

        # Step 3: Check for error responses from the Appointment Service
        if isinstance(result, dict) and "code" in result:
            # Error response from Appointment Service — propagate as-is
            return ToolResult(success=False, error=result.get("message", ""), data=result)

        # Success
        return ToolResult(success=True, data=result)
