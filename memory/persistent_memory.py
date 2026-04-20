"""Persistent Memory - PostgreSQL-backed long-term patient history and preferences.

Uses an async database interface (protocol) so callers can inject a real
asyncpg/SQLAlchemy session or a simple in-memory stub for testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from agent.models import (
    Language,
    PatientHistory,
    PatientPreferences,
    SessionSummary,
)


class AsyncDBLike(Protocol):
    """Minimal async database interface for dependency injection."""

    async def fetch_one(self, query: str, params: dict) -> Optional[dict]: ...
    async def fetch_all(self, query: str, params: dict) -> list[dict]: ...
    async def execute(self, query: str, params: dict) -> Any: ...


class PersistentMemory:
    """PostgreSQL-backed long-term patient history store.

    Accepts any object implementing AsyncDBLike so tests can inject
    an in-memory stub without requiring a real database.
    """

    def __init__(self, db: AsyncDBLike) -> None:
        self._db = db

    async def get_patient_history(self, patient_id: str) -> Optional[PatientHistory]:
        """Load a patient's long-term history from PostgreSQL."""
        patient = await self._db.fetch_one(
            "SELECT id, name, preferred_language FROM patients WHERE id = :id",
            {"id": patient_id},
        )
        if patient is None:
            return None

        appointments = await self._db.fetch_all(
            "SELECT id, doctor_id, date, start_time, status "
            "FROM appointments WHERE patient_id = :pid ORDER BY date DESC",
            {"pid": patient_id},
        )

        interactions = await self._db.fetch_all(
            "SELECT intents_used FROM interaction_history WHERE patient_id = :pid",
            {"pid": patient_id},
        )

        # Derive preferred doctors from past appointments
        preferred_doctors: list[str] = []
        doctor_counts: dict[str, int] = {}
        for appt in appointments:
            did = str(appt.get("doctor_id", ""))
            if did:
                doctor_counts[did] = doctor_counts.get(did, 0) + 1
        if doctor_counts:
            preferred_doctors = sorted(
                doctor_counts, key=doctor_counts.get, reverse=True  # type: ignore[arg-type]
            )

        lang_str = patient.get("preferred_language", "en")
        try:
            lang = Language(lang_str)
        except ValueError:
            lang = Language.EN

        return PatientHistory(
            patient_id=patient_id,
            name=patient.get("name", ""),
            preferred_language=lang,
            past_appointments=[dict(a) for a in appointments],
            preferred_doctors=preferred_doctors,
        )

    async def store_session_summary(
        self, patient_id: str, summary: SessionSummary
    ) -> None:
        """Persist a session summary to the interaction_history table."""
        await self._db.execute(
            "INSERT INTO interaction_history "
            "(patient_id, session_id, summary, intents_used, language_used, created_at) "
            "VALUES (:patient_id, :session_id, :summary, :intents_used, :language_used, :created_at)",
            {
                "patient_id": patient_id,
                "session_id": summary.session_id,
                "summary": summary.summary_text,
                "intents_used": summary.intents_used,
                "language_used": summary.language.value,
                "created_at": summary.ended_at,
            },
        )

    async def update_preferences(
        self, patient_id: str, prefs: PatientPreferences
    ) -> None:
        """Update a patient's preferences in the patients table."""
        updates: list[str] = []
        params: dict[str, Any] = {"pid": patient_id}

        if prefs.preferred_language is not None:
            updates.append("preferred_language = :lang")
            params["lang"] = prefs.preferred_language.value

        if not updates:
            return

        set_clause = ", ".join(updates)
        await self._db.execute(
            f"UPDATE patients SET {set_clause}, updated_at = :now WHERE id = :pid",
            {**params, "now": datetime.now(timezone.utc).isoformat()},
        )
