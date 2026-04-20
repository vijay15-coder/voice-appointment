"""Tests for PersistentMemory — unit tests for store/retrieve operations.

Covers:
  - get_patient_history with and without data
  - store_session_summary persists to interaction_history
  - update_preferences updates patient record
  - Integration: end_session → store_session_summary flow
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from agent.models import (
    Intent,
    Language,
    PatientHistory,
    PatientPreferences,
    SessionSummary,
)
from memory.persistent_memory import PersistentMemory


# ---------------------------------------------------------------------------
# In-memory DB stub
# ---------------------------------------------------------------------------


class FakeDB:
    """Minimal async DB stub backed by in-memory dicts."""

    def __init__(self) -> None:
        self.patients: dict[str, dict] = {}
        self.appointments: list[dict] = []
        self.interaction_history: list[dict] = []
        self.executed: list[tuple[str, dict]] = []  # log of execute calls

    async def fetch_one(self, query: str, params: dict) -> Optional[dict]:
        if "patients" in query:
            return self.patients.get(params.get("id", ""))
        return None

    async def fetch_all(self, query: str, params: dict) -> list[dict]:
        pid = params.get("pid", "")
        if "appointments" in query:
            return [a for a in self.appointments if a.get("patient_id") == pid]
        if "interaction_history" in query:
            return [h for h in self.interaction_history if h.get("patient_id") == pid]
        return []

    async def execute(self, query: str, params: dict) -> None:
        self.executed.append((query, params))
        if "INSERT INTO interaction_history" in query:
            self.interaction_history.append(params)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGetPatientHistory:
    async def test_returns_none_for_unknown_patient(self) -> None:
        db = FakeDB()
        pm = PersistentMemory(db)
        result = await pm.get_patient_history("unknown-id")
        assert result is None

    async def test_returns_history_for_known_patient(self) -> None:
        db = FakeDB()
        db.patients["pat-1"] = {
            "id": "pat-1",
            "name": "Alice",
            "preferred_language": "en",
        }
        db.appointments.append(
            {
                "id": "appt-1",
                "patient_id": "pat-1",
                "doctor_id": "doc-1",
                "date": "2025-01-10",
                "start_time": "09:00",
                "status": "completed",
            }
        )
        pm = PersistentMemory(db)
        history = await pm.get_patient_history("pat-1")
        assert history is not None
        assert history.patient_id == "pat-1"
        assert history.name == "Alice"
        assert history.preferred_language == Language.EN
        assert len(history.past_appointments) == 1
        assert "doc-1" in history.preferred_doctors

    async def test_preferred_doctors_sorted_by_frequency(self) -> None:
        db = FakeDB()
        db.patients["pat-2"] = {
            "id": "pat-2",
            "name": "Bob",
            "preferred_language": "hi",
        }
        # doc-2 appears twice, doc-1 once
        db.appointments.extend([
            {"id": "a1", "patient_id": "pat-2", "doctor_id": "doc-1", "date": "2025-01-01", "start_time": "09:00", "status": "completed"},
            {"id": "a2", "patient_id": "pat-2", "doctor_id": "doc-2", "date": "2025-01-02", "start_time": "10:00", "status": "completed"},
            {"id": "a3", "patient_id": "pat-2", "doctor_id": "doc-2", "date": "2025-01-03", "start_time": "11:00", "status": "completed"},
        ])
        pm = PersistentMemory(db)
        history = await pm.get_patient_history("pat-2")
        assert history is not None
        assert history.preferred_doctors[0] == "doc-2"

    async def test_defaults_to_english_for_invalid_language(self) -> None:
        db = FakeDB()
        db.patients["pat-3"] = {
            "id": "pat-3",
            "name": "Charlie",
            "preferred_language": "xx",
        }
        pm = PersistentMemory(db)
        history = await pm.get_patient_history("pat-3")
        assert history is not None
        assert history.preferred_language == Language.EN


class TestStoreSessionSummary:
    async def test_persists_summary_to_interaction_history(self) -> None:
        db = FakeDB()
        pm = PersistentMemory(db)
        summary = SessionSummary(
            session_id="sess-1",
            patient_id="pat-1",
            language=Language.EN,
            turns_count=3,
            intents_used=["book_appointment"],
            extracted_entities={"doctor_name": "Dr. Smith"},
            summary_text="Session with 3 turns",
            started_at="2025-01-15T10:00:00Z",
            ended_at="2025-01-15T10:05:00Z",
        )
        await pm.store_session_summary("pat-1", summary)

        assert len(db.interaction_history) == 1
        record = db.interaction_history[0]
        assert record["patient_id"] == "pat-1"
        assert record["session_id"] == "sess-1"
        assert record["intents_used"] == ["book_appointment"]
        assert record["language_used"] == "en"


class TestUpdatePreferences:
    async def test_updates_preferred_language(self) -> None:
        db = FakeDB()
        pm = PersistentMemory(db)
        prefs = PatientPreferences(preferred_language=Language.HI)
        await pm.update_preferences("pat-1", prefs)

        assert len(db.executed) == 1
        query, params = db.executed[0]
        assert "preferred_language" in query
        assert params["lang"] == "hi"

    async def test_no_op_when_no_preferences_set(self) -> None:
        db = FakeDB()
        pm = PersistentMemory(db)
        prefs = PatientPreferences()
        await pm.update_preferences("pat-1", prefs)
        assert len(db.executed) == 0


class TestEndSessionToPersistentMemoryFlow:
    """Integration-style test: end_session → store_session_summary."""

    async def test_end_session_summary_can_be_stored(self) -> None:
        """Verify the full disconnect flow: SessionMemory.end_session produces
        a summary that PersistentMemory.store_session_summary accepts."""
        from memory.session_memory import SessionMemory
        from agent.models import ConversationTurn

        # Set up session memory with fake redis
        class _FakeRedis:
            def __init__(self):
                self._store: dict[str, str] = {}
            async def get(self, key):
                return self._store.get(key)
            async def set(self, key, value, ex=None):
                self._store[key] = value
            async def delete(self, key):
                self._store.pop(key, None)
            async def expire(self, key, time):
                pass

        redis = _FakeRedis()
        sm = SessionMemory(redis)
        await sm.create_session("ws-sess", "ws-pat")
        await sm.add_turn(
            "ws-sess",
            ConversationTurn(
                role="patient",
                text="Book with Dr. Smith tomorrow at 10",
                intent=Intent.BOOK,
                entities={"doctor_name": "Dr. Smith", "time": "10:00"},
                timestamp="2025-01-15T10:00:00Z",
            ),
        )

        summary = await sm.end_session("ws-sess")

        # Now persist to PersistentMemory
        db = FakeDB()
        pm = PersistentMemory(db)
        await pm.store_session_summary("ws-pat", summary)

        assert len(db.interaction_history) == 1
        assert db.interaction_history[0]["session_id"] == "ws-sess"
        assert db.interaction_history[0]["patient_id"] == "ws-pat"
