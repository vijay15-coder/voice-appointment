"""Property-based and unit tests for the Response Formatter.

Tests cover:
- Property 9: Confirmation Messages contain doctor name, date, and time
"""

import pytest
from hypothesis import given, settings, strategies as st

from agent.models import Language
from services.response_formatter import ResponseFormatter


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Doctor names: non-empty strings with printable characters
doctor_names = st.text(
    alphabet=st.characters(whitelist_categories=("L", "Zs", "Nd"), whitelist_characters=".-"),
    min_size=1,
    max_size=60,
).filter(lambda s: s.strip())

# Dates in ISO format
dates = st.dates().map(lambda d: d.isoformat())

# Times in HH:mm format
times = st.times().map(lambda t: t.strftime("%H:%M"))

# Supported languages
languages = st.sampled_from([Language.EN, Language.HI, Language.TA])

# Operation types
operations = st.sampled_from(["book", "reschedule", "cancel"])


# ---------------------------------------------------------------------------
# Property 9: Confirmation Messages Contain Operation Details
# **Validates: Requirements 4.2, 5.2**
# ---------------------------------------------------------------------------

class TestProperty9ConfirmationMessages:
    """Property 9: For any successful appointment operation, the confirmation
    message SHALL contain the doctor name, date, and time."""

    @given(
        doctor_name=doctor_names,
        date=dates,
        time=times,
        language=languages,
        operation=operations,
    )
    @settings(max_examples=100)
    def test_confirmation_contains_doctor_date_time(
        self, doctor_name: str, date: str, time: str, language: Language, operation: str
    ):
        """**Validates: Requirements 4.2, 5.2**

        For any random operation result (doctor name, date, time), verify the
        confirmation message contains all three values.
        """
        formatter = ResponseFormatter()
        message = formatter.format_confirmation(operation, doctor_name, date, time, language)

        assert doctor_name in message, (
            f"Doctor name '{doctor_name}' not found in message: {message}"
        )
        assert date in message, (
            f"Date '{date}' not found in message: {message}"
        )
        assert time in message, (
            f"Time '{time}' not found in message: {message}"
        )

    @given(
        doctor_name=doctor_names,
        date=dates,
        time=times,
        language=languages,
    )
    @settings(max_examples=100)
    def test_booking_confirmation_contains_details(
        self, doctor_name: str, date: str, time: str, language: Language
    ):
        """**Validates: Requirements 4.2**

        Booking confirmation messages must contain doctor name, date, and time.
        """
        formatter = ResponseFormatter()
        message = formatter.format_booking_confirmation(doctor_name, date, time, language)

        assert doctor_name in message
        assert date in message
        assert time in message

    @given(
        doctor_name=doctor_names,
        date=dates,
        time=times,
        language=languages,
    )
    @settings(max_examples=100)
    def test_reschedule_confirmation_contains_details(
        self, doctor_name: str, date: str, time: str, language: Language
    ):
        """**Validates: Requirements 5.2**

        Rescheduling confirmation messages must contain doctor name, date, and time.
        """
        formatter = ResponseFormatter()
        message = formatter.format_reschedule_confirmation(doctor_name, date, time, language)

        assert doctor_name in message
        assert date in message
        assert time in message
