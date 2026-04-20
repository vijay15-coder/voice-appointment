"""Property-based and unit tests for TTS Engine and Language State.

Tests cover:
- Property 2: Session Language Consistency (TTS language matches most recently detected)
- Unit tests: TTS retry/fallback behavior and cancellation confirmation prompt
"""

import asyncio
from typing import AsyncIterator

import pytest
from hypothesis import given, settings, strategies as st

from agent.models import Language
from services.tts_engine import TTSEngine, TTSProvider, FALLBACK_MESSAGES, _fallback_stream
from services.language_state import SessionLanguageState
from services.response_formatter import ResponseFormatter


# ---------------------------------------------------------------------------
# Mock TTS providers
# ---------------------------------------------------------------------------

class SuccessProvider:
    """Always succeeds, records the language used."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        self.calls.append((text, language))

        async def _stream():
            yield f"[audio:{language}] {text}".encode()

        return _stream()


class FailOnceProvider:
    """Fails on the first call, succeeds on the second."""

    def __init__(self):
        self.attempt = 0
        self.calls: list[tuple[str, str]] = []

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        self.attempt += 1
        self.calls.append((text, language))
        if self.attempt == 1:
            raise ConnectionError("TTS service unavailable")

        async def _stream():
            yield f"[audio:{language}] {text}".encode()

        return _stream()


class AlwaysFailProvider:
    """Always fails."""

    def __init__(self):
        self.attempt = 0
        self.calls: list[tuple[str, str]] = []

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        self.attempt += 1
        self.calls.append((text, language))
        raise ConnectionError("TTS service unavailable")


# ---------------------------------------------------------------------------
# Helper to collect async iterator bytes
# ---------------------------------------------------------------------------

async def collect_stream(stream: AsyncIterator[bytes]) -> bytes:
    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

languages = st.sampled_from([Language.EN, Language.HI, Language.TA])

# Strategy: random interaction sequences with language switches
# Each element represents a detected language in a conversation turn
interaction_sequences = st.lists(languages, min_size=1, max_size=20)


# ---------------------------------------------------------------------------
# Property 2: Session Language Consistency and Switching
# **Validates: Requirements 2.2, 2.4**
# ---------------------------------------------------------------------------

class TestProperty2SessionLanguageConsistency:
    """Property 2: For any conversation session, the TTS response language
    SHALL always match the most recently detected language."""

    @given(sequence=interaction_sequences)
    @settings(max_examples=100)
    def test_tts_language_matches_most_recent_detection(self, sequence: list[Language]):
        """**Validates: Requirements 2.2, 2.4**

        Generate random interaction sequences with language switches, verify
        TTS language matches most recently detected language at every point.
        """
        state = SessionLanguageState()

        for detected_lang in sequence:
            state.update(detected_lang)
            # After each update, the current language must match the detection
            assert state.current_language == detected_lang, (
                f"Expected language {detected_lang} after update, "
                f"got {state.current_language}"
            )

    @given(sequence=interaction_sequences)
    @settings(max_examples=100)
    def test_tts_synthesis_uses_current_language(self, sequence: list[Language]):
        """**Validates: Requirements 2.2, 2.4**

        Verify that TTS synthesis is called with the most recently detected
        language across a sequence of interactions.
        """
        state = SessionLanguageState()
        provider = SuccessProvider()
        engine = TTSEngine(provider=provider)

        for i, detected_lang in enumerate(sequence):
            state.update(detected_lang)
            # Synthesize using the current session language
            asyncio.get_event_loop().run_until_complete(
                engine.synthesize(f"Turn {i}", state.current_language.value)
            )
            # The provider should have been called with the correct language
            last_call_lang = provider.calls[-1][1]
            assert last_call_lang == detected_lang.value, (
                f"Turn {i}: expected TTS language '{detected_lang.value}', "
                f"got '{last_call_lang}'"
            )

    @given(sequence=interaction_sequences)
    @settings(max_examples=100)
    def test_language_history_tracks_all_detections(self, sequence: list[Language]):
        """**Validates: Requirements 2.2, 2.4**

        The language state history should contain the initial language plus
        all subsequent detections in order.
        """
        state = SessionLanguageState(initial_language=Language.EN)

        for lang in sequence:
            state.update(lang)

        # History = initial + all updates
        expected = [Language.EN] + list(sequence)
        assert state.history == expected


# ---------------------------------------------------------------------------
# Unit tests: TTS retry/fallback behavior (Task 7.7)
# ---------------------------------------------------------------------------

class TestTTSRetryFallback:
    """Unit tests for TTS retry on first failure and fallback on second failure."""

    async def test_success_on_first_attempt(self):
        """TTS succeeds on the first attempt — no retry needed."""
        provider = SuccessProvider()
        engine = TTSEngine(provider=provider)

        stream = await engine.synthesize("Hello", "en")
        audio = await collect_stream(stream)

        assert len(provider.calls) == 1
        assert b"Hello" in audio

    async def test_retry_on_first_failure(self):
        """TTS fails once, retries, and succeeds on the second attempt."""
        provider = FailOnceProvider()
        engine = TTSEngine(provider=provider)

        stream = await engine.synthesize("Hello", "en")
        audio = await collect_stream(stream)

        assert len(provider.calls) == 2
        assert b"Hello" in audio

    async def test_fallback_on_second_failure(self):
        """TTS fails twice — returns pre-recorded fallback audio."""
        provider = AlwaysFailProvider()
        engine = TTSEngine(provider=provider)

        stream = await engine.synthesize("Hello", "en")
        audio = await collect_stream(stream)

        assert len(provider.calls) == 2
        assert audio == FALLBACK_MESSAGES[Language.EN]

    async def test_fallback_uses_correct_language_hindi(self):
        """Fallback audio should be in Hindi when language is 'hi'."""
        provider = AlwaysFailProvider()
        engine = TTSEngine(provider=provider)

        stream = await engine.synthesize("Namaste", "hi")
        audio = await collect_stream(stream)

        assert audio == FALLBACK_MESSAGES[Language.HI]

    async def test_fallback_uses_correct_language_tamil(self):
        """Fallback audio should be in Tamil when language is 'ta'."""
        provider = AlwaysFailProvider()
        engine = TTSEngine(provider=provider)

        stream = await engine.synthesize("Vanakkam", "ta")
        audio = await collect_stream(stream)

        assert audio == FALLBACK_MESSAGES[Language.TA]

    async def test_fallback_defaults_to_english_for_unknown_language(self):
        """Fallback defaults to English for unrecognized language codes."""
        provider = AlwaysFailProvider()
        engine = TTSEngine(provider=provider)

        stream = await engine.synthesize("Hello", "xx")
        audio = await collect_stream(stream)

        assert audio == FALLBACK_MESSAGES[Language.EN]


# ---------------------------------------------------------------------------
# Unit tests: Cancellation confirmation prompt (Task 7.7)
# ---------------------------------------------------------------------------

class TestCancellationConfirmationPrompt:
    """Unit tests for the cancellation confirmation prompt."""

    def test_cancellation_prompt_english(self):
        """Cancellation prompt in English contains doctor, date, time."""
        formatter = ResponseFormatter()
        msg = formatter.format_cancellation_prompt("Dr. Smith", "2026-03-15", "10:00", Language.EN)

        assert "Dr. Smith" in msg
        assert "2026-03-15" in msg
        assert "10:00" in msg
        assert "cancel" in msg.lower() or "Cancel" in msg

    def test_cancellation_prompt_hindi(self):
        """Cancellation prompt in Hindi contains doctor, date, time."""
        formatter = ResponseFormatter()
        msg = formatter.format_cancellation_prompt("Dr. Sharma", "2026-04-20", "14:30", Language.HI)

        assert "Dr. Sharma" in msg
        assert "2026-04-20" in msg
        assert "14:30" in msg

    def test_cancellation_prompt_tamil(self):
        """Cancellation prompt in Tamil contains doctor, date, time."""
        formatter = ResponseFormatter()
        msg = formatter.format_cancellation_prompt("Dr. Kumar", "2026-05-10", "09:00", Language.TA)

        assert "Dr. Kumar" in msg
        assert "2026-05-10" in msg
        assert "09:00" in msg

    def test_cancellation_confirmation_message(self):
        """Cancellation confirmation (post-cancel) contains details."""
        formatter = ResponseFormatter()
        msg = formatter.format_cancellation_confirmation("Dr. Smith", "2026-03-15", "10:00", Language.EN)

        assert "Dr. Smith" in msg
        assert "2026-03-15" in msg
        assert "10:00" in msg
        assert "cancelled" in msg.lower()
