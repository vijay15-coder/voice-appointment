"""TTS Engine - Text-to-Speech synthesis in English, Hindi, and Tamil.

Wraps a TTS API provider, returns async audio streams, and implements
retry logic with pre-recorded fallback on repeated failure.
"""

from typing import AsyncIterator, Protocol

from agent.models import Language


# ---------------------------------------------------------------------------
# TTS Provider protocol (for dependency injection / mocking)
# ---------------------------------------------------------------------------

class TTSProvider(Protocol):
    """Protocol for the underlying TTS API client."""

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]: ...


# ---------------------------------------------------------------------------
# Pre-recorded fallback messages (one per supported language)
# ---------------------------------------------------------------------------

FALLBACK_MESSAGES: dict[Language, bytes] = {
    Language.EN: b"[fallback-audio-en] We are experiencing a temporary issue. Please try again shortly.",
    Language.HI: b"[fallback-audio-hi] Hum ek aasthaayi samasya ka anubhav kar rahe hain.",
    Language.TA: b"[fallback-audio-ta] Tharkaalika piracchanai. Meendum muyarchikkavum.",
}


async def _fallback_stream(language: Language) -> AsyncIterator[bytes]:
    """Yield a single chunk of pre-recorded fallback audio."""
    lang = language if language in FALLBACK_MESSAGES else Language.EN
    yield FALLBACK_MESSAGES[lang]


# ---------------------------------------------------------------------------
# TTS Engine
# ---------------------------------------------------------------------------

class TTSEngine:
    """Converts text to speech audio in the specified language.

    Implements retry logic per the design:
    - First failure: retry once with the same text and language.
    - Second failure: stream a pre-recorded fallback audio message.
    """

    def __init__(self, provider: TTSProvider):
        self._provider = provider

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        """Synthesize speech from text, with retry and fallback.

        Args:
            text: The text to convert to speech.
            language: ISO 639-1 language code ("en", "hi", "ta").

        Returns:
            An async iterator yielding audio bytes.
        """
        lang_enum = _to_language_enum(language)

        # First attempt
        try:
            return await self._provider.synthesize(text, language)
        except Exception:
            pass

        # Retry (second attempt)
        try:
            return await self._provider.synthesize(text, language)
        except Exception:
            pass

        # Both attempts failed — return pre-recorded fallback
        return _fallback_stream(lang_enum)


def _to_language_enum(language: str) -> Language:
    """Convert a language string to a Language enum, defaulting to EN."""
    try:
        return Language(language)
    except ValueError:
        return Language.EN
