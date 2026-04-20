"""Session Language State Management.

Tracks the detected language per session and handles mid-conversation
language switches. The TTS language always matches the most recently
detected language.
"""

from agent.models import Language


class SessionLanguageState:
    """Tracks the current language for a conversation session.

    The language is updated whenever the Language Detector reports a new
    detection. TTS output should always use the language returned by
    ``current_language``.
    """

    def __init__(self, initial_language: Language = Language.EN):
        self._current: Language = initial_language
        self._history: list[Language] = [initial_language]

    @property
    def current_language(self) -> Language:
        """Return the most recently detected language."""
        return self._current

    @property
    def history(self) -> list[Language]:
        """Return the full history of detected languages (oldest first)."""
        return list(self._history)

    def update(self, detected_language: Language) -> None:
        """Update the session language based on a new detection.

        Args:
            detected_language: The language detected in the latest utterance.
        """
        self._current = detected_language
        self._history.append(detected_language)

    def has_switched(self) -> bool:
        """Return True if the language has changed at least once during the session."""
        return len(set(self._history)) > 1
