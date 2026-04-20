"""Language Detector - Identifies spoken language (EN, HI, TA) from text.

Uses Unicode script analysis to detect whether transcribed text is
English (Latin), Hindi (Devanagari), or Tamil (Tamil script).
Defaults to English when confidence is below threshold.
"""

import unicodedata

from agent.models import Language, LanguageResult

# Confidence threshold: below this, default to English
CONFIDENCE_THRESHOLD = 0.6


class LanguageDetector:
    """Detects language from transcribed text using Unicode script analysis.

    Examines the Unicode block of each character to classify text as
    English (Latin script), Hindi (Devanagari script), or Tamil (Tamil script).
    """

    def __init__(self, confidence_threshold: float = CONFIDENCE_THRESHOLD):
        self._threshold = confidence_threshold

    def detect(self, text: str) -> LanguageResult:
        """Detect the language of the given text.

        Args:
            text: Transcribed text string to analyse.

        Returns:
            LanguageResult with detected language and confidence score.
        """
        if not text or not text.strip():
            return LanguageResult(language=Language.EN, confidence=0.0)

        counts = {"latin": 0, "devanagari": 0, "tamil": 0}
        total = 0

        for ch in text:
            if ch.isspace() or ch in ".,;:!?\"'()-/0123456789":
                continue
            total += 1
            script = self._script_of(ch)
            if script in counts:
                counts[script] += 1

        if total == 0:
            return LanguageResult(language=Language.EN, confidence=0.0)

        # Determine dominant script
        dominant_script = max(counts, key=counts.get)  # type: ignore[arg-type]
        confidence = counts[dominant_script] / total

        script_to_lang = {
            "latin": Language.EN,
            "devanagari": Language.HI,
            "tamil": Language.TA,
        }

        language = script_to_lang.get(dominant_script, Language.EN)

        # Low-confidence fallback: default to English
        if confidence < self._threshold:
            return LanguageResult(language=Language.EN, confidence=confidence)

        return LanguageResult(language=language, confidence=confidence)

    @staticmethod
    def _script_of(ch: str) -> str:
        """Return the script category for a single character."""
        cp = ord(ch)
        # Devanagari: U+0900–U+097F, Extended: U+A8E0–U+A8FF
        if 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
            return "devanagari"
        # Tamil: U+0B80–U+0BFF
        if 0x0B80 <= cp <= 0x0BFF:
            return "tamil"
        # Latin: Basic Latin letters + Latin Extended
        if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
            return "latin"
        return "unknown"
