"""Tests for LanguageDetector: property-based and unit tests.

Property 1 (Language Detection Correctness): generate random text in EN/HI/TA
scripts and verify correct detection.

Unit tests for low-confidence fallback and empty/whitespace handling.
"""

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from agent.language_detector import LanguageDetector, CONFIDENCE_THRESHOLD
from agent.models import Language, LanguageResult


# --- Unicode character strategies for each script ---

# English: basic Latin letters
latin_chars = st.sampled_from(
    [chr(c) for c in range(0x0041, 0x005B)]  # A-Z
    + [chr(c) for c in range(0x0061, 0x007B)]  # a-z
)

# Hindi: Devanagari characters (common consonants and vowels)
devanagari_chars = st.sampled_from(
    [chr(c) for c in range(0x0905, 0x093A)]  # vowels + consonants
    + [chr(c) for c in range(0x093E, 0x094E)]  # dependent vowel signs
)

# Tamil: Tamil script characters
tamil_chars = st.sampled_from(
    [chr(c) for c in range(0x0B85, 0x0B8B)]  # vowels
    + [chr(c) for c in range(0x0B8E, 0x0B91)]
    + [chr(c) for c in range(0x0B92, 0x0B96)]
    + [chr(c) for c in range(0x0B99, 0x0B9B)]
    + [chr(c) for c in range(0x0B9C, 0x0B9D)]
    + [chr(c) for c in range(0x0B9E, 0x0BA0)]
    + [chr(c) for c in range(0x0BA3, 0x0BA5)]
    + [chr(c) for c in range(0x0BA8, 0x0BAB)]
    + [chr(c) for c in range(0x0BAE, 0x0BBA)]
    + [chr(c) for c in range(0x0BBE, 0x0BC3)]
)

# Generate text strings of at least 3 characters in a single script
english_text = st.text(alphabet=latin_chars, min_size=3, max_size=50)
hindi_text = st.text(alphabet=devanagari_chars, min_size=3, max_size=50)
tamil_text = st.text(alphabet=tamil_chars, min_size=3, max_size=50)


# --- Property 1: Language Detection Correctness ---
# **Validates: Requirements 2.1**


class TestLanguageDetectionCorrectnessProperty:
    """Property 1: For any text in EN/HI/TA, the detector SHALL identify the correct language."""

    detector = LanguageDetector()

    @given(text=english_text)
    @settings(max_examples=100)
    def test_english_text_detected_as_english(self, text: str):
        """English (Latin script) text should be detected as EN."""
        result = self.detector.detect(text)
        assert result.language == Language.EN
        assert result.confidence >= CONFIDENCE_THRESHOLD

    @given(text=hindi_text)
    @settings(max_examples=100)
    def test_hindi_text_detected_as_hindi(self, text: str):
        """Hindi (Devanagari script) text should be detected as HI."""
        result = self.detector.detect(text)
        assert result.language == Language.HI
        assert result.confidence >= CONFIDENCE_THRESHOLD

    @given(text=tamil_text)
    @settings(max_examples=100)
    def test_tamil_text_detected_as_tamil(self, text: str):
        """Tamil script text should be detected as TA."""
        result = self.detector.detect(text)
        assert result.language == Language.TA
        assert result.confidence >= CONFIDENCE_THRESHOLD


# --- Unit tests: low-confidence fallback and edge cases ---


class TestLowConfidenceFallback:
    """When confidence is below threshold, default to English."""

    detector = LanguageDetector()

    def test_empty_string_defaults_to_english(self):
        result = self.detector.detect("")
        assert result.language == Language.EN
        assert result.confidence == 0.0

    def test_whitespace_only_defaults_to_english(self):
        result = self.detector.detect("   \t\n  ")
        assert result.language == Language.EN
        assert result.confidence == 0.0

    def test_punctuation_only_defaults_to_english(self):
        result = self.detector.detect("...!!??")
        assert result.language == Language.EN
        assert result.confidence == 0.0

    def test_mixed_scripts_low_confidence_defaults_to_english(self):
        """When no script dominates above threshold, default to English."""
        # Mix of Latin, Devanagari, Tamil — each roughly 1/3
        mixed = "ab" + "\u0905\u0906" + "\u0B85\u0B86"
        result = self.detector.detect(mixed)
        # No script reaches 0.6 confidence, so should default to EN
        assert result.language == Language.EN
        assert result.confidence < CONFIDENCE_THRESHOLD

    def test_pure_hindi_returns_high_confidence(self):
        result = self.detector.detect("नमस्ते दुनिया")
        assert result.language == Language.HI
        assert result.confidence >= CONFIDENCE_THRESHOLD

    def test_pure_tamil_returns_high_confidence(self):
        result = self.detector.detect("வணக்கம் உலகம்")
        assert result.language == Language.TA
        assert result.confidence >= CONFIDENCE_THRESHOLD

    def test_pure_english_returns_high_confidence(self):
        result = self.detector.detect("Hello world")
        assert result.language == Language.EN
        assert result.confidence >= CONFIDENCE_THRESHOLD

    def test_custom_threshold(self):
        """Detector with a higher threshold should fallback more often."""
        strict = LanguageDetector(confidence_threshold=0.99)
        # Mix English with a few Hindi chars — confidence won't reach 0.99
        result = strict.detect("Hello दुनिया world")
        assert result.language == Language.EN
