"""LLM Agent - Intent classification, entity extraction, and response generation.

Core reasoning engine that classifies intent, extracts entities, generates
responses using conversation context, and handles errors gracefully.
"""

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Protocol

from agent.models import Intent, Language, SessionContext, PatientHistory


# ---------------------------------------------------------------------------
# LLM Response dataclass
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """Structured response from the LLM Agent."""

    intent: Intent
    entities: dict
    response_text: str
    needs_clarification: bool
    missing_entities: list[str]


# ---------------------------------------------------------------------------
# LLM Client protocol (for dependency injection / mocking)
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    """Protocol for LLM API clients, making the actual provider mockable."""

    async def chat(self, prompt: str) -> str:
        """Send a prompt and return the raw text response."""
        ...


# ---------------------------------------------------------------------------
# Default OpenAI-based client
# ---------------------------------------------------------------------------

class OpenAILLMClient:
    """Thin wrapper around the OpenAI ChatCompletion API."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", timeout: float = 2.0):
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    async def chat(self, prompt: str) -> str:
        import openai

        client = openai.AsyncOpenAI(api_key=self._api_key)
        response = await asyncio.wait_for(
            client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            ),
            timeout=self._timeout,
        )
        return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Fallback messages per language
# ---------------------------------------------------------------------------

FALLBACK_MESSAGES: dict[str, str] = {
    "en": "I'm having trouble processing your request. Please try again or contact the clinic directly.",
    "hi": "मुझे आपके अनुरोध को संसाधित करने में समस्या हो रही है। कृपया पुनः प्रयास करें या सीधे क्लिनिक से संपर्क करें।",
    "ta": "உங்கள் கோரிக்கையை செயலாக்குவதில் சிக்கல் உள்ளது. மீண்டும் முயற்சிக்கவும் அல்லது நேரடியாக மருத்துவமனையை தொடர்பு கொள்ளவும்.",
}

# ---------------------------------------------------------------------------
# Clarifying question templates per language
# ---------------------------------------------------------------------------

CLARIFYING_QUESTIONS: dict[str, str] = {
    "en": "I'm not sure I understood. Could you please tell me what you'd like to do? For example, you can book, reschedule, or cancel an appointment.",
    "hi": "मुझे समझ नहीं आया। कृपया बताएं कि आप क्या करना चाहते हैं? उदाहरण के लिए, आप अपॉइंटमेंट बुक, रीशेड्यूल या कैंसल कर सकते हैं।",
    "ta": "எனக்கு புரியவில்லை. நீங்கள் என்ன செய்ய விரும்புகிறீர்கள் என்று சொல்ல முடியுமா? உதாரணமாக, நீங்கள் சந்திப்பை முன்பதிவு செய்யலாம், மறுதிட்டமிடலாம் அல்லது ரத்து செய்யலாம்.",
}

# ---------------------------------------------------------------------------
# Missing entity prompt templates per language
# ---------------------------------------------------------------------------

MISSING_ENTITY_PROMPTS: dict[str, dict[str, str]] = {
    "en": {
        "doctor_name": "Which doctor would you like to see?",
        "date": "What date would you prefer?",
        "time": "What time works best for you?",
        "appointment_type": "What type of appointment is this?",
        "appointment_id": "Could you provide your appointment reference number?",
    },
    "hi": {
        "doctor_name": "आप किस डॉक्टर से मिलना चाहेंगे?",
        "date": "आप किस तारीख को पसंद करेंगे?",
        "time": "आपके लिए कौन सा समय सबसे अच्छा है?",
        "appointment_type": "यह किस प्रकार की अपॉइंटमेंट है?",
        "appointment_id": "क्या आप अपना अपॉइंटमेंट संदर्भ नंबर दे सकते हैं?",
    },
    "ta": {
        "doctor_name": "நீங்கள் எந்த மருத்துவரை பார்க்க விரும்புகிறீர்கள்?",
        "date": "எந்த தேதியை நீங்கள் விரும்புகிறீர்கள்?",
        "time": "உங்களுக்கு எந்த நேரம் வசதியாக இருக்கும்?",
        "appointment_type": "இது என்ன வகையான சந்திப்பு?",
        "appointment_id": "உங்கள் சந்திப்பு குறிப்பு எண்ணை வழங்க முடியுமா?",
    },
}


# ---------------------------------------------------------------------------
# Required entities per intent
# ---------------------------------------------------------------------------

REQUIRED_ENTITIES: dict[Intent, list[str]] = {
    Intent.BOOK: ["doctor_name", "date", "time"],
    Intent.RESCHEDULE: ["appointment_id", "date", "time"],
    Intent.CANCEL: ["appointment_id"],
    Intent.CHECK_AVAILABILITY: ["doctor_name"],
    Intent.GENERAL_INQUIRY: [],
}


# ---------------------------------------------------------------------------
# Entity validation helpers
# ---------------------------------------------------------------------------

def validate_date(value: str) -> bool:
    """Return True if *value* is a valid ISO 8601 date (YYYY-MM-DD)."""
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except (ValueError, TypeError):
        return False


def validate_time(value: str) -> bool:
    """Return True if *value* is a valid HH:mm time string."""
    if not isinstance(value, str):
        return False
    match = re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value)
    return match is not None


def validate_uuid(value: str) -> bool:
    """Return True if *value* is a valid UUID."""
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError):
        return False


def validate_non_empty_string(value: object) -> bool:
    """Return True if *value* is a non-empty string."""
    return isinstance(value, str) and len(value.strip()) > 0


# Mapping from entity name to its validator
ENTITY_VALIDATORS: dict[str, callable] = {
    "date": validate_date,
    "time": validate_time,
    "appointment_id": validate_uuid,
    "doctor_name": validate_non_empty_string,
    "appointment_type": validate_non_empty_string,
}


def validate_entities(entities: dict) -> dict:
    """Validate and filter entities, keeping only those that pass type checks.

    Returns a new dict containing only the valid entities.
    """
    valid: dict = {}
    for key, value in entities.items():
        validator = ENTITY_VALIDATORS.get(key)
        if validator is None:
            # Unknown entity key – keep it as-is
            valid[key] = value
        elif validator(value):
            valid[key] = value
        # else: silently drop invalid entity
    return valid


# ---------------------------------------------------------------------------
# Intent parsing helper
# ---------------------------------------------------------------------------

# Map common LLM output strings to Intent enum values
_INTENT_ALIASES: dict[str, Intent] = {
    "book": Intent.BOOK,
    "book_appointment": Intent.BOOK,
    "reschedule": Intent.RESCHEDULE,
    "reschedule_appointment": Intent.RESCHEDULE,
    "cancel": Intent.CANCEL,
    "cancel_appointment": Intent.CANCEL,
    "check_availability": Intent.CHECK_AVAILABILITY,
    "availability": Intent.CHECK_AVAILABILITY,
    "general_inquiry": Intent.GENERAL_INQUIRY,
    "general": Intent.GENERAL_INQUIRY,
    "inquiry": Intent.GENERAL_INQUIRY,
}


def parse_intent(raw: str) -> Intent:
    """Parse a raw intent string into a valid Intent enum.

    Falls back to GENERAL_INQUIRY if the string is unrecognised.
    """
    normalised = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if normalised in _INTENT_ALIASES:
        return _INTENT_ALIASES[normalised]
    # Try direct enum value match
    for member in Intent:
        if normalised == member.value:
            return member
    return Intent.GENERAL_INQUIRY


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a clinical appointment booking assistant. Analyse the patient's message and respond with a JSON object containing:
- "intent": one of "book_appointment", "reschedule_appointment", "cancel_appointment", "check_availability", "general_inquiry"
- "entities": an object with any of: "doctor_name" (string), "date" (ISO 8601 YYYY-MM-DD), "time" (HH:mm), "appointment_type" (string), "appointment_id" (UUID string)
- "response_text": a helpful response to the patient

Only include entities that are explicitly mentioned. Respond ONLY with valid JSON, no markdown."""


def build_prompt(
    text: str,
    language: str,
    session_context: SessionContext | None,
    patient_history: PatientHistory | None,
) -> str:
    """Build the full prompt sent to the LLM."""
    parts = [_SYSTEM_PROMPT]

    if patient_history:
        parts.append(
            f"\nPatient info: name={patient_history.name}, "
            f"preferred_language={patient_history.preferred_language.value}, "
            f"preferred_doctors={patient_history.preferred_doctors}"
        )

    if session_context and session_context.turns:
        history_lines = []
        for turn in session_context.turns[-6:]:  # last 6 turns for context
            history_lines.append(f"{turn.role}: {turn.text}")
        parts.append("\nConversation so far:\n" + "\n".join(history_lines))

    if session_context and session_context.extracted_entities:
        parts.append(f"\nAlready extracted entities: {json.dumps(session_context.extracted_entities)}")

    parts.append(f"\nLanguage: {language}")
    parts.append(f"\nPatient says: {text}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Missing entity prompt generation
# ---------------------------------------------------------------------------

def generate_missing_entity_prompt(missing_entities: list[str], language: str) -> str:
    """Generate a follow-up prompt asking for missing entities in the given language.

    Args:
        missing_entities: List of entity names that are still needed.
        language: ISO 639-1 language code ("en", "hi", "ta").

    Returns:
        A prompt string in the detected language asking for the missing info.
    """
    lang_key = language if language in MISSING_ENTITY_PROMPTS else "en"
    prompts = MISSING_ENTITY_PROMPTS[lang_key]

    questions = [prompts.get(entity, entity) for entity in missing_entities if entity in prompts]
    if not questions:
        # Fallback: generic prompt
        return CLARIFYING_QUESTIONS.get(lang_key, CLARIFYING_QUESTIONS["en"])
    return " ".join(questions)


# ---------------------------------------------------------------------------
# LLM Agent
# ---------------------------------------------------------------------------

class LLMAgent:
    """Core reasoning engine: intent classification, entity extraction, response generation.

    Accepts an ``LLMClient`` for dependency injection so the actual LLM
    provider can be swapped or mocked in tests.
    """

    def __init__(self, client: LLMClient):
        self._client = client

    async def process(
        self,
        text: str,
        language: str,
        session_context: SessionContext,
        patient_history: PatientHistory | None = None,
    ) -> LLMResponse:
        """Process patient text and return structured LLM response.

        On any failure (LLM error, timeout, unparseable output) a safe
        fallback response is returned.
        """
        try:
            prompt = build_prompt(text, language, session_context, patient_history)
            raw_response = await self._client.chat(prompt)
            return self._parse_response(raw_response, language, session_context)
        except (asyncio.TimeoutError, Exception):
            return self._fallback_response(language)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw: str,
        language: str,
        session_context: SessionContext | None,
    ) -> LLMResponse:
        """Parse raw LLM JSON output into a structured LLMResponse."""
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            # Unparseable → treat as general_inquiry, ask clarifying question
            return LLMResponse(
                intent=Intent.GENERAL_INQUIRY,
                entities={},
                response_text=CLARIFYING_QUESTIONS.get(language, CLARIFYING_QUESTIONS["en"]),
                needs_clarification=True,
                missing_entities=[],
            )

        # Intent
        raw_intent = data.get("intent", "general_inquiry")
        intent = parse_intent(str(raw_intent))

        # Entities – validate types
        raw_entities = data.get("entities", {})
        if not isinstance(raw_entities, dict):
            raw_entities = {}
        entities = validate_entities(raw_entities)

        # Merge with previously extracted entities from session
        if session_context and session_context.extracted_entities:
            merged = dict(session_context.extracted_entities)
            merged.update(entities)
            entities = validate_entities(merged)

        # Response text
        response_text = data.get("response_text", "")
        if not isinstance(response_text, str) or not response_text.strip():
            response_text = ""

        # Determine missing entities
        required = REQUIRED_ENTITIES.get(intent, [])
        missing = [e for e in required if e not in entities]

        needs_clarification = len(missing) > 0

        # If there are missing entities, generate a follow-up prompt
        if needs_clarification:
            follow_up = generate_missing_entity_prompt(missing, language)
            if response_text:
                response_text = f"{response_text} {follow_up}"
            else:
                response_text = follow_up

        # If intent could not be determined (general_inquiry from fallback)
        # and there's no useful response, generate a clarifying question
        if intent == Intent.GENERAL_INQUIRY and not response_text:
            response_text = CLARIFYING_QUESTIONS.get(language, CLARIFYING_QUESTIONS["en"])
            needs_clarification = True

        return LLMResponse(
            intent=intent,
            entities=entities,
            response_text=response_text,
            needs_clarification=needs_clarification,
            missing_entities=missing,
        )

    @staticmethod
    def _fallback_response(language: str) -> LLMResponse:
        """Return a safe fallback response in the detected language."""
        lang_key = language if language in FALLBACK_MESSAGES else "en"
        return LLMResponse(
            intent=Intent.GENERAL_INQUIRY,
            entities={},
            response_text=FALLBACK_MESSAGES[lang_key],
            needs_clarification=False,
            missing_entities=[],
        )
