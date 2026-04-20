"""Demo LLM client — rule-based intent classification for local testing.

No API keys needed. Parses natural language into intents and entities
using keyword matching, simulating what the real LLM would do.
"""

import json
import re
from datetime import datetime, timedelta


# Doctor name mapping
DOCTOR_ALIASES = {
    "smith": "Dr. Smith",
    "dr. smith": "Dr. Smith",
    "dr smith": "Dr. Smith",
    "patel": "Dr. Patel",
    "dr. patel": "Dr. Patel",
    "dr patel": "Dr. Patel",
    "kumar": "Dr. Kumar",
    "dr. kumar": "Dr. Kumar",
    "dr kumar": "Dr. Kumar",
    "sharma": "Dr. Sharma",
    "dr. sharma": "Dr. Sharma",
    "dr sharma": "Dr. Sharma",
}

DOCTOR_ID_MAP = {
    "Dr. Smith": "doc-1",
    "Dr. Patel": "doc-2",
    "Dr. Kumar": "doc-3",
    "Dr. Sharma": "doc-4",
}


def _extract_doctor(text: str) -> tuple[str, str]:
    lower = text.lower()
    for alias, name in DOCTOR_ALIASES.items():
        if alias in lower:
            return name, DOCTOR_ID_MAP.get(name, "")
    return "", ""


def _extract_date(text: str) -> str:
    lower = text.lower()
    today = datetime.now()
    if "tomorrow" in lower:
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")
    if "today" in lower:
        return today.strftime("%Y-%m-%d")
    if "next week" in lower:
        return (today + timedelta(days=7)).strftime("%Y-%m-%d")
    # Try to find YYYY-MM-DD
    m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if m:
        return m.group(1)
    # Try DD/MM or similar
    m = re.search(r"(\d{1,2})[/-](\d{1,2})", text)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
        if day > 12:
            day, month = month, day
        year = today.year
        return f"{year}-{month:02d}-{day:02d}"
    return ""


def _extract_time(text: str) -> str:
    lower = text.lower()
    # "10am", "2pm", "10:00", "14:00"
    m = re.search(r"(\d{1,2}):(\d{2})", text)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    m = re.search(r"(\d{1,2})\s*(am|pm)", lower)
    if m:
        h = int(m.group(1))
        if m.group(2) == "pm" and h < 12:
            h += 12
        if m.group(2) == "am" and h == 12:
            h = 0
        return f"{h:02d}:00"
    return ""


def _detect_intent(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ["cancel", "remove", "delete"]):
        return "cancel_appointment"
    if any(w in lower for w in ["reschedule", "change", "move", "shift"]):
        return "reschedule_appointment"
    if any(w in lower for w in ["book", "schedule", "appointment", "reserve", "set up"]):
        return "book_appointment"
    if any(w in lower for w in ["available", "availability", "free", "open slot", "when can"]):
        return "check_availability"
    return "general_inquiry"


class DemoLLMClient:
    """Rule-based LLM client for demo/testing without API keys."""

    async def chat(self, prompt: str) -> str:
        # Extract the patient's actual message from the prompt
        text = prompt
        if "Patient says:" in prompt:
            text = prompt.split("Patient says:")[-1].strip()

        intent = _detect_intent(text)
        doctor_name, doctor_id = _extract_doctor(text)
        date = _extract_date(text)
        time = _extract_time(text)

        entities = {}
        if doctor_name:
            entities["doctor_name"] = doctor_name
        if date:
            entities["date"] = date
        if time:
            entities["time"] = time

        # Generate response text
        if intent == "book_appointment":
            if doctor_name and date and time:
                response = f"I'll book your appointment with {doctor_name} on {date} at {time}."
            elif doctor_name:
                response = f"I can help you book with {doctor_name}."
            else:
                response = "I can help you book an appointment."
        elif intent == "reschedule_appointment":
            response = "I can help you reschedule your appointment."
        elif intent == "cancel_appointment":
            response = "I can help you cancel your appointment."
        elif intent == "check_availability":
            if doctor_name:
                response = f"Let me check {doctor_name}'s availability."
            else:
                response = "Which doctor's availability would you like to check?"
        else:
            response = "Hello! I can help you book, reschedule, or cancel appointments. What would you like to do?"

        return json.dumps({
            "intent": intent,
            "entities": entities,
            "response_text": response,
        })
