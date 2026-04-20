"""Response Formatter - Generates confirmation messages for appointment operations.

Produces human-readable confirmation messages for booking, rescheduling,
and cancellation operations. Messages always contain doctor name, date, and time.
"""

from agent.models import Language


# ---------------------------------------------------------------------------
# Message templates per language and operation
# ---------------------------------------------------------------------------

TEMPLATES: dict[str, dict[Language, str]] = {
    "book": {
        Language.EN: "Your appointment with {doctor_name} has been booked for {date} at {time}.",
        Language.HI: "{doctor_name} के साथ आपकी अपॉइंटमेंट {date} को {time} पर बुक हो गई है।",
        Language.TA: "{doctor_name} உடன் உங்கள் சந்திப்பு {date} அன்று {time} மணிக்கு பதிவு செய்யப்பட்டது.",
    },
    "reschedule": {
        Language.EN: "Your appointment with {doctor_name} has been rescheduled to {date} at {time}.",
        Language.HI: "{doctor_name} के साथ आपकी अपॉइंटमेंट {date} को {time} पर पुनर्निर्धारित कर दी गई है।",
        Language.TA: "{doctor_name} உடன் உங்கள் சந்திப்பு {date} அன்று {time} மணிக்கு மாற்றப்பட்டது.",
    },
    "cancel": {
        Language.EN: "Your appointment with {doctor_name} on {date} at {time} has been cancelled.",
        Language.HI: "{doctor_name} के साथ {date} को {time} पर आपकी अपॉइंटमेंट रद्द कर दी गई है।",
        Language.TA: "{doctor_name} உடன் {date} அன்று {time} மணிக்கு உங்கள் சந்திப்பு ரத்து செய்யப்பட்டது.",
    },
}

CANCEL_CONFIRM_TEMPLATES: dict[Language, str] = {
    Language.EN: "Are you sure you want to cancel your appointment with {doctor_name} on {date} at {time}?",
    Language.HI: "क्या आप {doctor_name} के साथ {date} को {time} पर अपनी अपॉइंटमेंट रद्द करना चाहते हैं?",
    Language.TA: "{doctor_name} உடன் {date} அன்று {time} மணிக்கு உங்கள் சந்திப்பை ரத்து செய்ய விரும்புகிறீர்களா?",
}


class ResponseFormatter:
    """Generates confirmation messages for appointment operations."""

    def format_booking_confirmation(
        self, doctor_name: str, date: str, time: str, language: Language = Language.EN
    ) -> str:
        """Generate a booking confirmation message."""
        template = TEMPLATES["book"].get(language, TEMPLATES["book"][Language.EN])
        return template.format(doctor_name=doctor_name, date=date, time=time)

    def format_reschedule_confirmation(
        self, doctor_name: str, date: str, time: str, language: Language = Language.EN
    ) -> str:
        """Generate a rescheduling confirmation message."""
        template = TEMPLATES["reschedule"].get(language, TEMPLATES["reschedule"][Language.EN])
        return template.format(doctor_name=doctor_name, date=date, time=time)

    def format_cancellation_confirmation(
        self, doctor_name: str, date: str, time: str, language: Language = Language.EN
    ) -> str:
        """Generate a cancellation confirmation message."""
        template = TEMPLATES["cancel"].get(language, TEMPLATES["cancel"][Language.EN])
        return template.format(doctor_name=doctor_name, date=date, time=time)

    def format_cancellation_prompt(
        self, doctor_name: str, date: str, time: str, language: Language = Language.EN
    ) -> str:
        """Generate a cancellation confirmation prompt (asks user to confirm)."""
        template = CANCEL_CONFIRM_TEMPLATES.get(language, CANCEL_CONFIRM_TEMPLATES[Language.EN])
        return template.format(doctor_name=doctor_name, date=date, time=time)

    def format_confirmation(
        self, operation: str, doctor_name: str, date: str, time: str, language: Language = Language.EN
    ) -> str:
        """Generate a confirmation message for any operation type.

        Args:
            operation: One of "book", "reschedule", "cancel".
            doctor_name: Name of the doctor.
            date: Appointment date string.
            time: Appointment time string.
            language: Target language for the message.
        """
        templates = TEMPLATES.get(operation, TEMPLATES["book"])
        template = templates.get(language, templates[Language.EN])
        return template.format(doctor_name=doctor_name, date=date, time=time)
