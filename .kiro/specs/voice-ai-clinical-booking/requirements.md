# Requirements Document

## Introduction

This document defines the requirements for a Real-Time Multilingual Voice AI Agent that manages clinical appointment booking through voice conversations. The system enables patients to book, reschedule, and cancel appointments via spoken language in English, Hindi, or Tamil, with sub-450ms response latency. The agent maintains conversational context and long-term patient history, and supports outbound AI-initiated campaigns for reminders and follow-ups.

## Glossary

- **Voice_Agent**: The core AI-powered voice assistant system that orchestrates the end-to-end pipeline from speech input to audio response
- **STT_Engine**: The Speech-to-Text component (Whisper / Speech API) that converts audio input into text transcription
- **TTS_Engine**: The Text-to-Speech component that converts text responses into audio output in the detected language
- **LLM_Agent**: The Large Language Model component responsible for intent recognition, reasoning, and generating text responses
- **Language_Detector**: The component that identifies the spoken language (English, Hindi, or Tamil) from audio or transcribed text
- **Tool_Orchestrator**: The component that maps LLM-determined intents to concrete appointment service actions
- **Appointment_Service**: The backend service managing appointment CRUD operations, conflict detection, and doctor availability
- **Session_Memory**: Redis-backed short-term memory storing the current conversation context for a single interaction session
- **Persistent_Memory**: Long-term storage of patient interaction history across multiple sessions
- **Campaign_Scheduler**: The component that initiates outbound AI calls for appointment reminders, follow-up checkups, and vaccination reminders
- **Patient**: A user who interacts with the Voice_Agent to manage clinical appointments
- **Doctor_Schedule**: The data structure representing a doctor's available time slots on a given date
- **Barge_In**: The ability for a Patient to interrupt the Voice_Agent mid-response with new speech input

## Requirements

### Requirement 1: Speech-to-Text Transcription

**User Story:** As a Patient, I want to speak naturally to the system, so that my voice input is accurately converted to text for processing.

#### Acceptance Criteria

1. WHEN the Patient provides audio input via WebSocket, THE STT_Engine SHALL convert the audio stream into a text transcription
2. WHEN the STT_Engine completes transcription, THE STT_Engine SHALL pass the transcribed text to the Language_Detector and LLM_Agent within the same processing pipeline
3. IF the STT_Engine receives audio with no recognizable speech, THEN THE STT_Engine SHALL return an empty transcription result and notify the Voice_Agent
4. IF the STT_Engine encounters a processing failure, THEN THE STT_Engine SHALL return an error status to the Voice_Agent within 200ms

### Requirement 2: Language Detection and Multilingual Support

**User Story:** As a Patient, I want to speak in English, Hindi, or Tamil, so that the system understands and responds in my preferred language.

#### Acceptance Criteria

1. WHEN the STT_Engine produces a transcription, THE Language_Detector SHALL identify the language as English, Hindi, or Tamil
2. WHEN the Language_Detector identifies the spoken language, THE Voice_Agent SHALL use the detected language for all subsequent TTS_Engine responses within the same session
3. IF the Language_Detector cannot determine the language with sufficient confidence, THEN THE Voice_Agent SHALL default to English and ask the Patient to confirm the preferred language
4. WHEN the Patient switches language mid-conversation, THE Language_Detector SHALL detect the new language and THE Voice_Agent SHALL switch response language accordingly

### Requirement 3: AI Agent Reasoning and Intent Recognition

**User Story:** As a Patient, I want to describe my appointment needs conversationally, so that the system understands my intent without rigid command structures.

#### Acceptance Criteria

1. WHEN the LLM_Agent receives transcribed text, THE LLM_Agent SHALL classify the intent as one of: book_appointment, reschedule_appointment, cancel_appointment, check_availability, or general_inquiry
2. WHEN the LLM_Agent classifies an intent, THE LLM_Agent SHALL extract relevant entities including doctor name, date, time, and appointment type
3. IF the LLM_Agent cannot determine the intent from the transcribed text, THEN THE LLM_Agent SHALL generate a clarifying question for the Patient
4. WHEN the LLM_Agent requires additional information to fulfill an intent, THE LLM_Agent SHALL prompt the Patient for the missing entities in the detected language
5. IF the LLM_Agent encounters a processing failure, THEN THE Voice_Agent SHALL deliver a safe fallback message: "I'm having trouble processing your request. Please try again or contact the clinic directly."

### Requirement 4: Appointment Booking

**User Story:** As a Patient, I want to book a clinical appointment by voice, so that I can schedule visits without manual form entry.

#### Acceptance Criteria

1. WHEN the LLM_Agent identifies a book_appointment intent with complete entities (doctor, date, time), THE Tool_Orchestrator SHALL invoke the Appointment_Service to create the appointment
2. WHEN the Appointment_Service successfully creates an appointment, THE Voice_Agent SHALL confirm the booking details (doctor name, date, time) to the Patient via TTS_Engine
3. IF the requested time slot is already occupied, THEN THE Appointment_Service SHALL reject the booking and THE Voice_Agent SHALL inform the Patient of the conflict
4. IF the Patient requests a booking for a past date or time, THEN THE Appointment_Service SHALL reject the booking and THE Voice_Agent SHALL ask the Patient to select a future time
5. IF the provided doctor ID does not exist in the system, THEN THE Appointment_Service SHALL reject the booking and THE Voice_Agent SHALL inform the Patient that the doctor was not found

### Requirement 5: Appointment Rescheduling

**User Story:** As a Patient, I want to reschedule an existing appointment by voice, so that I can change my visit time conveniently.

#### Acceptance Criteria

1. WHEN the LLM_Agent identifies a reschedule_appointment intent, THE Tool_Orchestrator SHALL invoke the Appointment_Service to locate the existing appointment and update it to the new requested time
2. WHEN the Appointment_Service successfully reschedules an appointment, THE Voice_Agent SHALL confirm the updated booking details to the Patient via TTS_Engine
3. IF the new requested time slot conflicts with an existing booking, THEN THE Appointment_Service SHALL reject the reschedule and THE Voice_Agent SHALL suggest alternative available slots
4. IF the referenced appointment does not exist, THEN THE Appointment_Service SHALL return a not-found status and THE Voice_Agent SHALL inform the Patient

### Requirement 6: Appointment Cancellation

**User Story:** As a Patient, I want to cancel an existing appointment by voice, so that I can free up the time slot without calling the clinic.

#### Acceptance Criteria

1. WHEN the LLM_Agent identifies a cancel_appointment intent, THE Tool_Orchestrator SHALL invoke the Appointment_Service to cancel the specified appointment
2. WHEN the Appointment_Service successfully cancels an appointment, THE Voice_Agent SHALL confirm the cancellation to the Patient via TTS_Engine
3. WHEN the Voice_Agent receives a cancellation intent, THE Voice_Agent SHALL ask the Patient to confirm the cancellation before executing the action
4. IF the referenced appointment does not exist or is already cancelled, THEN THE Appointment_Service SHALL return an appropriate status and THE Voice_Agent SHALL inform the Patient

### Requirement 7: Conflict Detection and Alternative Slot Suggestion

**User Story:** As a Patient, I want to receive alternative time slot suggestions when my preferred slot is unavailable, so that I can quickly find a suitable appointment time.

#### Acceptance Criteria

1. WHEN a booking or rescheduling request conflicts with an existing appointment, THE Appointment_Service SHALL query the Doctor_Schedule for the next 3 available slots for the same doctor
2. WHEN alternative slots are found, THE Voice_Agent SHALL present the available slots to the Patient via TTS_Engine and ask the Patient to select one
3. IF no alternative slots are available for the requested doctor on the requested date, THEN THE Voice_Agent SHALL suggest the next available date with open slots

### Requirement 8: Doctor Availability Checking

**User Story:** As a Patient, I want to check a doctor's availability before booking, so that I can choose a convenient time.

#### Acceptance Criteria

1. WHEN the LLM_Agent identifies a check_availability intent, THE Tool_Orchestrator SHALL invoke the Appointment_Service to query the Doctor_Schedule for available slots
2. WHEN available slots are retrieved, THE Voice_Agent SHALL present the available time slots to the Patient via TTS_Engine
3. IF the requested doctor has no available slots on the requested date, THEN THE Voice_Agent SHALL inform the Patient and suggest checking alternative dates

### Requirement 9: Session Memory (Conversation Context)

**User Story:** As a Patient, I want the system to remember what I said earlier in the conversation, so that I don't have to repeat information.

#### Acceptance Criteria

1. WHILE a conversation session is active, THE Session_Memory SHALL store all transcribed utterances, LLM_Agent responses, and extracted entities in Redis
2. WHEN the LLM_Agent processes a new utterance, THE Session_Memory SHALL provide the full conversation history to the LLM_Agent as context
3. WHEN a conversation session ends, THE Session_Memory SHALL persist a summary of the interaction to the Persistent_Memory store
4. THE Session_Memory SHALL associate each session with a unique session identifier and the Patient's identifier

### Requirement 10: Persistent Memory (Long-Term Patient History)

**User Story:** As a Patient, I want the system to remember my past interactions and preferences, so that future conversations are more personalized.

#### Acceptance Criteria

1. THE Persistent_Memory SHALL store a history of past appointments, cancellations, preferred doctors, and preferred language for each Patient
2. WHEN a new conversation session begins, THE Voice_Agent SHALL load the Patient's Persistent_Memory and provide relevant context to the LLM_Agent
3. WHEN the LLM_Agent generates a response, THE LLM_Agent SHALL use Persistent_Memory data to personalize interactions (e.g., greeting by name, referencing past appointments)

### Requirement 11: Text-to-Speech Response

**User Story:** As a Patient, I want to hear the system's responses spoken aloud in my language, so that I can interact hands-free.

#### Acceptance Criteria

1. WHEN the LLM_Agent produces a text response, THE TTS_Engine SHALL convert the text to audio in the language identified by the Language_Detector
2. THE TTS_Engine SHALL support audio generation in English, Hindi, and Tamil
3. WHEN the TTS_Engine generates audio, THE Voice_Agent SHALL stream the audio to the Patient via WebSocket
4. IF the TTS_Engine encounters a failure, THEN THE Voice_Agent SHALL retry once and, if the retry fails, inform the Patient via a pre-recorded fallback audio message

### Requirement 12: End-to-End Response Latency

**User Story:** As a Patient, I want near-instant responses from the system, so that the conversation feels natural and real-time.

#### Acceptance Criteria

1. THE Voice_Agent SHALL achieve a latency of less than 450ms measured from the end of Patient speech to the first byte of TTS_Engine audio response
2. THE Voice_Agent SHALL log the measured latency for each interaction, including per-component breakdown (STT_Engine duration, LLM_Agent duration, TTS_Engine duration)
3. IF the end-to-end latency exceeds 450ms for a given interaction, THEN THE Voice_Agent SHALL log a latency warning with the component-level breakdown

### Requirement 13: Real-Time Audio Communication

**User Story:** As a Patient, I want to communicate with the system in real-time over a persistent connection, so that there is no delay from connection setup.

#### Acceptance Criteria

1. THE Voice_Agent SHALL establish and maintain a WebSocket connection for bidirectional audio streaming with the Patient
2. WHEN the Patient connects via WebSocket, THE Voice_Agent SHALL initialize a new session and associate it with the Patient's identifier
3. IF the WebSocket connection drops unexpectedly, THEN THE Voice_Agent SHALL persist the Session_Memory state so the conversation can resume on reconnection within 5 minutes

### Requirement 14: Outbound Campaign Mode

**User Story:** As a clinic administrator, I want the system to proactively call patients for reminders and follow-ups, so that appointment adherence improves.

#### Acceptance Criteria

1. WHEN the Campaign_Scheduler triggers an outbound campaign, THE Voice_Agent SHALL initiate a voice call to the target Patient
2. THE Campaign_Scheduler SHALL support three campaign types: appointment reminders, follow-up checkup reminders, and vaccination reminders
3. WHEN an outbound call is answered, THE Voice_Agent SHALL deliver the campaign message in the Patient's preferred language from Persistent_Memory
4. IF the outbound call is not answered, THEN THE Campaign_Scheduler SHALL retry the call up to 2 additional times with a configurable interval between retries
5. WHEN the Patient responds to a campaign call with an intent (e.g., reschedule, cancel), THE Voice_Agent SHALL process the intent using the same LLM_Agent pipeline as inbound calls

### Requirement 15: Tool Orchestration

**User Story:** As a system operator, I want the AI agent to reliably map intents to backend actions, so that appointment operations are executed correctly.

#### Acceptance Criteria

1. WHEN the LLM_Agent determines an intent and entities, THE Tool_Orchestrator SHALL invoke the corresponding Appointment_Service function: checkAvailability, bookAppointment, cancelAppointment, or rescheduleAppointment
2. THE Tool_Orchestrator SHALL validate that all required parameters are present before invoking an Appointment_Service function
3. IF the Tool_Orchestrator receives incomplete parameters, THEN THE Tool_Orchestrator SHALL return a missing-parameters status to the LLM_Agent for follow-up prompting
4. IF the Appointment_Service returns an error, THEN THE Tool_Orchestrator SHALL pass the error details to the LLM_Agent for appropriate Patient-facing messaging

### Requirement 16: Interrupt Handling (Barge-In) [Optional]

**User Story:** As a Patient, I want to interrupt the system while it is speaking, so that I can correct or redirect the conversation without waiting.

#### Acceptance Criteria

1. WHERE Barge_In is enabled, WHILE the TTS_Engine is streaming audio to the Patient, WHEN the STT_Engine detects new Patient speech, THE Voice_Agent SHALL stop the current TTS_Engine audio stream
2. WHERE Barge_In is enabled, WHEN the Voice_Agent stops the TTS_Engine stream due to Barge_In, THE Voice_Agent SHALL process the new Patient utterance immediately through the standard pipeline
