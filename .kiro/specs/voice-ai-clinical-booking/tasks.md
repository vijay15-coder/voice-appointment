# Tasks: Voice AI Clinical Booking

## Task 1: Project Setup and Data Models

- [x] 1.1 Initialize project structure with `backend/` (TypeScript/Node.js), `agent/` (Python/FastAPI), `services/` (Python), `memory/` (Python), `scheduler/` (Python) directories and Docker configuration
- [x] 1.2 Set up Python environment with FastAPI, Hypothesis, Redis client, SQLAlchemy, and WebSocket dependencies
- [x] 1.3 Set up TypeScript environment with Node.js, Express/Fastify, fast-check, pg client, and TypeScript configuration
- [x] 1.4 Create PostgreSQL schema: patients, doctors, doctor_schedules, appointments, interaction_history, and campaigns tables
- [x] 1.5 Define Python data models: Intent, Language, TranscriptionResult, LanguageResult, ConversationTurn, SessionContext, PatientHistory, LatencyBreakdown dataclasses and enums
- [x] 1.6 Define TypeScript types: TimeSlot, Appointment, BookingParams, BookingError, CancelResult interfaces
- [x] 1.7 Define Redis session structure and key schema with TTL configuration (1800s)

## Task 2: STT Engine and Language Detection

- [x] 2.1 Implement STTEngine class with `transcribe(audio_stream)` method wrapping Whisper/Speech API, returning TranscriptionResult
- [x] 2.2 Implement empty speech detection: return `is_empty: true` when no recognizable speech is found
- [x] 2.3 Implement STT error handling: return error status within 200ms on processing failure
- [x] 2.4 Implement LanguageDetector class with `detect(text)` method returning LanguageResult (en, hi, ta)
- [x] 2.5 Implement low-confidence fallback: default to English when confidence is below threshold
- [x] 2.6 Write property test for Property 1 (Language Detection Correctness): generate random text in EN/HI/TA and verify correct detection
- [x] 2.7 Write unit tests for STT empty audio handling and error timeout

## Task 3: LLM Agent — Intent Classification and Entity Extraction

- [x] 3.1 Implement LLMAgent class with `process(text, language, session_context, patient_history)` method
- [x] 3.2 Implement intent classification: parse LLM output into valid Intent enum values (book, reschedule, cancel, check_availability, general_inquiry)
- [x] 3.3 Implement entity extraction: parse doctor_name, date, time, appointment_type, appointment_id from LLM output with type validation
- [x] 3.4 Implement clarifying question generation when intent cannot be determined
- [x] 3.5 Implement missing entity follow-up prompting in the detected language
- [x] 3.6 Implement LLM error handling: safe fallback message on processing failure or timeout
- [x] 3.7 Write property test for Property 3 (Intent Classification Validity): verify output is always a valid intent enum
- [x] 3.8 Write property test for Property 4 (Entity Extraction Type Validity): verify extracted entities conform to expected types
- [x] 3.9 Write property test for Property 5 (Missing Entity Prompts Language): verify prompts match detected language
- [x] 3.10 Write unit tests for fallback message on LLM failure and clarifying question generation

## Task 4: Appointment Service (TypeScript)

- [x] 4.1 Implement `checkAvailability(doctorId, date)` querying doctor_schedules for available slots
- [x] 4.2 Implement `bookAppointment(params)` with conflict detection, past-date validation, and doctor existence check
- [x] 4.3 Implement `rescheduleAppointment(appointmentId, newDate, newTime)` with conflict detection and not-found handling
- [x] 4.4 Implement `cancelAppointment(appointmentId)` with not-found and already-cancelled handling
- [x] 4.5 Implement `getAlternativeSlots(doctorId, date, count)` returning up to 3 next available slots
- [x] 4.6 Write property test for Property 10 (Conflict Detection): generate random schedules with overlapping slots, verify SLOT_CONFLICT rejection
- [x] 4.7 Write property test for Property 11 (Past Date Rejection): generate random past dates, verify PAST_DATE rejection
- [x] 4.8 Write property test for Property 12 (Alternative Slot Suggestion): generate random schedules, verify up to 3 available slots returned
- [x] 4.9 Write unit tests for doctor-not-found, already-cancelled appointment, and no-slots-available edge cases

## Task 5: Tool Orchestrator

- [x] 5.1 Implement ToolOrchestrator class with `execute(intent, entities)` method mapping intents to Appointment Service functions
- [x] 5.2 Implement `validate_params(intent, entities)` checking required parameters per intent type
- [x] 5.3 Implement error propagation: pass Appointment Service errors to LLM Agent without modification
- [x] 5.4 Write property test for Property 6 (Intent-to-Function Mapping): verify correct function is invoked for each intent
- [x] 5.5 Write property test for Property 7 (Parameter Validation): generate incomplete parameter sets, verify missing-parameters status
- [x] 5.6 Write property test for Property 8 (Error Propagation): generate random errors, verify propagation to LLM Agent

## Task 6: Session Memory and Persistent Memory

- [x] 6.1 Implement SessionMemory class with Redis: `create_session`, `get_context`, `add_turn`, `end_session` with 30-minute TTL
- [x] 6.2 Implement session-to-persistent-memory transfer: persist session summary to PostgreSQL on session end
- [x] 6.3 Implement PersistentMemory class: `get_patient_history`, `store_session_summary`, `update_preferences`
- [x] 6.4 Write property test for Property 13 (Session Memory Round-Trip): generate random turn sequences, verify all turns retrievable in order with correct session_id and patient_id
- [x] 6.5 Write unit tests for session TTL expiry and session persistence on WebSocket disconnect

## Task 7: Voice Agent Response Formatting and TTS

- [x] 7.1 Implement response formatter: generate confirmation messages for booking, rescheduling, and cancellation operations
- [x] 7.2 Implement TTSEngine class with `synthesize(text, language)` returning async audio stream
- [x] 7.3 Implement TTS retry logic: retry once on failure, fallback to pre-recorded audio on second failure
- [x] 7.4 Implement session language state management: track detected language, handle mid-conversation switches
- [x] 7.5 Write property test for Property 9 (Confirmation Messages): verify messages contain doctor name, date, and time
- [x] 7.6 Write property test for Property 2 (Session Language Consistency): verify TTS language matches most recently detected language across interaction sequences
- [x] 7.7 Write unit tests for TTS retry/fallback behavior and cancellation confirmation prompt

## Task 8: WebSocket Gateway and Real-Time Pipeline

- [x] 8.1 Implement WebSocket Gateway with FastAPI: `connect`, `receive_audio`, `send_audio`, `disconnect`
- [x] 8.2 Implement streaming pipeline: wire STT → Language Detection → LLM → Tool Orchestration → TTS with streaming between stages
- [x] 8.3 Implement session initialization on WebSocket connect with patient_id association
- [x] 8.4 Implement connection drop handling: persist session state with 5-minute reconnection window
- [x] 8.5 Implement latency logging: per-component breakdown (STT, LLM, TTS) and warning when >450ms
- [x] 8.6 Implement barge-in support (optional): stop TTS stream on new patient speech detection
- [x] 8.7 Write integration tests for WebSocket lifecycle, pipeline end-to-end flow, and reconnection

## Task 9: Campaign Scheduler

- [x] 9.1 Implement CampaignScheduler with Celery: `schedule_campaign`, `initiate_call`, `retry_call`
- [x] 9.2 Implement three campaign types: appointment_reminder, follow_up, vaccination
- [x] 9.3 Implement retry logic: up to 2 retries with configurable interval on unanswered calls
- [x] 9.4 Implement outbound call language selection from patient's preferred language in Persistent_Memory
- [x] 9.5 Implement campaign intent processing: route patient responses through standard LLM pipeline
- [x] 9.6 Write property test for Property 14 (Campaign Language Selection): verify messages use patient's preferred language
- [x] 9.7 Write property test for Property 15 (Campaign Retry Limit): verify retry count never exceeds max_retries
- [x] 9.8 Write unit tests for campaign type validation and retry exhaustion handling

## Task 10: Docker and Integration Testing

- [x] 10.1 Create Docker Compose configuration: FastAPI (agent), Node.js (appointment service), Redis, PostgreSQL
- [x] 10.2 Write integration tests: end-to-end pipeline with 2-3 representative booking/rescheduling/cancellation scenarios
- [x] 10.3 Write integration tests: session-to-persistent memory transfer, patient history loading on new session
- [x] 10.4 Write smoke tests: TTS in all 3 languages, Redis/PostgreSQL connectivity, WebSocket ping, campaign queue
- [x] 10.5 Write latency integration test: measure end-to-end response time with per-component breakdown
