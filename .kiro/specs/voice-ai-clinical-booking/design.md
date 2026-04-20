# Design Document: Voice AI Clinical Booking

## Overview

This system is a real-time multilingual Voice AI Agent for clinical appointment booking. Patients interact via voice over WebSocket connections, speaking in English, Hindi, or Tamil. The agent transcribes speech, detects language, reasons about intent using an LLM, executes appointment operations via a tool orchestration layer, and responds with synthesized speech — all within a 450ms end-to-end latency target.

The architecture follows a pipeline pattern: Audio In → STT → Language Detection → LLM Reasoning → Tool Orchestration → TTS → Audio Out. Session memory (Redis) maintains conversation context, while persistent memory (PostgreSQL) stores long-term patient history. An outbound campaign scheduler enables proactive patient outreach.

### Key Design Decisions

- **Dual-language stack**: Python (FastAPI) for AI pipeline services (STT, LLM, TTS orchestration) where ML ecosystem is strongest; TypeScript (Node.js) for the Appointment API service where async I/O and type safety benefit CRUD operations.
- **Streaming pipeline**: Each stage streams output to the next rather than waiting for full completion, critical for meeting the 450ms latency target.
- **Redis for session state**: Sub-millisecond reads for conversation context during the hot path; TTL-based expiration for automatic cleanup.
- **PostgreSQL for persistent data**: ACID guarantees for appointment operations and patient history.
- **WebSocket-first**: Persistent bidirectional connection eliminates per-request connection overhead for real-time audio.

## Architecture

```mermaid
graph TB
    subgraph Client
        P[Patient Device / Phone]
    end

    subgraph Gateway
        WS[WebSocket Gateway<br/>FastAPI]
    end

    subgraph AI Pipeline - Python/FastAPI
        STT[STT Engine<br/>Whisper]
        LD[Language Detector]
        LLM[LLM Agent<br/>OpenAI/Llama/Claude]
        TO[Tool Orchestrator]
        TTS[TTS Engine]
    end

    subgraph API Services - TypeScript/Node.js
        AS[Appointment Service<br/>Express/Fastify]
    end

    subgraph Data Stores
        RD[(Redis<br/>Session Memory)]
        PG[(PostgreSQL<br/>Persistent Memory +<br/>Appointments)]
    end

    subgraph Outbound
        CS[Campaign Scheduler<br/>Python/Celery]
    end

    P <-->|WebSocket Audio| WS
    WS --> STT
    STT --> LD
    STT --> LLM
    LD --> LLM
    LLM --> TO
    TO -->|HTTP/gRPC| AS
    LLM --> TTS
    TTS --> WS

    LLM <--> RD
    WS <--> RD
    AS <--> PG
    CS --> WS
    CS <--> PG
    WS --> PG
```

### Pipeline Flow

```mermaid
sequenceDiagram
    participant P as Patient
    participant WS as WebSocket Gateway
    participant STT as STT Engine
    participant LD as Language Detector
    participant LLM as LLM Agent
    participant SM as Session Memory (Redis)
    participant TO as Tool Orchestrator
    participant AS as Appointment Service
    participant TTS as TTS Engine

    P->>WS: Audio stream (WebSocket)
    WS->>STT: Forward audio chunks
    STT->>LD: Transcribed text
    STT->>LLM: Transcribed text
    LD->>LLM: Detected language
    LLM->>SM: Fetch conversation context
    SM-->>LLM: Context history
    LLM->>LLM: Intent classification + entity extraction
    LLM->>TO: Intent + entities
    TO->>AS: API call (e.g., bookAppointment)
    AS-->>TO: Result
    TO-->>LLM: Operation result
    LLM->>TTS: Response text + language
    TTS->>WS: Audio stream
    WS->>P: Audio response (WebSocket)
    LLM->>SM: Store turn in session
```

## Components and Interfaces

### 1. WebSocket Gateway (Python/FastAPI)

Manages persistent WebSocket connections, routes audio to the pipeline, and streams TTS audio back.

```python
# Interfaces
class WebSocketGateway:
    async def connect(session_id: str, patient_id: str) -> WebSocket
    async def receive_audio(session_id: str) -> AsyncIterator[bytes]
    async def send_audio(session_id: str, audio_stream: AsyncIterator[bytes]) -> None
    async def disconnect(session_id: str) -> None
```

### 2. STT Engine (Python)

Wraps Whisper or equivalent STT API. Accepts audio chunks, returns transcription.

```python
class STTEngine:
    async def transcribe(audio_stream: AsyncIterator[bytes]) -> TranscriptionResult
    # TranscriptionResult: { text: str, confidence: float, is_empty: bool }
```

### 3. Language Detector (Python)

Identifies language from transcribed text (or audio features). Returns ISO 639-1 code.

```python
class LanguageDetector:
    def detect(text: str) -> LanguageResult
    # LanguageResult: { language: "en" | "hi" | "ta", confidence: float }
```

### 4. LLM Agent (Python)

Core reasoning engine. Classifies intent, extracts entities, generates responses using conversation context.

```python
class LLMAgent:
    async def process(
        text: str,
        language: str,
        session_context: SessionContext,
        patient_history: PatientHistory | None
    ) -> LLMResponse

# LLMResponse: {
#   intent: "book_appointment" | "reschedule_appointment" | "cancel_appointment" |
#           "check_availability" | "general_inquiry",
#   entities: { doctor_name?: str, date?: str, time?: str, appointment_type?: str, appointment_id?: str },
#   response_text: str,
#   needs_clarification: bool,
#   missing_entities: list[str]
# }
```

### 5. Tool Orchestrator (Python)

Maps LLM intents to Appointment Service API calls. Validates parameters before invocation.

```python
class ToolOrchestrator:
    async def execute(intent: str, entities: dict) -> ToolResult
    def validate_params(intent: str, entities: dict) -> ValidationResult
    # ValidationResult: { valid: bool, missing_params: list[str] }
    # ToolResult: { success: bool, data: dict | None, error: str | None }
```

### 6. Appointment Service (TypeScript/Node.js)

REST API for appointment CRUD, conflict detection, and doctor availability queries.

```typescript
interface AppointmentService {
  checkAvailability(doctorId: string, date: string): Promise<TimeSlot[]>
  bookAppointment(params: BookingParams): Promise<Appointment | BookingError>
  rescheduleAppointment(appointmentId: string, newDate: string, newTime: string): Promise<Appointment | BookingError>
  cancelAppointment(appointmentId: string): Promise<CancelResult>
  getAlternativeSlots(doctorId: string, date: string, count: number): Promise<TimeSlot[]>
}

interface BookingParams {
  patientId: string
  doctorId: string
  date: string       // ISO 8601 date
  time: string       // HH:mm format
  appointmentType: string
}

type BookingError = {
  code: "SLOT_CONFLICT" | "PAST_DATE" | "DOCTOR_NOT_FOUND" | "INVALID_PARAMS"
  message: string
  alternativeSlots?: TimeSlot[]
}
```

### 7. Session Memory Manager (Python)

Redis-backed session context storage with TTL.

```python
class SessionMemory:
    async def create_session(session_id: str, patient_id: str) -> None
    async def get_context(session_id: str) -> SessionContext
    async def add_turn(session_id: str, turn: ConversationTurn) -> None
    async def end_session(session_id: str) -> SessionSummary
    # TTL: 30 minutes of inactivity
```

### 8. Persistent Memory Store (Python/TypeScript)

PostgreSQL-backed long-term patient history.

```python
class PersistentMemory:
    async def get_patient_history(patient_id: str) -> PatientHistory
    async def store_session_summary(patient_id: str, summary: SessionSummary) -> None
    async def update_preferences(patient_id: str, prefs: PatientPreferences) -> None
```

### 9. TTS Engine (Python)

Converts text to speech audio in the specified language.

```python
class TTSEngine:
    async def synthesize(text: str, language: str) -> AsyncIterator[bytes]
    # Streams audio chunks for low-latency delivery
```

### 10. Campaign Scheduler (Python/Celery)

Manages outbound call campaigns with retry logic.

```python
class CampaignScheduler:
    async def schedule_campaign(campaign: Campaign) -> str  # returns campaign_id
    async def initiate_call(patient_id: str, campaign_type: str, message: str) -> CallResult
    async def retry_call(call_id: str, attempt: int) -> CallResult
    # Max retries: 2, configurable interval
```

## Data Models

### PostgreSQL Schema

```sql
-- Patients
CREATE TABLE patients (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    phone VARCHAR(20) UNIQUE NOT NULL,
    preferred_language VARCHAR(5) DEFAULT 'en',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Doctors
CREATE TABLE doctors (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    specialization VARCHAR(100),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Doctor Schedules (available slots)
CREATE TABLE doctor_schedules (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doctor_id UUID REFERENCES doctors(id) NOT NULL,
    date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    is_available BOOLEAN DEFAULT TRUE,
    UNIQUE(doctor_id, date, start_time)
);

-- Appointments
CREATE TABLE appointments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id) NOT NULL,
    doctor_id UUID REFERENCES doctors(id) NOT NULL,
    date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    appointment_type VARCHAR(50),
    status VARCHAR(20) DEFAULT 'confirmed',  -- confirmed, cancelled, rescheduled, completed
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(doctor_id, date, start_time, status) -- partial: WHERE status = 'confirmed'
);

-- Interaction History (persistent memory)
CREATE TABLE interaction_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id) NOT NULL,
    session_id VARCHAR(100) NOT NULL,
    summary TEXT,
    intents_used TEXT[],
    language_used VARCHAR(5),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Campaigns
CREATE TABLE campaigns (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    campaign_type VARCHAR(50) NOT NULL,  -- appointment_reminder, follow_up, vaccination
    patient_id UUID REFERENCES patients(id) NOT NULL,
    message TEXT NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',  -- pending, in_progress, completed, failed
    attempts INTEGER DEFAULT 0,
    max_retries INTEGER DEFAULT 2,
    retry_interval_minutes INTEGER DEFAULT 30,
    scheduled_at TIMESTAMPTZ NOT NULL,
    last_attempted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### Redis Session Structure

```json
{
  "session:{session_id}": {
    "patient_id": "uuid",
    "language": "en|hi|ta",
    "started_at": "ISO8601",
    "turns": [
      {
        "role": "patient|agent",
        "text": "transcribed or generated text",
        "intent": "book_appointment|null",
        "entities": {},
        "timestamp": "ISO8601"
      }
    ],
    "extracted_entities": {
      "doctor_name": "Dr. Smith",
      "date": "2025-01-15",
      "time": "10:00"
    }
  }
}
```
TTL: 1800 seconds (30 minutes of inactivity), refreshed on each interaction.

### Key TypeScript Types

```typescript
interface TimeSlot {
  doctorId: string
  date: string        // ISO 8601
  startTime: string   // HH:mm
  endTime: string     // HH:mm
}

interface Appointment {
  id: string
  patientId: string
  doctorId: string
  date: string
  startTime: string
  endTime: string
  appointmentType: string
  status: "confirmed" | "cancelled" | "rescheduled" | "completed"
  createdAt: string
  updatedAt: string
}

interface CancelResult {
  success: boolean
  appointmentId: string
  message: string
}
```

### Key Python Types

```python
from dataclasses import dataclass
from typing import Optional
from enum import Enum

class Intent(str, Enum):
    BOOK = "book_appointment"
    RESCHEDULE = "reschedule_appointment"
    CANCEL = "cancel_appointment"
    CHECK_AVAILABILITY = "check_availability"
    GENERAL_INQUIRY = "general_inquiry"

class Language(str, Enum):
    EN = "en"
    HI = "hi"
    TA = "ta"

@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    is_empty: bool

@dataclass
class LanguageResult:
    language: Language
    confidence: float

@dataclass
class ConversationTurn:
    role: str  # "patient" | "agent"
    text: str
    intent: Optional[Intent]
    entities: dict
    timestamp: str

@dataclass
class SessionContext:
    session_id: str
    patient_id: str
    language: Language
    turns: list[ConversationTurn]
    extracted_entities: dict

@dataclass
class PatientHistory:
    patient_id: str
    name: str
    preferred_language: Language
    past_appointments: list[dict]
    preferred_doctors: list[str]

@dataclass
class LatencyBreakdown:
    stt_ms: float
    language_detection_ms: float
    llm_ms: float
    tool_orchestration_ms: float
    tts_ms: float
    total_ms: float
```


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Language Detection Correctness

*For any* text string written in English, Hindi, or Tamil, the Language_Detector SHALL identify the correct language with a confidence above the threshold.

**Validates: Requirements 2.1**

### Property 2: Session Language Consistency and Switching

*For any* conversation session, the TTS response language SHALL always match the most recently detected language — if the patient switches language mid-conversation, subsequent responses SHALL use the new language; otherwise, the language SHALL remain consistent throughout the session.

**Validates: Requirements 2.2, 2.4**

### Property 3: Intent Classification Validity

*For any* transcribed text input processed by the LLM_Agent, the classified intent SHALL be one of the valid intent enum values: book_appointment, reschedule_appointment, cancel_appointment, check_availability, or general_inquiry.

**Validates: Requirements 3.1**

### Property 4: Entity Extraction Type Validity

*For any* LLM_Agent response containing extracted entities, each entity SHALL conform to its expected type: date entities SHALL be valid ISO 8601 dates, time entities SHALL be valid HH:mm format, doctor_name SHALL be a non-empty string, and appointment_id SHALL be a valid UUID.

**Validates: Requirements 3.2**

### Property 5: Missing Entity Prompts in Detected Language

*For any* combination of missing required entities and detected session language, the generated follow-up prompt SHALL be in the detected language (English, Hindi, or Tamil).

**Validates: Requirements 3.4**

### Property 6: Tool Orchestrator Intent-to-Function Mapping

*For any* valid intent determined by the LLM_Agent, the Tool_Orchestrator SHALL invoke the corresponding Appointment_Service function: book_appointment → bookAppointment, reschedule_appointment → rescheduleAppointment, cancel_appointment → cancelAppointment, check_availability → checkAvailability.

**Validates: Requirements 4.1, 5.1, 6.1, 8.1, 15.1**

### Property 7: Tool Orchestrator Parameter Validation

*For any* intent with an incomplete set of required parameters, the Tool_Orchestrator SHALL reject the invocation and return a missing-parameters status listing exactly the missing fields, without calling the Appointment_Service.

**Validates: Requirements 15.2, 15.3**

### Property 8: Tool Orchestrator Error Propagation

*For any* error returned by the Appointment_Service, the Tool_Orchestrator SHALL propagate the error code and message to the LLM_Agent without modification or loss of information.

**Validates: Requirements 15.4**

### Property 9: Confirmation Messages Contain Operation Details

*For any* successful appointment operation (booking or rescheduling), the Voice_Agent's confirmation message SHALL contain the doctor name, date, and time from the operation result.

**Validates: Requirements 4.2, 5.2**

### Property 10: Conflict Detection Rejects Occupied Slots

*For any* booking or rescheduling request where the requested doctor+date+time slot is already occupied by a confirmed appointment, the Appointment_Service SHALL reject the request with a SLOT_CONFLICT error.

**Validates: Requirements 4.3, 5.3**

### Property 11: Past Date/Time Rejection

*For any* booking request where the requested date is in the past, or the date is today and the requested time has already passed, the Appointment_Service SHALL reject the request with a PAST_DATE error.

**Validates: Requirements 4.4**

### Property 12: Alternative Slot Suggestion

*For any* conflict scenario for a given doctor and date, the Appointment_Service SHALL return up to 3 available alternative time slots, and each returned slot SHALL be marked as available in the Doctor_Schedule.

**Validates: Requirements 7.1**

### Property 13: Session Memory Round-Trip

*For any* sequence of conversation turns added to a session, retrieving the session context SHALL return all turns in order, associated with the correct session_id and patient_id.

**Validates: Requirements 9.1, 9.2, 9.4**

### Property 14: Outbound Campaign Language Selection

*For any* patient with a stored preferred language in Persistent_Memory, outbound campaign messages delivered by the Voice_Agent SHALL use that patient's preferred language.

**Validates: Requirements 14.3**

### Property 15: Campaign Retry Limit

*For any* outbound campaign call that is not answered, the Campaign_Scheduler SHALL retry at most 2 additional times, never exceeding the configured max_retries count.

**Validates: Requirements 14.4**

## Error Handling

### STT Engine Errors
- **No recognizable speech**: Return empty transcription result (`is_empty: true`) and notify the Voice_Agent to prompt the patient to speak again.
- **Processing failure**: Return error status within 200ms. Voice_Agent delivers a retry prompt to the patient.
- **Timeout**: If STT does not respond within 3 seconds, the pipeline aborts and the Voice_Agent asks the patient to repeat.

### Language Detection Errors
- **Low confidence**: If confidence is below threshold (e.g., 0.6), default to English and ask the patient to confirm their preferred language.
- **Unsupported language detected**: Default to English with a message that only English, Hindi, and Tamil are supported.

### LLM Agent Errors
- **Processing failure**: Voice_Agent delivers the safe fallback message: "I'm having trouble processing your request. Please try again or contact the clinic directly."
- **Timeout**: If LLM does not respond within 2 seconds, use the same fallback message.
- **Invalid intent/entity output**: If the LLM response cannot be parsed into a valid intent or entity structure, treat as `general_inquiry` and ask a clarifying question.

### Appointment Service Errors
- **SLOT_CONFLICT**: Trigger alternative slot suggestion flow (query next 3 available slots).
- **PAST_DATE**: Inform patient the requested time is in the past and ask for a future date/time.
- **DOCTOR_NOT_FOUND**: Inform patient the doctor was not found and suggest listing available doctors.
- **NOT_FOUND** (appointment): Inform patient the appointment could not be located.
- **Database errors**: Return a generic error to the Voice_Agent; log the full error details. Voice_Agent delivers a retry prompt.

### Tool Orchestrator Errors
- **Missing parameters**: Return missing-parameters status to LLM_Agent, which generates a follow-up prompt asking for the missing information.
- **Service unavailable**: If Appointment Service is unreachable, Voice_Agent delivers a fallback message suggesting the patient try again later or contact the clinic.

### TTS Engine Errors
- **First failure**: Retry once with the same text and language.
- **Second failure**: Stream a pre-recorded fallback audio message in the detected language informing the patient of a temporary issue.

### WebSocket Errors
- **Connection drop**: Persist Session_Memory state with a 5-minute TTL. If the patient reconnects within 5 minutes, restore the session context.
- **Connection timeout**: After 5 minutes of inactivity, end the session and persist summary to Persistent_Memory.

### Campaign Scheduler Errors
- **Call not answered**: Retry up to 2 additional times with configurable interval (default 30 minutes).
- **All retries exhausted**: Mark campaign as `failed` and log for manual follow-up.
- **Telephony service failure**: Log error, mark campaign as `failed`, do not retry.

## Testing Strategy

### Unit Tests

Unit tests cover specific examples, edge cases, and error conditions:

- **STT Engine**: Empty audio handling, error response within 200ms timeout
- **Language Detector**: Low-confidence fallback to English, unsupported language handling
- **LLM Agent**: Fallback message on failure, clarifying question generation for ambiguous input
- **Appointment Service**: Doctor not found rejection, already-cancelled appointment handling, no available slots response
- **Tool Orchestrator**: Error propagation for each error type
- **TTS Engine**: Retry on first failure, fallback audio on second failure
- **Session Memory**: Session expiry after TTL, session persistence on disconnect
- **Campaign Scheduler**: Campaign type validation (3 types), retry exhaustion handling
- **Voice Agent**: Cancellation confirmation prompt before execution, barge-in TTS interruption, latency warning logging when >450ms
- **WebSocket**: Session initialization on connect, state persistence on disconnect

### Property-Based Tests

Property-based tests validate universal correctness properties using generated inputs. Each test runs a minimum of 100 iterations.

**Library**: Hypothesis (Python), fast-check (TypeScript)

| Property | Component Under Test | Generator Strategy |
|----------|--------------------|--------------------|
| Property 1: Language Detection | LanguageDetector | Random text in EN/HI/TA scripts |
| Property 2: Session Language Consistency | VoiceAgent session state | Random interaction sequences with language switches |
| Property 3: Intent Classification Validity | LLM response parser | Random transcribed text strings |
| Property 4: Entity Extraction Validity | Entity validator | Random entity dictionaries with mixed valid/invalid types |
| Property 5: Missing Entity Prompts Language | Prompt generator | Random (missing_entities, language) combinations |
| Property 6: Intent-to-Function Mapping | ToolOrchestrator | Random valid intents from Intent enum |
| Property 7: Parameter Validation | ToolOrchestrator.validate_params | Random parameter dicts with missing fields |
| Property 8: Error Propagation | ToolOrchestrator | Random AppointmentService error responses |
| Property 9: Confirmation Messages | Response formatter | Random successful operation results |
| Property 10: Conflict Detection | AppointmentService.bookAppointment | Random schedules with overlapping slots |
| Property 11: Past Date Rejection | AppointmentService.bookAppointment | Random past dates and times |
| Property 12: Alternative Slots | AppointmentService.getAlternativeSlots | Random doctor schedules with varying availability |
| Property 13: Session Memory Round-Trip | SessionMemory | Random conversation turn sequences |
| Property 14: Campaign Language | CampaignScheduler + VoiceAgent | Random patients with preferred languages |
| Property 15: Campaign Retry Limit | CampaignScheduler | Random failure sequences |

Each property test is tagged with: `Feature: voice-ai-clinical-booking, Property {N}: {title}`

### Integration Tests

Integration tests verify cross-component behavior and external service interactions:

- **End-to-end pipeline**: Audio in → STT → Language Detection → LLM → Tool Orchestration → TTS → Audio out (2-3 representative scenarios)
- **WebSocket lifecycle**: Connection establishment, bidirectional streaming, reconnection after drop
- **Session-to-Persistent Memory**: Session end triggers summary persistence to PostgreSQL
- **Patient history loading**: New session loads correct patient history from Persistent_Memory
- **Outbound campaign pipeline**: Campaign trigger → call initiation → intent processing through standard pipeline
- **Latency measurement**: End-to-end latency measurement with per-component breakdown

### Smoke Tests

- TTS Engine generates audio in all three supported languages (EN, HI, TA)
- WebSocket server accepts connections and responds to ping
- Redis is reachable and session CRUD works
- PostgreSQL is reachable and appointment CRUD works
- Campaign Scheduler can enqueue and dequeue campaigns
