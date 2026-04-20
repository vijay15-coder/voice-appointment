# Voice AI Clinical Booking

Real-Time Multilingual Voice AI Agent for clinical appointment booking. Patients
book, reschedule, and cancel appointments via voice in English, Hindi, or Tamil
with sub-450ms response latency.

## Architecture

- **agent/** — Python/FastAPI AI pipeline (STT, LLM, Language Detection, WebSocket Gateway)
- **backend/** — TypeScript/Node.js Appointment Service (CRUD, conflict detection, availability)
- **services/** — Python service layer (Tool Orchestrator, TTS Engine)
- **memory/** — Python memory layer (Session Memory via Redis, Persistent Memory via PostgreSQL)
- **scheduler/** — Python campaign scheduler (Celery-based outbound calls)

## Data Stores

- **Redis** — Session memory with 30-minute TTL
- **PostgreSQL** — Appointments, patient history, doctor schedules, campaigns

## Quick Start

```bash
docker-compose up --build
```

Services:
- Agent (FastAPI): http://localhost:8000
- Appointment Service (Node.js): http://localhost:3000
- Redis: localhost:6379
- PostgreSQL: localhost:5432
