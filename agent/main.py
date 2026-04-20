"""FastAPI application entry point for the Voice AI Agent pipeline.

Exposes the WebSocket endpoint for real-time audio communication,
a text chat endpoint for demo/testing, and wires up the streaming pipeline.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.language_detector import LanguageDetector
from agent.llm_agent import LLMAgent
from agent.models import ConversationTurn, Intent, Language, SessionContext
from agent.demo_llm import DemoLLMClient

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Voice AI Clinical Booking - Agent",
    description="AI Pipeline: STT, LLM Reasoning, Language Detection, WebSocket Gateway",
    version="0.1.0",
)

# Allow frontend to call the agent API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Demo components (no API keys needed) ---
lang_detector = LanguageDetector()
llm_agent = LLMAgent(client=DemoLLMClient())

# In-memory session store for the chat demo
_sessions: dict[str, SessionContext] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    intent: str
    entities: dict
    response: str
    language: str
    needs_clarification: bool


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "agent"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """Text-based chat endpoint simulating the full voice pipeline.

    Pipeline: Text → Language Detection → LLM Agent → Response
    (Replaces STT and TTS with text input/output for demo purposes)
    """
    sid = req.session_id or str(uuid.uuid4())

    # Get or create session
    if sid not in _sessions:
        _sessions[sid] = SessionContext(
            session_id=sid,
            patient_id="demo-patient",
            language=Language.EN,
            turns=[],
            extracted_entities={},
        )
    ctx = _sessions[sid]

    # Step 1: Language Detection
    lang_result = lang_detector.detect(req.message)
    ctx.language = lang_result.language

    # Step 2: LLM Agent processing
    llm_response = await llm_agent.process(
        text=req.message,
        language=lang_result.language.value,
        session_context=ctx,
    )

    # Step 3: Store conversation turns
    now = datetime.now(timezone.utc).isoformat()
    ctx.turns.append(ConversationTurn(
        role="patient",
        text=req.message,
        intent=llm_response.intent,
        entities=llm_response.entities,
        timestamp=now,
    ))
    ctx.turns.append(ConversationTurn(
        role="agent",
        text=llm_response.response_text,
        intent=llm_response.intent,
        entities=llm_response.entities,
        timestamp=now,
    ))

    # Merge entities into session
    if llm_response.entities:
        ctx.extracted_entities.update(llm_response.entities)

    return ChatResponse(
        session_id=sid,
        intent=llm_response.intent.value,
        entities=llm_response.entities,
        response=llm_response.response_text,
        language=lang_result.language.value,
        needs_clarification=llm_response.needs_clarification,
    )


@app.get("/chat/sessions/{session_id}")
async def get_session(session_id: str):
    """Get the current session context for debugging."""
    ctx = _sessions.get(session_id)
    if not ctx:
        return {"error": "Session not found"}
    return {
        "session_id": ctx.session_id,
        "language": ctx.language.value,
        "turns": len(ctx.turns),
        "extracted_entities": ctx.extracted_entities,
        "history": [
            {"role": t.role, "text": t.text, "intent": t.intent.value if t.intent else None}
            for t in ctx.turns
        ],
    }
