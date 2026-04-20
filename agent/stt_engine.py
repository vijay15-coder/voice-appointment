"""STT Engine - Speech-to-Text transcription using Whisper/Speech API.

Wraps the OpenAI Whisper/Speech API to convert audio streams into text
transcriptions. Handles empty speech detection and error timeouts.
"""

import asyncio
import io
import logging
from typing import AsyncIterator

from openai import AsyncOpenAI

from agent.models import TranscriptionResult

logger = logging.getLogger(__name__)

# Timeout for error handling: return error status within 200ms
STT_ERROR_TIMEOUT_S = 0.2


class STTEngine:
    """Speech-to-Text engine wrapping OpenAI Whisper/Speech API.

    Accepts async audio streams from WebSocket connections and returns
    TranscriptionResult with text, confidence, and empty-speech detection.
    """

    def __init__(self, client: AsyncOpenAI | None = None, model: str = "whisper-1"):
        """Initialize STTEngine.

        Args:
            client: An AsyncOpenAI client instance. If None, a default client
                    is created (reads OPENAI_API_KEY from environment).
            model: The Whisper model identifier to use.
        """
        self._client = client or AsyncOpenAI()
        self._model = model

    async def transcribe(self, audio_stream: AsyncIterator[bytes]) -> TranscriptionResult:
        """Transcribe an audio stream into text.

        Collects audio chunks from the async iterator, sends them to the
        OpenAI Whisper API, and returns a TranscriptionResult.

        Args:
            audio_stream: Async iterator yielding audio bytes from a WebSocket.

        Returns:
            TranscriptionResult with text, confidence, and is_empty flag.
        """
        try:
            return await asyncio.wait_for(
                self._process_audio(audio_stream),
                timeout=STT_ERROR_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning("STT processing timed out within %.0fms", STT_ERROR_TIMEOUT_S * 1000)
            return TranscriptionResult(text="", confidence=0.0, is_empty=True)
        except Exception as exc:
            logger.error("STT processing failure: %s", exc)
            return TranscriptionResult(text="", confidence=0.0, is_empty=True)

    async def _process_audio(self, audio_stream: AsyncIterator[bytes]) -> TranscriptionResult:
        """Internal method that performs the actual transcription.

        Collects all audio chunks, then calls the Whisper API.

        Args:
            audio_stream: Async iterator yielding audio bytes.

        Returns:
            TranscriptionResult from the API response.
        """
        # Collect audio chunks into a single buffer
        audio_buffer = io.BytesIO()
        async for chunk in audio_stream:
            audio_buffer.write(chunk)

        audio_data = audio_buffer.getvalue()

        # Empty audio detection: no data received
        if not audio_data:
            return TranscriptionResult(text="", confidence=0.0, is_empty=True)

        # Call OpenAI Whisper API
        audio_file = io.BytesIO(audio_data)
        audio_file.name = "audio.wav"

        response = await self._client.audio.transcriptions.create(
            model=self._model,
            file=audio_file,
            response_format="verbose_json",
        )

        text = (response.text or "").strip()

        # Empty speech detection: API returned no recognizable speech
        if not text:
            return TranscriptionResult(text="", confidence=0.0, is_empty=True)

        # Extract confidence from segments if available, default to 1.0
        confidence = 1.0
        if hasattr(response, "segments") and response.segments:
            avg_logprob = sum(
                seg.get("avg_log_prob", 0) if isinstance(seg, dict) else getattr(seg, "avg_log_prob", 0)
                for seg in response.segments
            ) / len(response.segments)
            # Convert log probability to a 0-1 confidence score
            import math
            confidence = math.exp(avg_logprob) if avg_logprob < 0 else 1.0

        return TranscriptionResult(text=text, confidence=confidence, is_empty=False)
