"""Tests for STTEngine: empty speech detection, error handling, and transcription."""

import asyncio
import time
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.models import TranscriptionResult
from agent.stt_engine import STTEngine, STT_ERROR_TIMEOUT_S


# --- Helpers ---

async def _async_iter(chunks: list[bytes]) -> AsyncIterator[bytes]:
    """Create an async iterator from a list of byte chunks."""
    for chunk in chunks:
        yield chunk


async def _empty_async_iter() -> AsyncIterator[bytes]:
    """Async iterator that yields nothing."""
    return
    yield  # noqa: unreachable — makes this a proper async generator


async def _slow_async_iter() -> AsyncIterator[bytes]:
    """Async iterator that takes too long, simulating a timeout scenario."""
    await asyncio.sleep(1.0)
    yield b"audio-data"


# --- Task 2.1: STTEngine.transcribe returns TranscriptionResult ---

@pytest.mark.asyncio
async def test_transcribe_returns_transcription_result():
    """transcribe() should return a TranscriptionResult with text, confidence, is_empty."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.text = "Hello, I need an appointment"
    mock_response.segments = None

    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    engine = STTEngine(client=mock_client)
    result = await engine.transcribe(_async_iter([b"fake-audio-data"]))

    assert isinstance(result, TranscriptionResult)
    assert result.text == "Hello, I need an appointment"
    assert result.confidence == 1.0
    assert result.is_empty is False


@pytest.mark.asyncio
async def test_transcribe_calls_whisper_api():
    """transcribe() should call the OpenAI Whisper API with the correct model."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.text = "Test"
    mock_response.segments = None

    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    engine = STTEngine(client=mock_client, model="whisper-1")
    await engine.transcribe(_async_iter([b"audio"]))

    mock_client.audio.transcriptions.create.assert_called_once()
    call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
    assert call_kwargs["model"] == "whisper-1"
    assert call_kwargs["response_format"] == "verbose_json"


# --- Task 2.2: Empty speech detection ---

@pytest.mark.asyncio
async def test_empty_audio_stream_returns_is_empty():
    """When no audio data is received, return is_empty=True."""
    mock_client = AsyncMock()
    engine = STTEngine(client=mock_client)

    result = await engine.transcribe(_empty_async_iter())

    assert result.is_empty is True
    assert result.text == ""
    assert result.confidence == 0.0


@pytest.mark.asyncio
async def test_api_returns_empty_text_is_empty():
    """When the API returns empty/whitespace text, return is_empty=True."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.text = "   "
    mock_response.segments = None

    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    engine = STTEngine(client=mock_client)
    result = await engine.transcribe(_async_iter([b"some-audio"]))

    assert result.is_empty is True
    assert result.text == ""
    assert result.confidence == 0.0


@pytest.mark.asyncio
async def test_api_returns_none_text_is_empty():
    """When the API returns None text, return is_empty=True."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.text = None
    mock_response.segments = None

    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    engine = STTEngine(client=mock_client)
    result = await engine.transcribe(_async_iter([b"audio"]))

    assert result.is_empty is True
    assert result.text == ""


# --- Task 2.3: Error handling within 200ms ---

@pytest.mark.asyncio
async def test_processing_failure_returns_error_within_200ms():
    """On API exception, return error result within 200ms."""
    mock_client = AsyncMock()
    mock_client.audio.transcriptions.create = AsyncMock(
        side_effect=Exception("API connection error")
    )

    engine = STTEngine(client=mock_client)

    start = time.monotonic()
    result = await engine.transcribe(_async_iter([b"audio"]))
    elapsed_ms = (time.monotonic() - start) * 1000

    assert result.is_empty is True
    assert result.text == ""
    assert result.confidence == 0.0
    assert elapsed_ms < 200, f"Error handling took {elapsed_ms:.0f}ms, expected <200ms"


@pytest.mark.asyncio
async def test_timeout_returns_error_within_200ms():
    """When processing takes too long, timeout and return error within 200ms."""
    mock_client = AsyncMock()

    async def slow_create(**kwargs):
        await asyncio.sleep(5.0)
        return MagicMock(text="late result", segments=None)

    mock_client.audio.transcriptions.create = slow_create

    engine = STTEngine(client=mock_client)

    start = time.monotonic()
    result = await engine.transcribe(_async_iter([b"audio"]))
    elapsed_ms = (time.monotonic() - start) * 1000

    assert result.is_empty is True
    assert result.text == ""
    # The timeout is STT_ERROR_TIMEOUT_S (200ms) + some overhead
    assert elapsed_ms < 400, f"Timeout handling took {elapsed_ms:.0f}ms, expected <400ms"


@pytest.mark.asyncio
async def test_slow_audio_stream_triggers_timeout():
    """When the audio stream itself is slow, the timeout should still apply."""
    mock_client = AsyncMock()
    engine = STTEngine(client=mock_client)

    start = time.monotonic()
    result = await engine.transcribe(_slow_async_iter())
    elapsed_ms = (time.monotonic() - start) * 1000

    assert result.is_empty is True
    assert result.text == ""
    assert elapsed_ms < 400, f"Slow stream handling took {elapsed_ms:.0f}ms, expected <400ms"


# --- Task 2.7: Additional edge cases for empty audio and error timeout ---

@pytest.mark.asyncio
async def test_multiple_empty_chunks_returns_is_empty():
    """When audio stream yields multiple zero-length chunks, return is_empty=True."""
    mock_client = AsyncMock()
    engine = STTEngine(client=mock_client)

    result = await engine.transcribe(_async_iter([b"", b"", b""]))

    assert result.is_empty is True
    assert result.text == ""
    assert result.confidence == 0.0


@pytest.mark.asyncio
async def test_error_result_is_valid_transcription_result():
    """On any error, the returned object must be a proper TranscriptionResult."""
    mock_client = AsyncMock()
    mock_client.audio.transcriptions.create = AsyncMock(
        side_effect=RuntimeError("unexpected failure")
    )

    engine = STTEngine(client=mock_client)
    result = await engine.transcribe(_async_iter([b"audio-data"]))

    assert isinstance(result, TranscriptionResult)
    assert result.is_empty is True
    assert result.text == ""
    assert result.confidence == 0.0


@pytest.mark.asyncio
async def test_timeout_error_is_valid_transcription_result():
    """Timeout errors should also produce a valid TranscriptionResult."""
    mock_client = AsyncMock()

    async def very_slow(**kwargs):
        await asyncio.sleep(10.0)

    mock_client.audio.transcriptions.create = very_slow

    engine = STTEngine(client=mock_client)

    start = time.monotonic()
    result = await engine.transcribe(_async_iter([b"data"]))
    elapsed_ms = (time.monotonic() - start) * 1000

    assert isinstance(result, TranscriptionResult)
    assert result.is_empty is True
    assert result.confidence == 0.0
    assert elapsed_ms < 400
