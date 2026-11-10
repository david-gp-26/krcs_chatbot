"""Speech to text over HTTP (AI/ML spec 6.3, 7.2): POST /transcribe.

Two callers share one model: the WhatsApp conversation, while the reporter waits, and Frappe's background job
(surveillance.transcription), which writes the text on the report for officers. Both upload the audio as the form
field `file`. Sending the raw audio as the request body works too.

The routes run inside the chatbot app, or on their own (create_speech_app, served by speech_service.py), so a long
voice note on CPU doesn't hold up chat answers.
"""

from __future__ import annotations

import hmac
import logging
import time
from collections.abc import Callable

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from . import __version__
from .config import Settings
from .transcription import AudioRejected, Transcriber, build_transcriber

log = logging.getLogger("krcs_chatbot.speech")


class TranscribeOut(BaseModel):
    """`usable`: treat `text` like typed free text. Otherwise the channel asks the reporter to type."""

    request_id: str | None
    text: str
    language: str
    confidence: float
    usable: bool
    duration_seconds: float
    model: str
    latency_ms: float


def token_check(settings: Settings) -> Callable[..., None]:
    """The bearer-token dependency: KRCS_SERVICE_TOKEN, or no check when it is unset (development only)."""
    bearer = HTTPBearer(auto_error=False)

    def authorised(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if not settings.service_token:
            return
        if creds is None or not hmac.compare_digest(creds.credentials, settings.service_token):
            raise HTTPException(401, "invalid service token")

    return authorised


async def _audio(request: Request) -> bytes:
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            raise HTTPException(422, "no audio: send the file as the form field 'file'")
        return await upload.read()
    return await request.body()


def speech_router(
    settings: Settings, transcriber: Transcriber | None, authorised: Callable[..., None]
) -> APIRouter:
    router = APIRouter()

    @router.post("/transcribe", response_model=TranscribeOut, dependencies=[Depends(authorised)])
    async def transcribe(
        request: Request, language: str | None = None, request_id: str | None = None
    ) -> TranscribeOut:
        """Neither the audio nor the text is kept or logged."""
        if transcriber is None:
            raise HTTPException(503, "speech to text is not configured")
        audio = await _audio(request)
        if not audio:
            raise HTTPException(422, "no audio")
        if len(audio) > settings.stt_max_bytes:
            raise HTTPException(413, "audio is too large")
        start = time.perf_counter()
        try:
            t = await run_in_threadpool(transcriber.transcribe, audio, language)
        except AudioRejected as exc:
            raise HTTPException(422, str(exc)) from exc
        log.info("transcribe %s", {"request_id": request_id, "seconds": t.duration_seconds, "conf": t.confidence})
        return TranscribeOut(
            request_id=request_id,
            text=t.text,
            language=t.language,
            confidence=t.confidence,
            usable=bool(t.text) and t.confidence >= settings.stt_min_confidence,
            duration_seconds=t.duration_seconds,
            model=t.model,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    return router


def create_speech_app(settings: Settings | None = None, transcriber: Transcriber | None = None) -> FastAPI:
    """The speech service on its own: /health, /ready (503 until a model is configured) and /transcribe."""
    settings = settings or Settings.from_env()
    if transcriber is None:
        transcriber = build_transcriber(settings)
    if not settings.service_token:
        log.warning("KRCS_SERVICE_TOKEN is not set: the API is unauthenticated (development only)")
    app = FastAPI(title="KRCS Speech to Text", version=__version__)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        if transcriber is None:
            raise HTTPException(503, "speech to text is not configured (KRCS_STT_MODEL)")
        return {"status": "ready", "kiswahili_model": bool(settings.stt_model_sw)}

    app.include_router(speech_router(settings, transcriber, token_check(settings)))
    return app
