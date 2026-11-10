"""BentoML entry point for speech to text on its own (AI/ML spec 6.5, 7.2).

Run: bentoml serve krcs_chatbot.speech_service:SpeechService --port 3200

Frappe's site config `stt_url` points here, for both the WhatsApp conversation and the background job that writes
transcripts on reports. One worker, so each model is loaded once (about 1 GB each at int8).
"""

from __future__ import annotations

import bentoml

from .speech import create_speech_app

app = create_speech_app()


@bentoml.asgi_app(app)
@bentoml.service(name="krcs-speech", workers=1, traffic={"timeout": 660})  # Frappe's job waits up to 600 s
class SpeechService:
    pass
