"""BentoML entry point: serves the FastAPI app unchanged, at the root path.

Run: bentoml serve krcs_chatbot.service:ChatbotService --port 3100

One worker: the corpus index lives in process memory, so POST /admin/reload and the refresh loop must reach the
only copy of it.
"""

from __future__ import annotations

import bentoml

from .api import app


@bentoml.asgi_app(app)
@bentoml.service(name="krcs-chatbot", workers=1, traffic={"timeout": 90})  # long enough for a voice note on CPU
class ChatbotService:
    pass
