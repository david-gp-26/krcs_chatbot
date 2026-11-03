# KRCS Agents

AI services for the KRCS surveillance platform. The KRCS Frappe app (`KRCS-Surveillance-WebApp`) is the source of
truth for every channel and the only caller of these services.

| Path | Contents |
|---|---|
| [`chatbot/`](chatbot/README.md) | Response Support Chatbot: retrieval service, Frappe interface, demo and tests |
| [`docs/ai_server.md`](docs/ai_server.md) | AI server architecture: MLflow registry, BentoML serving, network path and hardening plan |

## Development

```bash
cd chatbot
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # Linux/macOS: .venv/bin/...
.venv/Scripts/python -m ruff check src tests demo
.venv/Scripts/python -m ruff format --check src tests demo
.venv/Scripts/python -m pytest
```

Configuration is read from `KRCS_*` environment variables; see `chatbot/.env.example`.
