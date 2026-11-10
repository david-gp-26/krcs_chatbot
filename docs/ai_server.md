# AI Server Architecture

**Host:** AI server `10.249.99.50` (private network)
**Scope:** model tracking and registry (MLflow), model serving (BentoML), and how Frappe and WhatsApp reach the
services: the disease classifier and the Response Support Chatbot.

```mermaid
flowchart LR
    subgraph Frappe["Frappe (staging)"]
        FS[Case pages<br/>6 s timeout · 15 min cache · 60 s back-off]
    end

    WA[WhatsApp bot<br/>CHATBOT_URL / CHATBOT_TOKEN]

    subgraph AI["AI server 10.249.99.50"]
        UFW{{ufw<br/>ports 3000, 3100: allow-listed IPs}}
        BENTO[krcs-disease-classifier<br/>BentoML 1.4.40, FastAPI at /v1<br/>port 3000]
        CHAT[krcs-chatbot<br/>BentoML 1.4.40, FastAPI at /<br/>port 3100]
        MLF[MLflow tracking + registry<br/>127.0.0.1:5000]
        DB[(mlflow.db<br/>SQLite)]
        ART[(mlartifacts/<br/>local disk)]
    end

    DEV[Engineer] -. SSH tunnel .-> MLF
    FS -- "POST /v1/classify_batch<br/>bearer token, HTTP" --> UFW --> BENTO
    BENTO -- "load champion at start-up,<br/>poll every 5 min" --> MLF
    WA -- "POST /chat, POST /extract<br/>bearer token, HTTP" --> UFW --> CHAT
    CHAT -- "corpus + Knowledge Base<br/>(service user API key)" --> FS
    MLF --> DB
    MLF --> ART
```

## MLflow

| Item | Current state |
|---|---|
| Tracking URI | `http://127.0.0.1:5000`, bound to localhost on the AI server only |
| Access | SSH tunnel only. MLflow is not reachable from the network. |
| Version | 3.17.2 (client libraries) |
| Backend store | SQLite (`mlflow.db`) |
| Artifact store | Local disk (`mlartifacts/`) on the same server |
| Authentication | None on MLflow itself. The localhost binding plus SSH is the access control. |

To open the UI from a workstation:

```bash
ssh -N -L 5000:127.0.0.1:5000 <user>@10.249.99.50
# then browse http://127.0.0.1:5000
```

### Model registry and promotion

- **Registered model:** `krcs-disease-classifier`
- **Production marker:** the alias `champion` points at the version in production.
- **Promotion rule:** a new version gets `champion` only if it beats the current champion on evaluation.
- **Rollback:** move `champion` back to the previous version. No redeploy is needed, because the serving
  side picks up the change within one polling interval (see below).

```python
from mlflow import MlflowClient

MlflowClient().set_registered_model_alias("krcs-disease-classifier", "champion", "<previous-version>")
```

## BentoML

| Item | Current state |
|---|---|
| Version | 1.4.40, new service API (`@bentoml.service`) |
| HTTP surface | FastAPI app mounted at `/v1` |
| Port | 3000 |
| Process | `bentoml serve` as a user account, started with `nohup` |
| Supervision | None yet: not containerised and not under systemd, so it does not survive a reboot |
| Model loading | Loads `models:/krcs-disease-classifier@champion` at start-up and checks for a newer champion every 5 minutes |

The model is promoted by moving the alias in the registry. Serving never needs a redeploy for a new model.

## Response Support Chatbot (`krcs-chatbot`)

The chatbot service in [`chatbot/`](../chatbot/README.md) runs on the same server as a second BentoML service. It
serves the existing FastAPI app unchanged at the root path, so callers use the contract in
[`chatbot/docs/frappe_interface.md`](../chatbot/docs/frappe_interface.md) as is.

| Item | Value |
|---|---|
| Entry point | `krcs_chatbot.service:ChatbotService` (`chatbot/src/krcs_chatbot/service.py`) |
| Port | 3100 (3000 is the classifier) |
| Workers | 1. The corpus index is held in process memory, so `/admin/reload` and the 5-minute refresh must reach the only copy. |
| Process | systemd unit [`chatbot/deploy/krcs-chatbot.service`](../chatbot/deploy/krcs-chatbot.service) |
| Configuration | `chatbot/.env` (template `chatbot/.env.example`), loaded by systemd |
| Authentication | Bearer token `KRCS_SERVICE_TOKEN`; requests without it get 401 |
| Health | `GET /health` (process up), `GET /ready` (corpus loaded; 503 until then) |
| Callers | WhatsApp bot, which runs inside Frappe on `10.249.99.8` (`POST /chat`, `POST /extract`). URL and token are set in WhatsApp Settings (`chatbot_url`, `chatbot_token`). |
| Data received | **Not de-identified:** the user's own message text, and `user_ref` (the sender's phone number, or the staff member's Frappe login). TLS is required before real users. |
| Outbound | HTTPS to `publichealth.goodpartnerske.org` (Knowledge Base and disease vocabulary), as a Frappe user with the `kb_service` capability. Must resolve to the internal IP; see below. |

### Install

```bash
git clone <repo> /opt/krcs-agents && cd /opt/krcs-agents/chatbot
python3 -m venv .venv
.venv/bin/pip install -e ".[serve]"
cp .env.example .env && chmod 600 .env       # fill in; generate the token with: openssl rand -hex 32
sudo cp deploy/krcs-chatbot.service /etc/systemd/system/   # replace the <...> placeholders first
sudo systemctl daemon-reload && sudo systemctl enable --now krcs-chatbot
curl -s localhost:3100/ready
```

`KRCS_SOURCE` picks where the protocols come from. Use `frappe` once Frappe exposes the corpus method. Until then,
use `knowledge_base` (Knowledge Base passages only) or `file` (the bundled demo corpus, not approved for field use).

### Connect WhatsApp

1. If the bot runs on another host, allow it: `sudo ufw allow from <whatsapp-host-ip> to any port 3100 proto tcp`.
   If it runs on the AI server, use `http://127.0.0.1:3100` and no rule is needed.
2. In the bot's `.env`: `CHATBOT_URL=http://10.249.99.50:3100` and `CHATBOT_TOKEN=<KRCS_SERVICE_TOKEN>`.
   `/extract` uses the same URL and token unless `EXTRACT_URL` is set.
3. Check from the bot's host:

```bash
curl -s -X POST http://10.249.99.50:3100/chat   -H "Authorization: Bearer $CHATBOT_TOKEN" -H "Content-Type: application/json"   -d '{"message": "measles symptoms", "roles": ["Guest"], "capabilities": []}'
```

### Update

```bash
cd /opt/krcs-agents && git pull && chatbot/.venv/bin/pip install -e "chatbot[serve]"
sudo systemctl restart krcs-chatbot
```

## Speech to text (`krcs-speech`)

One speech service for voice notes (AI/ML spec 6.3, 7.2), used by two callers in Frappe:

- `surveillance.transcription` (web team): a background job after a report with a voice note is saved. It writes the
  text on the attachment row for officers and retries hourly.
- The WhatsApp conversation, when **Transcribe Voice Notes** is on in WhatsApp Settings: the text is used to fill
  in the report while the reporter waits, then saved on the same row (status Done), so the background job skips it.

Both read the site config `stt_url` and `stt_token`, and both upload the audio as the form field `file`.

| Item | Value |
|---|---|
| Entry point | `krcs_chatbot.speech_service:SpeechService` (`chatbot/src/krcs_chatbot/speech_service.py`) |
| Port | 3200. Separate from the chatbot (3100), so a 1 to 4 minute note on CPU does not hold up chat answers. |
| Process | systemd unit [`chatbot/deploy/krcs-speech.service`](../chatbot/deploy/krcs-speech.service) |
| Configuration | `chatbot/speech.env`: `KRCS_SERVICE_TOKEN` (the Frappe `stt_token`), `KRCS_STT_MODEL` (detects the language, transcribes English), `KRCS_STT_MODEL_SW` (Kiswahili), `KRCS_STT_MAX_NEW_TOKENS=128` |
| Health | `GET /health`, `GET /ready` (503 until a model is configured) |
| Data received | The audio only. Neither the audio nor the text is kept or logged. |
| MLflow | Not registered yet. Spec 6.5 asks for the speech model, and any Kiswahili fine-tuning runs, to be tracked there. |

Leave `KRCS_STT_MODEL` empty in the chatbot's own `.env`, so the models are loaded once, here.

```bash
cd /opt/krcs-agents/chatbot && .venv/bin/pip install -e ".[serve,speech]"
cp .env.example speech.env && chmod 600 speech.env      # set the STT values and a new token
sudo cp deploy/krcs-speech.service /etc/systemd/system/  # replace the <...> placeholders first
sudo systemctl daemon-reload && sudo systemctl enable --now krcs-speech
sudo ufw allow from 10.249.99.8 to any port 3200 proto tcp
curl -s localhost:3200/ready
```

On Frappe: `bench --site <site> set-config stt_url http://10.249.99.50:3200`, and `stt_token` set the same way
(type it with `read -rs`, never in chat). Then the background transcripts work. Turn on **Transcribe Voice Notes**
only once a model reaches a word error rate of 25% or better on real CHP voice notes (spec 7.2). Measured on 30
recorded notes: 29.6% with language routing.

## Network path, authentication and data

| Item | Current state |
|---|---|
| Caller | Frappe server `gp-betterpay`, connecting from `10.249.99.8` |
| Endpoint | `POST http://10.249.99.50:3000/v1/classify_batch` over the private network |
| Firewall | `ufw` allows 3000 and 3100 from `10.249.99.8` (Frappe), and 3000 from `172.26.99.2` (a developer laptop on the OpenVPN subnet `172.26.99.0/24`). Before 2026-11-03 only the laptop was allowed on 3000, so Frappe could not reach the classifier. |
| Authentication | Bearer token, stored in the Frappe site config |
| Transport | Plain HTTP on the private network. No TLS yet. |
| Data sent | Classifier: de-identified only (symptom names and an age group). Chatbot: see its section above. |

### Frappe-side resilience

| Setting | Value |
|---|---|
| Request timeout | 6 s |
| Response cache | 15 min |
| Back-off after a failure | 60 s |
| Degraded mode | The page works without the AI server |

### Reaching Frappe from the AI server

The AI server and Frappe sit behind the same pfSense firewall, which has NAT reflection off. Inside the network,
`publichealth.goodpartnerske.org` (public IP `62.12.113.35`) lands on pfSense's own admin page and its self-signed
certificate, so TLS verification fails. The name must resolve to Frappe's internal IP instead: a pfSense DNS Resolver
host override (preferred), or an `/etc/hosts` entry on the AI server. Frappe is expected at `10.249.99.8`; confirm
with `curl --resolve publichealth.goodpartnerske.org:443:10.249.99.8 https://publichealth.goodpartnerske.org/`. Keep
`KRCS_FRAPPE_URL` as the hostname so the certificate matches. Never disable certificate verification.

## Planned hardening (before production)

| # | Change | Why |
|---|---|---|
| 1 | Run the classifier under a systemd unit (or `bentoml build` + container), as the chatbot already is | Restarts on failure and survives reboots. `nohup` does neither. |
| 2 | nginx with TLS in front of both services; bind them to `127.0.0.1` | The bearer token and payloads are sent in clear text over HTTP today |
| 3 | MLflow backend store from SQLite to PostgreSQL | Concurrent writers, backups, and durability |
| 4 | Basic auth (via nginx) in front of MLflow, only if it is exposed beyond SSH | MLflow has no authentication of its own |
| 5 | Keep the `ufw` allow-list on the public-facing port after nginx is added | Defence in depth alongside the token |
| 6 | Rotate the bearer token when moving from staging to production | Staging has handled the token over plain HTTP |

### Reference: systemd unit (item 1)

```ini
# /etc/systemd/system/krcs-bentoml.service
[Unit]
Description=KRCS BentoML model service
After=network-online.target
Wants=network-online.target

[Service]
User=<service-user>
WorkingDirectory=<service-dir>
Environment=MLFLOW_TRACKING_URI=http://127.0.0.1:5000
EnvironmentFile=<service-dir>/.env
ExecStart=<service-dir>/.venv/bin/bentoml serve <module>:<ServiceClass> --host 127.0.0.1 --port 3000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now krcs-bentoml
journalctl -u krcs-bentoml -f
```

### Reference: nginx TLS proxy (item 2)

```nginx
server {
    listen 443 ssl;
    server_name <ai-server-hostname>;

    ssl_certificate     /etc/ssl/certs/<cert>.pem;
    ssl_certificate_key /etc/ssl/private/<key>.pem;

    location /v1/ {
        proxy_pass http://127.0.0.1:3000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 10s;
    }

    location /chatbot/ {
        proxy_pass http://127.0.0.1:3100/;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 30s;
    }
}
```

After item 2, the Frappe site config URL changes to `https://<ai-server-hostname>/v1/classify_batch`, and `ufw`
allows 443 from the allow-listed IPs instead of 3000 and 3100. WhatsApp's `CHATBOT_URL` becomes
`https://<ai-server-hostname>/chatbot`.
