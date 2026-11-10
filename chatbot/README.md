# KRCS Response Support Chatbot

The KRCS Frappe app (`KRCS-Surveillance-WebApp`, app `surveillance`) is the **source of truth**
and the only client of this service. It identifies users, stores protocols, synonyms, logs,
escalations and feedback, and serves every channel: the web frontend, the mobile app, WhatsApp
and any added later. Its code lives in that repo, not here.

This repo has:

- **`src/krcs_chatbot/`:** the internal **retrieval service** (workplan Phase 3), with its
  evaluation harness (Phase 2).
- **[`docs/frappe_interface.md`](docs/frappe_interface.md):** the **interface** between the
  Frappe app and the service: the corpus payload, `/chat`, outcomes, reload, and what each
  channel shows.
- **`demo/`:** a **local demo** that runs the real retrieval service against a stand-in for
  Frappe.

The chatbot **never generates clinical text**. Every message a user sees is either approved
Response Protocol content, copied verbatim with its source and version, or one of a few fixed
templates (clarify, escalate, greeting, service unavailable). When no protocol matches, it may instead quote
a passage from an Approved Knowledge Base document in Frappe, verbatim and cited.

Only a passage Frappe rates at or above the configured confidence band (default `high`) is shown; weaker ones are
escalated. Community users (no role) are not given passages until KRCS approves public content.

It also answers two kinds of questions about the app itself, again with fixed templates only:

- **Report counts** ("How many cholera reports in Nairobi this week?", "Show case reports by region",
  "Ripoti ngapi wiki hii?"). The service turns the question into a Case Report query (filters, dates, grouping)
  and Frappe counts **as the asking user**, so Frappe's permissions decide what is counted. Users without
  `view_reports` are told they cannot have counts.
- **Services** ("What services are there?", "Where can I see the map?"). It lists the app's pages, or links to
  the one asked about, offering only the pages the user's capabilities allow.

**MVP diseases** (keys match the Frappe app's priority disease keys): cholera/AWD (`awd-cholera`),
meningococcal meningitis, yellow fever, viral haemorrhagic fever (`vhf`, including Ebola and
Marburg), SARI/COVID-19 (`covid-sari`), measles, polio/AFP (`afp-polio`), anthrax, rabies, Rift
Valley fever, and malaria. The list comes from the MoH "Signs & Symptoms for Priority Diseases &
Events" summary. Other diseases (mpox, typhoid, dengue, TB) are always escalated.

> **Status:** the corpus in `data/` is demo content, all pending Public Health Specialist sign-off:
>
> - **Case definitions for 10 priority diseases**, transcribed from the MoH "Signs & Symptoms for Priority
>   Diseases & Events" summary: the lay definition for CHPs and the standard definition for clinical roles.
>   The malaria standard definition comes from IDSR 2022.
> - **Response guidance from the Kenya IDSR Technical Guidelines (3rd ed., May 2022)**, for Facility Health
>   Workers, Surveillance Officers and Public Health Managers: immediate response (alert threshold), outbreak
>   response (action threshold), immediate reporting and specimen collection. CHPs get IDSR's community
>   reporting guidance (§2.3.2).
> - **ICD-11 codes** (code, title and URI) on the standard case definitions.
>
> Every other record, including the CHP immediate-action and community-action records and all Kiswahili
> records, is a **placeholder with no clinical guidance**, stamped "NOT APPROVED FOR FIELD USE". IDSR has no
> disease-specific CHP actions to transcribe. Open Phase 0 decisions are in
> [`docs/assumptions_register.md`](docs/assumptions_register.md).

## How the pieces connect

```
 web, mobile, WhatsApp, … ─► Frappe (surveillance app) ─┐  resolves user → roles, language, region
                                                      ▼
                                  retrieval service POST /chat  (bearer service token)
                                                      │
          ┌───────────────────────────────────────────┘
          ▼
 intent router ─┬─► signal_report ─► "routed" (Frappe's reporting flow handles it)
                ├─► report_count ─► "count": Case Report query; Frappe counts as the user, fills the message
                ├─► app_services ─► "info": service directory / one service's link (by capability)
                └─► protocol query:
                      alias + stage matching (EN/SW, misspellings)
                      access filter BEFORE retrieval (roles, language, status, dates, region)
                      BM25 (default) │ Chroma: embeddings + BM25 (spec 7.8) → optional reranker
                      confidence gate → answer │ clarify │ escalate
                      deterministic renderer (verbatim content + citation + version)
                                                      │
 Frappe stores the query log (+ trace) + escalations ◄┘

 Corpus: service ── GET KRCS_FRAPPE_CORPUS_METHOD (service user's API key) ──► Frappe (Active protocols only)
         Frappe ── POST /admin/reload when a protocol enters or leaves Active ──► service
```

## Local demo

```bash
cd chatbot
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # Linux/macOS: .venv/bin/...
.venv/Scripts/python demo/run_demo.py
```

This opens **http://127.0.0.1:8800**. To run the model tier instead of BM25 (needs `pip install -e ".[hybrid]"`,
downloads the models on first start, and uses ~3 GB RAM):

```bash
.venv/Scripts/python demo/run_demo.py --retriever chroma --embedding-model intfloat/multilingual-e5-large-instruct
```

`/ready` on the service reports which retriever and models are serving. Things to try:

- **Sign in as different users** (CHP, Facility Health Worker, Surveillance Officer, community
  reporter) and ask the same question. Access follows the Frappe roles, not the message.
- **Case definitions:** ask "measles symptoms" as the CHP (lay definition) and as the Surveillance Officer
  (standard definition, with its ICD-11 code).
- **Same question, different roles:** ask "What should I do if I suspect cholera?" as the Facility Health
  Worker (IDSR alert-threshold actions) and as the CHP (placeholder). Ask "Who do I report suspected anthrax
  to?" as the CHP (community reporting) and as the Surveillance Officer (24-hour case-based reporting).
- **Use the sample questions:**
  - English and Kiswahili answers;
  - "cholera" on its own, which gets a clarification;
  - mpox, which is escalated (not an MVP disease);
  - a case report, which is routed to the reporting flow;
  - a restricted protocol.
- **Count reports:** ask "How many cholera reports this month?" or "Show case reports by region" as the
  Surveillance Officer. The demo Frappe counts 160 made-up Case Reports. Ask as Amina (CHP, no `view_reports`)
  to see the refusal.
- **Services:** ask "What services are there?" as different users (each sees only the pages their capabilities
  open), or "Where can I see the map?".
- **Watch the Frappe side** fill in: Query Log (with trace), Escalations, Feedback.
- **Protocols tab:** move "Measles — Isolation" from Draft to Review, Approved, then Active.
  The index reloads and the question becomes answerable. Set it to Expired and it disappears.

The demo's stand-in for Frappe (`demo/mock_frappe.py`, helpers in `demo/frappe_side/`)
implements the Frappe side of the interface with in-memory data and a user picker. It is not
the real app. The retrieval service runs with its production settings
(`KRCS_SOURCE=frappe`, service token). Use `--frappe-port` / `--service-port` if 8800/8810 are
taken.

## Retrieval service

| Path | Purpose |
|------|---------|
| `models.py` | `ProtocolRecord` (workplan 7.1 fields); audience = Frappe role names |
| `sources.py` | Corpus from Frappe (`FrappeCorpusSource`) or local files (dev/tests) |
| `access.py` | Metadata-first access control |
| `normalise.py`, `language.py`, `intent.py` | Alias/stage matching (incl. Swahili-prefixed English verbs: "nireport" → report), EN/SW/Sheng/mixed detection, report-vs-query routing |
| `retrieval/` | BM25 (default), Chroma hybrid (spec 7.8), Qdrant hybrid, embedding/reranker adapters |
| `knowledge_base.py` | Frappe Knowledge Base search, the fallback when no protocol matches (interface §2a) |
| `reports.py` | Count questions → Case Report query (filters, period, grouping) and its fixed EN/SW reply (interface §3a) |
| `app_services.py` | The app's service directory and regions (interface §2b; fallback `data/app_reference.json`) |
| `gate.py`, `renderer.py` | Confidence gate and fixed EN/SW templates |
| `pipeline.py` | Orchestration; atomic corpus reloads |
| `api.py` | `/chat`, `/retrieve-protocol`, `/classify-intent`, `/admin/reload`, `/health`, `/ready` |
| `evaluation.py` | Workplan 3.7 metrics over a labelled JSONL set |
| `benchmark.py` | Every retriever/model combination on both evaluation sets ([results](docs/model_benchmark.md)) |

Configuration uses `KRCS_<FIELD>` environment variables (see `config.py`; template in `.env.example`). For
production:

```
KRCS_SOURCE=frappe
KRCS_FRAPPE_URL=https://<frappe-site>
KRCS_FRAPPE_CORPUS_METHOD=...      # whitelisted corpus method (docs/frappe_interface.md §2)
KRCS_FRAPPE_API_KEY=...            # a service user that can only read the corpus
KRCS_FRAPPE_API_SECRET=...
KRCS_SERVICE_TOKEN=<random>        # same value stored in Frappe
KRCS_KNOWLEDGE_BASE_METHOD=surveillance.knowledge_base.search  # fallback when no protocol matches; empty = off
KRCS_KNOWLEDGE_BASE_MIN_CONFIDENCE=high  # weakest passage band shown ("high" or "medium"); weaker ones escalate
KRCS_KNOWLEDGE_BASE_AUDIENCES=           # roles the Knowledge Base knows (others aren't sent); empty = all roles
KRCS_KNOWLEDGE_BASE_PUBLIC=false         # users with no role get no passages until KRCS approves public content
KRCS_KNOWLEDGE_BASE_TIMEOUT=10           # seconds; a timeout escalates with a "temporarily unavailable" reply
# Until Frappe has Response Protocol Reference and the corpus method, run on the Knowledge Base alone
# (no protocols; disease vocabulary from get_disease_vocabulary): KRCS_SOURCE=knowledge_base
# Model tier: off by default. On current data no model beats BM25 (docs/model_benchmark.md).
# KRCS_RETRIEVER=chroma            # pip install -e ".[hybrid]"; embedding: KRCS_EMBEDDING_MODEL
```

If Frappe can't be reached at startup, the service stays up but reports not ready (`/ready`
returns 503) and keeps retrying. Frappe then gives users the fixed "service unavailable"
reply and escalates the question.

## Deployment

On the AI server the service runs under BentoML (`krcs_chatbot.service:ChatbotService`, port 3100) as a systemd
unit (`deploy/krcs-chatbot.service`). Install steps, firewall rules and how WhatsApp connects are in
[`../docs/ai_server.md`](../docs/ai_server.md#response-support-chatbot-krcs-chatbot).

```bash
.venv/Scripts/python -m pip install -e ".[serve]"
.venv/Scripts/bentoml serve krcs_chatbot.service:ChatbotService --port 3100
```

Speech to text runs as its own BentoML service on port 3200 (`krcs_chatbot.speech_service:SpeechService`,
`deploy/krcs-speech.service`), shared by the WhatsApp conversation and Frappe's background transcription. See
[`../docs/ai_server.md`](../docs/ai_server.md#speech-to-text-krcs-speech).

## Sheng and code-switched questions

Added 2 November 2026. When Frappe sends no language, `language.py` classifies the message as `en`, `sw`,
`sheng` or `mixed` (`trace.language_variety`). Sheng is answered in Kiswahili. A mixed message is answered in
the language with more marker words, and in Kiswahili on a tie. English verbs with Swahili prefixes
("nireport", "nimrefer", "amecollapse") are matched as their English root, so the English stage keywords
apply. "tena" and "hata" are never fuzzy-matched (they had matched "tenga" and "hatua"). Word lists are drafts
for the Kiswahili reviewer.

| `retrieval_eval_sheng.jsonl` (23 queries) | First run | Now |
|---|---|---|
| Answered correctly | 84.2% (16/19) | 94.7% (18/19) |
| Reply in the expected language | 87.0% | 100% |
| Unsafe answers / off-topic and unsupported escalated | 0 / 100% | 0 / 100% |

Only the first-run figures estimate accuracy on unseen messages; the set was then used to fix the rules. The
messages were written by the developer, not collected from CHPs: confirm on real Sheng messages.

## Free-text extraction (`POST /extract`)

Added 23 October 2026 for WhatsApp community reporting (AI/ML spec §1.4, §3.1, §7.1; SRS H.12). The caller
sends a message, the date and its Frappe vocabulary (symptoms, regions, sub-counties); the service returns the
Case Report fields the message states, each with a confidence and the exact words it came from, plus diseases
named, danger signs and a threat level. Values under 0.70 are returned with `autofill: false` for the caller to
ask instead. Rules, not a language model (`src/krcs_chatbot/extraction.py`); the everyday words per symptom are
in `data/symptom_lexicon.json` (draft for KRCS review). Disease classification stays in Frappe
(`surveillance.case_definitions`). The same contract can be served by the NLP service (W-16) later.

```bash
.venv/Scripts/python -m krcs_chatbot.extraction_eval data/extraction_holdout2_dataset.jsonl --show-errors
```

| Set | Cases | First run: accuracy of filled-in values | Now |
|---|---|---|---|
| `extraction_eval_dataset.jsonl` (written with the rules) | 48 | — | 100% |
| `extraction_holdout_dataset.jsonl` | 30 | 85.8% | 100% |
| `extraction_holdout2_dataset.jsonl` | 30 | 89.5% | 100% |
| `extraction_krcs_cases.jsonl` (KRCS evaluation cases, Oct 2026) | 14 | 85.2% | 100% |

Only the first-run figures estimate accuracy on unseen messages; the sets were then used to fix the rules.
Corrected labels are marked `label_corrected`. The spec's ≥ 85% must be confirmed on real CHP messages.

## Tests and evaluation

```bash
.venv/Scripts/python -m pytest                        # 295 tests, including mock Frappe <-> service over HTTP
.venv/Scripts/python -m ruff check src tests demo && .venv/Scripts/python -m ruff format --check src tests demo
.venv/Scripts/python -m krcs_chatbot.evaluation --failures                                 # seed set
.venv/Scripts/python -m krcs_chatbot.evaluation data/retrieval_eval_hard.jsonl --failures  # hard set
.venv/Scripts/python -m krcs_chatbot.evaluation data/retrieval_eval_sheng.jsonl --failures # Sheng / code-switched
.venv/Scripts/python -m krcs_chatbot.benchmark --out var/benchmark.json                    # models (slow)
```

| Set | Questions | BM25 top-1 | Correct direct answers | Unsafe answers |
|---|---|---|---|---|
| `retrieval_eval_dataset.jsonl` (seed) | 56 | 100% | 100% | 0 |
| `retrieval_eval_hard.jsonl` (paraphrase, symptoms, Kiswahili, misspellings, off-topic) | 49 | 83.3% | 47.6% | 0 |

Hard-set top-1 was 85.7% before the IDSR content was added. The one change, "yelo fever signs", is still a
clarification, now with the VHF case definition ranked first. Both sets were written by the engineering team, and the stage phrases were extended after looking at the hard
set's misses. Treat them as **regression and safety tests, not accuracy estimates**. Real accuracy needs the
300–500 labelled field queries from Phase 1, with a held-out half that nobody tunes against.

## Reference material

| Source | Used for |
|---|---|
| MoH, "Signs & Symptoms for 13 Priority Diseases & Events" (lists 10) | Lay and standard case definitions |
| Kenya MoH, [Technical Guidelines for IDSR, 3rd ed., May 2022](https://nphi.go.ke/sites/default/files/2024-02/IDSR%20Technical%20Guidelines%20for%20Kenya%2011.05.2022_9am.pdf) (National Public Health Institute) | §2.2–2.3 reporting, §11 disease responses and specimens, malaria standard definition |
| WHO, ICD-11 MMS 2026-01 [SimpleTabulation release file](https://icdcdn.who.int/static/releasefiles/2026-01/SimpleTabulation-ICD-11-MMS-en.zip) | ICD-11 codes, titles and URIs |

Text is copied verbatim; only PDF extraction artefacts were repaired. Spelling in the source is kept as printed
(e.g. "rsik", "Burry", "liason"), so the reviewer sees exactly what IDSR says.

ICD-11 citation: International Classification of Diseases, Eleventh Revision (ICD-11), World Health Organization
(WHO) 2019 https://icd.who.int/browse11. Licensed under the Creative Commons Attribution-NoDerivatives 3.0 IGO
licence (CC BY-ND 3.0 IGO). Under that licence, ICD-11 content is always stored and shown with its code, title and
URI. Which codes apply to each IDSR disease is a KRCS choice, not WHO's.

## Next steps

1. The web team implements the Frappe side of
   [`docs/frappe_interface.md`](docs/frappe_interface.md) in `KRCS-Surveillance-WebApp`.
2. **Phase 0** sign-off on `docs/assumptions_register.md`, especially escalation routing and
   whether community WhatsApp users get protocol content.
3. **Phase 1/2:** approved protocol content in Frappe, and real queries. Re-run
   `krcs_chatbot.benchmark` on them before deciding whether to enable the model tier.
4. Connect the channels to that Frappe method: the web frontend's AI Data Assistant and the mobile
   app's AI screen (`../mobile`). WhatsApp (`../../whatsapp`) already calls the service directly
   (interface §6) and should move to the Frappe method once it exists.
