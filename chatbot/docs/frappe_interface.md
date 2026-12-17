# Response Support Chatbot: Frappe Interface

**To:** KRCS web team (`KRCS-Surveillance-WebApp`, Frappe app `surveillance`)
**Date:** 7 October 2026

The Frappe app is the **source of truth** for the chatbot and the only system that talks to the
retrieval service. Every channel (the web frontend, the mobile app, WhatsApp, and any added
later) asks through Frappe. This repo provides only the retrieval service. This document
defines what the two sides exchange; how the Frappe side is built (DocTypes, permissions, UI)
is the web team's decision.

```
web frontend (frontend/) ─┐
mobile app (../mobile) ───┤  Frappe: identity, roles, region, account status,
WhatsApp (../whatsapp) ───┤  protocols, logs, escalations, feedback
future channels ──────────┘
                          │  §3 POST /chat (bearer service token)
                          ▼
                 retrieval service (internal, stateless)
                          │  §2 GET corpus method (API key of a service user)
                          └──────────────────────────────► Frappe: Active protocols only
       Frappe ── §4 POST /admin/reload when Active content changes ──► service
```

The service **never generates clinical text**. Every reply is approved protocol content copied
verbatim with its source and version, or one of a few fixed templates (clarify, escalate,
greeting, report count, service directory). The one exception, once switched on: labelled general answers to
easy questions with no approved document behind them (§3c); never diagnosis, treatment or outbreak information.

## 1. What already exists in the app

These parts of the app are already in place and the chatbot relies on them as they are:

| Existing | Used for |
|---|---|
| Frappe roles (`CHP`, `Facility Health Worker`, `Surveillance Officer`, `Public Health Manager`, `Public Health Specialist`, …) | Protocol audience. A user gets a protocol if **any** of their roles is in its audience |
| `User.assigned_region` (Link → Region) | Regional protocols |
| `User.language` | Reply language (`en` or `sw`; anything else = detect from the message) |
| `User.account_status` (Active / Inactive / Suspended) and `User.enabled` | Only enabled users with status Active may ask |
| Capabilities `view_response_protocols`, `manage_response_protocols` → DocType **Response Protocol Reference** | Protocol storage and editing |
| Capability `view_chatbot_logs` → DocType **Chatbot Query Log** | Who can read the questions asked |
| `Case Report.channel` options `Mobile / SMS / USSD / WhatsApp / Web` | Same channel names for chatbot logs |
| `capabilities.get_user_capabilities(user)`, capability `view_reports` | Who may get report counts (§3a) and which services are offered (§2b) |
| `Case Report` fields `suspected_disease`, `region`, `sub_county`, `channel`, `status`, `severity`, `signal_type` | Report count filters and groupings (§3a) |
| Sidebar menu (`frontend/src/data/sidebarMenu.js`) and routes | The service directory (§2b) |

Neither DocType exists yet. The fields the service needs are listed in §2.

## 2. Corpus: Frappe → service

The service pulls the corpus at startup, after every reload call (§4) and every 5 minutes as a
safety net.

- **Method:** a whitelisted `GET` method. Its path is set on the service with
  `KRCS_FRAPPE_CORPUS_METHOD` (default `surveillance.chatbot.api.get_retrieval_corpus`).
- **Auth:** `Authorization: token <api_key>:<api_secret>` of a dedicated service user that can
  do nothing else. Reject every other caller.
- **Only Active records leave Frappe.** The service also re-checks status, dates, audience,
  language and region before every search.

Response (`message` of the Frappe response):

```json
{
  "protocols": [
    {
      "protocol_id": "cholera_case_definition",
      "title": "Cholera — Case Definition",
      "disease": "awd-cholera",
      "disease_aliases": ["acute watery diarrhoea", "AWD", "kipindupindu"],
      "symptom_keywords": ["diarrhoea", "watery stool", "kuhara"],
      "audience": ["CHP", "Facility Health Worker", "Surveillance Officer"],
      "situation": "Recognising a suspected cholera case",
      "action_stage": "case_definition",
      "location_applicability": ["national"],
      "language": "en",
      "approved_content": "…approved text, plain, sent verbatim…",
      "source_document": "IDSR Technical Guidelines",
      "source_section": "4.2",
      "source_page": null,
      "source_version": "2026-04",
      "effective_date": "2026-04-01",
      "review_date": "2027-04-01",
      "approved_by": "jane@krcs.org",
      "approval_date": "2026-04-01",
      "status": "active",
      "placeholder": false,
      "icd11": [{"code": "1A00", "title": "Cholera", "uri": "http://id.who.int/icd/entity/257068234"}]
    }
  ],
  "aliases": {
    "diseases": {"awd-cholera": {"label": "Cholera / acute watery diarrhoea (AWD)", "aliases": ["cholera", "kipindupindu", "awd"]}},
    "unsupported_diseases": {"ebola": ["ebola", "evd"]},
    "stage_keywords": {"referral": ["refer", "rufaa"]}
  },
  "settings": {"escalation_contact": "the sub-county surveillance officer"}
}
```

| Field | Rule |
|---|---|
| `protocol_id` + `language` + `source_version` | Unique per record. One record per protocol × language × version |
| `audience` | Frappe role names, at least one |
| `location_applicability` | Region names, or `["national"]` |
| `language` | `en` or `sw` |
| `action_stage` | `case_definition`, `immediate_action`, `notification`, `isolation`, `referral`, `ipc`, `specimen_collection`, `community_action`, `follow_up` |
| `status` | `active` (other values are rejected at search time) |
| `approved_by`, `approval_date` | Required; the service refuses an Active record without them |
| dates | ISO `YYYY-MM-DD`. Content past `review_date` is never served |
| `approved_content` | Plain text (it goes to WhatsApp unchanged) |
| `placeholder` | `true` only for test content; replies are stamped "NOT APPROVED FOR FIELD USE" |
| `icd11` | Optional list of ICD-11 MMS `{code, title, uri}` for the disease, shown under the answer with WHO's attribution. WHO's licence requires all three together. In Frappe, a child table on the protocol. The choice of codes is KRCS's, not WHO's: keep it labelled as such |
| `disease` | The app's priority disease key, as in Alert Threshold Config (`awd-cholera`, `vhf`, `afp-polio`, …) |
| `aliases` | Synonyms for matching only, never shown. `unsupported_diseases` are always escalated. The optional `label` per disease (e.g. Alert Threshold Config's `disease_name`) is the name shown in the greeting; without it the key is shown |
| `settings.escalation_contact` | Shown in escalation replies |

The payload above is checked by `tests/test_frappe_contract.py`, and
`data/response_protocol_reference.json` is a full example (demo content plus placeholders).

## 2a. Knowledge Base search: service → Frappe

Built by the web team (October 2026; contract checked against `surveillance/knowledge_base.py` on 15 October 2026).
The service calls it per question when no protocol matches (outcome would be `escalate`/`no_match`). Diseases the
corpus marks unsupported are escalated without calling it. A passage is shown only when Frappe detected a disease
(`detected_disease`) or the question names a disease or an action stage; off-topic questions escalate.

**Knowledge-Base-only mode** (`KRCS_SOURCE=knowledge_base`): until Response Protocol Reference and the corpus method
(§2) exist, the service runs with no protocols. The disease names and synonyms come from
`GET /api/method/surveillance.knowledge_base.get_disease_vocabulary` (pulled at start-up, on `/admin/reload` and every
`KRCS_REFRESH_SECONDS`); only the stage phrases come from `data/disease_aliases.json`. Every protocol question goes to
the Knowledge Base; report counts and the service directory work as before.

- **Method:** `GET /api/method/surveillance.knowledge_base.search` (set on the service with
  `KRCS_KNOWLEDGE_BASE_METHOD`; empty = off).
- **Auth:** `Authorization: token <api_key>:<api_secret>`, the same service user as §2.
- **Parameters:**

  | Parameter | Sent |
  |---|---|
  | `query` | The user's text |
  | `audience` | All the user's roles, comma-separated (`CHP,Nurse`), in **one** call. `Guest` is never sent. With `KRCS_KNOWLEDGE_BASE_AUDIENCES` set, only roles in that list are sent, because an unknown audience fails the whole search with 417. **Never omitted:** with no qualifying role it is `All roles`, because without `audience` Frappe searches as the service account's own `primary_role` |
  | `language` | `English` or `Kiswahili`, from the request's language |
  | `region` | The request's `location` (`User.assigned_region`), when set; comma-separated for several. Not sent for a user with no assigned region, whom Frappe treats as national (every region). Frappe then uses the **service account's** assigned region, so the service account must have none |
  | `limit` | `KRCS_KNOWLEDGE_BASE_LIMIT` (default 5) |

  `disease` is no longer sent: Frappe detects the disease itself from its synonyms (`detected_disease`).
- **Frappe guarantees:** only Approved, unexpired passages are returned, for the given audiences plus "All roles"
  and the given region plus "All regions".
- **Users with no role** (community / public, `["Guest"]`) are **not searched** unless
  `KRCS_KNOWLEDGE_BASE_PUBLIC=true`. "All roles" documents are not necessarily approved for the public (SRS R73,
  R77). Until KRCS approves public content, their questions are escalated.

Response (`message`):

```json
{"query": "…", "count": 2, "results": [ … ],
 "detected_disease": {"key": "awd-cholera", "name": "Acute Watery Diarrhoea / Cholera"}, "score_range": [0, 1],
 "confidence_thresholds": {"high": 0.60, "low": 0.45}, "took_ms": 41}
```

Each result is read as:

| Field | Use |
|---|---|
| `id` | Stable passage id. Returned in `documents[].id` so the Query Log can link to the passage (`get_passage?id=…`) |
| `text` | The passage, shown verbatim |
| `score`, `confidence` | Cosine similarity and Frappe's band. **Only a passage at or above `KRCS_KNOWLEDGE_BASE_MIN_CONFIDENCE` (default `high`) is shown**; weaker ones are escalated. Frappe's band is always preferred. A result without one is banded from its `score` and the returned thresholds: `high` if score ≥ `high`, `medium` if ≥ `low`, else `low` (`medium` is accepted as an old name for `low`). Missing or malformed thresholds (`trace.knowledge_base.thresholds_valid: false`) are never replaced by constants: such a result is not shown |
| `doc` | The Knowledge Document name |
| `language` | `English` / `Kiswahili`. An English passage shown to a Kiswahili user carries the "English only" note |
| `diseases`, `regions` | Lists; passed through in `documents[]` |
| `title`, `version`, `section`, `page` | Citation and "Document version" line. **To confirm with the web team:** that results carry `title` (or `document_title`) and `version`. A result without a title or text cannot be cited and is skipped, and the service logs a warning |
| `review_date`, `expiry_date` | Returned in `documents[]`. Frappe never returns expired passages; the service drops any with a past `expiry_date` as a second check |

Errors are escalated and never retried automatically. `trace.knowledge_base.error_kind` says which:
`invalid_request` (417: empty query, unknown audience or region), `forbidden` (401/403), `not_found` (404),
`unavailable` (503, other 5xx, connection refused), `timeout` (`KRCS_KNOWLEDGE_BASE_TIMEOUT`, default 10 s), `malformed`.
For `unavailable` and `timeout` the user is told the library is temporarily unavailable and may try again; otherwise
they get the normal escalation message. `trace.knowledge_base_error` keeps Frappe's message (`_server_messages`),
never its traceback. `200` with `"results": []` escalates without an error.

`trace.knowledge_base` records `detected_disease` (key) and `detected_disease_name`, the thresholds, every returned
passage's `id`, `score` and `confidence` (including those too weak to show, for calibration), `status`, `took_ms`
(Frappe's processing time) and `elapsed_ms` (the service's wait, network included). The service log records the same
timings and counts, without the question text.

**Passage by id:** `GET /api/method/surveillance.knowledge_base.get_passage?id=…&audience=…&region=…`. When `/chat`
is sent `selected_passage_id` (an id from an earlier reply's `documents[]`), the service fetches the passage again with
the user's current audience and region and shows it verbatim (`reason: user_selected`). A 404 (re-indexed, retired,
expired, or not visible to this user) escalates with `reason: selection_not_available`; an id from an earlier reply
grants nothing.

**Service account** (the API key the service uses) needs capabilities `use_knowledge_base` and `kb_service`, no
assigned region, and should not have `manage_knowledge_base` (editors bypass the approval filter when
`include_drafts` is sent; the service never sends it).

**Synonyms:** Frappe's `get_disease_vocabulary` (Alert Threshold Config → Synonyms) should also fill the
`aliases.diseases` block of the corpus payload (§2), so protocol matching and Knowledge Base search use one list.

Staging is plain HTTP, so its keys are test-only; the service logs a warning for a non-local `http://` URL.

## 2b. App block in the corpus payload (optional)

Added 12 October 2026. The service directory and the places reports can be counted by. Without it, the service
uses its bundled `data/app_reference.json`, which mirrors the WebApp's sidebar, routes and capabilities as of
that date, with Kenya's 47 counties as regions.

```json
"app": {
  "url": "https://<frappe-site>/surveillance",
  "services": [
    {"key": "reports", "label": "Reports", "path": "/reports", "capability": "view_reports",
     "description": "View case reports", "description_sw": "Angalia ripoti za visa",
     "aliases": ["reports", "case reports", "ripoti"]}
  ],
  "regions": ["Nairobi", "Kisumu", "…"],
  "sub_counties": ["…"]
}
```

| Field | Rule |
|---|---|
| `url` | Base of the page links; each service's `path` is appended to it. Without it, links are bare paths |
| `services[]` | One per sidebar page that has a route. `capability` is the sidebar's `requiresCapability` (`null` = every signed-in user). `description_sw` is optional. `aliases` are matching phrases only, never shown |
| `regions`, `sub_counties` | `Region` and `Sub County` names, exactly as stored on Case Report, so count filters match |

## 3. Asking: Frappe → service

All channels go through one Frappe code path. For each question Frappe:

1. identifies the user (session for web and mobile; phone lookup for WhatsApp), and refuses
   Guests, disabled users and users whose `account_status` is not Active;
2. calls `POST <service_url>/chat` with `Authorization: Bearer <service token>` and:

   | Field | Value |
   |---|---|
   | `message` | The user's text, max 2,000 characters |
   | `roles` | `frappe.get_roles(user)` without `All`, `Guest`, `Desk User` (send `["Guest"]` if none remain) |
   | `language` | `en`/`sw` from the request or `User.language`, else `null` |
   | `location` | `User.assigned_region` or `null` |
   | `selected_protocol_id` | The option the user picked after a `clarify`, else `null` |
   | `user_ref`, `request_id` | User id and a unique id, for tracing |
   | `capabilities` | `capabilities.get_user_capabilities(user)` as a list (e.g. `["view_reports", "view_alerts"]`). Used to offer only the services the user can open, and to refuse report counts without `view_reports`. Optional; without it, only services that need no capability are offered |

   **Never take roles, region or identity from the message text or from the client.**
3. stores the exchange, including the channel (`Web`, `Mobile`, `WhatsApp`, …) set by the
   server-side entry point rather than reported by the client, and the `trace`;
4. returns to the client only `outcome`, `message`, `options`, `protocol` and the log id.
   Scores and `trace` stay in Frappe.

Response:

| Field | Meaning |
|---|---|
| `outcome` | `answer`, `reference`, `clarify`, `escalate`, `routed`, `greeting`, `count` or `info` |
| `reason` | `confident_match`, `user_selected`, `knowledge_base`, `ambiguous`, `low_confidence`, `no_match`, `unsupported_disease`, `selection_not_available`, `signal_report`, `greeting`, `report_count`, `missing_capability`, `count_disease_unknown`, `service_catalogue`, `service_info` |
| `route` | `protocol_query`, `mixed`, `signal_report`, `greeting`, `report_count` or `app_services` |
| `message` | Text to show, unchanged (`null` for `routed`; for `count`, fill it in first, §3a) |
| `query` | For `count`: the Case Report query to run (§3a) |
| `services[]` | For `info`: `{key, label, path, link, description}` of the services offered, for links or buttons |
| `options[]` | `{number, protocol_id, title}` for `clarify` |
| `protocol` | `{protocol_id, language, source_version, title, citation, placeholder, icd11}` for `answer` |
| `documents[]` | `{id, doc, title, version, section, page, citation, category, diseases, regions, language, score, confidence}` for `reference`; the first is the passage shown |
| `escalate` | `true` when the question must go to a person |
| `confidence`, `latency_ms`, `trace` | For the log only (`trace.knowledge_base_error` when the search failed; `trace.language_variety` is what the message looked like, `en`, `sw`, `sheng` or `mixed`, while `language` stays `en`/`sw`). When `language` is `null`, Sheng and mixed messages are answered in Kiswahili |

What Frappe does with each outcome:

- **answer:** show `message`; it already contains the content, citation and version.
- **reference:** no protocol matched, so `message` quotes the closest Knowledge Base passage verbatim, says
  it is not a matched protocol, and cites it. Show `message`; log `documents`. Not escalated.
- **clarify:** show `options` as choices; send the chosen `protocol_id` back as
  `selected_protocol_id`.
- **escalate:** show `message` and create an escalation record for follow-up.
- **routed:** the message is a case report, not a question; hand it to the reporting flow.
  `route = mixed` means it was both: the answer is returned and the text should also go to
  reporting.
- **greeting:** show `message`.
- **count:** run `query` as the user and fill in `message` (§3a), then show it.
- **info:** a fixed reply about the app: the service directory, one service's link, or why the user cannot
  have a count or a service. Show `message`; `services` can be shown as links. Not escalated.
  Also the safety refusals, by `reason`: `blocked_instruction` (the message tries to override the bot's
  instructions), `prescription_boundary` and `diagnosis_boundary` (asks for a dose or a diagnosis; fixed referral
  text, `route = mixed` so the channel can still offer a report). Nothing is retrieved for these.

**Service unavailable** (timeout, connection error, 5xx; retry once): do not show an error or
generate text. Show this fixed reply, escalate and log the error:

> The guidance service is not available right now, so I have not answered. Your question has
> been passed to {contact}. If this is an emergency, follow your usual emergency reporting procedure.

> Huduma ya miongozo haipatikani kwa sasa, kwa hivyo sijajibu. Swali lako limetumwa kwa {contact}.
> Ikiwa ni dharura, fuata utaratibu wako wa kawaida wa kuripoti dharura.

## 3b. Voice notes

Not handled by this service. Frappe sends voice notes to the web team's speech-to-text service on the AI server
(`surveillance/transcription.py`, site config `stt_url`, `stt_token`); the WhatsApp conversation uses the same one.

`POST /extract` also returns `safety` (`blocked_instruction`, `prescription_boundary`, `diagnosis_boundary` or `null`).
On `blocked_instruction` it returns no fields and `is_report = false`.

## 3c. Triage and general answers: `knowledge_base.ask` → service

**Status:** service side built (`/triage`, `/general-answer`); Frappe side to do. Rules:
[`GENERAL_ANSWERS_POLICY.md`](../../../whatsapp/GENERAL_ANSWERS_POLICY.md) (draft, KRCS sign-off after implementation,
PLAN 7c). Plan items 7d–7e.

Web, mobile and WhatsApp all ask questions through `surveillance.knowledge_base.ask`, so both calls go **inside
`ask()`**, once, and every channel gets them without channel code. They fill two gaps: urgent questions that were
handed to the desk like any other, and easy general questions ("how do I protect my family from malaria?") with no
approved document behind them, which got no answer.

### Order inside `ask()`

1. **`POST /triage`** with the question. On `decision = urgent`: return the urgent outcome (below), alert the desk,
   stop. No document search, no model answer.
2. **Approved documents**, as today, searching with `search_query` from step 1 instead of the raw question.
3. **Staff only: trusted websites**, as today, when the documents don't answer.
4. **`POST /general-answer`**, only when steps 2–3 found nothing **and** step 1 said `decision = answer`. For
   everyone, staff and public alike (the policy starts with staff only for two weeks, 7g: a site config switch).
   On `ok = true`, return `text` as the answer.
5. Otherwise escalate, as today.

A `refer` decision does not stop steps 2–3: approved content may still answer it. It only rules out step 4.

### `POST /triage`

Same bearer token as `/chat`.

| Request field | Value |
|---|---|
| `text` | The question, max 4,000 characters |
| `roles` | The asker's Frappe roles as for `/chat` (§3); `[]` for a community member |
| `request_id` | The `correlation_id` of `ask()`, for tracing |

| Response field | Meaning |
|---|---|
| `decision` | `urgent`, `refer` or `answer` |
| `kind` | For `urgent`: `danger_sign`, `self_harm` or `violence` (picks the reply); else empty |
| `topic` | The policy topic (`prevention`, `what_is`, `treatment`, `danger_sign`, …), for the log |
| `language` | `en` or `sw`, the language to answer in. Send it to `/general-answer` |
| `search_query` | The text to search the documents with: the question plus plain-English terms, spelling fixed ("rabbies" → rabies, "miguu imelegea" → sudden floppy legs). Equals the question when the model added nothing |
| `search_terms`, `reasons`, `source`, `model`, `latency_ms` | For the log only |

Fixed rules (urgent words in English, Kiswahili and Sheng; the dose, diagnosis and prompt-trick refusals) run first and
the model can only make a decision stricter. Without a model, or when it fails or is slow, the rules decide alone and
nothing is `answer`. `/triage` never fails because of the model: only an outage of the service itself is an error.

### `POST /general-answer`

| Request field | Value |
|---|---|
| `text` | The question, as sent to `/triage` |
| `language` | `language` from `/triage` |
| `request_id` | As above |

| Response field | Meaning |
|---|---|
| `ok` | `true`: send `text`. `false`: send nothing from it, escalate as today |
| `text` | The answer, at most about 80 words, ending with the fixed label *"General information, not official KRCS guidance. If someone is very sick, go to a health facility or call 1199."* (Kiswahili label to be reviewed). Shown unchanged; never edited or shortened |
| `reason` | Why not, when `ok = false` (`model_unavailable:…`, a failed output check, or the rules found it urgent or refused) |
| `flags`, `model`, `latency_ms`, `language` | For the log |

Every answer is checked before it is returned (no medicine names, doses, diagnosis of a person, promises, reasoning
text, wrong language, over 100 words); one that fails comes back `ok = false`. `503` means no model is configured:
treat it like `ok = false`.

### Urgent outcome

`ask()` returns it like any other answer, so channels only display it:

- the reply is a fixed, KRCS-approved text by `kind`: `danger_sign` → go to a health facility now / call 1199;
  `self_harm` and `violence` → the hotline. Keep the texts in one place in Frappe for all channels (today they exist
  only in the WhatsApp module's translations, `emergency` and `urgent`);
- Frappe alerts the desk on the server, like an escalation marked urgent. No channel code;
- WhatsApp also runs its own urgent check before asking (`conversation/core.urgent`). Keep it (instant, no model),
  but alert once per question: skip the alert in `ask()` when the WhatsApp module has already raised one for that
  message, or the reverse.

### Logging

On the Chatbot Query Log record that `ask()` already writes: `mode = general` for a general answer, plus triage's
`decision`, `kind`, `topic` and `model`, and `/general-answer`'s `model`, `flags` and `reason`. An urgent outcome is
logged with its alert. Each week someone reviews a sample of `general` answers (policy step 8).

### Timeouts

Ours to tune, not a WhatsApp limit: questions are answered in Frappe's background job. Suggested: 5 s for `/triage`,
8 s for `/general-answer` (each service call has a 4 s model budget inside). On a timeout or connection error:
`/triage` → search the documents with the raw question and skip step 4; `/general-answer` → escalate. The asker never
gets an error from either.

## 3a. Report counts: Frappe runs the query

Added 12 October 2026. Questions like "How many cholera reports in Nairobi this week?", "Show case reports by
region" or "Ripoti ngapi wiki hii?" get outcome `count`. The service reads no case reports: it returns a
structured query, and Frappe counts **as the asking user**, so Frappe's permissions decide what is counted.

```json
"query": {
  "doctype": "Case Report",
  "filters": [["suspected_disease", "=", "awd-cholera"], ["region", "in", ["Nairobi", "Kisumu"]],
              ["creation", "between", ["2026-10-05", "2026-10-11"]]],
  "group_by": "region",
  "date_field": "creation", "from_date": "2026-10-05", "to_date": "2026-10-11"
}
```

Frappe:

1. Requires `view_reports` (the service already refuses when `capabilities` lacks it, but Frappe checks again).
2. **Validates the query** before using it: `doctype` is `Case Report`; filter fields are only
   `suspected_disease`, `region`, `sub_county`, `channel`, `status`, `severity`, `signal_type` with `=` (string)
   or `in` (list of strings), plus `creation` with `between`; `group_by` is `null` or one of those seven fields.
   Reject anything else. `validate_query` in `demo/frappe_side/reports.py` is a reference.
3. Counts with `frappe.get_list("Case Report", filters=query["filters"], fields=[group_by, "count(name) as count"],
   group_by=group_by)` (or `frappe.db.count` without `group_by`), never with `ignore_permissions`.
4. Fills `message` by plain string replacement, not `str.format`: `{count}` is the total; `{rows}` (grouped only)
   is one line per group, `"<label>: <n>"`, largest first, `-` for an empty value. For `suspected_disease`, show
   Alert Threshold Config's `disease_name` rather than the key.
5. If the query is rejected or fails, shows this fixed reply instead and logs the error:

   > I could not count the reports just now. Please try again later or use the Reports page.

   > Sikuweza kuhesabu ripoti kwa sasa. Tafadhali jaribu tena baadaye au tumia ukurasa wa Ripoti.

Periods: today, yesterday, this/last week (weeks start on Monday, as in Weekly Count), this/last month,
this/last year, last N days/weeks/months, a month name, a year, and "recent" (last 7 days). With no period,
all reports are counted. The message always states the dates used. "My region" uses the request's `location`.

## 4. Reload: Frappe → service

Call `POST <service_url>/admin/reload` (same bearer token, no body) after a commit that moves a
protocol into or out of Active, or changes a synonym. The service pulls §2 again and returns
`{status, source, corpus_version, records, loaded_at, diseases}`. `502` means the pull failed
and the previous corpus is still served; `409` means the service has no corpus source configured. `GET /ready`
returns the same status, or `503` until a corpus is loaded.

## 5. Records Frappe should keep

Suggested, to fit the existing capability model:

- **Chatbot Query Log** (`surveillance.chatbot_log`, on main; links `documents[0].doc` to the Knowledge Document): user, channel, question,
  roles, region, language, outcome, reason, protocol, confidence, reply, `corpus_version`,
  `trace`, report `query`, latency, service error. Holds personal data: set a retention period (Kenya Data
  Protection Act 2019).
- **Escalation**: one per `escalate` outcome and per outage, with status
  Open → In Progress → Answered → Closed. Needs a capability for who handles it.
- **Feedback**: helpful yes/no and comment on a log entry, by the user who asked.
- **Synonyms**: the `aliases` block of §2, editable by protocol managers.
- **Settings**: service URL, service token, timeout, escalation contact, last sync result.

Protocol lifecycle the service assumes: Draft → Public Health Review → Approved → Active →
Superseded | Expired. Only a qualified approver (Public Health Specialist / IDSR Consultant)
approves or activates; approved content is frozen and changed only by a new version;
activating a version supersedes the previous one for the same protocol and language.

## 6. Channels

- **Web frontend** (`frontend/src/pages/AiDataAssistant.jsx`): `queryAiAssistant(question)` in
  `src/api/frappe.js` is still a mock returning `{answer, table?}`. Point it at the Frappe
  method with `callMethodPost` (same origin, CSRF header already handled) and render
  `options` for `clarify`. Its suggested prompts "Show cholera cases by region" and "Summarize recent
  case reports" are now answered as report counts (§3a); for grouped counts the page's `table` can be built
  from the counted rows. "What are the active alerts this week?" is not covered yet: alerts are not counted.
- **Mobile app** (`../mobile`, Expo, native and browser builds): `src/features/ai/service.ts`
  throws "AI service is not connected". Call the same Frappe method through
  `src/frappe/client.ts` (cookie session).
- **WhatsApp** (`../whatsapp`): **connected (14 October 2026).** Until the Frappe method exists, the WhatsApp bot
  calls `POST /chat` itself as a trusted server-side caller: it identifies the sender by phone in Frappe, sends their
  Frappe roles (`User.roles`, `["Guest"]` for community members) and `assigned_region`, never anything taken from
  the message, and sends `capabilities: []` so report counts are not offered. It logs each exchange and escalation
  as a JSON line and alerts `ESCALATION_NUMBERS`, pending the Query Log and Escalation DocTypes. Once the Frappe
  method exists, point the bot's `src/chatbot.js` at it instead. Up to 3 options as reply buttons, 4+ as a list (row titles max 24
  characters); split replies over 4,096 characters; send `routed` messages to the report flow.

## 7. Running the service

```
KRCS_SOURCE=frappe
KRCS_FRAPPE_URL=https://<frappe-site>
KRCS_FRAPPE_CORPUS_METHOD=<whitelisted method from §2>
KRCS_FRAPPE_API_KEY=... / KRCS_FRAPPE_API_SECRET=...   # the service user
KRCS_SERVICE_TOKEN=<random>                            # the same value stored in Frappe
KRCS_KNOWLEDGE_BASE_METHOD=surveillance.knowledge_base.search   # §2a; empty = off
KRCS_KNOWLEDGE_BASE_MIN_CONFIDENCE=high                         # or medium
KRCS_KNOWLEDGE_BASE_AUDIENCES=                                  # roles the KB knows; empty = send all
KRCS_KNOWLEDGE_BASE_PUBLIC=false                                # community users get no KB passages
# §3c triage and general answers; empty URL = rules only. Claude stands in until the fine-tuned model is hosted.
KRCS_GENERAL_MODEL_URL=https://api.anthropic.com
KRCS_GENERAL_MODEL_API=anthropic
KRCS_GENERAL_MODEL=claude-sonnet-5-5
KRCS_GENERAL_MODEL_KEY=<Anthropic API key>
KRCS_GENERAL_MODEL_TIMEOUT=4
```

Run it on a private network that only Frappe can reach.

## 8. Decisions needed from KRCS

- General answers (§3c), after implementation: sign-off on the allowed and never lists, the label wording (with the
  Kiswahili check), the urgent reply texts, and who reviews the weekly sample (`GENERAL_ANSWERS_POLICY.md`).

- Community (non-staff) WhatsApp users: should any protocol content reach them? With no
  protocol role, every question they ask is escalated.
- Escalations: who is notified, and how.
- Query log retention period.
- Whether a `reference` reply (closest Knowledge Base passage, no matched protocol) should also create an
  escalation for follow-up. It currently does not.
- Report counts: whether they should be by `creation` (when the report reached the system, as in
  `get_channel_stats`) or by `report_date`; and whether users with `view_reports` should only count their own
  region. Counts follow Frappe's permissions on Case Report, so any region scoping belongs there.
