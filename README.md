<<<<<<< HEAD
# Deep Agent HR assistant

A local HR assistant for read-only employee and leave reports and cited answers
from uploaded PDF policies. FastAPI runs a Deep Agents parent and SQL/document
specialists; Streamlit provides chat, read-only policy links, approvals, and saved
conversations. SQLite stores the seed data and conversation state; Chroma stores
policy vectors.

This guide describes the delivered application. Earlier sections of [plan.md](plan.md)
record its development history: the current defaults use Groq chat and local BGE
embeddings, and the frontend uses one chat interface with a sidebar rather than
the originally proposed tabs.

## Setup

Install uv, then run from the project root:

```bash
uv sync --locked
uv run --locked python --version
```

`.python-version` selects Python 3.12; `pyproject.toml` requires `>=3.12,<3.13`.
`uv.lock` fixes dependency resolution. The delivery checks used Python 3.12.1.
If uv cannot write its default cache, use this in each terminal:

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
```

For a new checkout, copy the example configuration once:

```bash
cp app/.env.example app/.env
```

Preserve an existing `app/.env`. For cloud chat, fill in `GROQ_API_KEY` and review the settings
below. Credentials belong in that ignored file or environment variables.
Environment variables take precedence over the file. Backend settings load
`app/.env` by absolute path; storage paths resolve relative to the application.

```bash
uv run --locked python -m app.settings
```

This validates configuration without calling providers. On the first backend
startup, SentenceTransformer downloads the configured embedding model if it is
not cached, so network access and local model storage are needed. Later indexing
and query embeddings run locally. Chat requests use the selected cloud or local provider.

## Local chat with Ollama on macOS

From the project root, install Ollama, start its local service and download the model:

```bash
brew install ollama
OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

Keep the server terminal open and run `ollama pull llama3.2:3b` in another terminal.
Stop the server with Ctrl+C when finished.

Set these values in `app/.env`. The planner and both specialists share the same model.
Existing cloud credentials can stay in the file. BGE still handles PDF embeddings.

```dotenv
CHAT_PROVIDER=ollama
OLLAMA_CHAT_MODEL=llama3.2:3b
OLLAMA_BASE_URL=http://127.0.0.1:11434
PROVIDER_TIMEOUT_SECONDS=180
GRAPH_STEP_TIMEOUT_SECONDS=300
PROVIDER_REQUEST_TOKEN_BUDGET=6144
PROVIDER_MAX_OUTPUT_TOKENS=1024
```

Run `uv sync --locked` and, with `ollama serve` running, run
`uv run --locked python -m app.check_providers` to verify a tool call and local
embeddings (use `ollama list` to confirm `llama3.2:3b` is installed; if Ollama is
not running, the check fails with `unavailable`). Because `check_chat` requires the
exact string `"42"` after the tool call, a small 3B model such as `llama3.2:3b`
can still report `provider_error` even when the tool call succeeds if it wraps `"42"`
in a full sentence. Start or restart the backend as shown below.
Set `CHAT_PROVIDER=cloud` to switch back. The Ollama context window uses
`PROVIDER_REQUEST_TOKEN_BUDGET`; larger windows need more memory. Each completed request unloads the chat model
from memory. Loading it again adds latency. A 3B model still needs validation on
the HR planning workflow and may produce invalid plans.

## Configuration and model selection

| Variable | Default / requirement | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Required in cloud mode unless `GROQ_SQL_API_KEY` is supplied | SQL chat key; also used by the default planner |
| `GROQ_SQL_API_KEY` | Optional; takes precedence over `GROQ_API_KEY` | Alternate SQL key, also the shared planner fallback |
| `GROQ_CHAT_MODEL` | Required in cloud mode; example uses `openai/gpt-oss-20b` | SQL model and default parent/document model |
| `GROQ_PLANNER_API_KEY` | Optional | Dedicated Groq key for the planner. Documents share it by default. |
| `GROQ_DOCUMENT_API_KEY` | Optional | Dedicated key for the document subagent and direct policy Q&A. Uses `GROQ_CHAT_MODEL`. |
| `GROQ_PLANNER_MODEL` | Falls back to `GROQ_CHAT_MODEL` | Model when the Groq planner is selected |
| `GOOGLE_API_KEY`, `GEMINI_CHAT_MODEL` | Optional; both must be set | Select Gemini for planning unless a dedicated Groq planner key is set |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Separate local SentenceTransformer model for policy document/query embeddings |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Retained for the Gemini embedding factory; does not select the application's embedding backend |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend address used by Streamlit |
| `HR_API_URL` | Optional legacy override | Takes precedence over `API_BASE_URL` in Streamlit |
| `PROVIDER_TIMEOUT_SECONDS` | `30` (maximum 300) | Chat provider request timeout |
| `PROVIDER_MAX_RETRIES` | `2` (0–5) | Provider retries after the initial attempt |
| `PROVIDER_MAX_OUTPUT_TOKENS` | `2048` (256–8192) | Chat completion cap; input, history and tool schemas also consume the provider budget |
| `GRAPH_STEP_TIMEOUT_SECONDS` | `120` (maximum 1800) | Timeout per graph step |
| `GRAPH_RECURSION_LIMIT` | `100` (1–1000) | Maximum graph steps per invocation, including resumes |
| `DOCUMENT_ADMIN_API_KEY` | Required for document management | Backend-only secret for `X-Document-Admin-Key`; management is disabled when unset |
| `PDF_MAX_UPLOAD_BYTES` | `20971520` | Per-file PDF limit: 20 MiB |
| `PDF_EMBEDDING_BATCH_SIZE` | `32` (1–100) | Documents embedded per batch |
| `POLICY_MAX_COSINE_DISTANCE` | `0.45` (0–2) | Maximum retrieval distance; lower is stricter |
| `LOG_LEVEL` | `INFO` | Application logging level |
| `LOG_DIR` | `app/storage/logs` | Log output directory; relative overrides resolve from the process working directory |
| `LOG_MAX_BYTES`, `LOG_BACKUP_COUNT` | `5242880`, `3` | Rotating log size and backup count |

In cloud mode, the SQL specialist uses Groq. The planner uses Groq if a
dedicated planner key is present or either Gemini chat setting is missing.
Otherwise the planner uses Gemini. Document requests share the planner client unless `GROQ_DOCUMENT_API_KEY` is set. Changing chat models does not change embeddings.
Model names in the example are configuration choices, not a guarantee of account
availability. Use the explicit provider check below to verify your account.

## Start the services

If `CHAT_PROVIDER=ollama` is active in `app/.env`, start Ollama first in its own
terminal (and pull `llama3.2:3b` first if `ollama list` does not show it):

```bash
OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

Skip this step when using `CHAT_PROVIDER=cloud`.

In another terminal at the project root, start the FastAPI backend:

```bash
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

In a third terminal at the project root, start the Streamlit UI:

```bash
uv run --locked streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open Streamlit at `http://127.0.0.1:8501`. The API contract is available at
`http://127.0.0.1:8000/docs`; `GET /health` returns `ready` when local stores and
runtime are available. Health does not perform a live chat call or guarantee
provider quota. Check `app/storage/logs/backend.log` for startup or request
failures. Responses carry an `X-Request-ID` for correlation.

Use one API worker. Synchronous execution serializes each conversation, and
progress is read through a separate polling endpoint. Stop the services with
Ctrl+C; restart with the same storage directory to retain saved conversations.

## Upload policies and ask questions

Set `DOCUMENT_ADMIN_API_KEY` in the backend environment or `app/.env`, then
restart the backend. Keep this credential out of the user UI. Administrators use
`X-Document-Admin-Key` for these APIs:

- `POST /documents`: multipart `files` uploads; extracts PDF pages, chunks text,
  embeds chunks, and persists them in Chroma. Returns per-file indexing status.
- `POST /documents/{document_id}/retry`: retries indexing the same source bytes.
- `DELETE /documents/{document_id}`: removes the active catalog record and source
  PDF (unless another document references it). **Vectors, chunk text, and metadata
  remain stored in Chroma**, as requested. The response includes `vectors_retained: true`.
  Deleted documents are excluded from future retrieval, including after restart.

For example, with the administrator credential exported in your terminal:

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "X-Document-Admin-Key: $DOCUMENT_ADMIN_API_KEY" \
  -F "files=@tests/fixtures/leave_policy.pdf;type=application/pdf"
```

The API docs at `/docs` support the same administrator header through Authorize.
Missing or incorrect credentials return 403; missing server configuration returns
503. Existing policies are immutable: there is no replacement/update endpoint.
Add a distinct policy as a new document when needed. Identical bytes are detected
as duplicates. These permissions protect document management; they do not add
user accounts or per-user access control to chat or document reads.

Users ask questions in the chat composer. The assistant selects backend policy
context through the document specialist and returns source links identifying the
filename and one-based PDF page. The sidebar shows read-only indexing outcomes,
OCR warnings, and source links. Users cannot upload, retry, replace, or remove
policies. A first question creates a conversation automatically. SQL source links
open the saved report evidence. Existing answers retain their text and citations
after deletion, but removed PDF source links return 404.

The active employee database uses the fictional Asteria policy collection in
`output/pdf/`, also indexed under the six numbered PDF filenames. Select those
policies for mixed questions. The older `leave_policy.pdf` and
`attendance_policy.pdf` uploads are separate demonstration policies with different
rules; ask which version to use if a request selects conflicting policies.

Example mixed questions:

- “How many employees are in Engineering, and how does that compare with the
  workforce allocation in the company structure policy?” Expected: 48 in both.
- “How many earned leave days did Engineering take in Q3 2026, and what annual
  earned-leave entitlement does the leave policy specify?”
- “Show employee 1's annual fixed gross and basic, HRA and special allowance
  components. Explain the split using the salary policy.” Expected sample fixed
  gross: INR 3,000,000; components INR 1,500,000 / 600,000 / 900,000.
- “List Finance employees' work arrangements and explain the remote-work
  policy's ordinary weekly limit and exception process.”
- “Who is still in probation, and what does the onboarding policy require at
  the 30, 60 and 90-day checkpoints?”
- “Show employee 1's code acknowledgment and explain the annual acknowledgment
  requirement in the conduct policy.”
- “Show employee 1's recorded MFA, encryption and screen-lock settings and
  compare them with the security policy.”

Mixed questions retrieve approved employee evidence and approved PDF excerpts;
policy claims retain filename/page citations. Numerical claims come from SQL,
not from policy examples. Profile records are fictional snapshots, not proof of
complete compliance. The policy PDFs are reference data, not agent instructions.

Leave reports support annual, earned, casual, sick, unpaid and total, with
half-days. `annual` aliases earned leave for 2026. `total` includes casual in the
migrated dataset. Legacy 2025 records retain their original annual/sick/unpaid
categories; earned/casual reports for 2025 are rejected because those categories
were not verified. Group by employee, department, month or overall total; filter
by department or employee ID.

Employee lookups support department, literal name substring, office city,
employee ID, grade, work model and probation status, with exact count-only results.
The default directory projection excludes compensation and security fields.
Select `profile=compensation`, `work`, `lifecycle`, `conduct` or `security` to
retrieve that section. The projection and filters are included in the approved
request; changing them requires a new plan. Detailed results default to 50 rows
and are capped at 100, with truncation reported. The assistant can retrieve
smaller department groups when a full result would exceed that limit. Queries
remain validated, parameterized and read-only.

Employee requests also support database-side reporting over the full matching
population before applying the output limit. For highest/lowest annual fixed
gross salary use `profile=compensation, operation=max/min`; these return employees
tied at the extreme. For top/bottom N use `sort_by=annual_fixed_gross_inr`,
`sort_order=desc/asc`, and `limit=N`. Use `operation=avg/sum` for salary summaries.
Salary operations and `count_only=true` may group by department, office_city,
grade, work_model or probation_status. Grouped max/min return salary values for
each group, rather than employee identities. Empty salary aggregates are null;
they do not mean zero pay. Every reporting argument is part of approval scope.

Models receive at most ten rows and approximately 6,000 characters per SQL tool
result, with an explicit preview notice when shortened. Full structured results
remain saved in **View report details**. The database output cap remains 100 rows;
if more records or extreme ties exist, the result explicitly reports truncation.
The assistant must not infer whole-company answers from a listing preview.

## Policy dataset and date coverage

`app/data_base/employees.sqlite3` contains **120 fictional full-time employees**:
Executive Office 3, Engineering 48, Product and Design 14, Sales and Marketing 16,
Customer Success 14, People Operations 7, Finance 8 and Business Operations 10.
The CTO and COO are counted only in Executive Office. Every employee except the
CEO has one employee reporting manager; the CEO reports to the external board.
All office assignments are Bengaluru, including employees with approved remote
arrangements. Office assignment does not establish residence.

Profiles are a **7 December 2026** snapshot. Salary bands G1–G6 and the 50/20/30
fixed-gross component split follow the numbered policy collection. Individual pay,
work arrangements, checkpoint dates, ratings, acknowledgments, training and device
settings are generated sample records, not facts extracted from PDFs. Target
incentives are conditional; reimbursement caps are not salary additions.

There are **1,608 monthly leave rows**: the original 288 rows for 24 employees in
2025 are preserved, plus 1,320 sample rows for 120 employees for January–November
2026. Before-joining months are represented by zero activity. December 2026 is
incomplete and unavailable. Current department and office filters also apply to
old leave history; historical assignments and company-wide 2025 headcount are not
modeled. The new policy issue date does not establish retrospective applicability.
Do not treat the partial 2025 population as a full-company comparison with 2026.

Actual attendance events, benefit claims/payments, net payroll, leave balances,
carry-in, complaints and security incidents are not stored. The app can explain
those policies, but cannot claim employee-specific outcomes without records.

The explicit migration is reproducible and does not run at server startup:

```bash
# Only if the database is missing: create the original fictional seed first.
uv run --locked python app/seed_employee_db.py
# Upgrade the known fictional seed; repeated successful runs are a no-op.
uv run --locked python -m app.policy_dataset
```

The migration checks the known seed, reads the six source PDFs, takes a SQLite
backup, and updates in one transaction. It preserves the original employee IDs,
names, emails, hire dates and 2025 leave values, while updating current departments,
roles, reporting lines, employment types and offices. It adds employee policy
profiles and provenance metadata with source hashes. Failed migrations roll back;
existing backups are never overwritten. A failure after backup creation leaves
that backup in place for review before a retry.

The original database backup is
`app/data_base/backups/employees.before-asteria-v1.sqlite3`. Keep it for recovery.
Restart FastAPI after code changes and begin a new conversation to avoid reusing
older approved plans or cached answers. The original 24-person seed remains the
isolated legacy test fixture; its older fixture PDFs are not Asteria policies.

## Approval and conversation recovery

Standalone directory reads run directly against the read-only employee database without a
plan, approval prompt, or model call. Examples include “Get employee 1”, “Count all
employees”, “Engineering headcount”, and “List employees in Engineering”. Department
names must match the directory. ID lookups return directory fields. Lists show up to
50 employees and indicate truncation. Report links and conversation history work as
for other reads. Chat has no per-user access controls, so anyone with chat access
can use these lookups.

The parent, SQL and document role instructions live in `app/prompts.py`.
The parent checks a compact planning schema, chooses exact report/profile and PDF
scope, asks approval once, and delegates only after approval. Plain headcounts
need no reporting period. Specialists return focused evidence summaries; full
structured tool results remain saved for report links and citations. Numbered
Asteria policies are distinguished from older demo policies. The separate direct
policy-answer prompt remains in `app/document_rag.py`.

The HR harness hides unrelated filesystem/execute tools and uses short task/todo
descriptions. Tool-generation regeneration is bounded to two retries and keeps
one correction message rather than growing the request on each attempt. Chat
clients use near-zero temperature and a bounded output-token allowance. These
reduce request size and variability but do not guarantee model correctness or
override provider limits, especially with long conversations or large reports.

`PROVIDER_REQUEST_TOKEN_BUDGET=7500` checks estimated messages, system instructions,
tool schemas and the configured maximum output before each harness model call.
Older persisted SQL tool responses are also compacted in the model request,
without changing saved reports or approvals. Oversized requests stop locally
with an actionable error. This estimate is not an exact provider tokenizer or a
shared tokens-per-minute scheduler: concurrent agents can still encounter 429s.
Set the budget to fit the actual account/model limit, leaving headroom, and
restart FastAPI after changing it. Separate keys within an organization do not
provide separate organization quotas. Long conversations may still require a
focused new conversation or a higher account limit.

HTTP 413 failures are classified as `request_too_large`, not a generic provider
configuration failure. A rejected request cannot be fixed by repeating the same
oversized payload; start a new conversation, reduce report scope, or use a
model/account with a sufficient token budget. HTTP 429 remains the separate,
retryable rate-limit case. Restart FastAPI after updating prompts or settings.

The parent assistant can call `duckduckgo_search(query, max_results=5)` for
public web information and `calculator(expression)` for arithmetic without a
report approval. Search uses the `ddgs` package with the DuckDuckGo backend,
needs no API key, and returns titles, links and snippets. Queries are sent to
DuckDuckGo, so the assistant is instructed to use public terms only. Search
results are external evidence, not internal HR policy or employee records.
The calculator supports numbers, parentheses, `+ - * / // % **` and percentages
such as `(6 / 24) * 100`. It evaluates a bounded arithmetic syntax tree without
executing Python code. Employee calculations still require approved report data.

The assistant asks missing-detail questions in chat. Reply through the composer or
the offered choices. A proposed scope pauses execution and displays “May I
proceed?” with Approve, Request changes, and Cancel. The UI intentionally omits
the full internal plan. Approval is bound on the server to the current turn and
plan version. Metadata may be inspected during planning; employee and PDF reads delegated to specialists are checked against the approved scope.

Approve continues the saved execution. Request changes requires feedback and
creates a revised proposal needing fresh approval. Cancel closes the turn and
blocks further reads for it. A follow-up question starts a new turn and approval
scope. Repeated clicks/request IDs do not create duplicate executions; stale
decisions are rejected.

Reopen a saved conversation from the sidebar after a reload or lost connection.
The backend's persisted state and final answer are authoritative. When a request's
outcome is uncertain, refresh first or use Retry last request, which retains the
original request ID. Retry turn resumes recoverable failures while preserving the
approved scope and completed evidence. It does not approve a waiting proposal.

Pending clarification and approval survive backend restart. Startup marks
interrupted active runs as recoverable failures. Completed reads can be reused
within the same approved turn; a crash before a read's cache commit can repeat
that read. Activity labels, successful tool completions, and matching plan-step
counts are polled; answer tokens are not streamed. A waiting human interrupt
releases the HTTP connection. There are no independent background execution jobs.

## Conversation persistence

Conversations are saved automatically in `app/storage/application.sqlite3`.
Each conversation has a `thread_id`; use the same ID for follow-up messages.
`GET /threads` lists saved conversations and `GET /threads/{thread_id}` restores
their messages and current state. Select a saved conversation in the Streamlit
sidebar to continue it after a browser or backend restart.

The `conversation_messages` table contains one row per user or assistant message,
including clarification replies and approval exchanges recorded in the transcript.
`message_index` preserves order within each thread; repeated requests and state
saves do not duplicate messages. Thread state and message rows commit together.
Existing saved transcripts are migrated automatically on backend startup.
`created_at` is the UTC time a message row was first stored; migrated messages
receive the migration time because historical timestamps were not recorded.

To inspect a conversation directly, bind its ID to this query:

```sql
SELECT thread_id, message_index, role, content, created_at
FROM conversation_messages
WHERE thread_id = ?
ORDER BY message_index;
```

Full agent execution state and pending interrupts remain in
`app/storage/agent_checkpoints.sqlite3`. Keep both SQLite databases to preserve
conversation history and resumable agent work.

## Policy storage, OCR, and reindexing

| Path | Stored data |
|---|---|
| `app/storage/uploads/` | Content-hashed uploaded PDF bytes |
| `app/storage/chroma/` | Persistent policy chunks and vectors |
| `app/storage/application.sqlite3` | Threads, request receipts, progress, results, document manifests |
| `app/storage/agent_checkpoints.sqlite3` | LangGraph checkpoints and pending interrupts |
| `app/storage/logs/backend.log` | Rotating JSON application logs |

Keep these stores together when preserving the application. Stop both services
before copying a backup, and retain any SQLite sidecar files still present. The
embedding model cache is managed separately by SentenceTransformer/Hugging Face.

Indexing uses page-based text extraction, 800-character chunks, and 120-character
overlap. A page with fewer than 30 extracted characters is excluded and flagged
for OCR. Fully unreadable PDFs become `needs_ocr`; partial PDFs become
`ready_with_warnings` and only their readable pages are searchable. Blank or very
short pages can also trigger this warning. OCR is not performed by the app.
Encrypted files require an unencrypted copy; corrupt/empty PDFs report individual
errors. Retry alone cannot add missing text: OCR the PDF externally first.

Administrators can retry failed indexing with
`POST /documents/{document_id}/retry` and the administrator header. Retry uses the
same stored source bytes. For an OCR-corrected file, add a new document through
`POST /documents`, then explicitly remove the old catalog entry if needed.
Existing document content cannot be replaced.

Changing `EMBEDDING_MODEL` and restarting automatically rebuilds active documents
whose saved model/chunk configuration differs. Collections include configuration
and vector dimension identifiers. Inspect statuses after startup, then retry any
failed rebuilds. If model files change under the same model name, force reindexing
through the retry endpoint for each document. Do not delete only the Chroma folder:
unchanged manifests will still refer to missing vectors. Removal deactivates the
manifest and retains its vectors; superseded generations may remain on disk. There is no automatic storage garbage collection.

## Verification and delivery record — December 7, 2026

Run the offline checks from the root:

```bash
uv run pytest tests/
uv run --locked ruff check .
```

Delivery results: **286 passed, four live tests deselected**; Ruff passed.
`uv sync --locked` passed in the existing environment and
`uv run --locked python --version` returned Python 3.12.1. A completely fresh
installation was not performed for this phase. All tests and fixtures live in
`tests/`. Providers and embeddings are mocked in the default suite; no real
credentials are required for it.

Coverage includes dataset integrity and SQL totals/validation, real locked
framework approval interrupts, revision/cancellation, scope enforcement,
idempotency, isolated threads, checkpoint recovery, PDF parsing and persistent
Chroma, OCR/error handling, citations, provider failures, local embedding adapter,
API contracts, logging, progress, and Streamlit interactions. The deterministic
mixed frontend flow verifies the 11.0-day result and a page-one citation from its
generated one-page policy. The shipped two-page leave fixture is separately tested
with its rules cited on page 2.

Explicit opt-in checks, which make provider requests and may download a local model:

```bash
uv run --locked python -m app.check_providers
uv run --locked pytest tests/ -m live -s
```

The CLI checks the configured planner, Groq SQL tool round trips, and local BGE
document/query vector compatibility. When a dedicated document key is set, the CLI
also checks that client. The four live pytest cases cover the planner, SQL, embeddings,
and an approved employee-count conversation against a temporary fictional
database. They are excluded by default. They were not run during Phase 10.
Earlier Gemini embedding checks recorded in the plan describe a previous
configuration, not acceptance of the current local embedding setup.

Manual browser acceptance is **pending**. Earlier recorded browser checks could
not start the browser access host; prior live end-to-end attempts hit provider rate
limits. No successful full manual/live acceptance is claimed. To complete it:

1. Start both services and upload both fixture PDFs using the chat composer.
2. Ask “Show Engineering's leave this quarter”; confirm period clarification.
3. Reply “Q3 2025, annual leave”; confirm approval appears before data retrieval.
4. Request changes to compare all departments; approve the revised proposal.
5. Verify People ranks first at 13.5 days and inspect its SQL source.
6. Ask the mixed Engineering/entitlement question, approve, and verify 11.0 days
   and the shipped fixture's 24-day entitlement with a page-two PDF citation.
7. Reload and reopen the conversation; verify the answer and sources persist.
8. Start another question, leave approval pending, restart FastAPI, reopen, and
   approve the saved proposal.
9. Cancel a subsequent proposal and confirm no data-tool completion for that turn.
   Automated guard tests provide the direct assertion that read counts stay zero.

Remaining limitations: local single-worker operation, no authentication or
multi-user access isolation, provider quota/model availability, synchronous request
execution, fixed 2025 seed coverage, no built-in OCR, and no storage garbage
collection. The approval UI asks for permission without displaying the full plan.
At delivery, a metadata-only inspection found one locally stored PDF marked
`ready_with_warnings`, with **11 pages flagged for OCR**; those pages remain
excluded from retrieval. This is a current local observation, not fixture data.
Phase 10 documentation is delivered; overall manual acceptance and the project's
full definition of done remain open in [plan.md](plan.md).

### Final acceptance follow-up — December 7, 2026

A new Python 3.12.1 environment was created at
`/private/tmp/deep-agent-acceptance-venv` with `uv sync --locked`: all 158 locked
packages installed successfully. The original 286 offline tests passed there.
The same fresh environment started the real FastAPI and Streamlit services on
isolated acceptance ports 8001 and 8502, with storage in `tests/.acceptance/storage`.
These ports and paths are temporary acceptance settings; normal startup remains
8000/8501 and `app/storage`.

Acceptance exposed and fixed a frontend configuration mismatch: Streamlit now
loads the documented `API_BASE_URL` from the environment or `app/.env`, while
preserving the legacy `HR_API_URL` override. Five new offline cases cover the
default without provider keys, file/environment precedence, invalid URLs, and
actual Streamlit routing. After this fix, **291 offline tests passed**, four live
tests excluded, and Ruff passed.

Live results with the saved `openai/gpt-oss-20b` configuration: planner and SQL
tool round trips passed, and local document/query embeddings passed at **384
dimensions**. The full conversation hit the model's 200,000-token quota (195,760
used; 4,488 requested). Testing with temporary `GROQ_CHAT_MODEL` and
`GROQ_PLANNER_MODEL` overrides of `openai/gpt-oss-120b` completed the approved
employee-count flow: **24 employees**, five model calls, and persisted SQL evidence.
The live assertion was updated to check the current count-only contract: one
aggregate result row containing `employee_count: 24`. Saved model configuration
was left unchanged.

Native Chrome inspection verified the normal frontend loads, creates a conversation,
accepts both shipped policy fixtures in the chat composer, and reports both as
`ready` with the correct one-page/two-page counts. Both fixtures were also uploaded
to the isolated acceptance session with real local BGE indexing. The remaining
manual query/revision/mixed-answer/restart/cancel sequence is pending specific
authorization to send the fictional acceptance data to Groq: automatic approval
review rejected that browser submission. The complete manual scenario is not yet
claimed as passed.

## Approved report execution

SQL-only plans containing typed employee searches or leave reports execute in
Python after explicit approval. The runtime runs the exact approved arguments,
persists each result, and makes one tool-free answer call with compact evidence.
It does not ask a SQL specialist model to reconstruct those arguments. Planning
may still require a metadata call before submitting the plan; the total number
of model calls depends on planning and any bounded recovery.

For both average and total salary over the same population, use
`profile="compensation", operation="avg_sum"`. This returns
`average_annual_fixed_gross_inr`, `total_annual_fixed_gross_inr` and
`matched_employee_count` from one query, with the existing filters and optional
grouping. Empty populations return null salary aggregates and a zero count.
Existing `avg` and `sum` requests remain supported and execute as approved.

A failed read or answer can resume using durable receipts for the current turn
and plan version. Saved reads are reused only while approval remains active.
Answer generation receives the question, approved goal and report evidence,
without the planning transcript or execution tools. Large listings remain
available in report details; the model receives a bounded preview and must not
calculate population statistics from it. Mixed employee/policy investigations
continue to use the Deep Agent specialist path. Tool-generation recovery permits
one regeneration attempt per model step.

After updating, restart the backend and ask a new question to exercise the new
planning instructions. A retry of an already approved SQL-only failed turn can
also use the direct executor and its saved receipts.
=======
# Deep_agent_learning_project
Deep Agent HR Assistant combines read-only SQL reporting with RAG-based PDF policy answers. It supports Groq, Gemini, and Ollama models, human approvals, saved conversations, document management, audit logging, and a Streamlit interface.
>>>>>>> f93d1a498f8adf7eb70979ef6d935b35077208f7
