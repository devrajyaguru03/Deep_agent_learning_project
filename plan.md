# Deep Agent HR chatbot development plan

Build a working HR assistant using LangChain Deep Agents, FastAPI, Streamlit, SQLite, Chroma, Gemini, Groq, and uv. This document covers implementation, testing, recovery, and completion criteria.

All unchecked items represent planned work. The existing seed dataset is the starting asset. Completion of this document does not indicate completion of the application.

## 1. Scope and implementation decisions

| Area | Decision |
|---|---|
| Agent framework | LangChain `deepagents` with one parent and two named specialist subagents |
| Parent | Gemini chat model for planning, clarification, delegation, and synthesis |
| SQL Agent | Groq chat model with typed SQLite reporting tools |
| Document Agent | Gemini chat model with PDF retrieval tools |
| Structured data | Existing `app/data_base/employees.sqlite3` |
| Document storage | Chroma with local persistence |
| Embeddings | Gemini text embeddings, configured independently from chat models |
| Backend | FastAPI |
| Frontend | Streamlit with Chat, Plan & Approval, and Documents tabs |
| Human input | Persistent clarification and plan approval interrupts |
| Python and dependencies | uv, Python 3.12, `pyproject.toml`, and `uv.lock` |
| Initial runtime | One local FastAPI worker and one Streamlit process |
| Initial report operations | Read employee and leave information, calculate totals, trends, and comparisons |

Chroma is the chosen vector store. FAISS can be evaluated after this project meets its acceptance criteria. Changes to employee data, payroll operations, and leave application workflows require a separate scope decision.

The seed requirement was interpreted as at least 20 employee records with 10 employee columns. The existing dataset contains 24 fictional employees and 288 monthly leave records for January through December 2025.

## 2. Expected user experience

1. Open Streamlit and create or reopen a conversation.
2. Upload one or more PDF policies in Documents and wait for their indexing status.
3. Ask a question through Chat.
4. If a required detail is missing, answer a question in Plan & Approval.
5. Review the proposed data sources, period, metrics, and execution steps.
6. Choose Approve, Request changes, or Cancel.
7. After approval, see progress while the parent delegates to the relevant specialists.
8. Receive an answer with the SQL report scope and PDF citations where applicable.
9. Ask a follow-up question and approve its new scope when it requires more data access.

Example SQL question — “Which department took the most annual leave in Q3 2025?”

Example document question — “What is the carry-forward rule in the uploaded leave policy?”

Example mixed question — “How many annual leave days did Engineering take in Q3 2025, and what annual entitlement does the policy specify?”

## 3. Architecture

```mermaid
flowchart TD
    UI[Streamlit tabs] --> API[FastAPI routes]
    API --> R[Thread and turn runtime]
    R --> P[Parent Deep Agent]
    P --> H[Clarification and plan approval]
    H --> C[Persistent checkpoint]
    P --> G[Approval enforcement]
    G --> S[SQL Agent]
    G --> D[Document Agent]
    S --> SQL[Read-only SQLite tools]
    SQL --> DB[Employee SQLite dataset]
    D --> RET[PDF retrieval tool]
    RET --> CH[Persistent Chroma collection]
    API --> ING[PDF ingestion]
    ING --> E[Gemini embeddings]
    E --> CH
    R --> META[Application metadata SQLite]
```

LangGraph checkpointing supports the Deep Agents runtime. Construct the agents with `create_deep_agent` and use the framework's subagent mechanisms. Keep execution state, application metadata, and employee data in separate files with distinct responsibilities.

## 4. Proposed project layout

```text
Deep_agent/
  plan.md
  pyproject.toml
  uv.lock
  .python-version
  .gitignore
  README.md
  app/
    __init__.py
    .env
    .env.example
    main.py
    settings.py
    schemas.py
    runtime.py
    approval.py
    metadata.py
    agents.py
    sql_tools.py
    documents.py
    vector_store.py
    streamlit_app.py
    seed_employee_db.py
    data_base/
      employees.sqlite3
    storage/
      uploads/
      chroma/
      agent_checkpoints.sqlite3
      application.sqlite3
  tests/
    conftest.py
    test_dataset.py
    test_sql_tools.py
    test_approval.py
    test_documents.py
    test_api.py
    test_end_to_end.py
    fixtures/
      leave_policy.pdf
      attendance_policy.pdf
```

Create modules as the corresponding phase needs them. The fixture policies must contain explicitly fictional rules with known answers and page locations so retrieval tests can make concrete assertions.

## 5. Phase 1 — Set up uv and configuration

### Tasks

- [x] Initialize the project from the Deep_agent root.
- [x] Pin Python 3.12 and set `requires-python = ">=3.12,<3.13"` in `pyproject.toml`.
- [x] Add runtime dependencies and development tools.
- [x] Generate and retain `uv.lock`.
- [x] Configure `.gitignore` for `.venv/`, `.uv-cache/`, `.pytest_cache/`, `__pycache__/`, `app/.env`, and `app/storage/`.
- [x] Create `app/__init__.py` so module startup commands work consistently.
- [x] Implement settings with Pydantic Settings and an explicit path to `app/.env`.
- [x] Resolve data paths from the application directory, independent of the shell working directory.
- [x] Create `.env.example` with empty credentials and documented model settings.

From the project root, run the locked setup and configuration check. For a new checkout, copy `app/.env.example` to `app/.env` and fill in the API keys first.

```bash
uv sync --locked
uv run --locked python --version
uv run --locked python -m app.settings
uv run --locked python -m app.check_providers
```

The live check sends synthetic text to the providers. On December 4, 2026, both account catalogs listed the selected models, both chat models completed a typed tool call and consumed its result, and the embedding client returned 3,072-dimensional vectors for two documents and one query.

| Environment variable | Verified model | Use |
|---|---|---|
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Parent and document agent chat with function calling |
| `GROQ_CHAT_MODEL` | `openai/gpt-oss-20b` | SQL specialist chat with local tool calling |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Chroma policy retrieval using the locked Gemini integration's document and query task types |

If uv cannot write to its default cache, use a workspace cache.

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
```

### Acceptance criteria

- [x] `uv sync --locked` installs the locked environment successfully.
- [x] All application imports succeed on Python 3.12.
- [x] Missing configuration produces a clear startup error identifying the variable.
- [x] Configuration and provider-check output exclude credential values. Verify HTTP error responses when the API is implemented in Phase 7.
- [x] A fresh environment can be recreated from `pyproject.toml` and `uv.lock`.

## 6. Phase 2 — Verify and expose the SQLite dataset

The seed script and dataset already exist. Preserve the seed script's protection against overwriting an existing dataset.

### Data contract

`employee_info` contains `employee_id`, `first_name`, `last_name`, `work_email`, `department`, `job_title`, `hire_date`, `office_city`, `employment_type`, and `manager_id`.

`employee_leave_monthly` contains `employee_id`, `month`, `annual_leave_days`, `sick_leave_days`, and `unpaid_leave_days`. Its primary key is `(employee_id, month)`. Leave amounts use days and can include half-days.

### Tasks

- [x] Verify exactly two business tables, 24 employees, and 288 leave records.
- [x] Verify every employee has 12 unique monthly records.
- [x] Verify SQLite integrity and foreign keys.
- [x] Build `get_employee_schema()` with fields, join rules, units, and dataset date coverage.
- [x] Build `run_leave_report()` using validated arguments and parameterized SQL.
- [x] Build `find_employees()` for employee details using validated department, name, city, or employee ID filters.
- [x] Support annual, sick, unpaid, and total leave metrics.
- [x] Support report grouping by employee, department, month, and an overall total.
- [x] Support a single employee or department filter when requested.
- [x] Use fixed mappings for selectable fields, grouping expressions, and sorting.
- [x] Open report connections in read-only mode and close them after use.
- [x] Limit detailed result rows and indicate truncation in the response.
- [x] Validate periods against the dataset's actual coverage.

### Tool response contract

Return `columns`, `rows`, `filters`, `units`, `row_count`, and `truncated`. Keep numeric values numeric until display. Include the covered period so the final answer can explain its scope.

### Acceptance criteria

- [x] Engineering's annual leave total for July–September 2025 is 11.0 days.
- [x] People ranks first for Q3 annual leave with 13.5 days.
- [x] An annual report and its monthly breakdown produce matching totals.
- [x] Half-days remain accurate.
- [x] Invalid dates, unknown departments, and unsupported grouping fields return actionable validation errors.
- [x] A request for 2026 identifies the available period and triggers clarification.
- [x] An empty valid result is distinguished from unavailable date coverage.
- [x] Report tools cannot change the employee database.

### Implementation and verification

Implemented in `app/sql_tools.py` with typed Pydantic request models and plain Python functions for later agent registration. Report periods are inclusive `YYYY-MM` months. `row_count` counts returned rows; `truncated` indicates additional matches beyond the requested limit (default 50, maximum 100). Reports use `leave_days` as the numeric metric column, with a `units` mapping. Employee searches combine filters with AND, match literal name substrings, and return employee-ID order.

Out-of-coverage requests raise `CoverageClarificationRequired` with `code="needs_clarification"`, the requested period, and the actual available period. The persistent clarification UI/runtime will consume this signal in Phase 4. Unknown departments/cities and invalid inputs produce validation errors; valid employee/name searches with no matches return empty rows. An overall sum over no matches returns 0.0 days.

Verification: `uv run pytest tests/` passed **73 tests**, and `uv run --locked ruff check .` passed. Tests verify the existing database as well as temporary seeded databases, Q3 totals, every metric/grouping, monthly reconciliation, fractional values, filter validation, literal SQL parameters, bounded results, actual coverage, read-only connections, connection cleanup, and seed overwrite protection. No live services or credentials are required.

## 7. Phase 3 — Verify Gemini and Groq integration

### Tasks

- [x] Create provider model instances in `agents.py` using settings.
- [x] Test Gemini with one small typed tool call and its tool result.
- [x] Test Groq with the same tool-call round trip.
- [x] Test embedding a sample passage and query with the configured Gemini embedding model.
- [x] Record the returned embedding dimensions.
- [x] Set request timeouts, bounded retries for transient failures, and clear error messages for invalid keys or unavailable models.
- [x] Keep model instances and configuration initialization in backend startup.

### Acceptance criteria

- [x] Both chat providers complete a tool call and consume its result.
- [x] Embedding document and query calls succeed with compatible dimensions.
- [x] A provider failure appears as a recoverable error in thread state.
- [x] Retrying after an error preserves the approved scope and completed results.

### Implementation and verification

Provider factories in `app/agents.py` now share configurable request timeouts (default 30 seconds) and bounded retries (default two retries after the initial attempt). Gemini uses an attempt count of three for this setting; Groq uses a retry count of two. The locked Gemini embedding integration does not forward its `request_options` field, so `BoundedGeminiEmbeddings` attaches timeout and retry options to each shared embedding request config, covering synchronous and asynchronous document/query calls.

`app/main.py` initializes settings and the provider bundle during FastAPI lifespan, with no client creation or credential loading at module import. Thread and document endpoints remain scheduled for later phases. `app/provider_runtime.py` provides JSON-compatible failure updates with safe error codes, corrective messages, and retryability. Its provider-step helper preserves the supplied approved scope and completed results, reuses completed steps, and lets application errors and LangGraph interrupts propagate. Phase 4 will persist this state and enforce approval; callers must bind step IDs to the same immutable turn and plan version.

On December 4, 2026, `uv run --locked python -m app.check_providers` passed both live typed tool-call round trips and Gemini document/query embedding checks at **3,072 dimensions**, using only synthetic input. No credentials or raw provider errors are included in check output.

Verification: `uv run pytest tests/` passed **114 offline tests**; `uv run --locked ruff check .` passed. Provider coverage includes actual SDK tool round trips over mocked HTTP, typed tool schemas, malformed tool responses, embedding task types/dimensions, bounded embedding retries, invalid keys/models, timeouts, safe startup, recovery with preserved scope/results, and propagation of real LangGraph interrupts. External services are mocked in the default suite.

Three credential-dependent smoke tests are explicitly marked `live` and excluded by default. Run them separately using configured credentials:

```bash
uv run --locked pytest tests/ -m live -s
```

The `-s` option displays the measured embedding dimensions. To use a workspace-local uv cache, prefix commands with `UV_CACHE_DIR="$PWD/.uv-cache"`.

## 8. Phase 4 — Implement persistent threads and approval

### State contract

Persist at least `thread_id`, `turn_id`, `run_id`, `status`, conversation messages, plan version, plan scope, pending interrupt, approval decision, progress, result references, and any error.

Use statuses `planning`, `needs_clarification`, `awaiting_approval`, `running`, `completed`, `cancelled`, and `failed`.

Create the checkpoint connection during FastAPI lifespan and close it on shutdown. For the initial synchronous implementation, run synchronous graph calls through synchronous FastAPI route functions. Maintain one local API worker and serialize execution per thread.

### Plan contract

Each plan contains a server-assigned identifier and version, a concise goal, ordered steps, selected specialists, SQL filters, document IDs, and expected output. Metadata inspection may expose table structure and uploaded document names during planning. Access to employee rows and PDF contents requires approval.

### Tasks

- [x] Implement `ask_clarification()` using a JSON-serializable `interrupt()` payload.
- [x] Implement `submit_plan()` and configure its approval through `interrupt_on`.
- [x] Validate proposed plans using Pydantic schemas before presenting them.
- [x] Store the pending proposal and interrupt identifiers durably.
- [x] Resume the same thread with the correct `Command(resume=...)` payload for that interrupt type.
- [x] Enforce approval before delegation and inside data tools.
- [x] Obtain approved scope from runtime context or persisted server state, independent of model-supplied approval flags.
- [x] Bind approvals to a turn and plan version.
- [x] Validate that SQL arguments and PDF document IDs fit the approved plan.
- [x] Treat revised scope as a new proposal requiring review.
- [x] Implement Approve, Request changes, and Cancel server behavior.
- [x] Implement duplicate request handling using client request IDs.
- [x] Reject stale or already resolved decisions with `409 Conflict`.
- [x] Ensure cancellation prevents further data tool calls, including after resume or retry.

For approval middleware, submit decisions in the order of pending `action_requests`. For a custom clarification interrupt, resume with the clarification payload it expects. Normalize both forms to the API's pending-action schema.

LangGraph can re-execute code before an interrupt on resume. Keep work before the interrupt repeatable and place side effects after the appropriate decision. Do not swallow the framework's interrupt exception in broad exception handlers.

### Acceptance criteria

- [x] Before approval, data-tool invocation count stays at zero.
- [x] Approving a plan executes only its authorized scope.
- [x] Rejection with feedback generates an updated proposal.
- [x] Cancellation closes the turn and blocks further data access for it.
- [x] A new question receives a new turn ID and approval state.
- [x] Backend restart preserves pending clarification and approval.
- [x] Double-clicking Approve produces a single execution.
- [x] Two different threads do not share plans, decisions, or results.

### Implementation and verification

Implemented typed plan/request contracts in `app/schemas.py`, separate application metadata and request receipts in `app/metadata.py`, guarded specialist/data entry points in `app/approval.py`, and a SQLite-checkpointed synchronous LangGraph runtime in `app/runtime.py`. FastAPI lifespan opens/closes the runtime connections; synchronous thread, turn, proposal, clarification, and decision routes serialize work per thread. Run one local API worker.

Clarifications use `interrupt()` with JSON payloads. Plan submission runs through `HumanInTheLoopMiddleware(interrupt_on={"submit_plan": ...})`; decisions resume the saved interrupt ID with ordered middleware decisions or a clarification answer. Plans receive server-owned IDs and versions. Request changes returns the turn to planning with feedback; the next submitted proposal receives a new version and requires fresh approval. Phase 5 will connect the parent planner and specialist agents to these runtime interfaces.

`ApprovedTools` obtains approval from persisted server state, checks the current turn/version and active status, and permits only normalized SQL request arguments explicitly listed in the plan or approved document IDs. Exact SQL argument matching deliberately requires another proposal for any scope change. Existing Phase 2 SQL functions remain internal data primitives; agents must receive only guarded tools. Document retrieval accepts an injected implementation until Phase 6. Provider-step results are checkpointed and reused; cancellation blocks subsequent delegation, data calls, and retries. Unavailable SQL coverage revokes approval and creates a persistent clarification.

Duplicate client request IDs return the original response; reused IDs with different arguments and stale/resolved decisions return 409. Cancellation of a turn without a pending interrupt uses an empty `interrupt_id` and the current turn/version. Execution and cancellation serialize on the same thread lock, so cancellation takes effect after any already-running synchronous call returns. This local implementation does not provide distributed locking or transactional exactly-once guarantees for future external side effects; report operations are read-only.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **131 offline tests**, with three live smoke tests excluded. Added tests cover real middleware and clarification interrupts, restart recovery, approval before data access, SQL/document scope checks, new turns, revised proposals, stale decisions, concurrent duplicate approval/step requests, cross-thread isolation, provider retry, cancellation after failure, unavailable coverage, exception propagation, and synchronous HTTP route validation. `uv run ruff check .` also passed. No live services or credentials are required by the default suite.

## 9. Phase 5 — Assemble the Deep Agents

### Parent Deep Agent

- [x] Construct with `create_deep_agent()`.
- [x] Register SQL Agent and Document Agent through the documented subagent mechanism.
- [x] Disable the automatic general-purpose subagent using the installed version's documented harness configuration.
- [x] Use the built-in `write_todos` capability to track concrete user-visible steps.
- [x] Attach clarification and plan submission tools.
- [x] Attach the persistent checkpointer.
- [x] Define delegation descriptions so the parent selects SQL, documents, or both.
- [x] Keep the agent filesystem virtual or confined to its working area.
- [x] Add middleware enforcing the approval state before specialist delegation.

### SQL Agent

- [x] Use Groq and the typed tools from Phase 2.
- [x] Return structured report results with filters and units.
- [x] Handle validation feedback by correcting arguments within the approved scope.

### Document Agent

- [x] Use Gemini and a guarded, injectable retrieval tool; use an explicit unavailable-evidence placeholder until Phase 6.
- [x] Return excerpts and source metadata to the parent.
- [x] Treat retrieved PDF text as source material during synthesis.
- [x] Report when retrieved evidence cannot answer the question.

### Acceptance criteria

- [x] An SQL question invokes the SQL specialist.
- [x] A PDF question invokes the document specialist.
- [x] A mixed question invokes both specialists under the approved plan.
- [x] Specialist output is consumed by the parent to produce the final answer.
- [x] Runtime checks prevent data access if the model skips or misorders planning steps.
- [x] The final answer uses tool results for numerical claims and cited policy claims.

### Implementation and verification

Implemented the parent harness in `app/hr_agent.py` with `create_deep_agent()`, two declarative named subagents (`sql` on Groq and `documents` on Gemini), `TodoListMiddleware` for `write_todos`, and a virtual `StateBackend`. The installed SDK's model-specific `HarnessProfile` disables the automatic general-purpose subagent. Parent tools expose schema metadata, persistent clarification, and typed plan submission. Only specialists receive the guarded data tools.

`ThreadRuntime` now runs the parent automatically when provider clients are supplied by FastAPI startup. The existing `/threads/{thread_id}/turns` and `/decisions` routes drive planning, clarification, approval, revision, delegation, and final synthesis. Server-assigned plan IDs and versions remain separate from model arguments. The Deep Agent has its own durable checkpoint stream in the existing checkpoint database; public messages, plans, structured evidence, and completed todo steps remain in the turn state. Both clarification and approval resume after restart. Delegation middleware rejects premature or unauthorized specialists; data tools independently check the persisted scope. Framework tool workers use a separate data lock while requests retain per-thread serialization.

Completed reads are cached by turn, plan version, tool, and normalized arguments. Safe provider failures preserve approved scope and evidence; `POST /threads/{thread_id}/retry` with `{"client_request_id": "a-new-id"}` resumes the failed graph. Cancellation prevents retry, stale decisions are rejected, and duplicate requests retain their original response. Invalid proposals fail without authorization or data access. Graph execution is bounded to 100 steps. Parent and specialist prompts require numerical claims from tool results and policy claims from cited excerpts, and treat PDF contents as untrusted source material.

At Phase 5 completion, the document specialist accepted an injected retrieval implementation while the default tool returned an explicit unavailable status. Phase 6 below now supplies PDF ingestion, catalog metadata, embeddings, and persistent vector search. Final answer grounding is prompted and covered with scripted models; it is not a general semantic verifier of live model answers.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **142 offline tests**, with three credential-dependent live checks excluded. Eleven new cases exercise the actual locked Deep Agents framework with distinct scripted parent/document and SQL clients: SQL, PDF, and mixed routing (including parallel specialists), evidence consumption and citations, todos, restart at clarification and approval, revision and cancellation, premature delegation, specialist/scope expansion attempts, employee searches, virtual filesystem isolation, malformed/multiple plans, unavailable document evidence, provider recovery with cached reads, and the synchronous FastAPI flow. `UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .` passed. No live provider calls were required.

## 10. Phase 6 — Build PDF ingestion and Chroma retrieval

### Ingestion tasks

- [x] Accept multiple uploaded PDFs and enforce a configurable file size limit.
- [x] Generate server-side file paths and preserve the original filename as metadata.
- [x] Hash PDF content to detect duplicate uploads.
- [x] Extract text page by page using `pypdf`.
- [x] Mark scanned pages with insufficient text as needing OCR and show that status.
- [x] Define whether partially readable PDFs are ready with warnings or excluded until OCR. Show the chosen behavior clearly in Documents.
- [x] Split within page boundaries, starting at roughly 800 characters with 120 characters of overlap.
- [x] Preserve document ID, filename, one-based PDF page number, chunk ID, and content hash.
- [x] Batch Gemini embedding requests and respect provider retry delays.
- [x] Store chunks, embeddings, and metadata in persistent Chroma collections.
- [x] Record model, dimensions, chunk settings, and active index generation in the application manifest.
- [x] Activate a document generation only after all chunks are written successfully.
- [x] On failure, preserve the previous successful generation and offer Retry.
- [x] Use stable chunk identifiers so retries can upsert without duplication.
- [x] Allow explicit document replacement and removal, with the frontend showing the affected document.
- [x] Rebuild embeddings when the embedding configuration changes.

### Retrieval tasks

- [x] Implement `search_policy_documents(query, document_ids, top_k)`.
- [x] Intersect requested IDs with the server's approved document scope.
- [x] Search active, ready document generations using Chroma metadata filters.
- [x] Start with five chunks per query and evaluate against known passages.
- [x] Return snippets, filenames, PDF page numbers, chunk IDs, and retrieval scores.
- [x] Have the parent cite PDF page numbers consistently.
- [x] Handle unrelated questions by reporting insufficient evidence.
- [x] Allow document removal to invalidate a pending proposal referencing that document.

### Acceptance criteria

- [x] Several PDFs can be uploaded in one batch with an individual status for each.
- [x] A repeated upload does not duplicate indexed chunks.
- [x] Search restricted to one PDF returns passages from that PDF.
- [x] Persisted vectors remain searchable after restart.
- [x] A malformed, encrypted, empty, or scanned PDF receives a useful status.
- [x] A failed replacement preserves the previously available document.
- [x] Removed documents stop appearing in retrieval results.
- [x] Citations resolve to the correct source document and page.

### Implementation and verification

Implemented `app/documents.py` and `app/vector_store.py` with page-by-page pypdf extraction, SHA-256 upload deduplication, server-owned source paths, page-bounded 800-character chunks with 120-character overlap, batched provider embeddings, and persistent cosine-distance Chroma search. Application SQLite stores each document's candidate and active generation, embedding model/dimensions, content hash, chunk configuration, page count, and OCR pages. Chunk IDs are deterministic per document/content/configuration/page/offset. Only a fully written generation becomes active; failed and interrupted candidates retain the previous successful generation and can be retried without duplicate chunks.

Partially readable PDFs become `ready_with_warnings`: readable pages are indexed and pages with fewer than 30 extracted characters are explicitly excluded as needing OCR. Fully unreadable PDFs are `needs_ocr`; zero-page, encrypted, malformed, and oversized uploads return individual statuses. OCR is not performed automatically. This heuristic detects low-text pages, not the quality or completeness of every extraction.

FastAPI now exposes multi-file `POST /documents`, `GET /documents`, source `GET /documents/{document_id}/file`, retry `POST /documents/{document_id}/retry`, explicit replacement `PUT /documents/{document_id}`, and `DELETE /documents/{document_id}`. Responses identify the affected document and preserve candidate and active source metadata. The Documents tab itself remains Phase 8; its backend now supplies OCR warnings and the partial-PDF behavior notice. Source links use one-based PDF page fragments.

Startup connects the document specialist to real retrieval and supplies a metadata-only `list_policy_documents` parent tool. Data access still requires persisted approval; requested document IDs are intersected with the server-approved scope inside retrieval, and the existing tool boundary rejects scope expansion. Search filters to active generations, defaults to five chunks, and returns filenames, one-based pages, chunk IDs, source links, snippets, and cosine distances (lower is closer). `POLICY_MAX_COSINE_DISTANCE` defaults to 0.45; results above the cutoff produce insufficient evidence. This is a configurable relevance heuristic, not a semantic guarantee. Known passages and unrelated queries are evaluated with deterministic embeddings in offline tests; live Gemini retrieval quality still needs evaluation on actual uploaded policies.

`PDF_MAX_UPLOAD_BYTES` defaults to 20 MiB per file; `PDF_EMBEDDING_BATCH_SIZE` defaults to 32. The existing bounded Gemini client handles provider retries and delays. Changed model or chunk configuration triggers synchronous reindexing on startup; interrupted indexing is exposed as retryable. Previous vectors and source files remain intact on failure. Retrieval does not mix different embedding models or incompatible dimensions; if a model-change rebuild fails, retry with working configuration before searching that older generation. Old inactive generations/source files are retained locally; deletion removes the document manifest and its vectors, while unreferenced source-file garbage collection is deferred.

Document removal invalidates affected pending/running approvals. Availability is checked again at approval, delegation, and guarded reads, including cached evidence. Final answers continue to require filename and PDF page citations in the parent/specialist prompts.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **155 offline tests**, with three live provider checks excluded; `UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .` passed. Thirteen new cases cover real persistent Chroma with deterministic embeddings, duplicates, multiple uploads, page/chunk metadata, scoped and unrelated retrieval, restart, malformed/encrypted/empty/scanned/partial PDFs, atomic replacement and failed-batch recovery, stable retry upserts, configuration rebuild, invalid embeddings, interrupted indexing, file-size limits, source/retry/replacement/removal routes, stale approval invalidation, and a real Deep Agents document-specialist flow consuming indexed evidence. Fictional leave and attendance PDF fixtures are under `tests/fixtures/`; all three pages were rendered and visually inspected. No live credentials were needed.

## 11. Phase 7 — Build the FastAPI contracts

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check application and storage readiness |
| `POST /threads` | Create a conversation |
| `GET /threads` | List local conversations for reopening |
| `GET /threads/{thread_id}` | Read messages, plan, progress, and pending input |
| `POST /threads/{thread_id}/messages` | Start a turn using a client request ID |
| `POST /threads/{thread_id}/resume` | Answer, approve, revise, or cancel a pending interrupt |
| `POST /documents` | Upload and ingest multiple PDFs |
| `GET /documents` | List documents and statuses |
| `GET /documents/{document_id}/file` | Open the source PDF for citations |
| `POST /documents/{document_id}/retry` | Retry failed ingestion |
| `DELETE /documents/{document_id}` | Remove an explicitly selected document |

### Tasks

- [x] Define request and response models in `schemas.py`.
- [x] Map interrupts and errors to stable API responses.
- [x] Return validation errors as `422`, missing resources as `404`, and stale decisions or busy threads as `409`.
- [x] Include the pending interrupt ID and plan version in every decision request.
- [x] Return source references and structured SQL results alongside answer text.
- [x] Make health checks inexpensive and keep live provider calls in an explicit smoke test.
- [x] Bound graph execution through configurable timeouts and iteration limits.
- [x] Preserve enough state to retry recoverable provider errors.

Start with regular JSON responses and synchronous ingestion suitable for a local demo. Show an upload spinner and final per-file statuses. If real PDF batches exceed request time limits, add persisted ingestion jobs and a status endpoint before adding background execution.

### Acceptance criteria

- [x] The full question, clarification, approval, and answer flow works through FastAPI's `/docs` UI.
- [x] API clients can reload a paused conversation after reconnecting.
- [x] Invalid IDs and malformed decisions produce stable, useful errors.
- [x] The API never returns raw provider exceptions containing credentials or local secret contents.

### Implementation and verification

Consolidated public request and response contracts in `app/schemas.py` and attached them to the FastAPI routes for OpenAPI and `/docs`. Added `GET /health`, `GET /threads`, `POST /threads/{thread_id}/messages`, and `POST /threads/{thread_id}/resume`. Existing `/turns` and `/decisions` routes remain deprecated aliases; proposal, clarification, retry, and document replacement routes remain available. Decision requests require the current turn ID, interrupt ID, and plan version. Conversation responses include `answer`, `sql_results`, and deduplicated PDF `sources` alongside persisted messages, plan, progress, and result references; private runtime bookkeeping is excluded.

Errors have a stable `detail` plus `error` object containing `code`, `message`, and `retryable`. Request validation returns 422 without echoing rejected input values or arbitrary field names; missing resources return 404, and stale decisions, reused request IDs with changed arguments, or busy threads return 409. Concurrent mutations are rejected while another request owns the thread; completed duplicate requests replay their saved response. Reads can return persisted thread state during execution. Provider and unexpected HTTP failures use sanitized responses. Recoverable provider failures retain checkpoints, approved scope, and completed evidence for the existing `/retry` route; terminal iteration and invalid-plan failures cannot be retried.

Health checks use local SQLite reads and a local Chroma heartbeat without provider requests, returning 200 when ready and 503 with individual readiness flags otherwise. Provider smoke checks remain explicit via `python -m app.check_providers` or the existing live pytest marker. `GRAPH_STEP_TIMEOUT_SECONDS` (default 120) and `GRAPH_RECURSION_LIMIT` (default 100) configure the installed synchronous LangGraph execution limits on every invocation/resume. The timeout applies per graph step, including a delegated specialist step, rather than to the entire HTTP request. Synchronous work already running cannot be forcibly stopped: LangGraph waits for in-flight work to finish before returning its timeout, while provider clients retain their own bounded timeouts/retries. Ingestion remains synchronous with final per-file statuses.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **180 offline tests**, with three credential-dependent live tests excluded; `UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .` passed. The 25 new cases cover OpenAPI response contracts and `/docs` availability, local health and readiness failures, thread listing, private-field exclusion, malformed messages/decisions, safe error responses, missing/stale resources, busy-thread reads, cancellation/idempotency, execution-setting bounds, actual LangGraph timeout and recursion limits, and a full scripted-model API flow with PDF upload, clarification, two backend restarts, plan revision, approval, provider failure/retry, numeric SQL results, and a resolvable PDF citation. Existing concurrency coverage now permits a busy response for an in-flight duplicate and verifies replay after completion. The `/docs` schema and its underlying HTTP flow were tested offline; browser-driven Swagger interaction and live-provider acceptance were not run for this phase.

## 12. Phase 8 — Build Streamlit

### Chat tab

- [x] Use chat input and conversation history fetched from FastAPI.
- [x] Show the answer, relevant result tables, and source citations.
- [x] Show a clear notice when clarification or approval is pending.
- [x] Disable conflicting submissions while the active thread is running or waiting on a decision.
- [x] Allow opening an existing conversation from a thread selector.

### Plan & Approval tab

- [x] Display the concise goal, date range, metric, employee or department filters, document names, and planned steps.
- [x] Render clarification options or a text answer form from the pending payload.
- [x] Provide Approve, Request changes, and Cancel controls.
- [x] Require feedback for Request changes.
- [x] Submit decisions with the current interrupt ID and plan version.
- [x] Fetch fresh thread state after every action.
- [x] Show completed and pending steps using the latest persisted progress.

### Documents tab

- [x] Support selecting multiple PDFs.
- [x] Display filename, page count, indexing status, and any OCR warning.
- [x] Offer opening a PDF, retrying failed ingestion, and explicit document removal.
- [x] Present backend errors with a retry action when recovery is possible.

### State and acceptance criteria

- [x] Keep the selected thread ID in `st.session_state` and offer thread reopening after a browser refresh.
- [x] Keep HTTP requests inside explicit submit actions so reruns do not repeat approvals or uploads.
- [x] A browser rerun displays the backend's current state.
- [x] Each tab works through FastAPI.
- [x] A user can complete the mixed question example entirely through Streamlit.

### Implementation and verification

Implemented `app/streamlit_app.py` and an isolated HTTP client in `app/ui_client.py`. Following the frontend correction, the UI uses one chat interface: the assistant asks for clarification and approval directly in chat, an integrated + attachment control in the composer uploads PDFs, and the sidebar holds document management. The UI only accesses application data through FastAPI. Conversation selection lives in `st.session_state`; a fresh browser session can reopen saved threads from the backend list. Every rerun reads current threads, documents, and the selected conversation. Explicit controls submit messages, decisions, uploads, retries, and removals, then rerun to fetch authoritative state. Pending approval and active execution disable new chat questions. During clarification, the composer accepts an answer and resumes the current interrupt rather than starting another turn. Decision forms are keyed by thread, interrupt, and plan version; revision requires feedback.

Chat displays persisted history, numeric SQL tables with scope and truncation notices, and PDF page links. Plan review shows the goal, SQL dates/metrics/filters, document filenames, output, ordered steps, and persisted completed work. Documents supports multiple uploads, per-file outcomes, page counts, OCR warnings, opening indexed sources, retrying failed indexing, and removal with an explicit confirmation checkbox. Recoverable thread failures offer Retry turn. Failed HTTP mutations retain their original request arguments for an explicit retry, preserving client request IDs for messages and decisions; reruns never automatically resubmit them. Busy/stale responses refresh backend state. New-conversation creation has no backend idempotency key, so retrying a lost creation response can leave an extra empty conversation.

Start FastAPI with the existing local startup command, then run `uv run --locked streamlit run app/streamlit_app.py --server.address 127.0.0.1`. The frontend defaults to `http://127.0.0.1:8000`; set `HR_API_URL` in the Streamlit process environment to use another backend address. Read requests use a five-second connection timeout; synchronous operations show a spinner and allow up to 600 seconds for a response. Use Refresh backend state to inspect work after reconnecting; streaming and independent progress polling remain Phase 9 work.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **199 offline tests**, with three live provider checks excluded; `UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .` passed. Nineteen new cases cover Streamlit reruns, reopening conversations, message submission, disabled chat states, clarification text/options, required revision feedback, current decision identifiers/versions, cancellation, stale UI actions, lost approval responses with identical retry IDs, multi-file uploads, OCR warnings, explicit removal, indexing/provider retries, backend unavailability, safe PDF links, and a mixed question through Streamlit and real FastAPI/Deep Agents/SQLite/Chroma. The mixed flow displays 11.0 Engineering annual leave days and a page-one policy citation for the fictional 24-day entitlement. Provider and embedding responses are deterministic; no live credentials were used. Streamlit AppTest does not expose a file-uploader setter, so multi-file tests inject selected bytes at that widget boundary while exercising real forms, multipart HTTP, and ingestion. Manual browser interaction and live-provider acceptance were not run in this phase.

### Frontend correction — approval prompts and attachments in chat

Replaced the separate tabs with a single chat interface. Pending approvals appear immediately as assistant messages with the plan and Approve, Request changes, and Cancel controls. Clarification questions also appear as assistant messages, with suggested-answer controls where provided and support for replying directly through the chat composer. The + button beside the composer opens a multi-PDF upload form, including before creating a conversation. Uploaded sources remain accessible through Policy documents in the sidebar. These changes preserve explicit uploads, current interrupt/version checks, and request-ID reuse on retries. Completed plan details remain available in a collapsed chat expander.

Verification for this correction: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **202 offline tests**, with three live tests excluded; Ruff passed. New assertions verify approval controls are inside an assistant chat message, typed clarification resumes the current interrupt once, and the + popover contains the uploader. The mixed Streamlit flow now replies to clarification through the composer before approving the plan. Live-provider and manual browser checks were not run.

### Frontend refinement — integrated composer and live loader

The current interface uses the native Streamlit chat composer with multiple PDF attachments enabled. Its attachment control is styled as + inside the rounded input, alongside the send arrow. Submitting files and a question indexes the PDFs first and sends the question only when every upload is ready (including ready with OCR warnings). A failed upload reports its outcome without submitting the question. A first chat message creates a conversation automatically. Native attachments are one-shot and are not replayed on reruns.

Approval now shows only “May I proceed?” and decision controls. Plan details, SQL arguments, document IDs, and steps are omitted from the approval message. Change feedback remains available under Request a change. Server-side plan scope, version binding, stale-decision rejection, and approval enforcement remain in place.

Added `app/activity.py` with allowlisted public labels emitted by actual LangChain model/tool lifecycle callbacks, plus persisted current activity in the application metadata database. `GET /threads/{thread_id}/activity` remains readable while a synchronous graph call executes. Labels include planning, report metadata inspection, approved SQL reads, approved policy search, and answer preparation. No prompts, arguments, tool outputs, or model reasoning are included. Terminal/waiting statuses supersede old events, and events from another run are ignored.

The frontend keeps the synchronous HTTP mutation in a worker thread while polling activity every 250 ms and updating an animated Streamlit status loader. It submits each mutation once; polling only reads activity. A reopened active conversation polls once per second and reloads its final persisted state when work stops. This provides live activity labels; it does not stream answer tokens or implement independent backend jobs. PDF indexing uses a general indexing loader rather than fabricated page-level progress. The synchronous request and stored final response remain authoritative.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **209 offline tests**, with three live tests excluded; Ruff passed. Tests include real in-flight model and SQL activity over FastAPI, persisted activity and run/thread isolation, polling connection failures, no duplicate mutations, native multi-PDF chat attachments, uploads followed by a question, failed uploads withholding the question, first-message thread creation, minimal approval rendering, and existing approval/retry/mixed-answer flows. Native chat attachments are exercised directly with Streamlit AppTest's upload API. Browser inspection was attempted but unavailable because the browser access host could not start; no live-provider queries were sent for this refinement. The idle local backend was restarted to load the activity endpoint.

## 13. Phase 9 — Add progress and recovery

Complete the JSON flow before adding live streaming. Use the documented Deep Agents stream interface for the locked version and normalize graph events into application events.

- [x] Expose planning, waiting for approval, SQL retrieval, document retrieval, and completion statuses.
- [x] If token streaming is added, make the final persisted answer authoritative on reconnect.
- [x] Surface tool completion and todo updates without displaying private model reasoning.
- [x] Release the HTTP connection while awaiting user input.
- [x] If progress runs independently of the request, persist its run status and provide polling or an event endpoint.
- [x] Keep completed read results reusable within the same approved turn after transient failure.
- [x] On restart, identify interrupted active runs and expose a safe retry state.
- [x] Ensure retry does not silently approve a pending proposal or expand scope.

### Acceptance criteria

- [x] Frontend connection loss preserves the conversation and pending decisions.
- [x] A provider timeout gives the user a retry path.
- [x] A repeated decision remains a single execution.
- [x] Restarting during an active run produces a recoverable state.

### Implementation and verification

The synchronous JSON request flow now consumes the locked Deep Agents/LangGraph `stream(..., stream_mode="updates", subgraphs=True, version="v2", durability="sync")` interface. Model/tool lifecycle callbacks still supply current activity labels. Graph updates add persisted, allowlisted successful tool-completion labels and parent todos that exactly match the saved plan steps. Private model content, tool arguments/results, arbitrary todo text, and subagent scratch work are excluded from public progress. `GET /threads/{thread_id}/activity` returns this summary without waiting for the execution lock. Streamlit displays tool completions and step counts while a request is in flight or an active conversation is reopened.

Backend startup marks interrupted planning/running turns as recoverable failures with code `run_interrupted`, retaining their turn, run, plan, approval decision, and completed evidence. Retry resumes the deep checkpoint or submits the original messages when execution stopped before its first checkpoint. Explicit human resume payloads are saved before execution, so a restart between accepting a decision and consuming it can replay that exact decision. A newly checkpointed proposal without a saved decision returns to approval; a saved rejection produces a revised proposal requiring fresh approval. Cancellation and tool scope guards remain enforced on retry, including cached reads.

Clarification and approval interrupts return JSON and release the HTTP connection while waiting for the user. Execution remains synchronous within the backend request; there are no independent background jobs or streamed answer tokens. Progress is polled separately, and reopening a conversation always reads its persisted messages, pending decision, evidence, and final answer. A disconnected client may retry the identical request ID; an in-flight duplicate receives a busy conflict and a completed duplicate replays its receipt. A process loss after a read but before its durable cache commit may repeat that read; read-only operations make this safe. Continue to use one local API worker.

Verification: `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed **217 offline tests**, with three live provider checks excluded; `UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .` passed. Eight new cases cover interrupted execution before initial input, between approval and resume, after a completed read, and after graph completion; unreviewed proposal and revision recovery; durable/run-isolated progress with private-content filtering; and actual graph progress over FastAPI while synthesis is blocked, reconnecting after discarding the final response, and duplicate decisions. Existing tests continue to cover provider timeout recovery, cached evidence reuse, pending decisions across restarts, cancellation, scope enforcement, and Streamlit retries. Crash cases simulate abrupt interruption at checkpoint boundaries and reopen the SQLite stores; manual browser/process-kill and live-provider acceptance were not run.

### Approval-loop correction — execution before final answers

Observed a saved turn marked completed with approval granted but no retrieved evidence: the parent returned another prose approval request. `submit_plan` now returns explicit `status="approved"` and execution instructions. Parent model calls receive server-owned approval state and missing-read scope. Execution middleware rejects premature final answers when approved reads remain, repairs repeated approval text or an identical plan submission before HITL can interrupt again, and permits at most two corrections. Exhausted corrections produce `execution_incomplete` rather than a misleading completed answer. Final-answer instructions favor plain conversational answers over internal plan IDs and arguments. Changed scope still requires a fresh proposal; authorization remains inside delegation/data tools.

Verification: 222 offline tests passed and Ruff passed. Five regression cases cover prose approval without an interrupt, repeated approval after approval, fabricated employee counts without a read, duplicate approved proposals, and bounded failure. The scripted employee-count flow retrieves the actual seeded rows and answers with 24 employees. Added an explicitly marked live end-to-end test using only a freshly generated fictional fixture database. Live acceptance remains blocked by provider rate limits: one real-provider run reached approval then failed during execution; a subsequent run hit the rate limit during planning. The idle local FastAPI process was restarted to load the correction and `/health` reported ready; existing saved answers are retained. No successful live end-to-end result is claimed for this correction.

## 14. Testing plan

Use deterministic fake model and embedding responses for automated tests. Keep credential-dependent smoke tests separate and run them explicitly. Test interruption and resume behavior against the actual locked framework with a scripted model so approval tests cover runtime integration.

| Test area | Required cases | Expected result |
|---|---|---|
| Dataset | Counts, columns, monthly uniqueness, integrity, foreign keys | Existing fixture remains consistent |
| SQL reports | All metrics, supported groups, filters, fractional values | Correct totals and report scope |
| SQL validation | Invalid periods, unknown values, unavailable years | Useful validation and clarification |
| Approval | Approve, revise, cancel, scope expansion attempt | Data access follows the saved decision |
| Persistence | Restart during clarification or plan review | Same pending decision can resume |
| Concurrency | Duplicate requests and two threads | Single execution and isolated state |
| Ingestion | Several PDFs, duplicates, replacement, removal | Consistent active chunks and statuses |
| PDF failures | Corrupt, encrypted, scanned, empty, partial extraction | Per-file errors or OCR status |
| Retrieval | Known passages, selected PDFs, unrelated question | Correct evidence or insufficient evidence |
| Citations | Filename and PDF page | Source is traceable |
| Providers | Tool calling, invalid key, unavailable model, timeout | Successful calls or clear recoverable failure |
| API | Validation, missing thread, stale decision | Stable response contracts |
| Streamlit | Reruns, reload, tab navigation, repeated clicks | Current backend state and single submissions |
| Mixed answer | SQL result plus policy passage | Accurate numbers and cited policy claims |

### Automated commands

```bash
uv run --locked ruff check .
uv run --locked pytest
```

Configure explicit pytest markers for live provider checks and exclude them from the default suite. Document a separate `uv run --locked pytest -m live` command when those tests exist.

### Manual end-to-end scenario

1. Start both services and upload the fixture leave and attendance policies.
2. Ask “Show Engineering's leave this quarter.”
3. Confirm the app asks for a period because the sample database covers 2025.
4. Answer “Q3 2025, annual leave.”
5. Confirm a plan appears and no report has executed yet.
6. Request a change to compare all departments.
7. Confirm a new plan version appears and approve it.
8. Confirm People ranks first at 13.5 days.
9. Ask the mixed Engineering and entitlement example and approve its plan.
10. Confirm the answer contains 11.0 annual leave days for Engineering and the fixture policy's correctly cited entitlement.
11. Reload the browser and reopen the thread.
12. Start another question, restart FastAPI while approval is pending, and complete approval after restart.
13. Cancel a subsequent plan and verify the data tools remain uncalled for that turn.

## 15. Phase 10 — Documentation and final delivery

- [x] Document uv setup and the locked Python version.
- [x] Document environment settings, model choices, and the separate embedding configuration.
- [x] Document startup, fixture upload, example questions, and supported SQL metrics.
- [x] Explain the fixed 2025 seed period and how to regenerate a missing dataset.
- [x] Document Chroma storage paths, reindexing, and the treatment of scanned PDFs.
- [x] Explain approval, revision, cancellation, and conversation recovery.
- [x] Record completed automated tests and manual acceptance results.
- [x] Record actual remaining limitations, including any PDFs requiring OCR.

### Implementation and verification

Delivered [README.md](README.md) with reproducible setup/startup commands, a complete
configuration reference, fictional fixture upload instructions and expected answers,
supported reporting operations, seed recovery, document replacement/reindexing, OCR
handling, approval/recovery behavior, storage paths, and troubleshooting guidance.
It describes the current Groq-default chat routing, optional Gemini chat, separate
local BGE embeddings, and single-chat frontend; earlier phase entries retain their
historical configuration and UI descriptions.

On December 7, 2026, `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/` passed
**286 offline tests**, with **four live tests excluded**.
`UV_CACHE_DIR="$PWD/.uv-cache" uv run --locked ruff check .` and
`UV_CACHE_DIR="$PWD/.uv-cache" uv sync --locked` passed; the existing locked
environment reports Python **3.12.1**. This phase changes documentation only, so
no application behavior or automated test cases were changed.

The README records manual acceptance as pending, includes an updated single-chat
acceptance checklist, and distinguishes previous browser-host failures and live
provider rate limits from successful automated verification. No live provider calls,
manual browser acceptance, or clean-environment installation were performed in
Phase 10. A read-only inspection of local document metadata found one
`ready_with_warnings` document with **11 OCR-flagged pages**; no OCR or reindexing
was performed as part of documentation delivery. Completing this documentation
phase does not assert that the full project definition of done or milestone M5's
manual acceptance has been demonstrated.

### Local startup

Run from the Deep_agent root after implementation.

```bash
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open a second terminal in the same directory.

```bash
uv run --locked streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

If the seeded database is missing, recreate it with the existing script.

```bash
uv run --locked python app/seed_employee_db.py
```

The seed script exits when the dataset already exists. Decide explicitly whether to preserve or replace existing data before regenerating it.

## 16. Milestones and dependencies

| Milestone | Phases | Demonstration |
|---|---|---|
| M1 | 1–3 | Locked environment, correct SQL reports, provider round trips |
| M2 | 4–5 and thread routes from 7 | Parent and SQL specialist pause, restart, approve, and answer |
| M3 | 6 and document routes from 7 | Multiple PDFs persist and return cited passages |
| M4 | 5–8 complete | Both specialists work through Streamlit with approval |
| M5 | 9–10 and full testing | Recovery, acceptance results, and reproducible startup |

Build thread routes when needed for M2 and document routes when needed for M3. Phase 7 consolidates their shared API contracts. The Document Agent can be wired with a placeholder tool while PDF ingestion is being built, then connected to retrieval before M4.

## 17. Definition of done

The project is complete when all of these outcomes are demonstrated.

- [x] A fresh environment starts with uv using the committed lockfile.
- [x] The parent uses Deep Agents and delegates to the two named specialists.
- [x] Employee details, monthly trends, and leave comparisons work against SQLite.
- [x] Multiple text-based PDFs are indexed in persistent Chroma.
- [x] The Document Agent answers with verifiable PDF citations.
- [x] Clarifications and approval controls appear in chat (the Phase 8 refinement supersedes the original approval-tab layout and hides full plan details).
- [x] Approve, Request changes, and Cancel work with server-enforced scope.
- [x] Paused conversations survive a backend restart.
- [x] Duplicate submissions and independent threads are handled consistently.
- [x] The mixed SQL and PDF example works through the normal frontend entry point.
- [ ] Automated checks and the manual end-to-end scenario pass.
- [x] Setup instructions match the delivered application and describe remaining limitations.

### Final acceptance evidence — December 7, 2026

Checked items combine actual fresh-environment startup, real PDF upload/indexing,
and the deterministic integration suite; they do not imply every item has passed
with live models in a manual browser session. Fresh uv installation into
`/private/tmp/deep-agent-acceptance-venv` installed 158 locked packages on Python
3.12.1. All original 286 offline tests passed there. Real FastAPI/Streamlit services
started from that environment using isolated acceptance storage and ports.

Acceptance found that Streamlit ignored the documented `API_BASE_URL`. It now
loads that setting from `app/.env` or environment variables without requiring
provider credentials; the legacy `HR_API_URL` override is retained. Five new tests
cover file/environment loading, precedence, invalid URLs, credential independence,
and actual frontend routing. `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/`
then passed **291 offline tests**, four live tests excluded; Ruff passed.

Evidence mapping: `test_agents.py` covers named specialist delegation and synthesis;
`test_sql_tools.py` covers details, trends, comparisons and exact totals;
`test_documents.py` covers persistent multi-PDF Chroma and verifiable source pages;
`test_streamlit.py` covers clarification, approval, revision, cancellation, reconnect,
and the mixed question through the actual frontend entry point with deterministic
providers; `test_approval.py` and `test_recovery.py` cover saved decisions across
restart, single execution for duplicate requests, thread isolation, and scope guards.

Three live checks passed with the saved model settings: planner tool calling, SQL
tool calling, and BGE document/query compatibility at **384 dimensions**. The live
conversation hit the configured `openai/gpt-oss-20b` model's 200,000-token quota.
With temporary model overrides to `openai/gpt-oss-120b`, the approved employee-count
conversation passed in five model calls, answered **24**, and persisted the exact
count evidence. Its outdated live assertion was corrected to validate a single
aggregate `employee_count: 24` row. Saved model configuration was not changed.

Native Chrome verified normal startup, conversation creation, multi-file fixture
selection/submission, and both shipped PDFs reaching `ready`. The isolated frontend
also accepted both fixtures with real BGE indexing. The remaining manual scenario
is pending specific authorization to transmit fictional seed/fixture evidence to
Groq: automatic approval review rejected that browser submission. Full manual
acceptance remains unchecked. See the README's follow-up record for details.

## 18. Official implementation references

- [uv project management](https://docs.astral.sh/uv/guides/projects/)
- [uv lockfile and sync behavior](https://docs.astral.sh/uv/concepts/projects/sync/)
- [uv with FastAPI](https://docs.astral.sh/uv/guides/integration/fastapi/)
- [Deep Agents overview](https://docs.langchain.com/oss/python/deepagents/overview)
- [Deep Agents subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
- [Deep Agents profiles](https://docs.langchain.com/oss/python/deepagents/profiles)
- [Deep Agents human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)
- [LangGraph interrupts and resume](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [Deep Agents streaming](https://docs.langchain.com/oss/python/deepagents/streaming)
- [Chroma LangChain integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [Chroma metadata filters](https://docs.trychroma.com/docs/querying-collections/metadata-filtering)
- [Gemini embeddings integration](https://docs.langchain.com/oss/python/integrations/embeddings/google_generative_ai)
- [Groq tool use](https://console.groq.com/docs/tool-use/overview)
- [FastAPI uploads](https://fastapi.tiangolo.com/tutorial/request-files/)
- [Streamlit session state](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state)
- [pypdf text extraction](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)

Check framework signatures against the installed, locked versions during implementation. Provider model availability and preview APIs can change.
