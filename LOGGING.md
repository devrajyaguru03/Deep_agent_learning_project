# Backend logging

Run the backend as usual with `uv run uvicorn app.main:app`. On startup it
configures the `app` logger with JSON output to stderr and
`app/storage/logs/backend.log`. Files rotate at 5 MiB, keeping three backups.

Optional settings in `app/.env` or the environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `LOG_DIR` | `app/storage/logs` | Directory for `backend.log` |
| `LOG_MAX_BYTES` | `5242880` | Positive rotation size in bytes |
| `LOG_BACKUP_COUNT` | `3` | Number of rotated files to retain, at least one |

HTTP responses include a generated `X-Request-ID`. Match it to `request_id`
in logs to find request method, route template, status, and duration in milliseconds.
Client errors log at WARNING; server errors log at ERROR. Lifecycle and successful
requests log at INFO. Provider and unexpected request failures include exception
types and stack locations, excluding exception messages, source code and locals.
Request logs exclude bodies, query strings, headers, and concrete path parameters.

To log from another backend module:

```python
import logging

logger = logging.getLogger(__name__)
logger.info("operation_completed")
```

Use fixed event names. Do not put employee information, prompts, documents,
credentials, provider output or exception text in messages. This configuration
applies to the `app` logger; Uvicorn and library logging use their own configuration.
Use one backend worker per log file when using the built-in rotating file handler.

## Live interactive viewer

Restart the backend, then open **http://127.0.0.1:8000/logs** (or choose
**Backend logs** in the Streamlit sidebar). The viewer refreshes every second.
Filter by exact severity, search any field including request ID, pause/resume,
refresh manually, expand an event to see its JSON, and export the filtered snapshot.
Turn off **Follow latest** to inspect older rows. Pause to keep expanded details
stable while investigating. Connection errors appear in the viewer and retry
automatically while live.

The viewer reads up to 500 events from the last 512 KiB of the current
`backend.log`, including events recorded before a restart. Rotated backups remain
on disk. Polling `/logs/data` does not generate request-completion events.
The viewer uses the configured `LOG_DIR`; it never initializes providers or calls
external services. These diagnostic routes share the backend's access controls;
keep them on your local/internal backend.

Terminal output now defaults to readable text. Set `LOG_CONSOLE_FORMAT=json`
for the previous structured stderr format, or `pretty` for readable text.
The rotating file always uses JSON regardless of the console setting.

## Terminal appearance

The backend terminal uses colored severity labels, compact UTC timestamps, and
request rows with a colored HTTP status, method, route, elapsed milliseconds and
request ID. Startup and shutdown show readable status messages. Errors show safe
stack locations on separate lines.

Run the backend in your terminal:

```sh
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Use `LOG_CONSOLE_FORMAT=pretty` (the default). If your IDE terminal does not detect
colors, set `LOG_COLOR=always` in `app/.env` and restart. `LOG_COLOR=never` disables
colors; `auto` respects terminal detection and `NO_COLOR`. JSON files remain plain
structured records. This is live styled output; no keyboard controls are required.

## Model calls and direct policy answers

Clear policy questions now use direct RAG: embed the question locally, search
existing Chroma chunks, and make one chat-model invocation to answer with PDF
citations. There is no planning, approval, or specialist delegation on this path.
Missing documents or missing evidence return an explanation with zero model calls.
Employee reports and mixed report/policy questions retain the approved workflow.
Routing is conservative; ambiguous questions can still enter that workflow.
The direct path uses the same configured chat client as the parent. Provider quota
limits still apply; stored PDF vectors do not remove the answer-generation call.
Retrying a failed direct answer reuses saved excerpts and checks document availability.

Model lifecycle events are `llm_call_started`, `llm_call_completed`, and
`llm_call_failed`. JSON records include `thread_id` and `run_id` to count calls
for a turn. Failure records include a sanitized `error_code`. No prompts, source
excerpts, credentials, or raw provider errors are logged. These count application
model invocations; SDK-internal HTTP retries are included within an invocation.
UI polling requests such as `GET /activity` do not invoke a model.

Failure events also include the exception class and, when present, the numeric
`provider_status`. Allowlisted `provider_code` values identify tool-generation,
rate-limit and context-length failures. When a provider supplies numeric
`Limit ..., Requested ...` diagnostics, `token_limit` and `requested_tokens` are
recorded. The raw provider message, organization identifiers and rejected tool
output are excluded.

The failed Engineering requests investigated on 7 December 2026 were HTTP 413:
the provider reported 9,584 and 8,532 requested tokens against an 8,000-token
budget. Earlier `tool_generation_failed` events triggered regeneration; the later
413 terminated the turn. A warning for one call can precede successful recovery,
so also check the saved turn status. The old logs lacked these safe status/count
fields; the diagnosis was recovered from the saved checkpoint errors.

`request_too_large` is non-retryable for the unchanged payload. It differs from
`rate_limit` (429), where waiting can help. The model context window and account
token-rate budget are separate limits. Smaller prompts do not eliminate quota,
authentication, transport or model-generation failures.

Model lifecycle events now include `workflow_stage`: `deep_agent` for the harness
and `report_answer` for direct report synthesis. Completion and failure events
include elapsed `duration_ms` when a matching start event was observed. Completion
events include numeric `input_tokens`, `output_tokens` and `total_tokens` when
provided by the model integration. Missing usage is omitted rather than estimated.
Prompts, answers and report data are not added to these events. Count
`llm_call_started` events per thread/run to compare workflow call counts; SDK
internal network retries may not produce separate model lifecycle events.
