"""Backend startup and synchronous persistent thread/approval routes."""

import sqlite3
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agents import initialize_providers
from app.conversation import evidence_page
from app.documents import DocumentService
from app.log_viewer import VIEWER_PATH, recent_logs
from app.logging_config import RequestLoggingMiddleware, configure_logging, logger
from app.provider_runtime import PROVIDER_ERRORS, provider_error
from app.runtime import Conflict, ThreadRuntime
from app.schemas import (
    ActivityResponse,
    ClarificationRequest,
    DecisionRequest,
    DocumentListResponse,
    DocumentRemovalResponse,
    DocumentResponse,
    ErrorResponse,
    HealthResponse,
    ProposalRequest,
    RetryRequest,
    ThreadListResponse,
    ThreadResponse,
    TurnRequest,
)
from app.settings import STORAGE_DIR, ConfigurationError, load_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(STORAGE_DIR / "logs")
    logger.info("backend_starting")
    settings = load_settings()
    try:
        providers = initialize_providers(settings)
    except PROVIDER_ERRORS as error:
        logger.error("provider_initialization_failed", exc_info=True)
        failure = provider_error("providers", error)
        raise ConfigurationError(failure["message"]) from None
    app.state.settings = settings
    app.state.providers = providers
    app.state.documents = DocumentService(
        STORAGE_DIR,
        getattr(providers, "embeddings", None),
        model=getattr(settings, "embedding_model", "BAAI/bge-small-en-v1.5"),
        max_bytes=getattr(settings, "pdf_max_upload_bytes", 20 * 1024 * 1024),
        batch_size=getattr(settings, "pdf_embedding_batch_size", 32),
        max_distance=getattr(settings, "policy_max_cosine_distance", 0.45),
    )
    app.state.documents.rebuild_changed()
    app.state.runtime = ThreadRuntime(
        STORAGE_DIR,
        providers=providers,
        graph_step_timeout_seconds=getattr(settings, "graph_step_timeout_seconds", 120),
        graph_recursion_limit=getattr(settings, "graph_recursion_limit", 100),
    )
    app.state.runtime.documents = app.state.documents
    app.state.runtime.retrieve = app.state.documents.search_policy_documents
    logger.info("backend_ready")
    try:
        yield
    finally:
        app.state.runtime.close()
        app.state.documents.close()
        del app.state.documents
        del app.state.runtime
        del app.state.providers
        del app.state.settings
        logger.info("backend_stopped")


ERROR_RESPONSES = {
    code: {"model": ErrorResponse} for code in (403, 404, 409, 422, 500, 502, 503)
}
app = FastAPI(title="HR assistant", lifespan=lifespan, responses=ERROR_RESPONSES)
app.add_middleware(RequestLoggingMiddleware)


@app.get("/logs", response_class=HTMLResponse, include_in_schema=False)
def logs_viewer():
    return HTMLResponse(VIEWER_PATH.read_text(), headers={"Cache-Control": "no-store"})


@app.get("/logs/data", include_in_schema=False)
def logs_data():
    try:
        events = recent_logs()
    except OSError:
        return api_error(
            503, "logs_unavailable", "Backend logs are unavailable.", retryable=True
        )
    return JSONResponse({"events": events}, headers={"Cache-Control": "no-store"})


def api_error(status, code, message, *, retryable=False):
    return JSONResponse(
        status_code=status,
        content={
            "detail": message,
            "error": {"code": code, "message": message, "retryable": retryable},
        },
    )


@app.exception_handler(Conflict)
async def conflict_handler(request, error):
    return api_error(409, "conflict", str(error))


@app.exception_handler(RequestValidationError)
async def validation_handler(request, error):
    # Pydantic's default response includes rejected inputs and custom exceptions.
    # Return locations/types only; request bodies may contain credentials.
    allowed = {
        "body",
        "query",
        "path",
        "thread_id",
        "document_id",
        "files",
        "file",
        "client_request_id",
        "question",
        "turn_id",
        "interrupt_id",
        "plan_version",
        "decision",
        "feedback",
        "proposal",
        "goal",
        "steps",
        "specialists",
        "leave_reports",
        "employee_searches",
        "document_ids",
        "expected_output",
    }
    fields = [
        ".".join(
            str(part) if isinstance(part, int) or part in allowed else "field"
            for part in item["loc"]
        )
        for item in error.errors()
    ]
    return api_error(
        422, "validation_error", "Invalid request fields: " + ", ".join(fields)
    )


@app.exception_handler(StarletteHTTPException)
async def http_handler(request, error):
    code = {404: "not_found", 409: "conflict"}.get(error.status_code, "http_error")
    return api_error(error.status_code, code, str(error.detail))


async def provider_handler(request, error):
    failure = provider_error("provider", error)
    logger.error(
        "provider_failed", extra={"error_code": failure["code"]}, exc_info=True
    )
    return api_error(
        502, failure["code"], failure["message"], retryable=failure["retryable"]
    )


for error_type in PROVIDER_ERRORS:
    app.add_exception_handler(error_type, provider_handler)


@app.exception_handler(Exception)
async def unexpected_handler(request, error):
    response = api_error(
        500,
        "internal_error",
        "The operation failed. Reload the current state before retrying.",
    )
    if request_id := getattr(request.state, "request_id", None):
        response.headers["X-Request-ID"] = request_id
    return response


@app.get(
    "/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}}
)
def health():
    checks = {
        "application": False,
        "metadata": False,
        "checkpoints": False,
        "employee_database": False,
        "documents": False,
        "vectors": False,
    }
    runtime = getattr(app.state, "runtime", None)
    documents = getattr(app.state, "documents", None)
    checks["application"] = runtime is not None and documents is not None
    if runtime is not None:
        try:
            with runtime.metadata.lock:
                runtime.metadata.connection.execute(
                    "SELECT id FROM threads LIMIT 1"
                ).fetchone()
            checks["metadata"] = True
        except sqlite3.Error:
            pass
        try:
            with runtime.checkpointer.lock:
                runtime.connection.execute(
                    "SELECT 1 FROM checkpoints LIMIT 1"
                ).fetchone()
            checks["checkpoints"] = True
        except sqlite3.Error:
            pass
        try:
            connection = sqlite3.connect(
                runtime.db_path.resolve().as_uri() + "?mode=ro", uri=True
            )
            try:
                connection.execute(
                    "SELECT employee_id FROM employee_info LIMIT 1"
                ).fetchone()
                connection.execute(
                    "SELECT employee_id FROM employee_leave_monthly LIMIT 1"
                ).fetchone()
                checks["employee_database"] = True
            finally:
                connection.close()
        except sqlite3.Error:
            pass
    if documents is not None:
        try:
            with documents.lock:
                documents.connection.execute(
                    "SELECT id FROM documents LIMIT 1"
                ).fetchone()
            checks["documents"] = True
            checks["vectors"] = bool(documents.vectors.client.heartbeat())
        except Exception:  # noqa: BLE001 - health reports readiness without leaking storage errors
            checks["vectors"] = False
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )


def runtime_for(thread_id):
    try:
        app.state.runtime.metadata.read(thread_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Thread not found.") from None
    return app.state.runtime


@app.post("/threads", response_model=ThreadResponse)
def create_thread():
    return app.state.runtime.create_thread()


@app.get("/threads", response_model=ThreadListResponse)
def list_threads():
    return {"threads": app.state.runtime.list_threads()}


@app.get("/threads/{thread_id}", response_model=ThreadResponse)
def get_thread(thread_id: str):
    return runtime_for(thread_id).get(thread_id)


@app.get("/threads/{thread_id}/reports/{source_id}", response_class=HTMLResponse)
def report_source(thread_id: str, source_id: str):
    runtime = runtime_for(thread_id)
    try:
        reports = runtime.metadata.read_report_source(thread_id, source_id)
    except KeyError:
        raise HTTPException(
            status_code=404, detail="This report is unavailable."
        ) from None
    return HTMLResponse(
        evidence_page(reports),
        headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'"
        },
    )


@app.get("/threads/{thread_id}/activity", response_model=ActivityResponse)
def thread_activity(thread_id: str):
    return runtime_for(thread_id).activity(thread_id)


@app.post("/threads/{thread_id}/messages", response_model=ThreadResponse)
@app.post("/threads/{thread_id}/turns", deprecated=True, response_model=ThreadResponse)
def start_turn(thread_id: str, request: TurnRequest):
    return runtime_for(thread_id).start_turn(
        thread_id, request.client_request_id, request.question
    )


@app.post("/threads/{thread_id}/plans", response_model=ThreadResponse)
def propose(thread_id: str, request: ProposalRequest):
    return runtime_for(thread_id).propose(
        thread_id, request.client_request_id, request.proposal
    )


@app.post("/threads/{thread_id}/clarifications", response_model=ThreadResponse)
def clarify(thread_id: str, request: ClarificationRequest):
    return runtime_for(thread_id).clarify(
        thread_id, request.client_request_id, request.question
    )


@app.post("/threads/{thread_id}/resume", response_model=ThreadResponse)
@app.post(
    "/threads/{thread_id}/decisions", deprecated=True, response_model=ThreadResponse
)
def decide(thread_id: str, request: DecisionRequest):
    return runtime_for(thread_id).decide(thread_id, request)


@app.post("/threads/{thread_id}/retry", response_model=ThreadResponse)
def retry(thread_id: str, request: RetryRequest):
    return runtime_for(thread_id).retry_agent(thread_id, request.client_request_id)


def document_for(document_id):
    try:
        return app.state.documents.get(document_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Document not found.") from None


document_admin_header = APIKeyHeader(name="X-Document-Admin-Key", auto_error=False)


def require_document_admin(key: str | None = Security(document_admin_header)):
    configured = getattr(app.state.settings, "document_admin_api_key", None)
    if not configured:
        raise HTTPException(
            503, "Document management is disabled. Configure DOCUMENT_ADMIN_API_KEY."
        )
    expected = configured.get_secret_value()
    if not key or not compare_digest(key.encode(), expected.encode()):
        raise HTTPException(
            403, "Administrator credentials are required to manage documents."
        )


@app.post(
    "/documents",
    response_model=DocumentListResponse,
    dependencies=[Depends(require_document_admin)],
)
def upload_documents(files: Annotated[list[UploadFile], File()]):
    results = []
    for upload in files:
        try:
            content = upload.file.read(app.state.documents.max_bytes + 1)
            results.append(
                app.state.documents.upload(upload.filename or "policy.pdf", content)
            )
        finally:
            upload.file.close()
    return {"documents": results}


@app.get("/documents", response_model=DocumentListResponse)
def list_documents():
    return {
        "documents": app.state.documents.list(),
        "partial_pdf_behavior": "Readable pages are searchable; pages needing OCR are excluded.",
    }


@app.get(
    "/documents/{document_id}/file",
    response_class=FileResponse,
    responses={
        200: {
            "content": {
                "application/pdf": {"schema": {"type": "string", "format": "binary"}}
            }
        }
    },
)
def document_file(document_id: str):
    document_for(document_id)
    try:
        path, filename = app.state.documents.source(document_id)
    except KeyError:
        raise HTTPException(
            status_code=409, detail="Document has no indexed source yet."
        ) from None
    if not path.exists():
        raise HTTPException(
            status_code=404, detail="Document source file is missing."
        )
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=filename,
        content_disposition_type="inline",
    )


@app.post(
    "/documents/{document_id}/retry",
    response_model=DocumentResponse,
    dependencies=[Depends(require_document_admin)],
)
def retry_document(document_id: str):
    document_for(document_id)
    return app.state.documents.retry(document_id)


@app.delete(
    "/documents/{document_id}",
    response_model=DocumentRemovalResponse,
    dependencies=[Depends(require_document_admin)],
)
def remove_document(document_id: str):
    document_for(document_id)
    app.state.documents.remove(document_id)
    app.state.runtime.invalidate_document(document_id)
    return {"document_id": document_id, "status": "removed", "vectors_retained": True}
