"""Validated, JSON-compatible contracts for persistent turns and plans."""

import json
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.sql_tools import EmployeeSearchRequest, LeaveReportRequest


def new_id() -> str:
    return str(uuid4())


def decode_json_container(value, expected_type: type):
    """Unwrap JSON-encoded dicts/lists emitted by local/small tool-calling models."""
    if isinstance(value, str):
        stripped = value.strip()
        prefix = "{" if expected_type is dict else "["
        if stripped.startswith(prefix):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return value
            if isinstance(parsed, expected_type):
                return parsed
    return value


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PlanProposal(Contract):
    approval_message: str = Field(default="May I proceed?", min_length=1)
    goal: str = Field(min_length=1)
    steps: list[str] = Field(min_length=1)
    specialists: list[Literal["sql", "documents"]] = Field(min_length=1)
    leave_reports: list[LeaveReportRequest] = Field(default_factory=list)
    employee_searches: list[EmployeeSearchRequest] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    expected_output: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def coerce_json_containers(cls, data):
        data = decode_json_container(data, dict)
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        for field in ("leave_reports", "employee_searches", "document_ids"):
            if normalized.get(field) is None and field in normalized:
                normalized[field] = []
        for field in (
            "steps",
            "specialists",
            "leave_reports",
            "employee_searches",
            "document_ids",
        ):
            if field in normalized:
                normalized[field] = decode_json_container(normalized[field], list)
        for field in ("leave_reports", "employee_searches"):
            if isinstance(normalized.get(field), list):
                normalized[field] = [
                    decode_json_container(item, dict) for item in normalized[field]
                ]
        return normalized

    @model_validator(mode="after")
    def consistent_scope(self):
        self.specialists = list(dict.fromkeys(self.specialists))
        self.document_ids = list(dict.fromkeys(self.document_ids))
        if (
            self.leave_reports or self.employee_searches
        ) and "sql" not in self.specialists:
            raise ValueError("SQL scope requires the sql specialist.")
        if self.document_ids and "documents" not in self.specialists:
            raise ValueError("Document scope requires the documents specialist.")
        for report in self.leave_reports:
            if report.start_month > report.end_month:
                raise ValueError("start_month must be on or before end_month.")
            if report.department and report.employee_id is not None:
                raise ValueError("Use department or employee_id, not both.")
        return self


class Plan(PlanProposal):
    plan_id: str
    version: int = Field(ge=1)
    turn_id: str


class RetryRequest(Contract):
    client_request_id: str = Field(min_length=1)


class TurnRequest(RetryRequest):
    question: str = Field(min_length=1)


class ProposalRequest(Contract):
    client_request_id: str = Field(min_length=1)
    proposal: PlanProposal


class ClarificationRequest(Contract):
    client_request_id: str = Field(min_length=1)
    question: str = Field(min_length=1)


class DecisionRequest(Contract):
    client_request_id: str = Field(min_length=1)
    turn_id: str
    interrupt_id: str
    plan_version: int = Field(ge=0)
    decision: Literal["approve", "request_changes", "cancel", "clarify"]
    feedback: str = ""

    @model_validator(mode="after")
    def require_feedback(self):
        if (
            self.decision in {"request_changes", "clarify"}
            and not self.feedback.strip()
        ):
            raise ValueError("Feedback is required for clarification or changes.")
        return self


# Public responses deliberately exclude private checkpoint messages and receipts.
class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class APIError(ResponseModel):
    code: str
    message: str
    retryable: bool = False


class ErrorResponse(ResponseModel):
    detail: str
    error: APIError


class Message(ResponseModel):
    role: Literal["user", "assistant"]
    content: str


class PendingInterrupt(ResponseModel):
    id: str
    type: Literal["approval", "clarification"]
    payload: dict


class SQLResult(ResponseModel):
    columns: list[str]
    rows: list[dict]
    filters: dict
    units: dict
    row_count: int
    truncated: bool
    period: dict | None = None
    available_period: dict | None = None
    metric: str | None = None
    group_by: str | None = None
    sort_by: str | None = None
    sort_order: str | None = None


class SourceReference(ResponseModel):
    document_id: str
    filename: str
    page: int = Field(ge=1)
    chunk_id: str
    score: float
    snippet: str = ""
    source_url: str


class ThreadResponse(ResponseModel):
    message_sources: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    thread_id: str
    turn_id: str | None
    run_id: str | None
    status: Literal[
        "planning",
        "needs_clarification",
        "awaiting_approval",
        "running",
        "completed",
        "cancelled",
        "failed",
    ]
    messages: list[Message]
    plan_version: int
    plan: Plan | None
    pending_interrupt: PendingInterrupt | None
    approval_decision: str | None
    progress: list[str]
    result_references: dict
    error: APIError | None
    answer: str | None = None
    sql_results: list[SQLResult] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def include_evidence(cls, state):
        if not isinstance(state, dict):
            return state
        state = dict(state)
        # Older checkpoints classified unrecognized provider failures as terminal.
        error = state.get("error") or {}
        if error.get("code") == "provider_error" and error.get("recoverable"):
            state["error"] = {**error, "retryable": True}
        messages = state.get("messages", [])
        state["answer"] = (
            messages[-1]["content"]
            if state.get("status") == "completed"
            and messages
            and messages[-1]["role"] == "assistant"
            else None
        )
        results = list(state.get("result_references", {}).values())
        state["sql_results"] = [
            r for r in results if isinstance(r, dict) and "columns" in r
        ]
        sources = {}
        for result in results:
            for excerpt in (
                result.get("excerpts", []) if isinstance(result, dict) else []
            ):
                source = dict(excerpt)
                source.setdefault("snippet", source.get("text", ""))
                source.setdefault(
                    "source_url",
                    f"/documents/{source['document_id']}/file#page={source['page']}",
                )
                sources[source["chunk_id"]] = source
        state["sources"] = list(sources.values())
        return state


class ThreadListResponse(ResponseModel):
    threads: list[ThreadResponse]


class DocumentGeneration(ResponseModel):
    filename: str
    content_hash: str
    generation: str | None = None
    collection: str | None = None
    dimensions: int | None = None
    configuration: dict | None = None
    page_count: int | None = None
    ocr_pages: list[int] = Field(default_factory=list)
    chunk_count: int | None = None


class DocumentResponse(ResponseModel):
    document_id: str | None = None
    filename: str
    status: Literal[
        "indexing",
        "ready",
        "ready_with_warnings",
        "failed",
        "encrypted",
        "empty",
        "needs_ocr",
        "rejected",
    ]
    page_count: int | None = None
    ocr_pages: list[int] = Field(default_factory=list)
    error: str | None = None
    warning: str | None = None
    active: DocumentGeneration | None = None
    candidate: DocumentGeneration | None = None
    duplicate: bool = False


class DocumentListResponse(ResponseModel):
    documents: list[DocumentResponse]
    partial_pdf_behavior: str = (
        "Readable pages are searchable; pages needing OCR are excluded."
    )


class DocumentRemovalResponse(ResponseModel):
    document_id: str
    status: Literal["removed"]
    vectors_retained: Literal[True] = True


class HealthResponse(ResponseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, bool]


class ActivityResponse(ResponseModel):
    answer_text: str = ""
    run_id: str | None
    status: str
    active: bool
    stage: str
    message: str
    completed_tools: list[str] = Field(default_factory=list)
    todos: list[dict] = Field(default_factory=list)
