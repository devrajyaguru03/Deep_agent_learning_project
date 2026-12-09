"""Safe provider errors and repeatable steps for the future thread runtime.

These helpers return JSON-compatible state updates. Durable storage and approval
validation belong to Phase 4; this module never grants or changes approval.
"""

import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import httpx
from google.genai.errors import APIError as GeminiAPIError
from groq import APIError as GroqAPIError
from langchain_core.exceptions import ModelError
from langchain_google_genai._common import GoogleGenerativeAIError
from ollama import ResponseError as OllamaResponseError


class RequestBudgetExceeded(RuntimeError):
    """Local preflight stopped a request before calling the provider."""


PROVIDER_ERRORS = (
    RequestBudgetExceeded,
    GeminiAPIError,
    GroqAPIError,
    OllamaResponseError,
    ModelError,
    GoogleGenerativeAIError,
    httpx.HTTPError,
    TimeoutError,
    ConnectionError,
)


def is_tool_generation_error(error: Exception) -> bool:
    """Recognize rejected tool-call output across Groq and Ollama, including wrapped errors."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, GroqAPIError):
            msg = (error.message or "").strip()
            if msg.startswith(
                (
                    "Parsing failed. The model generated output that could not be parsed.",
                    "Failed to parse tool call arguments as JSON",
                    "Tool choice is none, but model called a tool",
                )
            ) or ("tool call" in msg.lower() and "parse" in msg.lower()):
                return True
        if isinstance(error, OllamaResponseError):
            err_text = str(getattr(error, "error", "") or error).lower()
            if "tool" in err_text and any(
                marker in err_text for marker in ("parse", "json", "invalid", "unmarshal")
            ):
                return True
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            detail = body.get("error", body)
            if isinstance(detail, dict) and detail.get("code") == "tool_use_failed":
                return True
        error = error.__cause__ or error.__context__
    return False


def provider_error(provider: str, error: Exception) -> dict:
    """Classify SDK errors without exposing response bodies or credentials."""
    causes = []
    current = error
    while current is not None and id(current) not in {id(e) for e in causes}:
        causes.append(current)
        current = current.__cause__ or current.__context__
    statuses = {
        status
        for cause in causes
        for status in [
            getattr(cause, "status_code", None),
            getattr(cause, "code", None),
        ]
        if type(status) is int
    }
    names = {type(cause).__name__ for cause in causes}
    invalid_key = any(
        marker in str(cause).lower()
        for cause in causes
        for marker in ("api_key_invalid", "api key not valid", "invalid api key")
    )
    if (
        invalid_key
        or statuses & {401, 403}
        or names
        & {
            "AuthenticationError",
            "PermissionDeniedError",
            "ModelAuthenticationError",
            "ModelPermissionDeniedError",
        }
    ):
        code, retryable, message = (
            "authentication",
            False,
            "Check the configured API key and model permissions.",
        )
    elif 404 in statuses or "ModelNotFoundError" in names:
        code, retryable, message = (
            "model_unavailable",
            False,
            "Check the configured model name and account access.",
        )
    elif "RequestBudgetExceeded" in names:
        code, retryable, message = (
            "request_too_large",
            False,
            (
                "The request exceeds the configured token budget before contacting the provider. "
                "Use a focused report or start a new conversation. If your account supports a "
                "higher limit, update PROVIDER_REQUEST_TOKEN_BUDGET and restart the backend."
            ),
        )
    elif 413 in statuses or names & {"ModelContextWindowExceededError"}:
        code, retryable, message = (
            "request_too_large",
            False,
            (
                "The request exceeds the provider's input/token budget. Start a new conversation "
                "or request a smaller report. If it persists, use a model/account with a higher token limit."
            ),
        )
    elif is_tool_generation_error(error):
        code, retryable, message = (
            "tool_generation_failed",
            True,
            (
                "The model could not generate a valid tool call. "
                "Retry this step; if it persists, use a different tool-calling model."
            ),
        )
    elif 400 in statuses or "ModelInvalidRequestError" in names:
        code, retryable, message = (
            "invalid_request",
            False,
            "Check the model configuration and request arguments.",
        )
    elif any(
        isinstance(cause, (TimeoutError, httpx.TimeoutException)) for cause in causes
    ) or names & {"APITimeoutError", "ModelTimeoutError"}:
        code, retryable, message = (
            "timeout",
            True,
            "The request timed out. Retry this step.",
        )
    elif 429 in statuses or names & {"RateLimitError", "ModelRateLimitError"}:
        code, retryable, message = (
            "rate_limit",
            True,
            "Provider rate limit reached. Retry after a delay.",
        )
    elif (
        any(status >= 500 for status in statuses)
        or any(
            isinstance(cause, (ConnectionError, httpx.TransportError))
            for cause in causes
        )
        or names & {"APIConnectionError", "ModelConnectionError", "ModelAPIError"}
    ):
        code, retryable, message = (
            "unavailable",
            True,
            "Provider temporarily unavailable. Retry this step.",
        )
    else:
        code, retryable, message = (
            "provider_error",
            False,
            "Provider request failed. Check the provider configuration before retrying.",
        )
    return {
        "provider": provider,
        "code": code,
        "message": message,
        "retryable": retryable,
        "recoverable": True,
    }


def provider_diagnostics(error: Exception) -> dict:
    """Allowlisted failure metadata, never raw error text, identifiers or bodies."""
    result = {"exception_type": type(error).__name__}
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        status = getattr(error, "status_code", None)
        if type(status) is int:
            result["provider_status"] = status
        body = getattr(error, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else None
        if isinstance(detail, dict):
            code = detail.get("code")
            if code in (
                "rate_limit_exceeded",
                "tool_use_failed",
                "context_length_exceeded",
            ):
                result["provider_code"] = code
            message = detail.get("message")
            if isinstance(message, str):
                match = re.search(r"Limit\s+(\d+),\s*Requested\s+(\d+)", message)
                if match:
                    result.update(
                        token_limit=int(match[1]), requested_tokens=int(match[2])
                    )
        error = error.__cause__ or error.__context__
    return result


def execute_provider_step(
    state: dict, step_id: str, provider: str, operation: Callable[[], Any]
) -> dict:
    """Return a state update, reusing results when retrying the same approved turn.

    The caller must scope step IDs to an immutable turn/plan version and enforce
    approval before calling. Unexpected application and framework exceptions
    propagate, including LangGraph interrupts.
    """
    updated = deepcopy(state)
    results = updated.setdefault("completed_results", {})
    if step_id in results:
        return updated
    try:
        result = operation()
    except PROVIDER_ERRORS as error:
        updated.update(
            status="failed",
            error={
                **provider_error(provider, error),
                "step_id": step_id,
            },
        )
    else:
        results[step_id] = result
        updated.update(status="running", error=None)
    return updated
