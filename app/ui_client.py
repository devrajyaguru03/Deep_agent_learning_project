"""Small HTTP boundary for the Streamlit client; never initializes backend services."""

import re
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.parse import urlsplit
from uuid import uuid4

import httpx


class APIError(Exception):
    def __init__(self, message, *, retryable=False, status=None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class APIClient:
    def __init__(self, base_url, *, transport=None):
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    def request(self, method, path, **kwargs):
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=httpx.Timeout(600, connect=5),
                transport=self.transport,
            ) as client:
                response = client.request(method, path, **kwargs)
        except httpx.RequestError:
            raise APIError(
                "Cannot reach FastAPI. Check that the backend is running, then retry.",
                retryable=True,
            ) from None
        if response.is_error:
            try:
                error = response.json().get("error", {})
            except (ValueError, AttributeError):
                error = {}
            if not isinstance(error, dict):
                error = {}
            raise APIError(
                error.get(
                    "message", "The backend request failed. Refresh the current state."
                ),
                retryable=error.get("retryable", response.status_code >= 500),
                status=response.status_code,
            )
        try:
            return response.json()
        except ValueError:
            raise APIError(
                "The backend returned an invalid response. Refresh and retry.",
                retryable=True,
            ) from None

    def request_with_progress(
        self, method, path, on_activity, *, on_text=None, **kwargs
    ):
        """Keep a synchronous mutation in flight while the caller renders real activity."""
        parts = path.strip("/").split("/")
        thread_id = parts[1] if len(parts) > 2 and parts[0] == "threads" else None
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.request, method, path, **kwargs)
            last_text = ""
            while not wait([future], timeout=0.25).done:
                if thread_id:
                    try:
                        activity = self.request("GET", f"/threads/{thread_id}/activity")
                        if activity["active"]:
                            on_activity(activity_label(activity))
                            text = activity.get("answer_text", "")
                            if on_text and text != last_text:
                                on_text(text)
                                last_text = text
                    except APIError:
                        # The mutation's response remains authoritative on connection loss.
                        pass
            return future.result()

    def source_url(self, path):
        # Only open backend-owned PDF routes, even when an answer contains a URL.
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc:
            return None
        if not re.fullmatch(
            r"/(?:documents/[A-Za-z0-9_-]+/file|threads/[A-Za-z0-9_-]+/reports/[A-Za-z0-9_-]+)",
            parsed.path,
        ):
            return None
        return self.base_url + path


def approval_reply(text):
    """Recognize explicit consent; conditional replies become revision feedback."""
    normalized = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    normalized = " ".join(normalized.split())
    if normalized in {
        "yes",
        "yes please",
        "yes go ahead",
        "go ahead",
        "go on",
        "approved",
        "approve",
        "i approve",
        "please proceed",
        "proceed",
        "looks good",
        "sure go ahead",
        "yes do it",
        "that looks good",
        "yes please proceed",
        "okay",
        "ok",
        "ok proceed",
        "alright",
        "sure",
        "yep",
        "yeah",
        "sounds good",
        "yes please go ahead",
        "confirmed",
        "confirm",
    }:
        return "approve"
    if normalized in {
        "no",
        "nope",
        "no thanks",
        "no thank you",
        "cancel",
        "cancel it",
        "cancel turn",
        "no cancel it",
        "stop",
        "stop please",
        "abort",
        "never mind",
        "nevermind",
    }:
        return "cancel"
    if re.search(
        r"\b(but|instead|change|only|rather|use|include|exclude|switch|modify|revise|update|filter)\b",
        normalized,
    ):
        return "request_changes"
    return None


def activity_label(activity):
    parts = [activity["message"], *activity.get("completed_tools", [])]
    todos = activity.get("todos", [])
    if todos:
        done = sum(todo["status"] == "completed" for todo in todos)
        parts.append(f"{done}/{len(todos)} steps complete")
    return " · ".join(parts)


def decision_body(state, decision, feedback=""):
    return {
        "client_request_id": str(uuid4()),
        "turn_id": state["turn_id"],
        "interrupt_id": state["pending_interrupt"]["id"],
        "plan_version": state["plan_version"],
        "decision": decision,
        "feedback": feedback.strip(),
    }


def chat_disabled(state):
    return (
        bool(state.get("pending_interrupt"))
        or state["status"]
        in {"planning", "running", "needs_clarification", "awaiting_approval"}
        and bool(state.get("turn_id"))
    )
