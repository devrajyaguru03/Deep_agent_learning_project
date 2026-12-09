"""Phase 7 public contracts, durable API flow, execution limits and safe errors."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from test_agents import call, proposal, providers
from test_documents import LEAVE, FakeEmbeddings, pdf_bytes

from app import main
from app.runtime import ThreadRuntime


def resume_body(state, decision="approve", request_id="approve", feedback=""):
    return {
        "client_request_id": request_id,
        "turn_id": state["turn_id"],
        "interrupt_id": state["pending_interrupt"]["id"],
        "plan_version": state["plan_version"],
        "decision": decision,
        "feedback": feedback,
    }


def test_openapi_contracts_and_docs(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    for path, method in [
        ("/health", "get"),
        ("/threads", "get"),
        ("/threads", "post"),
        ("/threads/{thread_id}", "get"),
        ("/threads/{thread_id}/messages", "post"),
        ("/threads/{thread_id}/resume", "post"),
        ("/documents", "get"),
        ("/documents", "post"),
        ("/documents/{document_id}/retry", "post"),
        ("/documents/{document_id}", "delete"),
    ]:
        operation = schema["paths"][path][method]
        assert (
            "$ref"
            in operation["responses"]["200"]["content"]["application/json"]["schema"]
        )
    assert {"interrupt_id", "plan_version", "turn_id"} <= set(
        schema["components"]["schemas"]["DecisionRequest"]["required"]
    )
    assert schema["paths"]["/threads/{thread_id}/turns"]["post"]["deprecated"]


def test_health_uses_only_local_storage(client, monkeypatch, tmp_path):
    main.app.state.providers = Mock()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert all(response.json()["checks"].values())
    assert not main.app.state.providers.mock_calls
    missing = tmp_path / "missing.sqlite3"
    main.app.state.runtime.db_path = missing
    response = client.get("/health")
    assert response.status_code == 503
    assert not response.json()["checks"]["employee_database"]
    assert not missing.exists()
    monkeypatch.setattr(
        main.app.state.documents.vectors.client,
        "heartbeat",
        Mock(side_effect=RuntimeError("secret")),
    )
    assert "secret" not in client.get("/health").text


def test_thread_listing_and_public_state(client):
    assert client.get("/threads").json() == {"threads": []}
    state = client.post("/threads").json()
    assert state["answer"] is None and state["sources"] == state["sql_results"] == []
    tid = state["thread_id"]
    state = client.post(
        f"/threads/{tid}/messages",
        json={"client_request_id": "q", "question": "Leave?"},
    ).json()
    assert "last_request" not in state and "pause_type" not in state
    assert client.get("/threads").json()["threads"] == [state]
    assert client.get(f"/threads/{tid}").json() == state


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"client_request_id": "q", "question": "   "},
        {"client_request_id": "", "question": "Leave?"},
        {"client_request_id": "q", "question": {"api_key": "secret-token"}},
        {"client_request_id": "q", "question": "Leave?", "api_key": "secret-token"},
        {"client_request_id": "q", "question": "Leave?", "secret-token": "value"},
    ],
)
def test_invalid_message_contracts_are_safe(client, body):
    tid = client.post("/threads").json()["thread_id"]
    response = client.post(f"/threads/{tid}/messages", json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert "secret-token" not in response.text


@pytest.mark.parametrize(
    "changes",
    [
        {"interrupt_id": None},
        {"plan_version": -1},
        {"decision": "invalid"},
        {"decision": "request_changes", "feedback": "  "},
        {"decision": "clarify", "feedback": ""},
    ],
)
def test_malformed_decisions(client, changes):
    tid = client.post("/threads").json()["thread_id"]
    body = {
        "client_request_id": "d",
        "turn_id": "turn",
        "interrupt_id": "i",
        "plan_version": 1,
        "decision": "approve",
    } | changes
    response = client.post(f"/threads/{tid}/resume", json=body)
    assert (
        response.status_code == 422
        and response.json()["error"]["code"] == "validation_error"
    )


def test_missing_resources_and_stale_decision(client):
    for url in ["/threads/missing", "/documents/missing/file"]:
        response = client.get(url)
        assert (
            response.status_code == 404
            and response.json()["error"]["code"] == "not_found"
        )
    tid = client.post("/threads").json()["thread_id"]
    body = {
        "client_request_id": "d",
        "turn_id": "wrong",
        "interrupt_id": "wrong",
        "plan_version": 1,
        "decision": "approve",
    }
    response = client.post(f"/threads/{tid}/resume", json=body)
    assert (
        response.status_code == 409 and response.json()["error"]["code"] == "conflict"
    )
    assert (
        client.post(
            "/threads/missing/messages",
            json={"client_request_id": "q", "question": "Leave?"},
        ).status_code
        == 404
    )


def test_busy_threads_return_conflict_and_allow_reads(client):
    runtime = main.app.state.runtime
    tid = client.post("/threads").json()["thread_id"]
    entered, release = Event(), Event()

    def hold_lock():
        with runtime.lock(tid):
            entered.set()
            assert release.wait(5)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(hold_lock)
        assert entered.wait(5)
        try:
            response = client.post(
                f"/threads/{tid}/messages",
                json={"client_request_id": "q", "question": "Leave?"},
            )
            assert response.status_code == 409 and "busy" in response.json()["detail"]
            assert client.get(f"/threads/{tid}").status_code == 200
            assert client.get("/threads").status_code == 200
        finally:
            release.set()
        future.result()


def test_safe_provider_and_unexpected_http_failures(client, monkeypatch):
    secret = "private API key and local secret contents"
    for error, code, status in [
        (TimeoutError(secret), "timeout", 502),
        (RuntimeError(secret), "internal_error", 500),
    ]:
        monkeypatch.setattr(
            main.app.state.runtime, "create_thread", Mock(side_effect=error)
        )
        isolated = TestClient(main.app, raise_server_exceptions=False)
        try:
            response = isolated.post("/threads")
            assert response.status_code == status
            assert response.json()["error"]["code"] == code
            assert secret not in response.text

        finally:
            isolated.close()


def test_full_api_flow_reconnect_revision_mixed_evidence_and_retry(
    tmp_path, employee_db, monkeypatch
):
    plan = proposal(["sql", "documents"])
    revised = {**plan, "goal": "Revised mixed report"}
    scripts = {
        "parent": [
            call("clarify", question="Which period and metric?"),
            # Plans are supplied after upload assigns the document ID.
        ],
        "sql": [
            call("run_leave_report", request=plan["leave_reports"][0]),
            TimeoutError("secret-provider-credential"),
            call("run_leave_report", request=plan["leave_reports"][0]),
            lambda messages: AIMessage(content=messages[-1].content),
        ],
        "documents": [
            # Document ID is supplied below.
        ],
    }
    clients = providers(scripts)
    clients.embeddings = FakeEmbeddings()
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path / "api")
    monkeypatch.setattr(
        main,
        "load_settings",
        lambda: SimpleNamespace(
            gemini_embedding_model="fake",
            document_admin_api_key=SecretStr("test-admin"),
        ),
    )
    monkeypatch.setattr(main, "initialize_providers", lambda settings: clients)
    with TestClient(main.app, headers={"X-Document-Admin-Key": "test-admin"}) as client:
        main.app.state.runtime.db_path = employee_db
        doc = client.post(
            "/documents", files={"files": ("leave_policy.pdf", pdf_bytes([LEAVE]))}
        ).json()["documents"][0]
        plan["document_ids"] = revised["document_ids"] = [doc["document_id"]]
        clients.gemini_chat.scripts["parent"].extend(
            [
                call("submit_plan", plan=plan),
                call("submit_plan", plan=revised),
                call("task", subagent_type="sql", description="Approved report"),
                call(
                    "task",
                    subagent_type="documents",
                    description="Approved entitlement",
                ),
                AIMessage(
                    content="Engineering took 11.0 annual leave days in Q3 2025. Entitlement: 24 days (leave_policy.pdf, PDF page 1)."
                ),
            ]
        )
        clients.gemini_chat.scripts["documents"].extend(
            [
                call(
                    "search_policy_documents",
                    query="annual entitlement",
                    document_ids=[doc["document_id"]],
                ),
                lambda messages: AIMessage(content=messages[-1].content),
            ]
        )
        tid = client.post("/threads").json()["thread_id"]
        base = f"/threads/{tid}"
        state = client.post(
            base + "/messages",
            json={
                "client_request_id": "q",
                "question": "Engineering leave and entitlement?",
            },
        ).json()
        assert (
            state["status"] == "needs_clarification" and not state["result_references"]
        )
    with TestClient(main.app, headers={"X-Document-Admin-Key": "test-admin"}) as client:
        main.app.state.runtime.db_path = employee_db
        assert client.get(base).json() == state
        assert client.get("/threads").json()["threads"] == [state]
        state = client.post(
            base + "/resume",
            json=resume_body(state, "clarify", "clarify", "Q3 2025 annual leave"),
        ).json()
        assert state["status"] == "awaiting_approval" and state["plan_version"] == 1
        state = client.post(
            base + "/resume",
            json=resume_body(state, "request_changes", "revise", "Revise goal"),
        ).json()
        assert state["plan_version"] == 2 and not state["sql_results"]
    with TestClient(main.app, headers={"X-Document-Admin-Key": "test-admin"}) as client:
        main.app.state.runtime.db_path = employee_db
        assert client.get(base).json() == state
        decision = resume_body(state)
        response = client.post(base + "/resume", json=decision)
        assert response.status_code == 200
        state = response.json()
        assert state["status"] == "failed" and state["error"]["code"] == "timeout"
        assert "secret-provider" not in response.text
        assert state["sql_results"][0]["rows"] == [{"leave_days": 11.0}]
        assert client.post(base + "/resume", json=decision).json() == state
        state = client.post(base + "/retry", json={"client_request_id": "retry"}).json()
        assert state["status"] == "completed" and "11.0" in state["answer"]
        assert state["plan"]["version"] == 2
        assert len(state["sql_results"]) == 1
        assert state["sources"][0]["filename"] == "leave_policy.pdf"
        assert state["sources"][0]["page"] == 1
        assert "24" in state["sources"][0]["snippet"]
        assert client.get(state["sources"][0]["source_url"]).status_code == 200
        assert "last_request" not in state
        assert client.get(base).json() == state
        assert (
            client.post(
                base + "/resume", json={**decision, "client_request_id": "stale"}
            ).status_code
            == 409
        )


def test_graph_timeout_is_recoverable_and_keeps_checkpoint(tmp_path, employee_db):
    def slow_response(messages):
        sleep(0.05)
        return AIMessage(content="Slow model result")

    clients = providers(
        {"parent": [slow_response, AIMessage(content="Recovered answer")]}
    )
    runtime = ThreadRuntime(
        tmp_path,
        db_path=employee_db,
        providers=clients,
        graph_step_timeout_seconds=0.01,
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Help")
        assert state["status"] == "failed" and state["error"]["code"] == "timeout"
        assert state["error"]["retryable"]
        runtime.graph_step_timeout_seconds = 10
        state = runtime.retry_agent(tid, "retry")
        assert state["status"] == "completed"
    finally:
        runtime.close()


def test_iteration_limit_is_configurable_and_not_retryable(tmp_path, employee_db):
    clients = providers({"parent": [call("get_employee_schema")] * 10})
    runtime = ThreadRuntime(
        tmp_path, db_path=employee_db, providers=clients, graph_recursion_limit=2
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Loop")
        assert (
            state["status"] == "failed" and state["error"]["code"] == "iteration_limit"
        )
        assert state["error"]["retryable"] is False
        from app.runtime import Conflict

        with pytest.raises(Conflict):
            runtime.retry_agent(tid, "retry")
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "setting,value",
    [
        ("graph_step_timeout_seconds", 0),
        ("graph_step_timeout_seconds", 1801),
        ("graph_recursion_limit", 0),
        ("graph_recursion_limit", 1001),
    ],
)
def test_invalid_execution_settings(setting, value):
    from pydantic import ValidationError

    from app.settings import Settings

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            google_api_key="fake",
            groq_api_key="fake",
            gemini_chat_model="fake",
            groq_chat_model="fake",
            gemini_embedding_model="fake",
            **{setting: value},
        )


def test_resume_cancellation_and_duplicate_replay(client):
    tid = client.post("/threads").json()["thread_id"]
    base = f"/threads/{tid}"
    client.post(
        base + "/messages", json={"client_request_id": "q", "question": "Leave?"}
    )
    state = client.post(
        base + "/clarifications",
        json={"client_request_id": "ask", "question": "Which period?"},
    ).json()
    body = resume_body(state, "cancel", "cancel")
    cancelled = client.post(base + "/resume", json=body).json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["pending_interrupt"] is None
    assert not cancelled["result_references"]
    assert client.post(base + "/resume", json=body).json() == cancelled
    assert (
        client.post(
            base + "/resume", json={**body, "client_request_id": "stale"}
        ).status_code
        == 409
    )
    assert client.get(base).json() == cancelled
