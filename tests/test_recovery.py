"""Crash boundaries, stream privacy, and reconnects with the real locked graph."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from test_agents import approve, call, proposal, providers

from app import main, sql_tools
from app.activity import record_update
from app.runtime import Conflict, ThreadRuntime
from app.ui_client import activity_label, decision_body


class ProcessStopped(BaseException):
    """Simulate process loss without translating it into a provider error."""


def models():
    plan = proposal(["sql"])
    return providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                call("task", subagent_type="sql", description="Approved report"),
                AIMessage(
                    content="Engineering took 11.0 annual leave days in Q3 2025."
                ),
            ],
            "sql": [
                call("run_leave_report", request=plan["leave_reports"][0]),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )


@pytest.mark.parametrize(
    "boundary", ["initial_input", "decision", "after_read", "after_graph"]
)
def test_restart_active_run_resumes_saved_work_once(
    tmp_path, employee_db, monkeypatch, boundary
):
    clients = models()
    read = Mock(wraps=sql_tools.run_leave_report)
    monkeypatch.setattr(sql_tools, "run_leave_report", read)
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    tid = runtime.create_thread()["thread_id"]
    if boundary == "initial_input":
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "_run_agent", Mock(side_effect=ProcessStopped()))
            with pytest.raises(ProcessStopped):
                runtime.start_turn(tid, "q", "Leave?")
    else:
        state = runtime.start_turn(tid, "q", "Leave?")
        assert not read.called
        if boundary == "after_read":

            def stop(messages):
                raise ProcessStopped()

            clients.groq_chat.scripts["sql"].insert(1, stop)
            # The parent task may re-enter the specialist after restart. Either
            # path must reuse the durable approved read.
            clients.groq_chat.scripts["sql"].extend(
                [
                    call(
                        "run_leave_report",
                        request=proposal(["sql"])["leave_reports"][0],
                    ),
                    AIMessage(content="11.0 days"),
                ]
            )
        with monkeypatch.context() as patch:
            if boundary == "decision":
                patch.setattr(runtime, "_run_agent", Mock(side_effect=ProcessStopped()))
            elif boundary == "after_graph":
                patch.setattr(
                    runtime, "_finish_agent", Mock(side_effect=ProcessStopped())
                )
            with pytest.raises(ProcessStopped):
                approve(runtime, state)
    before = runtime.metadata.read(tid)
    runtime.close()
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        failed = runtime.get(tid)
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "run_interrupted"
        assert failed["error"]["retryable"]
        assert failed["plan"] == before["plan"]
        assert failed["result_references"] == before["result_references"]
        assert not runtime.activity(tid)["active"]
        state = runtime.retry_agent(tid, "retry")
        if boundary == "initial_input":
            assert state["status"] == "awaiting_approval"
            assert not read.called
            state = approve(runtime, state)
        assert state["status"] == "completed"
        assert read.call_count == 1
        assert state["approval_decision"] == "approve"
        assert len(state["result_references"]) == 1
        assert runtime.retry_agent(tid, "retry")["status"] in {
            "completed",
            "awaiting_approval",
        }
        with pytest.raises(Conflict):
            runtime.retry_agent(tid, "another-retry")
    finally:
        runtime.close()


def test_committed_unreviewed_proposal_still_requires_approval(
    tmp_path, employee_db, monkeypatch
):
    clients = models()
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    tid = runtime.create_thread()["thread_id"]
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_finish_agent", Mock(side_effect=ProcessStopped()))
        with pytest.raises(ProcessStopped):
            runtime.start_turn(tid, "q", "Leave?")
    runtime.close()
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        state = runtime.retry_agent(tid, "retry")
        assert state["status"] == "awaiting_approval"
        assert state["approval_decision"] is None
        assert not state["result_references"]
        assert len(clients.gemini_chat.seen) == 1  # No new model call on recovery.
        state = approve(runtime, state, "cancel")
        with pytest.raises(Conflict):
            runtime.retry_agent(tid, "retry-cancelled")
        assert not state["result_references"]
    finally:
        runtime.close()


def test_restart_during_revision_never_approves_new_scope(
    tmp_path, employee_db, monkeypatch
):
    clients = models()
    revised = {**proposal(["sql"]), "goal": "Revised report"}
    clients.gemini_chat.scripts["parent"][1:] = [call("submit_plan", plan=revised)]
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    tid = runtime.create_thread()["thread_id"]
    state = runtime.start_turn(tid, "q", "Leave?")
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_run_agent", Mock(side_effect=ProcessStopped()))
        with pytest.raises(ProcessStopped):
            approve(runtime, state, "request_changes", feedback="Revise the goal")
    runtime.close()
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        state = runtime.retry_agent(tid, "retry")
        assert state["status"] == "awaiting_approval"
        assert state["plan_version"] == 2
        assert state["plan"]["goal"] == "Revised report"
        assert state["approval_decision"] is None
        assert not state["result_references"]
        assert {role for role, _ in clients.groq_chat.seen} == {"parent"}
    finally:
        runtime.close()


def test_graph_progress_is_durable_public_and_run_isolated(tmp_path):
    runtime = ThreadRuntime(tmp_path)
    state = runtime.create_thread()
    state.update(turn_id="t", run_id="r", status="running", plan=proposal(["sql"]))
    runtime.save_agent_state(state)
    tid = state["thread_id"]
    record_update(
        runtime.metadata,
        state,
        (),
        {
            "tools": {
                "messages": [
                    ToolMessage(
                        content="secret SQL results",
                        name="run_leave_report",
                        tool_call_id="x",
                    ),
                    ToolMessage(
                        content="secret failure",
                        name="find_employees",
                        tool_call_id="y",
                        status="error",
                    ),
                    AIMessage(content="secret reasoning"),
                ],
                "todos": [
                    {"content": "Read approved sources", "status": "completed"},
                    {"content": "Synthesize evidence", "status": "pending"},
                    {"content": "secret scratch work", "status": "completed"},
                ],
            }
        },
    )
    record_update(
        runtime.metadata,
        state,
        ("tools:child",),
        {
            "tools": {
                "todos": [{"content": "Synthesize evidence", "status": "completed"}],
                "messages": [
                    ToolMessage(
                        content="secret file", name="write_file", tool_call_id="z"
                    )
                ],
            }
        },
    )
    activity = runtime.activity(tid)
    assert activity["completed_tools"] == ["Leave report retrieved"]
    assert activity["todos"] == [
        {"content": "Read approved sources", "status": "completed"},
        {"content": "Synthesize evidence", "status": "pending"},
    ]
    assert "secret" not in json.dumps(activity)
    assert "1/2 steps complete" in activity_label(activity)
    runtime.close()
    runtime = ThreadRuntime(tmp_path)
    try:
        assert runtime.activity(tid)["todos"] == activity["todos"]
        state.update(run_id="new", status="running")
        runtime.metadata.save(state)
        assert not runtime.activity(tid)["completed_tools"]
        assert not runtime.activity(tid)["todos"]
    finally:
        runtime.close()


def test_stream_progress_reconnect_and_repeated_decision(
    tmp_path, employee_db, monkeypatch
):
    started, release = Event(), Event()
    clients = models()

    def finish(messages):
        started.set()
        assert release.wait(10)
        return AIMessage(content="Engineering: 11.0 days, Q3 2025.")

    clients.gemini_chat.scripts["parent"][-1:] = [
        call(
            "write_todos",
            todos=[
                {"content": "Read approved sources", "status": "completed"},
                {"content": "Synthesize evidence", "status": "in_progress"},
            ],
        ),
        finish,
    ]
    read = Mock(wraps=sql_tools.run_leave_report)
    monkeypatch.setattr(sql_tools, "run_leave_report", read)
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(main, "load_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(main, "initialize_providers", lambda settings: clients)
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        main.app.state.runtime.db_path = employee_db
        tid = client.post("/threads").json()["thread_id"]
        path = f"/threads/{tid}"
        state = client.post(
            path + "/messages",
            json={
                "client_request_id": "q",
                "question": "Leave?",
            },
        ).json()
        assert state["status"] == "awaiting_approval"  # HTTP released for human input.
        assert not read.called
        # A fresh connection reads the pending decision from persisted state.
        assert (
            client.get(path).json()["pending_interrupt"] == state["pending_interrupt"]
        )
        body = decision_body(state, "approve")
        future = executor.submit(client.post, path + "/resume", json=body)
        try:
            assert started.wait(10)
            activity = client.get(path + "/activity").json()
            assert "Leave report retrieved" in activity["completed_tools"]
            assert "Specialist work completed" in activity["completed_tools"]
            assert activity["todos"][0]["status"] == "completed"
            assert activity["todos"][1]["status"] == "in_progress"
            assert activity["active"]
            # A double click cannot launch another run while the first is active.
            assert client.post(path + "/resume", json=body).status_code == 409
        finally:
            release.set()
        future.result(timeout=10)  # Simulate discarding the response on disconnect.
        reopened = client.get(path).json()
        assert reopened["answer"] == "Engineering: 11.0 days, Q3 2025."
        assert reopened["status"] == "completed"
        assert client.post(path + "/resume", json=body).json() == reopened
        assert read.call_count == 1
        assert client.get(path + "/activity").json()["message"] == "Done"


@pytest.fixture(autouse=True)
def exercise_deep_agent_fallback(monkeypatch):
    """Keep coverage of delegated workflows and their checkpoint/guard hooks."""
    monkeypatch.setattr("app.runtime.supports_direct_reports", lambda state: False)
