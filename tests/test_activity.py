"""Real lifecycle activity is available during blocked model/tool execution."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from test_agents import ScriptedChat, call, proposal, providers

from app import main, sql_tools
from app.activity import STAGES, ActivityCallback, record_answer_chunk
from app.runtime import ThreadRuntime
from app.ui_client import APIClient, APIError, decision_body


def test_live_model_and_sql_activity_during_http_execution(
    tmp_path, employee_db, monkeypatch
):
    started, release = Event(), Event()
    report_started, report_release = Event(), Event()
    answer_started, answer_release = Event(), Event()
    plan = proposal(["sql"])

    def slow_plan(messages):
        started.set()
        assert release.wait(10)
        return call("submit_plan", plan=plan)

    original_report = sql_tools.run_leave_report

    def slow_report(**kwargs):
        report_started.set()
        assert report_release.wait(10)
        return original_report(**kwargs)

    models = providers(
        {
            "parent": [
                slow_plan,
                AIMessage(content="Engineering: 11.0 days"),
            ],
            "sql": [
                call("run_leave_report", request=plan["leave_reports"][0]),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )

    class StreamingChat(ScriptedChat):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            message = (
                self._generate(messages, stop, run_manager, **kwargs)
                .generations[0]
                .message
            )
            if message.content == "Engineering: 11.0 days":
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content="Engineering: ")
                )
                answer_started.set()
                assert answer_release.wait(10)
                yield ChatGenerationChunk(message=AIMessageChunk(content="11.0 days"))
            else:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=message.content, tool_calls=message.tool_calls
                    )
                )

    models.gemini_chat = StreamingChat(
        scripts=models.gemini_chat.scripts, expected_roles=["parent"]
    )
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path / "api")
    monkeypatch.setattr(main, "load_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(main, "initialize_providers", lambda settings: models)
    monkeypatch.setattr(sql_tools, "run_leave_report", slow_report)
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        main.app.state.runtime.db_path = employee_db
        tid = client.post("/threads").json()["thread_id"]
        try:
            future = executor.submit(
                client.post,
                f"/threads/{tid}/messages",
                json={"client_request_id": "q", "question": "secret-user-content"},
            )
            assert started.wait(10)
            activity = client.get(f"/threads/{tid}/activity").json()
            assert activity["active"] and activity["stage"] == "planning"
            assert activity["message"] == STAGES["planning"]
            assert "secret" not in str(activity)
            assert not client.get(f"/threads/{tid}").json()["result_references"]
        finally:
            release.set()
        state = future.result(timeout=10).json()
        activity = client.get(f"/threads/{tid}/activity").json()
        assert (
            not activity["active"]
            and activity["message"] == "Waiting for your approval"
        )
        try:
            future = executor.submit(
                client.post,
                f"/threads/{tid}/resume",
                json=decision_body(state, "approve"),
            )
            assert report_started.wait(10)
            activity = client.get(f"/threads/{tid}/activity").json()
            assert activity["active"] and activity["stage"] == "run_leave_report"
            assert activity["message"] == STAGES["run_leave_report"]
        finally:
            report_release.set()
        try:
            assert answer_started.wait(10)
            activity = client.get(f"/threads/{tid}/activity").json()
            assert activity["active"]
            assert activity["answer_text"] == "Engineering: "
            assert not future.done()
        finally:
            answer_release.set()
        assert future.result(timeout=10).json()["status"] == "completed"
        activity = client.get(f"/threads/{tid}/activity").json()
        assert not activity["active"] and activity["message"] == "Done"
        assert activity["answer_text"] == "Engineering: 11.0 days"
        assert client.get("/threads/missing/activity").status_code == 404


def test_stream_excludes_specialists_tools_and_reasoning_and_resets_message(tmp_path):
    runtime = ThreadRuntime(tmp_path)
    state = runtime.create_thread()
    state.update(run_id="r", status="running")
    runtime.metadata.save(state)
    context = {"langgraph_node": "model"}
    for namespace, message in [
        (("task:sql",), AIMessageChunk(content="private specialist text")),
        (
            (),
            AIMessageChunk(
                content=[{"type": "reasoning", "reasoning": "private thought"}]
            ),
        ),
        (
            (),
            AIMessageChunk(
                content="private tool text",
                tool_call_chunks=[
                    {"name": "task", "args": "{}", "id": "t", "index": 0}
                ],
            ),
        ),
    ]:
        record_answer_chunk(runtime.metadata, state, namespace, (message, context))
    assert runtime.activity(state["thread_id"])["answer_text"] == ""
    for text in ["There are ", "24 employees."]:
        record_answer_chunk(
            runtime.metadata,
            state,
            (),
            (AIMessageChunk(content=text, id="answer"), context),
        )
    assert (
        runtime.activity(state["thread_id"])["answer_text"] == "There are 24 employees."
    )
    record_answer_chunk(
        runtime.metadata,
        state,
        (),
        (AIMessageChunk(content="Fresh answer", id="new-answer"), context),
    )
    assert runtime.activity(state["thread_id"])["answer_text"] == "Fresh answer"
    state.update(run_id="new-run")
    runtime.metadata.save(state)
    assert runtime.activity(state["thread_id"])["answer_text"] == ""
    runtime.close()


def test_client_delivers_incremental_text_without_duplicate_updates(monkeypatch):
    release = Event()
    api = APIClient("http://localhost:8000")
    updates = []
    texts = iter(["There are ", "There are ", "There are 24 employees."])

    def request(method, path, **kwargs):
        if method == "POST":
            assert release.wait(5)
            return {"status": "completed"}
        return {
            "active": True,
            "message": "Preparing your answer…",
            "answer_text": next(texts),
        }

    def on_text(text):
        updates.append(text)
        if text.endswith("employees."):
            release.set()

    monkeypatch.setattr(api, "request", request)
    api.request_with_progress(
        "POST", "/threads/t/resume", lambda _: None, on_text=on_text
    )
    assert updates == ["There are ", "There are 24 employees."]


def test_activity_persistence_isolation_and_stale_run(tmp_path):
    runtime = ThreadRuntime(tmp_path)
    a = runtime.create_thread()
    b = runtime.create_thread()
    a.update(turn_id="turn", run_id="run", status="running")
    runtime.metadata.save(a)
    callback = ActivityCallback(runtime.metadata, a["thread_id"], "run")
    callback.on_tool_start({"name": "search_policy_documents"}, "secret arguments")
    assert runtime.activity(a["thread_id"])["stage"] == "search_policy_documents"
    assert runtime.activity(b["thread_id"])["message"] == "Done"
    runtime.close()
    runtime = ThreadRuntime(tmp_path)
    try:
        assert runtime.activity(a["thread_id"])["stage"] == "failed"
        assert runtime.get(a["thread_id"])["error"]["code"] == "run_interrupted"
        a.update(run_id="new-run", status="running")
        runtime.metadata.save(a)
        assert runtime.activity(a["thread_id"])["stage"] == "thinking"
        callback = ActivityCallback(runtime.metadata, a["thread_id"], "new-run")
        callback.on_tool_start({"name": "secret unknown tool"}, "secret content")
        assert runtime.activity(a["thread_id"])["message"] == "Thinking…"
        callback.on_tool_end("secret tool output")
        assert "secret" not in str(runtime.activity(a["thread_id"]))
        a.update(status="failed")
        runtime.metadata.save(a)
        assert not runtime.activity(a["thread_id"])["active"]
    finally:
        runtime.close()


def test_http_client_polls_without_repeating_mutation(monkeypatch):
    release = Event()
    calls, messages = [], []
    api = APIClient("http://localhost:8000")

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if method == "POST":
            assert release.wait(5)
            return {"status": "completed"}
        return {"active": True, "message": "Searching the approved policies…"}

    def update(message):
        messages.append(message)
        release.set()

    monkeypatch.setattr(api, "request", request)
    result = api.request_with_progress(
        "POST", "/threads/t/resume", update, json={"client_request_id": "same-id"}
    )
    assert result == {"status": "completed"}
    assert messages == ["Searching the approved policies…"]
    assert sum(method == "POST" for method, _, _ in calls) == 1
    assert ("GET", "/threads/t/activity", {}) in calls


def test_progress_poll_failure_keeps_mutation_authoritative(monkeypatch):
    release = Event()
    api = APIClient("http://localhost:8000")

    def request(method, path, **kwargs):
        if method == "POST":
            assert release.wait(5)
            raise APIError("Connection lost", retryable=True)
        release.set()
        raise APIError("Polling disconnected", retryable=True)

    monkeypatch.setattr(api, "request", request)
    with pytest.raises(APIError, match="Connection lost"):
        api.request_with_progress(
            "POST",
            "/threads/t/messages",
            lambda message: pytest.fail("No fake updates"),
        )
