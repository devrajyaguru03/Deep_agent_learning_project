"""Streamlit reruns and controls over offline FastAPI, with real persisted state."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest
from test_agents import call, proposal, providers
from test_documents import LEAVE, FakeEmbeddings, pdf_bytes

from app import main
from app.ui_client import APIClient, APIError, chat_disabled

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"


def connect_ui(monkeypatch, client):
    calls = []
    failures = []

    def handle(request):
        calls.append((request.method, request.url.path, request.read()))
        if failures and request.method != "GET":
            mode = failures.pop(0)
            if mode == "after":
                client.request(
                    request.method,
                    request.url.path,
                    content=request.read(),
                    headers=request.headers,
                )
            raise httpx.ReadTimeout("secret transport detail")
        response = client.request(
            request.method,
            request.url.path,
            content=request.read(),
            headers=request.headers,
        )
        return httpx.Response(
            response.status_code, content=response.content, headers=response.headers
        )

    original = APIClient.__init__
    monkeypatch.setattr(
        APIClient,
        "__init__",
        lambda self, url: original(self, url, transport=httpx.MockTransport(handle)),
    )
    return calls, failures


@pytest.fixture
def ui_api(client, monkeypatch):
    calls, failures = connect_ui(monkeypatch, client)
    return client, calls, failures


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_frontend_uses_configured_backend_url(ui_api, monkeypatch):
    monkeypatch.delenv("HR_API_URL", raising=False)
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8001")
    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert any("http://127.0.0.1:8001" in item.value for item in app.caption)


def start(client):
    state = client.post("/threads").json()
    tid = state["thread_id"]
    client.post(
        f"/threads/{tid}/messages",
        json={"client_request_id": "q", "question": "Engineering leave?"},
    )
    return tid


def planned(client):
    tid = start(client)
    state = client.post(
        f"/threads/{tid}/plans",
        json={"client_request_id": "plan", "proposal": proposal(["sql"])},
    ).json()
    return tid, state


def mutations(calls):
    return [c for c in calls if c[0] != "GET"]


def test_new_conversation_rerun_and_reopen(ui_api):
    client, calls, _ = ui_api
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert not mutations(calls)
    button(app, "New conversation").click().run()
    tid = app.session_state.thread_id
    assert client.get(f"/threads/{tid}").status_code == 200
    app.run()
    assert len(mutations(calls)) == 1
    app.chat_input[0].set_value("Engineering leave?").run()
    assert app.chat_input[0].disabled
    assert len(mutations(calls)) == 2
    app.run()
    assert len(mutations(calls)) == 2
    # A fresh browser session discovers the saved conversation through FastAPI.
    fresh = AppTest.from_file(APP, default_timeout=15).run()
    assert "thread_id" not in fresh.session_state
    assert not fresh.chat_message
    fresh.button(key="thread:" + tid).click().run()
    assert fresh.session_state.thread_id == tid
    assert any("Engineering leave?" in m.value for m in fresh.markdown)
    other = client.post("/threads").json()["thread_id"]
    fresh.run().button(key="thread:" + other).click().run()
    assert fresh.session_state.thread_id == other
    assert not fresh.chat_input[0].disabled


def test_approval_feedback_version_and_cancellation(ui_api):
    client, calls, _ = ui_api
    tid, state = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    assert not app.exception and not app.chat_input[0].disabled
    assert not any("2025-07 to 2025-09" in m.value for m in app.markdown)
    button(app, "Request changes").click().run()
    assert not mutations(calls)
    assert any("Feedback is required" in e.value for e in app.error)
    app.text_area[0].set_value("Compare departments")
    button(app, "Request changes").click().run()
    body = json.loads(mutations(calls)[0][2])
    assert body["interrupt_id"] == state["pending_interrupt"]["id"]
    assert body["plan_version"] == 1 and body["turn_id"] == state["turn_id"]
    assert body["feedback"] == "Compare departments"
    state = client.post(
        f"/threads/{tid}/plans",
        json={"client_request_id": "v2", "proposal": proposal(["sql"])},
    ).json()
    app.run()
    button(app, "Cancel").click().run()
    body = json.loads(mutations(calls)[-1][2])
    assert (
        body["plan_version"] == 2
        and body["interrupt_id"] == state["pending_interrupt"]["id"]
    )
    assert client.get(f"/threads/{tid}").json()["status"] == "cancelled"
    assert not app.chat_input[0].disabled
    app.run()
    assert len(mutations(calls)) == 2


def test_clarification_validation_and_refresh(ui_api):
    client, calls, _ = ui_api
    tid = start(client)
    client.post(
        f"/threads/{tid}/clarifications",
        json={"client_request_id": "clarify", "question": "Which period?"},
    )
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    assert any("Which period?" in m.value for m in app.markdown)
    button(app, "Send answer").click().run()
    assert not mutations(calls)
    app.text_input[0].set_value("Q3 2025 annual leave")
    button(app, "Send answer").click().run()
    assert json.loads(mutations(calls)[0][2])["feedback"] == "Q3 2025 annual leave"
    assert client.get(f"/threads/{tid}").json()["pending_interrupt"] is None
    app.run()
    assert len(mutations(calls)) == 1


def test_uncertain_approval_retry_reuses_request_id(ui_api):
    client, calls, failures = ui_api
    tid, _ = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    failures.append("after")  # The server commits, but its response is lost.
    button(app, "Approve").click().run()
    assert not app.exception
    assert any("Cannot reach FastAPI" in e.value for e in app.error)
    assert client.get(f"/threads/{tid}").json()["approval_decision"] == "approve"
    app.run()
    assert len(mutations(calls)) == 1
    button(app, "Retry last request").click().run()
    assert len(mutations(calls)) == 2
    assert mutations(calls)[0] == mutations(calls)[1]
    assert "pending_request" not in app.session_state
    assert not app.exception


def test_stale_decision_refreshes_server_state(ui_api):
    client, calls, _ = ui_api
    tid, state = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    client.post(
        f"/threads/{tid}/resume",
        json={
            "client_request_id": "elsewhere",
            "turn_id": state["turn_id"],
            "interrupt_id": state["pending_interrupt"]["id"],
            "plan_version": 1,
            "decision": "cancel",
        },
    )
    button(app, "Approve").click().run()
    # The rerun reloads the cancelled thread before rendering the old click.
    assert not app.chat_input[0].disabled
    assert "pending_request" not in app.session_state
    assert len(mutations(calls)) == 0


def test_policy_sidebar_has_no_management_controls(ui_api):
    client, calls, _ = ui_api
    doc = client.post("/documents", files={"files": ("broken.pdf", b"invalid")}).json()[
        "documents"
    ][0]
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert not any(b.key == "remove:" + doc["document_id"] for b in app.button)
    assert not any(b.label == "Retry indexing" for b in app.button)
    app.chat_input[0].set_value("   ").run()
    assert not mutations(calls)
    assert client.get("/documents").json()["documents"]


def test_mixed_question_entire_chat_approval_flow(tmp_path, employee_db, monkeypatch):
    plan = proposal(["sql", "documents"])
    scripts = {
        "parent": [
            call("clarify", question="Which period?"),
            call("submit_plan", plan=plan),
        ],
        "sql": [
            call("run_leave_report", request=plan["leave_reports"][0]),
            lambda messages: AIMessage(content=messages[-1].content),
        ],
        "documents": [],
    }
    models = providers(scripts)
    models.embeddings = FakeEmbeddings()
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path / "api")
    monkeypatch.setattr(
        main,
        "load_settings",
        lambda: SimpleNamespace(
            gemini_embedding_model="fake",
            document_admin_api_key=SecretStr("test-admin"),
        ),
    )
    monkeypatch.setattr(main, "initialize_providers", lambda settings: models)
    with TestClient(main.app, headers={"X-Document-Admin-Key": "test-admin"}) as client:
        main.app.state.runtime.db_path = employee_db
        doc = client.post(
            "/documents", files={"files": ("leave_policy.pdf", pdf_bytes([LEAVE]))}
        ).json()["documents"][0]
        plan["document_ids"] = [doc["document_id"]]
        # The script stores the Pydantic tool arguments at creation time.
        models.gemini_chat.scripts["parent"][1] = call("submit_plan", plan=plan)
        models.gemini_chat.scripts["parent"].extend(
            [
                call("task", subagent_type="sql", description="Approved report"),
                call("task", subagent_type="documents", description="Approved policy"),
                AIMessage(
                    content="Engineering took 11.0 annual leave days. Entitlement: 24 days (leave_policy.pdf, PDF page 1)."
                ),
            ]
        )
        models.gemini_chat.scripts["documents"].extend(
            [
                call(
                    "search_policy_documents",
                    query="annual entitlement",
                    document_ids=plan["document_ids"],
                ),
                lambda messages: AIMessage(content=messages[-1].content),
            ]
        )
        calls, _ = connect_ui(monkeypatch, client)
        app = AppTest.from_file(APP, default_timeout=30).run()
        button(app, "New conversation").click().run()
        app.chat_input[0].set_value(
            "How many annual leave days did Engineering take in Q3 2025, and what annual entitlement does the policy specify?"
        ).run()
        assert not app.exception and not app.chat_input[0].disabled
        app.chat_input[0].set_value("Q3 2025, annual leave").run()
        assert any("May I proceed?" in m.value for m in app.markdown)
        assert not client.get(f"/threads/{app.session_state.thread_id}").json()[
            "result_references"
        ]
        button(app, "Approve").click().run(timeout=30)
        assert not app.exception
        assert any("11.0" in m.value and "24 days" in m.value for m in app.markdown)
        assert app.dataframe[0].value.iloc[0]["leave_days"] == 11.0
        assert any("page 1" in b.label for b in app.get("link_button"))
        app.run()
        assert len(mutations(calls)) == 4


@pytest.mark.parametrize(
    "status,turn,pending,disabled",
    [
        ("planning", None, None, False),
        ("planning", "t", None, True),
        ("running", "t", None, True),
        ("awaiting_approval", "t", {"id": "i"}, True),
        ("completed", "t", None, False),
        ("failed", "t", None, False),
    ],
)
def test_submission_gate(status, turn, pending, disabled):
    assert (
        chat_disabled({"status": status, "turn_id": turn, "pending_interrupt": pending})
        is disabled
    )


def test_http_errors_uploads_and_safe_source_links():
    seen = []

    def handle(request):
        seen.append(request)
        if request.url.path == "/bad":
            return httpx.Response(502, text="secret upstream trace")
        return httpx.Response(200, json={"documents": []})

    api = APIClient("http://localhost:8000/", transport=httpx.MockTransport(handle))
    api.request(
        "POST",
        "/documents",
        files=[
            ("files", ("a.pdf", b"a", "application/pdf")),
            ("files", ("b.pdf", b"b", "application/pdf")),
        ],
    )
    assert b"a.pdf" in seen[0].content and b"b.pdf" in seen[0].content
    with pytest.raises(APIError, match="backend request failed") as error:
        api.request("GET", "/bad")
    assert error.value.retryable and "secret" not in str(error.value)
    assert (
        api.source_url("/documents/abc/file#page=2")
        == "http://localhost:8000/documents/abc/file#page=2"
    )
    assert api.source_url("https://external.test/documents/abc/file") is None
    assert api.source_url("//external.test/documents/abc/file") is None


def test_backend_uploaded_policies_show_warnings_and_sources(ui_api):
    client, calls, _ = ui_api
    main.app.state.documents.embeddings = FakeEmbeddings()
    client.post(
        "/documents",
        files={"files": ("policy.pdf", pdf_bytes([LEAVE, ""]), "application/pdf")},
    )
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert any("OCR" in warning.value for warning in app.warning)
    assert any(b.label == "Open PDF" for b in app.get("link_button"))
    app.run()
    assert not mutations(calls)


def test_failed_indexing_is_read_only_in_ui(ui_api):
    client, calls, _ = ui_api
    doc = client.post(
        "/documents", files={"files": ("policy.pdf", pdf_bytes([LEAVE]))}
    ).json()["documents"][0]
    assert doc["status"] == "failed"
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert any("indexing failed" in error.value for error in app.error)
    assert not any(b.label == "Retry indexing" for b in app.button)
    app.run()
    assert not mutations(calls)


@pytest.mark.parametrize("code", ["timeout", "provider_error"])
def test_retry_provider_failure_uses_backend_route(ui_api, monkeypatch, code):
    client, calls, _ = ui_api
    tid = start(client)
    state = main.app.state.runtime.get(tid)
    state.update(
        status="failed",
        error={
            "code": code,
            "message": "Provider request failed.",
            "retryable": code == "timeout",
            "recoverable": True,
        },
    )
    main.app.state.runtime.save_agent_state(state)

    def recover(thread_id, request_id):
        assert thread_id == tid and request_id
        updated = main.app.state.runtime.get(tid)
        updated.update(status="completed", error=None)
        main.app.state.runtime.save_agent_state(updated)
        return updated

    monkeypatch.setattr(main.app.state.runtime, "retry_agent", recover)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    button(app, "Retry turn").click().run()
    assert not app.exception and not app.error
    assert mutations(calls)[0][1] == f"/threads/{tid}/retry"
    app.run()
    assert len(mutations(calls)) == 1


def test_document_failure_is_visible_in_chat_after_approval(ui_api):
    client, _, _ = ui_api
    tid, _ = planned(client)
    state = main.app.state.runtime.get(tid)
    state.update(
        status="failed",
        pending_interrupt=None,
        messages=[
            {"role": "user", "content": "What is the leave policy?"},
            {"role": "assistant", "content": "May I proceed?"},
            {"role": "user", "content": "Approved"},
        ],
        error={
            "code": "rate_limit",
            "message": "Provider rate limit reached. Retry after a delay.",
            "retryable": True,
        },
    )
    main.app.state.runtime.save_agent_state(state)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    assert not app.exception
    assert app.chat_message[-1].name == "assistant"
    assert "rate limit" in app.chat_message[-1].error[0].value
    assert any(b.label == "Retry turn" for b in app.chat_message[-1].button)


def test_load_failure_has_explicit_retry(monkeypatch):
    def unavailable(self, method, path, **kwargs):
        raise APIError("Cannot reach FastAPI.", retryable=True)

    monkeypatch.setattr(APIClient, "request", unavailable)
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert app.error[0].value == "Cannot reach FastAPI."
    assert button(app, "Retry loading backend state")


def test_clarification_options_are_explicit_submissions(ui_api, monkeypatch):
    client, calls, _ = ui_api
    tid = start(client)
    client.post(
        f"/threads/{tid}/clarifications",
        json={"client_request_id": "clarify", "question": "Which period?"},
    )
    original = APIClient.request

    def with_options(self, method, path, **kwargs):
        result = original(self, method, path, **kwargs)
        if (
            method == "GET"
            and path == f"/threads/{tid}"
            and result.get("pending_interrupt")
        ):
            result["pending_interrupt"]["payload"]["options"] = ["Q3 2025", "Q4 2025"]
        return result

    monkeypatch.setattr(APIClient, "request", with_options)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    next(s for s in app.selectbox if s.label == "Suggested answer").select("Q3 2025")
    button(app, "Send answer").click().run()
    assert not app.exception
    assert json.loads(mutations(calls)[0][2])["feedback"] == "Q3 2025"


def test_approval_ping_is_inside_chat(ui_api):
    client, calls, _ = ui_api
    tid, _ = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    assert not app.exception and not app.tabs
    prompt = app.chat_message[-1]
    assert [message.value for message in prompt.markdown] == ["May I proceed?"]
    assert {"Approve", "Request changes", "Cancel"} <= {b.label for b in prompt.button}
    assert not prompt.subheader
    assert not any("2025-07 to 2025-09" in message.value for message in prompt.markdown)
    assert not app.chat_input[0].disabled
    app.run()
    assert not mutations(calls)


@pytest.mark.parametrize(
    "reply,decision",
    [
        ("Yes, go ahead!", "approve"),
        ("Use Engineering instead", "request_changes"),
        ("No, cancel it", "cancel"),
    ],
)
def test_approval_accepts_conversational_replies(ui_api, reply, decision):
    client, calls, _ = ui_api
    tid, _ = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    app.chat_input[0].set_value(reply).run()
    assert not app.exception
    body = json.loads(mutations(calls)[0][2])
    assert body["decision"] == decision
    assert body["feedback"] == (reply if decision == "request_changes" else "")
    assert client.get(f"/threads/{tid}").json()["pending_interrupt"] is None
    assert not {"Approve", "Request changes", "Cancel"} & {b.label for b in app.button}


def test_unclear_approval_reply_keeps_waiting(ui_api):
    client, calls, _ = ui_api
    tid, _ = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    app.chat_input[0].set_value("maybe later?").run()
    assert not app.exception
    assert not mutations(calls)
    assert client.get(f"/threads/{tid}").json()["status"] == "awaiting_approval"
    assert app.info


def test_approval_becomes_user_message_and_options_close(ui_api):
    client, calls, _ = ui_api
    tid, _ = planned(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    button(app, "Approve").click().run()
    assert not app.exception
    assert not {"Approve", "Request changes", "Cancel"} & {b.label for b in app.button}
    state = client.get(f"/threads/{tid}").json()
    assert state["messages"][-2:] == [
        {"role": "assistant", "content": "May I proceed?"},
        {"role": "user", "content": "Approved"},
    ]
    assert app.chat_message[-2].name == "assistant"
    assert app.chat_message[-1].name == "user"
    assert app.chat_message[-1].markdown[0].value == "Approved"
    app.run()
    fresh = AppTest.from_file(APP, default_timeout=15).run()
    fresh.button(key="thread:" + tid).click().run()
    assert fresh.chat_message[-1].markdown[0].value == "Approved"
    assert len(mutations(calls)) == 1


def test_question_is_rendered_before_backend_request(ui_api, monkeypatch):
    import streamlit as st

    events = []
    original_markdown = st.markdown
    original_request = APIClient.request

    def markdown(text, *args, **kwargs):
        if text == "Count all employees immediately":
            events.append("question shown")
        return original_markdown(text, *args, **kwargs)

    def request(self, method, path, **kwargs):
        if method == "POST" and path.endswith("/messages"):
            assert "question shown" in events
            events.append("backend started")
        return original_request(self, method, path, **kwargs)

    monkeypatch.setattr(st, "markdown", markdown)
    monkeypatch.setattr(APIClient, "request", request)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.chat_input[0].set_value("Count all employees immediately").run()
    assert not app.exception
    assert events.index("question shown") < events.index("backend started")


def test_clarification_reply_in_chat_resumes_current_interrupt(ui_api):
    client, calls, _ = ui_api
    tid = start(client)
    state = client.post(
        f"/threads/{tid}/clarifications",
        json={"client_request_id": "ask", "question": "Which period?"},
    ).json()
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.button(key="thread:" + tid).click().run()
    prompt = app.chat_message[-1]
    assert any("Which period?" in message.value for message in prompt.markdown)
    assert not app.chat_input[0].disabled
    app.chat_input[0].set_value("Q3 2025 annual leave").run()
    method, path, raw = mutations(calls)[0]
    body = json.loads(raw)
    assert method == "POST" and path == f"/threads/{tid}/resume"
    assert body["decision"] == "clarify"
    assert body["feedback"] == "Q3 2025 annual leave"
    assert body["interrupt_id"] == state["pending_interrupt"]["id"]
    assert body["plan_version"] == state["plan_version"]
    app.run()
    assert len(mutations(calls)) == 1


def test_user_chat_has_no_document_upload(ui_api):
    _, calls, _ = ui_api
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert not app.get("file_uploader")
    assert app.chat_input[0].proto.accept_file == 0
    assert any(
        "Policy answers include links to their sources." in c.value for c in app.caption
    )
    assert not any("add policy PDFs" in c.value for c in app.caption)
    assert not app.chat_input[0].disabled
    assert not mutations(calls)


def test_question_uses_backend_policy_without_upload(ui_api):
    client, calls, _ = ui_api
    main.app.state.documents.embeddings = FakeEmbeddings()
    client.post("/documents", files={"files": ("policy.pdf", pdf_bytes([LEAVE]))})
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.chat_input[0].set_value("What is my annual entitlement?").run()
    assert not app.exception
    assert [c[1] for c in mutations(calls)] == [
        "/threads",
        f"/threads/{app.session_state.thread_id}/messages",
    ]


def test_first_chat_message_creates_a_conversation(ui_api):
    client, calls, _ = ui_api
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.chat_input[0].set_value("Engineering leave?").run()
    assert not app.exception
    assert [c[1] for c in mutations(calls)] == [
        "/threads",
        f"/threads/{app.session_state.thread_id}/messages",
    ]
    assert (
        client.get(f"/threads/{app.session_state.thread_id}").json()["messages"][0][
            "content"
        ]
        == "Engineering leave?"
    )


def test_sidebar_history_titles_ids_and_selection(ui_api):
    client, calls, _ = ui_api
    first = start(client)
    second = client.post("/threads").json()["thread_id"]
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert not app.selectbox
    assert not any(b.label == "Refresh backend state" for b in app.button)
    assert app.button(key="thread:" + first).label == "Engineering leave?"
    assert app.button(key="thread:" + second).label == "New conversation"
    for tid in (first, second):
        assert any(c.value == "Thread ID: " + tid for c in app.sidebar.caption)
    app.button(key="thread:" + first).click().run()
    assert app.session_state.thread_id == first
    assert app.button(key="thread:" + first).proto.type == "primary"
    assert any(m.value == "Engineering leave?" for m in app.markdown)
    assert not mutations(calls)


def test_empty_sidebar_and_missing_selected_thread(ui_api):
    client, calls, _ = ui_api
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert any("No policies uploaded" in c.value for c in app.sidebar.caption)
    assert any("No conversations yet" in c.value for c in app.sidebar.caption)
    tid = client.post("/threads").json()["thread_id"]
    app.session_state.thread_id = "missing"
    app.run()
    assert app.button(key="thread:" + tid)
    assert not app.exception
    assert "thread_id" not in app.session_state
    assert not app.chat_message
    assert not mutations(calls)


def test_reload_starts_blank_chat_and_submission_creates_new_thread(ui_api):
    client, calls, _ = ui_api
    original = start(client)
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception and not app.chat_message
    assert "thread_id" not in app.session_state
    assert not app.chat_input[0].disabled
    assert not mutations(calls)
    app.chat_input[0].set_value("A fresh question").run()
    new = app.session_state.thread_id
    assert new != original
    assert [c[1] for c in mutations(calls)] == ["/threads", f"/threads/{new}/messages"]
    app.run()
    assert app.session_state.thread_id == new
    assert len(mutations(calls)) == 2
    reloaded = AppTest.from_file(APP, default_timeout=15).run()
    assert not reloaded.chat_message
    assert "thread_id" not in reloaded.session_state
    assert reloaded.button(key="thread:" + original)
    assert reloaded.button(key="thread:" + new)
    assert len(mutations(calls)) == 2


def test_backend_logs_link_is_visible(ui_api):
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    link = next(b for b in app.get("link_button") if b.label == "Backend logs")
    assert link.proto.url.endswith("/logs")
