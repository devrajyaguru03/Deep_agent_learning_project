"""Regression tests for architectural fixes, edge cases, and multi-turn hardening."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from groq import APIError
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from ollama import ResponseError as OllamaResponseError
from streamlit.testing.v1 import AppTest
from test_agents import approve, call, proposal, providers
from test_documents import FakeEmbeddings, pdf_bytes
from test_streamlit import APP, connect_ui

from app import main, utility_tools
from app.conversation import conversational_response
from app.directory_reads import directory_request, level_action, requested_level
from app.document_rag import is_policy_question
from app.documents import DocumentService
from app.hr_agent import ExecutionGuard, RequestBudget
from app.planning import InvalidPlan, is_text_tool_call, validate_plan_actions
from app.provider_runtime import is_tool_generation_error, provider_error
from app.runtime import ThreadRuntime
from app.schemas import PlanProposal
from app.sql_tools import CoverageClarificationRequired
from app.ui_client import APIClient, approval_reply
from app.ui_client import APIError as ClientAPIError
from app.vector_store import PolicyVectors


@pytest.mark.parametrize(
    "question",
    [
        "hi",
        "Hi!",
        "Hello there",
        "Hey assistant, how are you?",
        "Thanks!",
        "Thank you so much",
        "Bye",
        "What can you do?",
        "Who are you?",
    ],
)
def test_greetings_and_capabilities_complete_without_planner(
    tmp_path, policy_db, question
):
    assert conversational_response(question) is not None
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=providers({}))
    try:
        tid = runtime.create_thread()["thread_id"]
        with patch.object(
            runtime, "_run_agent", side_effect=AssertionError("unexpected agent call")
        ):
            state = runtime.start_turn(tid, "q", question)
        assert state["status"] == "completed"
        assert state["execution_mode"] == "conversational"
        assert state["error"] is None
        assert state["messages"][-1]["role"] == "assistant"
        assert state["messages"][-1]["content"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "question",
    [
        "hi, how many employees are in Finance?",
        "hello, what is the leave policy?",
        "Help",
    ],
)
def test_mixed_greetings_and_help_do_not_short_circuit(question):
    assert conversational_response(question) is None


@pytest.mark.parametrize(
    "question,expected_text",
    [
        ("give me total number of employees", "120 employees"),
        ("give me total numbers of employees in database ?", "120 employees"),
        ("how many employees in my database ?", "120 employees"),
        ("how many employees in finance ?", "Finance has 8 employees"),
        ("Sales and Marketing headcount", "Sales and Marketing has 16 employees"),
        ("list Finance employees", "Employees in Finance"),
        ("list employees in Sales and Marketing", "Employees in Sales and Marketing"),
        ("who is employee 1", "Aisha"),
    ],
)
def test_natural_directory_phrasings_complete_directly(tmp_path, policy_db, question, expected_text):
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=providers({}))
    try:
        tid = runtime.create_thread()["thread_id"]
        with patch.object(
            runtime, "_run_agent", side_effect=AssertionError("unexpected agent call")
        ):
            state = runtime.start_turn(tid, "q", question)
        assert state["status"] == "completed"
        assert state["execution_mode"] == "directory_read"
        assert expected_text in state["messages"][-1]["content"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "question",
    [
        "Employee 1?",
        "Count employees",
        "list employees at associate level",
        "show employee 1 salary",
        "how many employees in Finance and explain the policy",
    ],
)
def test_ambiguous_or_sensitive_queries_do_not_bypass_approval(question):
    assert directory_request(question) is None


@pytest.mark.parametrize(
    "question",
    [
        "what is Standards and shared responsibilities for employees ?",
        "what is purpose and scope of the company ?",
        "Hey what is the purpose of employee lifecycle and fair decisions?",
        "What are the 30, 60 and 90 day onboarding checkpoints?",
        "What are the salary bands G1 to G6?",
        "What are MFA, disk encryption and screen lock requirements?",
        "What is the gift and hospitality limit in code of conduct?",
    ],
)
def test_expanded_policy_topics_route_to_document_rag(tmp_path, policy_db, question):
    assert is_policy_question(question)
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="Here is the policy rule (01_leave_and_attendance_policy.pdf, PDF page 1)."
    )
    retrieval = Mock(
        return_value={
            "status": "ready",
            "excerpts": [
                {
                    "filename": "01_leave_and_attendance_policy.pdf",
                    "page": 1,
                    "document_id": "doc1",
                    "snippet": "Policy text",
                    "chunk_id": "c1",
                    "score": 0.2,
                }
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path,
        db_path=policy_db,
        providers=SimpleNamespace(gemini_chat=model),
        retrieve=retrieval,
    )
    runtime.documents = Mock()
    runtime.documents.catalog.return_value = [{"document_id": "doc1", "available": True}]
    runtime.documents.available.return_value = True
    try:
        tid = runtime.create_thread()["thread_id"]
        with patch(
            "app.hr_agent.create_hr_agent", side_effect=AssertionError("No planner")
        ):
            state = runtime.start_turn(tid, "q", question)
        assert state["status"] == "completed"
        assert state["execution_mode"] == "document_rag"
        model.invoke.assert_called_once()
    finally:
        runtime.close()


def test_policy_followup_uses_prior_context_and_non_policy_followup_keeps_planner(
    tmp_path, policy_db
):
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="Remote work allows 2 days weekly (06_remote.pdf, PDF page 1)."
    )
    retrieval = Mock(
        return_value={
            "status": "ready",
            "excerpts": [
                {
                    "filename": "06_remote.pdf",
                    "page": 1,
                    "document_id": "doc6",
                    "snippet": "Two days weekly with manager approval.",
                    "chunk_id": "c6",
                    "score": 0.2,
                }
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path,
        db_path=policy_db,
        providers=SimpleNamespace(gemini_chat=model),
        retrieve=retrieval,
    )
    runtime.documents = Mock()
    runtime.documents.catalog.return_value = [{"document_id": "doc6", "available": True}]
    runtime.documents.available.return_value = True
    try:
        tid = runtime.create_thread()["thread_id"]
        first = runtime.start_turn(tid, "q1", "What is the remote work policy?")
        assert first["status"] == "completed"
        second = runtime.start_turn(tid, "q2", "give me details about that")
        assert second["status"] == "completed"
        assert second["execution_mode"] == "document_rag"
        assert "remote work policy" in retrieval.call_args_list[-1].kwargs["query"].lower()
        sent_messages = model.invoke.call_args_list[-1].args[0]
        assert len(sent_messages) == 4  # system + prev user + prev assistant + user
        # A subsequent employee/SQL request must NOT be hijacked as a policy follow-up.
        assert runtime._policy_followup(second, "give me details about employee 1") is None
    finally:
        runtime.close()


def test_empty_vector_collection_and_hybrid_lexical_reranking(tmp_path):
    vectors = PolicyVectors(tmp_path / "chroma")
    empty_res = vectors.search("empty-collection", ["gen1"], [1.0, 0.0, 0.0], 5)
    assert empty_res == {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    service = DocumentService(tmp_path, FakeEmbeddings(), model="fake")
    try:
        doc = service.upload(
            "onboarding.pdf",
            pdf_bytes(["FICTIONAL POLICY\nGeneric introduction exceeding thirty characters."]),
        )
        active = doc["active"]
        meta_base = {
            "document_id": doc["document_id"],
            "generation": active["generation"],
            "filename": "onboarding.pdf",
        }
        # Generic chunk has closer raw distance (0.30) than exact checkpoint chunk (0.36).
        service.vectors.search = Mock(
            return_value={
                "documents": [
                    [
                        "FICTIONAL SAMPLE header generic text",
                        "At day 30 review training; at day 60 review ownership; at day 90 confirm.",
                        "Unrelated distant text beyond cutoff",
                    ]
                ],
                "metadatas": [
                    [
                        {**meta_base, "page": 6, "chunk_id": "c1", "start": 0, "end": 36},
                        {**meta_base, "page": 4, "chunk_id": "c2", "start": 0, "end": 72},
                        {**meta_base, "page": 2, "chunk_id": "c3", "start": 0, "end": 37},
                    ]
                ],
                "distances": [[0.30, 0.36, 0.90]],
            }
        )
        res = service.search_policy_documents(
            "30 60 90 day onboarding checkpoints",
            [doc["document_id"]],
            top_k=5,
            approved_document_ids=[doc["document_id"]],
        )
        assert [e["page"] for e in res["excerpts"]] == [4, 6]
        assert res["excerpts"][0]["score"] == 0.36
    finally:
        service.close()


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"name": "get_employee_schema", "parameters": {}}', True),
        ('{"name": "find_employees", "arguments": {"department": "Finance"}}', True),
        ('<function name="submit_plan">{"plan": {}}</function>', True),
        ("<tool_call>run_leave_report</tool_call>", True),
        ("Hello! I can help with HR policies and reports.", False),
        ('{"employee_count": 48}', False),
    ],
)
def test_text_tool_call_detection_covers_all_tools(text, expected):
    assert is_text_tool_call(text) is expected


def test_tool_generation_error_recognizes_groq_json_parse_and_ollama_errors():
    req = httpx.Request("POST", "https://example.test")
    groq_stream_err = APIError("Failed to parse tool call arguments as JSON", request=req, body=None)
    ollama_err = OllamaResponseError("error parsing tool call arguments: invalid json", 400)
    for err in (groq_stream_err, ollama_err):
        assert is_tool_generation_error(err)
        classified = provider_error("agent", err)
        assert classified["code"] == "tool_generation_failed"
        assert classified["retryable"] is True


def test_plan_proposal_deduplicates_specialists_and_documents():
    plan = PlanProposal(
        goal="Mixed query",
        steps=["Read"],
        specialists=["sql", "sql", "documents", "sql"],
        employee_searches=[{"count_only": True}],
        document_ids=["d1", "d1"],
        expected_output="Result",
    )
    assert plan.specialists == ["sql", "documents"]
    assert plan.document_ids == ["d1"]


@pytest.mark.parametrize(
    "bad_plan,expected_msg",
    [
        (
            {
                "goal": "Count",
                "steps": ["Count"],
                "specialists": ["sql"],
                "expected_output": "Count",
            },
            "requires at least one concrete request",
        ),
        (
            {
                "goal": "Policy",
                "steps": ["Read"],
                "specialists": ["documents"],
                "expected_output": "Rule",
            },
            "ready document_id",
        ),
        (
            {
                "goal": "Policy",
                "steps": ["Read"],
                "specialists": ["documents"],
                "document_ids": ["fake-id.pdf"],
                "expected_output": "Rule",
            },
            "Unknown or unavailable document_ids",
        ),
        (
            {
                "goal": "Leave",
                "steps": ["Read"],
                "specialists": ["sql"],
                "leave_reports": [{"start_month": "2025-07", "end_month": "2025-09", "metric": "earned"}],
                "expected_output": "Days",
            },
            "no verified earned/casual mapping",
        ),
        (
            {
                "goal": "Leave",
                "steps": ["Read"],
                "specialists": ["sql"],
                "leave_reports": [{"start_month": "2026-12", "end_month": "2026-12", "metric": "earned"}],
                "expected_output": "Days",
            },
            "outside available leave coverage",
        ),
    ],
)
def test_execution_guard_rejects_invalid_plan_scopes_before_approval(
    tmp_path, policy_db, bad_plan, expected_msg
):
    valid_plan = {
        "goal": "Valid",
        "steps": ["Count"],
        "specialists": ["sql"],
        "employee_searches": [{"count_only": True}],
        "expected_output": "Count",
    }

    def check_correction(messages):
        assert expected_msg in str(messages[-1].content)
        return call("submit_plan", plan=valid_plan)

    clients = providers({"parent": [call("submit_plan", plan=bad_plan), check_correction]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    runtime.documents = Mock()
    runtime.documents.catalog.return_value = [
        {"document_id": "real-uuid", "filename": "policy.pdf", "available": True}
    ]
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Run a check")
        assert state["status"] == "awaiting_approval"
        assert state["plan"]["goal"] == "Valid"
    finally:
        runtime.close()


def test_execution_guard_and_budget_filter_tools_and_compact_metadata(tmp_path, policy_db):
    runtime = ThreadRuntime(tmp_path, db_path=policy_db)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Mixed question")
        guard = ExecutionGuard(runtime, tid)
        dummy_tools = [
            {"type": "function", "function": {"name": name, "parameters": {}}}
            for name in (
                "task",
                "submit_plan",
                "clarify",
                "get_employee_schema",
                "describe_employee_values",
                "list_policy_documents",
                "calculator",
                "write_todos",
            )
        ]
        # Planning phase hides `task`.
        planning_req = ModelRequest(
            model=Mock(), messages=[HumanMessage(content="Mixed question")], tools=dummy_tools
        )
        seen_planning = []
        guard.wrap_model_call(
            planning_req,
            lambda req: seen_planning.append([t["function"]["name"] for t in req.tools]),
        )
        assert "task" not in seen_planning[0]
        assert "submit_plan" in seen_planning[0]

        # Approved synthesis phase (no missing reads) hides planning & delegation tools.
        state.update(
            status="running",
            approval_decision="approve",
            plan={"specialists": ["sql"], "employee_searches": [], "leave_reports": [], "document_ids": []},
            plan_version=1,
        )
        runtime.metadata.save(state)
        seen_synth = []
        guard.wrap_model_call(
            planning_req,
            lambda req: seen_synth.append([t["function"]["name"] for t in req.tools]),
        )
        assert set(seen_synth[0]) == {"calculator", "write_todos"}

        # RequestBudget compacts earlier duplicate metadata and submit_plan plan echoes.
        m1 = ToolMessage(content='{"big": "schema1"}', name="get_employee_schema", tool_call_id="1", id="m1")
        m2 = ToolMessage(content='{"big": "schema2"}', name="get_employee_schema", tool_call_id="2", id="m2")
        m3 = ToolMessage(
            content=json.dumps({"status": "approved", "instruction": "Run now", "plan": {"huge": "x" * 500}}),
            name="submit_plan",
            tool_call_id="3",
            id="m3",
        )
        req = ModelRequest(model=Mock(max_tokens=2048), messages=[m1, m2, m3], tools=[])
        captured = []
        RequestBudget().wrap_model_call(req, lambda r: captured.append(r.messages))
        assert json.loads(captured[0][0].content)["compacted"] is True
        assert json.loads(captured[0][1].content) == {"big": "schema2"}
        assert "plan" not in json.loads(captured[0][2].content)
    finally:
        runtime.close()


def test_unexpected_runtime_errors_fail_cleanly_without_deadlocking_thread(
    tmp_path, policy_db
):
    clients = providers({"parent": [RuntimeError("unexpected bug"), AIMessage(content="Recovered turn 2")]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        failed = runtime.start_turn(tid, "q1", "Check something")
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "internal_error"
        # Thread is NOT stuck in planning/running; a follow-up question succeeds cleanly.
        recovered = runtime.start_turn(tid, "q2", "Try again")
        assert recovered["status"] == "completed"
        assert recovered["messages"][-1]["content"] == "Recovered turn 2"
    finally:
        runtime.close()


def test_agent_input_messages_cleans_dangling_failed_approval_fragment(tmp_path, policy_db):
    runtime = ThreadRuntime(tmp_path, db_path=policy_db)
    try:
        state = {
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "May I proceed?"},
                {"role": "user", "content": "Approved"},
                {"role": "user", "content": "Q2"},
            ]
        }
        cleaned = runtime._agent_input_messages(state)
        assert [m["role"] for m in cleaned] == ["user", "assistant", "user"]
        assert cleaned[-1]["content"] == "Q2"
        assert all(m["content"] != "Approved" for m in cleaned)
    finally:
        runtime.close()


def test_approved_reports_handles_coverage_error_and_budget_compaction(
    tmp_path, policy_db, monkeypatch
):
    plan = proposal(["sql"])
    plan["leave_reports"] = []
    plan["employee_searches"] = [{"department": "Engineering", "limit": 50}]
    clients = providers({"parent": [call("submit_plan", plan=plan), AIMessage(content="Listed.")]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q1", "Show Engineering work models")
        clients.request_token_budget = 2800  # Tight budget, still enough when rows compact to 1.
        done = approve(runtime, state)
        assert done["status"] == "completed"

        # Coverage error during approved_reports returns explicit invalid_scope rather than generic failure.
        monkeypatch.setattr(
            "app.sql_tools.find_employees",
            Mock(
                side_effect=CoverageClarificationRequired(
                    {"start_month": "2026-12", "end_month": "2026-12"},
                    {"start_month": "2025-01", "end_month": "2026-11"},
                )
            ),
        )
        clients2 = providers({"parent": [call("submit_plan", plan=plan)]})
        rt2 = ThreadRuntime(tmp_path / "rt2", db_path=policy_db, providers=clients2)
        try:
            tid2 = rt2.create_thread()["thread_id"]
            s2 = rt2.start_turn(tid2, "q1", "Show Engineering work models")
            res2 = approve(rt2, s2)
            assert res2["status"] == "failed"
            assert res2["error"]["code"] == "invalid_scope"
            assert "2025-01 through 2026-11" in res2["error"]["message"]
        finally:
            rt2.close()
    finally:
        runtime.close()


def test_missing_pdf_source_on_disk_returns_404_and_search_handles_httpx_error(
    client, monkeypatch
):
    main.app.state.documents.embeddings = FakeEmbeddings()
    doc = client.post(
        "/documents",
        files={"files": ("leave.pdf", pdf_bytes(["Fictional policy rule text exceeding thirty characters."]))},
    ).json()["documents"][0]
    path, _ = main.app.state.documents.source(doc["document_id"])
    path.unlink()
    resp = client.get(f"/documents/{doc['document_id']}/file")
    assert resp.status_code == 404

    factory = MagicMock()
    factory.return_value.__enter__.return_value.text.side_effect = httpx.ConnectError("dns fail")
    monkeypatch.setattr(utility_tools, "DDGS", factory)
    out = utility_tools.duckduckgo_search.invoke({"query": "public facts"})
    assert out["status"] == "error"
    assert "dns fail" not in str(out)


def test_approval_reply_extensions_and_streamlit_thread_create_error(
    client, monkeypatch
):
    assert approval_reply("no") == "cancel"
    assert approval_reply("nope") == "cancel"
    assert approval_reply("no thanks") == "cancel"
    assert approval_reply("yep") == "approve"
    assert approval_reply("switch to Finance") == "request_changes"
    assert approval_reply("Don't approve yet") is None
    assert approval_reply("maybe later?") is None

    connect_ui(monkeypatch, client)
    original = APIClient.request

    def fail_create(self, method, path, **kwargs):
        if method == "POST" and path == "/threads":
            raise ClientAPIError("Backend unreachable", retryable=True)
        return original(self, method, path, **kwargs)

    monkeypatch.setattr(APIClient, "request", fail_create)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.chat_input[0].set_value("hi").run()
    assert not app.exception
    assert any("Backend unreachable" in e.value for e in app.error)


def test_plan_coerces_stringified_containers_and_null_lists_and_rejects_bad_json(
    tmp_path, policy_db
):
    stringified_plan = {
        "goal": "Total salary in Finance",
        "steps": json.dumps(["Sum Finance compensation"]),
        "specialists": json.dumps(["sql"]),
        "employee_searches": json.dumps(
            [json.dumps({"department": "Finance", "profile": "compensation", "operation": "sum"})]
        ),
        "leave_reports": "[]",
        "document_ids": None,
        "expected_output": "Total INR salary in Finance",
        "approval_message": "Shall I go ahead?",
    }
    validated = validate_plan_actions(
        [{"name": "submit_plan", "args": json.dumps({"plan": json.dumps(stringified_plan)})}]
    )
    assert validated.specialists == ["sql"]
    assert validated.leave_reports == []
    assert validated.document_ids == []
    assert validated.employee_searches[0].department == "Finance"
    assert validated.employee_searches[0].operation == "sum"

    with pytest.raises(InvalidPlan):
        validate_plan_actions(
            [
                {
                    "name": "submit_plan",
                    "args": {
                        "plan": {
                            **stringified_plan,
                            "leave_reports": '[{"inclusive": "2023-01-01/2023-12-31"}',
                        }
                    },
                }
            ]
        )

    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=stringified_plan),
                AIMessage(content="Total annual fixed gross salary in Finance is INR 12,796,800."),
            ]
        }
    )
    runtime = ThreadRuntime(tmp_path / "str-plan", db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Show total salary in Finance")
        assert state["status"] == "awaiting_approval"
        assert state["plan"]["employee_searches"][0]["department"] == "Finance"
        done = approve(runtime, state)
        assert done["status"] == "completed"
        (report,) = done["result_references"].values()
        assert report["rows"][0]["annual_fixed_gross_inr"] == 12796800
        assert report["rows"][0]["matched_employee_count"] == 8
    finally:
        runtime.close()


def test_execution_guard_gates_value_discovery_until_schema_and_gives_helpful_repairs(
    tmp_path, policy_db
):
    runtime = ThreadRuntime(tmp_path, db_path=policy_db)
    try:
        tid = runtime.create_thread()["thread_id"]
        runtime.start_turn(tid, "q", "Show total salary in Finance")
        guard = ExecutionGuard(runtime, tid)
        dummy_tools = [
            {"type": "function", "function": {"name": name, "parameters": {}}}
            for name in (
                "task",
                "submit_plan",
                "get_employee_schema",
                "describe_employee_values",
                "list_policy_documents",
            )
        ]
        # Before get_employee_schema succeeds, describe_employee_values stays hidden.
        before_schema = ModelRequest(
            model=Mock(), messages=[HumanMessage(content="Show total salary in Finance")], tools=dummy_tools
        )
        seen_before = []
        guard.wrap_model_call(
            before_schema,
            lambda req: seen_before.append([t["function"]["name"] for t in req.tools]),
        )
        assert "get_employee_schema" in seen_before[0]
        assert "describe_employee_values" not in seen_before[0]

        # After get_employee_schema runs, describe_employee_values becomes available.
        after_schema = ModelRequest(
            model=Mock(),
            messages=[
                HumanMessage(content="Show total salary in Finance"),
                ToolMessage(content='{"filter_values": {}}', name="get_employee_schema", tool_call_id="s1"),
            ],
            tools=dummy_tools,
        )
        seen_after = []
        guard.wrap_model_call(
            after_schema,
            lambda req: seen_after.append([t["function"]["name"] for t in req.tools]),
        )
        assert "describe_employee_values" in seen_after[0]

        # Bad submit_plan produces actionable schema keys + discovery guidance + example.
        bad_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "submit_plan",
                    "args": {
                        "plan": {
                            "goal": "Total salary",
                            "steps": ["Query salary"],
                            "specialists": ["sql"],
                            "employee_searches": [{"field": "salary", "related_field": "Finance"}],
                            "expected_output": "Sum",
                        }
                    },
                    "id": "p1",
                }
            ],
        )
        res = guard.after_model({"messages": [HumanMessage(content="Show total salary in Finance"), bad_msg]}, None)
        repair_text = res["messages"][1].content
        assert "get_employee_schema" in repair_text
        assert "employee_searches keys:" in repair_text
        assert "never quoted strings" in repair_text

        # Empty document_ids with documents specialist tells model to remove documents if unneeded.
        extra_docs_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "submit_plan",
                    "args": {
                        "plan": {
                            "goal": "Total salary",
                            "steps": ["Query salary"],
                            "specialists": ["sql", "documents"],
                            "employee_searches": [{"department": "Finance", "profile": "compensation", "operation": "sum"}],
                            "expected_output": "Sum",
                        }
                    },
                    "id": "p2",
                }
            ],
        )
        res2 = guard.after_model({"messages": [HumanMessage(content="Show total salary in Finance"), extra_docs_msg]}, None)
        assert "Remove 'documents'" in res2["messages"][1].content

        # Approved phase with outstanding reads hides discovery tools and submit_plan, keeping task.
        saved = runtime.metadata.read(tid)
        saved.update(
            status="running",
            approval_decision="approve",
            plan_version=1,
            plan={
                "specialists": ["sql", "documents"],
                "employee_searches": [{"department": "Finance", "profile": "compensation", "operation": "sum"}],
                "leave_reports": [],
                "document_ids": ["doc-1"],
            },
        )
        runtime.metadata.save(saved)
        seen_delegation = []
        guard.wrap_model_call(
            after_schema,
            lambda req: seen_delegation.append([t["function"]["name"] for t in req.tools]),
        )
        assert seen_delegation[0] == ["task"]
    finally:
        runtime.close()


def test_subagent_tools_decode_json_string_arguments_on_mixed_execution(
    tmp_path, policy_db
):
    plan = {
        "goal": "Compare Finance salary sum against policy",
        "steps": ["Sum Finance salary", "Check policy rules"],
        "specialists": ["sql", "documents"],
        "employee_searches": [
            {"department": "Finance", "profile": "compensation", "operation": "sum"}
        ],
        "document_ids": ["salary-policy"],
        "expected_output": "Salary sum and policy comparison",
    }
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "task", "args": {"subagent_type": "sql", "description": "Sum Finance salary"}, "id": "t-sql"},
                        {"name": "task", "args": {"subagent_type": "documents", "description": "Check salary policy"}, "id": "t-doc"},
                    ],
                ),
                AIMessage(content="Finance total salary is INR 12,796,800 per salary-policy."),
            ],
            "sql": [
                call(
                    "find_employees",
                    request=json.dumps(
                        {"department": "Finance", "profile": "compensation", "operation": "sum"}
                    ),
                ),
                AIMessage(content="Finance total annual_fixed_gross_inr=12796800."),
            ],
            "documents": [
                call(
                    "search_policy_documents",
                    query="salary structure",
                    document_ids=json.dumps(["salary-policy"]),
                ),
                AIMessage(content="Basic pay is 50% (03_salary_structure_and_benefits.pdf page 2)."),
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path,
        db_path=policy_db,
        providers=clients,
        retrieve=lambda **kwargs: {
            "status": "ok",
            "excerpts": [
                {
                    "document_id": "salary-policy",
                    "filename": "03_salary_structure_and_benefits.pdf",
                    "page": 2,
                    "chunk_id": "c1",
                    "score": 0.9,
                    "text": "Basic pay is 50% of annual fixed gross.",
                }
            ],
        },
    )
    runtime.documents = SimpleNamespace(
        catalog=lambda: [{"document_id": "salary-policy", "filename": "03_salary_structure_and_benefits.pdf", "available": True}],
        available=lambda ids: set(ids) == {"salary-policy"},
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Check Finance salary against policy")
        assert state["status"] == "awaiting_approval"
        done = approve(runtime, state)
        assert done["status"] == "completed", done.get("error")
        assert "12,796,800" in done["messages"][-1]["content"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "question",
    [
        "dose 1st employee 's salary is match with Salary structure policy ?",
        "Does 2nd employee's leave match policy?",
        "Check employee salary breakup compliance",
    ],
)
def test_ordinal_and_possessive_employee_queries_do_not_route_to_document_rag(question):
    assert not is_policy_question(question)


def test_execution_guard_rejects_unapproved_prose_tool_claim_and_hallucinated_employee_data(
    tmp_path, policy_db
):
    hallucinated = AIMessage(
        content=(
            "To answer your question, I will call the describe_employee_values tool "
            "with the correct field. Here is the corrected response:\n\n"
            "According to the employee data, the salary structure policy is not explicitly stated for Employee 1."
        )
    )
    plan = {
        "goal": "Check Employee 1 salary breakup against policy",
        "steps": ["Read Employee 1 compensation", "Read salary policy"],
        "specialists": ["sql", "documents"],
        "employee_searches": [{"employee_id": 1, "profile": "compensation"}],
        "document_ids": ["salary-policy"],
        "expected_output": "Breakup comparison",
    }
    clients = providers(
        {
            "parent": [
                hallucinated,
                call("submit_plan", plan=plan),
                call("task", subagent_type="sql", description="Employee 1 compensation"),
                call("task", subagent_type="documents", description="Salary policy rules"),
                AIMessage(content="Employee 1 matches the 50/20/30 salary structure policy."),
            ],
            "sql": [
                call("find_employees", request={"employee_id": 1, "profile": "compensation"}),
                AIMessage(content="Employee 1 basic=1500000, hra=600000, special=900000."),
            ],
            "documents": [
                call("search_policy_documents", query="salary breakup", document_ids=["salary-policy"]),
                AIMessage(content="Basic 50%, HRA 20%, Special 30% (03_salary_structure_and_benefits.pdf page 2)."),
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path,
        db_path=policy_db,
        providers=clients,
        retrieve=lambda **kwargs: {
            "status": "ok",
            "excerpts": [
                {
                    "document_id": "salary-policy",
                    "filename": "03_salary_structure_and_benefits.pdf",
                    "page": 2,
                    "chunk_id": "c2",
                    "score": 0.9,
                    "text": "Basic pay is 50%, HRA is 20%, special allowance is 30%.",
                }
            ],
        },
    )
    runtime.documents = SimpleNamespace(
        catalog=lambda: [{"document_id": "salary-policy", "filename": "03_salary_structure_and_benefits.pdf", "available": True}],
        available=lambda ids: set(ids) == {"salary-policy"},
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(
            tid, "q1", "Does Employee 1's salary breakup match the salary structure policy?"
        )
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        done = approve(runtime, state)
        assert done["status"] == "completed", done.get("error")
        assert "50/20/30" in done["messages"][-1]["content"]
    finally:
        runtime.close()


def test_execution_guard_blocks_hallucination_from_schema_output_and_mixed_clarify(
    tmp_path, policy_db
):
    schema_hallucination = AIMessage(
        content=(
            "According to the get_employee_schema response, the annual_fixed_gross_inr "
            "value for Employee 1 is 1000000."
        )
    )
    mixed_tools = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_employee_schema", "args": {}, "id": "s1"},
            {"name": "clarify", "args": {"question": "Does Employee 1"}, "id": "c1"},
        ],
    )
    valid_limitation = AIMessage(
        content="Remaining leave balances are not stored in the employee database."
    )
    runtime = ThreadRuntime(tmp_path, db_path=policy_db)
    try:
        tid = runtime.create_thread()["thread_id"]
        runtime.start_turn(tid, "q", "Does Employee 1's salary match policy?")
        guard = ExecutionGuard(runtime, tid)

        # Unapproved answer after get_employee_schema citing fabricated numbers is blocked.
        schema_msg = ToolMessage(content='{"profiles": {}}', name="get_employee_schema", tool_call_id="s1")
        out = guard.after_model(
            {"messages": [HumanMessage(content="q"), schema_msg, schema_hallucination]},
            None,
        )
        assert "schema/catalog metadata only" in out["messages"][1].content

        # Honest limitation notice after get_employee_schema is still allowed.
        ok = guard.after_model(
            {"messages": [HumanMessage(content="leave balance?"), schema_msg, valid_limitation]},
            None,
        )
        assert ok is None

        # Mixing clarify with discovery tools warns not to call clarify unnecessarily.
        mixed = guard.after_model({"messages": [HumanMessage(content="q"), mixed_tools]}, None)
        assert "Never mix clarify with other tools" in mixed["messages"][1].content
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "question",
    [
        "give me all data of employees that at associate level ?",
        "show information for employees at associate level",
    ],
)
def test_associate_data_phrasings_resolve_to_deterministic_grade_plan(policy_db, question):
    assert requested_level(question) == "associate"
    name, args = level_action(question, policy_db)
    assert name == "submit_plan"
    assert args["plan"]["employee_searches"] == [{"grade": "G1", "limit": 100}]
