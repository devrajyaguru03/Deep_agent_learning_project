"""Actual Deep Agents tool routing with deterministic offline chat models."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from groq import APIError, BadRequestError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.runtime import ThreadRuntime
from app.schemas import DecisionRequest


def tool_generation_error(code="tool_use_failed"):
    return BadRequestError(
        "Rejected tool call",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://example.test")
        ),
        body={"error": {"code": code, "failed_generation": "private model output"}},
    )


def stream_parse_error():
    return APIError(
        "Parsing failed. The model generated output that could not be parsed. "
        "Please adjust your prompt. See 'failed_generation' for more details.",
        request=httpx.Request("POST", "https://example.test"),
        body=None,
    )


@pytest.mark.parametrize("make_error", [tool_generation_error, stream_parse_error])
@pytest.mark.parametrize("wrapped", [False, True])
def test_tool_generation_retry_is_bounded_and_safe(wrapped, make_error):
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.messages import HumanMessage

    from app.hr_agent import ToolGenerationRetry
    from app.provider_runtime import provider_error

    original = make_error()
    error = original
    if wrapped:
        from langchain_core.exceptions import ModelInvalidRequestError

        error = ModelInvalidRequestError("private wrapper")
        error.__cause__ = original
    request = ModelRequest(model=Mock(), messages=[HumanMessage(content="Leave?")])
    handler = Mock(side_effect=error)
    with pytest.raises(type(error)):
        ToolGenerationRetry().wrap_model_call(request, handler)
    assert handler.call_count == 2
    assert len(request.messages) == 1
    assert "private" not in str(handler.call_args.args[0].messages)
    failure = provider_error("agent", error)
    assert failure["code"] == "tool_generation_failed"
    assert failure["retryable"]
    assert "private" not in json.dumps(failure)


@pytest.mark.parametrize(
    "error", [tool_generation_error("invalid_request"), TimeoutError()]
)
def test_tool_generation_retry_leaves_other_failures_to_runtime(error):
    from app.hr_agent import ToolGenerationRetry

    handler = Mock(side_effect=error)
    with pytest.raises(type(error)):
        ToolGenerationRetry().wrap_model_call(Mock(), handler)
    assert handler.call_count == 1


class ScriptedChat(BaseChatModel):
    model_name: str = "hr-scripted"
    scripts: dict[str, list[Any]]
    expected_roles: list[str] = Field(default_factory=list)
    seen: list[Any] = Field(default_factory=list)
    offered: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.offered.extend(
            getattr(item, "name", "") + " " + getattr(item, "description", "")
            for item in tools
        )
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        first = str(messages[0].content)
        role = (
            "sql"
            if "You are the SQL specialist" in first
            else (
                "documents" if "You are the document specialist" in first else "parent"
            )
        )
        assert role in self.expected_roles
        self.seen.append((role, messages))
        response = self.scripts[role].pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(messages)
        return ChatResult(generations=[ChatGeneration(message=response)])


def call(name, **args):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": name + "-call"}]
    )


def proposal(specialists):
    return {
        "goal": "Engineering annual leave and policy entitlement",
        "steps": ["Read approved sources", "Synthesize evidence"],
        "specialists": specialists,
        "leave_reports": [
            {
                "start_month": "2025-07",
                "end_month": "2025-09",
                "department": "Engineering",
                "group_by": "overall",
            }
        ]
        if "sql" in specialists
        else [],
        "document_ids": ["leave-policy"] if "documents" in specialists else [],
        "expected_output": "Days and cited policy evidence",
    }


def approve(runtime, state, decision="approve", request_id="approve", feedback=""):
    return runtime.decide(
        state["thread_id"],
        DecisionRequest(
            client_request_id=request_id,
            turn_id=state["turn_id"],
            plan_version=state["plan_version"],
            interrupt_id=state["pending_interrupt"]["id"],
            decision=decision,
            feedback=feedback,
        ),
    )


def providers(scripts):
    model = ScriptedChat(scripts=scripts, expected_roles=["parent", "documents"])
    sql_model = ScriptedChat(
        model_name="hr-scripted-sql", scripts=scripts, expected_roles=["sql"]
    )
    sql_model.seen = model.seen
    sql_model.offered = model.offered
    return SimpleNamespace(gemini_chat=model, groq_chat=sql_model)


def test_employee_total_recovers_false_database_denial(tmp_path, employee_db):
    plan = {
        "goal": "Count all employees",
        "steps": ["Count employees"],
        "specialists": ["sql"],
        "employee_searches": [{"count_only": True}],
        "expected_output": "Exact employee count",
    }

    def answer(messages):
        assert any(
            isinstance(message, ToolMessage)
            and '"employee_count": 24' in str(message.content)
            for message in messages
        )
        return AIMessage(content="There are 24 employees in the database.")

    clients = providers(
        {
            "parent": [
                AIMessage(
                    content="I don't have access to the employee database to count the rows."
                ),
                call("get_employee_schema"),
                call("submit_plan", plan=plan),
                call("task", subagent_type="sql", description=json.dumps(plan)),
                answer,
            ],
            "sql": [
                call("find_employees", request={"count_only": True}),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(
            tid, "question", "Prepare a report of the total number of employees"
        )
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        state = approve(runtime, state)
        assert state["status"] == "completed"
        assert (
            state["messages"][-1]["content"]
            == "There are 24 employees in the database."
        )
        assert len(state["result_references"]) == 1
    finally:
        runtime.close()


@pytest.mark.parametrize("specialists", [["sql"], ["documents"], ["sql", "documents"]])
@pytest.mark.parametrize("dedicated_planner", [False, True])
@pytest.mark.parametrize("tool_failure", [False, True])
def test_specialist_routing_and_synthesis(
    tmp_path, employee_db, specialists, dedicated_planner, tool_failure
):
    plan = proposal(specialists)
    parent = [
        call(
            "write_todos",
            todos=[{"content": "Read approved sources", "status": "pending"}],
        ),
        call("submit_plan", plan=plan),
    ]
    parent.append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "task",
                    "args": {"subagent_type": role, "description": json.dumps(plan)},
                    "id": role + "-task",
                }
                for role in specialists
            ],
        )
    )
    parent.append(
        call(
            "write_todos",
            todos=[{"content": "Read approved sources", "status": "completed"}],
        )
    )

    def synthesize(messages):
        # Final synthesis sees the completion state, without another copy of
        # the plan or a request to delegate the same reads again.
        instruction = str(messages[0].content)
        assert "All approved reads are complete" in instruction
        assert "Missing reads:" not in instruction
        evidence = " ".join(
            str(m.content) for m in messages if isinstance(m, ToolMessage)
        )
        if "sql" in specialists:
            assert "11.0" in evidence and "leave_days" in evidence
        if "documents" in specialists:
            assert "leave_policy.pdf" in evidence and "24" in evidence
        return AIMessage(
            content="Engineering: 11.0 annual leave days, Q3 2025. Entitlement: 24 days (leave_policy.pdf, PDF page 2)."
        )

    def summarize_report(messages):
        evidence = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
        return AIMessage(content=evidence.content)

    parent.append(synthesize)
    scripts = {
        "parent": parent,
        "sql": [
            call("run_leave_report", request=plan["leave_reports"][0]),
            summarize_report,
        ]
        if "sql" in specialists
        else [],
        "documents": [
            call(
                "search_policy_documents",
                query="annual entitlement",
                document_ids=["leave-policy"],
            ),
            lambda messages: AIMessage(content=messages[-1].content),
        ],
    }
    if tool_failure:
        scripts["parent"].insert(0, tool_generation_error())
        if "sql" in specialists:
            scripts["sql"].insert(1, stream_parse_error())
        if "documents" in specialists:
            scripts["documents"].insert(0, tool_generation_error())
    clients = providers(scripts)
    if dedicated_planner:
        clients.planner_chat = clients.gemini_chat
        clients.gemini_chat = Mock(
            side_effect=AssertionError("Legacy Gemini chat must not be used")
        )
    planner = clients.planner_chat if dedicated_planner else clients.gemini_chat
    if dedicated_planner:
        planner.expected_roles = ["parent"]
        clients.groq_chat.offered = []
        clients.document_chat = ScriptedChat(
            model_name="hr-scripted-document", scripts=scripts, expected_roles=["documents"]
        )
        clients.document_chat.seen = planner.seen
    retrieval = Mock(
        return_value={
            "excerpts": [
                {
                    "text": "Fictional annual entitlement: 24 days.",
                    "filename": "leave_policy.pdf",
                    "page": 2,
                    "document_id": "leave-policy",
                    "chunk_id": "p2",
                    "score": 0.9,
                }
            ]
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients, retrieve=retrieval
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Report and policy?")
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"] and not retrieval.called
        assert [role for role, _ in planner.seen] == ["parent"] * (2 + tool_failure)
        state = approve(runtime, state)
        assert state["status"] == "completed"
        assert len(state["result_references"]) == len(specialists)
        assert state["progress"] == ["Read approved sources"]
        assert state["messages"][-1]["role"] == "assistant"
        assert {role for role, _ in planner.seen} == {
            "parent",
            *specialists,
        }
        if dedicated_planner:
            planner_tools = {item.split(" ", 1)[0] for item in planner.offered}
            sql_tools = {item.split(" ", 1)[0] for item in clients.groq_chat.offered}
            document_tools = {
                item.split(" ", 1)[0] for item in clients.document_chat.offered
            }
            assert not planner_tools & {
                "run_leave_report", "find_employees", "search_policy_documents"
            }
            assert "search_policy_documents" not in sql_tools
            assert not document_tools & {"run_leave_report", "find_employees"}
            if "sql" in specialists:
                assert {"run_leave_report", "find_employees"} <= sql_tools
            if "documents" in specialists:
                assert "search_policy_documents" in document_tools
        assert "- general-purpose:" not in str(planner.offered)
        assert (
            runtime.start_turn(tid, "q", "Report and policy?")["status"]
            == "awaiting_approval"
        )
    finally:
        runtime.close()


def test_restart_clarification_revision_and_cancel(tmp_path, employee_db):
    from app.runtime import Conflict

    plan = proposal(["sql"])
    revised = {**plan, "goal": "Revised report"}
    clients = providers(
        {
            "parent": [
                call("clarify", question="Which period?"),
                call("submit_plan", plan=plan),
                call("submit_plan", plan=revised),
            ]
        }
    )
    directory = tmp_path / "persistent"
    runtime = ThreadRuntime(directory, db_path=employee_db, providers=clients)
    tid = runtime.create_thread()["thread_id"]
    state = runtime.start_turn(tid, "q", "Leave?")
    assert state["status"] == "needs_clarification"
    runtime.close()
    runtime = ThreadRuntime(directory, db_path=employee_db, providers=clients)
    try:
        assert runtime.get(tid)["pending_interrupt"] == state["pending_interrupt"]
        state = approve(runtime, state, "clarify", "clarify", "Q3 2025 annual")
        assert state["status"] == "awaiting_approval" and state["plan_version"] == 1
        runtime.close()
        runtime = ThreadRuntime(directory, db_path=employee_db, providers=clients)
        assert runtime.get(tid)["pending_interrupt"] == state["pending_interrupt"]
        state = approve(runtime, state, "request_changes", "revise", "Revise the goal")
        assert state["plan_version"] == 2 and state["plan"]["goal"] == "Revised report"
        assert not state["result_references"]
        state = approve(runtime, state, "cancel", "cancel")
        assert state["status"] == "cancelled"
        with pytest.raises(Conflict):
            runtime.retry_agent(tid, "retry")
        assert not state["result_references"]
    finally:
        runtime.close()


def test_misordered_delegation_and_scope_expansion(tmp_path, employee_db):
    plan = proposal(["sql"])

    def blocked(messages):
        assert "active approval" in messages[-1].content
        return call("submit_plan", plan=plan)

    def denied(messages):
        assert "outside the approved scope" in messages[-1].content
        return call("run_leave_report", request=plan["leave_reports"][0])

    clients = providers(
        {
            "parent": [
                call("task", subagent_type="sql", description="Skip approval"),
                blocked,
                call("task", subagent_type="documents", description="Wrong specialist"),
                call("task", subagent_type="sql", description="Report"),
                AIMessage(content="11.0 days"),
            ],
            "sql": [
                call(
                    "run_leave_report",
                    request={**plan["leave_reports"][0], "department": "People"},
                ),
                denied,
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Leave?")
        assert {role for role, _ in clients.gemini_chat.seen} == {"parent"}
        state = approve(runtime, state)
        assert state["status"] == "completed" and len(state["result_references"]) == 1
        assert next(iter(state["result_references"].values()))["rows"] == [
            {"leave_days": 11.0}
        ]
        assert "documents" not in {role for role, _ in clients.gemini_chat.seen}
    finally:
        runtime.close()


def test_document_placeholder_and_scope_checks(tmp_path, employee_db):
    plan = proposal(["documents"])

    def scope_error(messages):
        assert "outside the approved scope" in messages[-1].content
        return call(
            "search_policy_documents",
            query="Entitlement?",
            document_ids=["leave-policy"],
        )

    def insufficient(messages):
        assert (
            "unavailable" in messages[-1].content and "excerpts" in messages[-1].content
        )
        return AIMessage(
            content="Insufficient evidence: PDF retrieval is unavailable until Phase 6."
        )

    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                call("task", subagent_type="documents", description="Entitlement?"),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
            "documents": [
                call(
                    "search_policy_documents",
                    query="Entitlement?",
                    document_ids=["private"],
                ),
                scope_error,
                insufficient,
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = approve(runtime, runtime.start_turn(tid, "q", "Policy?"))
        assert "Insufficient evidence" in state["messages"][-1]["content"]
        assert len(state["result_references"]) == 1
    finally:
        runtime.close()


def test_provider_retry_preserves_evidence_and_scope(
    tmp_path, employee_db, monkeypatch
):
    from app import sql_tools

    plan = proposal(["sql"])
    actual = sql_tools.run_leave_report
    read = Mock(wraps=actual)
    monkeypatch.setattr(sql_tools, "run_leave_report", read)
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                call("task", subagent_type="sql", description="Report"),
                AIMessage(content="11.0 days"),
            ],
            "sql": [
                call("run_leave_report", request=plan["leave_reports"][0]),
                TimeoutError("secret API key"),
                call("run_leave_report", request=plan["leave_reports"][0]),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = approve(runtime, runtime.start_turn(tid, "q", "Leave?"))
        assert state["status"] == "failed" and state["error"]["code"] == "timeout"
        assert "secret" not in json.dumps(state)
        saved_plan = state["plan"]
        state = runtime.retry_agent(tid, "retry")
        assert state["status"] == "completed" and state["plan"] == saved_plan
        assert read.call_count == 1
    finally:
        runtime.close()


def test_api_agent_flow(tmp_path, employee_db, monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    plan = proposal(["sql"])
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                call("task", subagent_type="sql", description="Report"),
                AIMessage(content="11.0 days"),
            ],
            "sql": [
                call("run_leave_report", request=plan["leave_reports"][0]),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    monkeypatch.setattr(main, "load_settings", lambda: object())
    monkeypatch.setattr(main, "initialize_providers", lambda settings: clients)
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path / "api")
    with TestClient(main.app) as client:
        main.app.state.runtime.db_path = employee_db
        tid = client.post("/threads").json()["thread_id"]
        state = client.post(
            f"/threads/{tid}/turns",
            json={"client_request_id": "q", "question": "Leave?"},
        ).json()
        assert state["status"] == "awaiting_approval"
        body = {
            "client_request_id": "approve",
            "turn_id": state["turn_id"],
            "plan_version": 1,
            "interrupt_id": state["pending_interrupt"]["id"],
            "decision": "approve",
        }
        response = client.post(f"/threads/{tid}/decisions", json=body)
        assert response.status_code == 200 and response.json()["status"] == "completed"
        assert (
            client.post(f"/threads/{tid}/decisions", json=body).json()
            == response.json()
        )
        assert (
            client.post(
                f"/threads/{tid}/retry", json={"client_request_id": "r"}
            ).status_code
            == 409
        )


def test_employee_search_without_filesystem_tools(tmp_path, employee_db):
    destination = tmp_path / "should_not_exist.txt"
    plan = {
        **proposal(["sql"]),
        "leave_reports": [],
        "employee_searches": [{"employee_id": 1}],
    }

    def employee_result(messages):
        result = json.loads(messages[-1].content)
        assert result["rows"][0]["employee_id"] == 1
        assert result["row_count"] == 1 and not result["truncated"]
        return AIMessage(content=messages[-1].content)

    clients = providers(
        {
            "parent": [
                call("get_employee_schema"),
                call("submit_plan", plan=plan),
                call("task", subagent_type="sql", description="Employee 1"),
                AIMessage(content="Employee 1 details from approved search."),
            ],
            "sql": [
                call("find_employees", request={"employee_id": 1}),
                employee_result,
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Employee 1?")
        assert state["status"] == "awaiting_approval"
        assert not destination.exists() and not state["result_references"]
        state = approve(runtime, state)
        assert state["status"] == "completed" and len(state["result_references"]) == 1
        assert not destination.exists()
        assert not any(
            item.startswith(("write_file ", "read_file "))
            for item in clients.gemini_chat.offered
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("invalid", ["missing_fields", "multiple_plans"])
def test_invalid_plans_fail_without_data_access(tmp_path, employee_db, invalid):
    plan = proposal(["sql"])
    response = (
        call("submit_plan", plan={"goal": "bad"})
        if invalid == "missing_fields"
        else AIMessage(
            content="",
            tool_calls=[
                {"name": "submit_plan", "args": {"plan": plan}, "id": str(i)}
                for i in range(2)
            ],
        )
    )
    clients = providers({"parent": [response, response, response]})
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=employee_db, providers=clients
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Leave?")
        assert state["status"] == "failed" and state["error"]["code"] == "invalid_plan"
        assert state["approval_decision"] is None and not state["result_references"]
        assert len(clients.gemini_chat.seen) == 3
        assert state["pending_interrupt"] is None
    finally:
        runtime.close()


def test_mixed_plan_batches_metadata_and_approved_reads(tmp_path, employee_db):
    """Exercise a short mixed turn with both metadata calls and both delegations batched."""
    plan = proposal(["sql", "documents"])
    metadata_calls = [
        {"name": name, "args": {}, "id": name}
        for name in ("get_employee_schema", "list_policy_documents")
    ]
    tasks = [
        {
            "name": "task",
            "args": {"subagent_type": role, "description": json.dumps(scope)},
            "id": role,
        }
        for role, scope in (
            ("sql", plan["leave_reports"]),
            ("documents", plan["document_ids"]),
        )
    ]

    def combined_answer(messages):
        returned = [
            str(message.content)
            for message in messages
            if isinstance(message, ToolMessage)
        ]
        assert any("11.0" in item for item in returned)
        assert any(
            "24 days" in item and "leave_policy.pdf" in item for item in returned
        )
        return AIMessage(
            content="Engineering took 11 days. Annual entitlement is 24 days (leave_policy.pdf, page 2)."
        )

    clients = providers(
        {
            "parent": [
                AIMessage(content="", tool_calls=metadata_calls),
                call("submit_plan", plan=plan),
                AIMessage(content="", tool_calls=tasks),
                combined_answer,
            ],
            "sql": [
                call("run_leave_report", request=plan["leave_reports"][0]),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
            "documents": [
                call(
                    "search_policy_documents",
                    query="annual leave entitlement",
                    document_ids=plan["document_ids"],
                ),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    retrieval = Mock(
        return_value={
            "excerpts": [
                {
                    "filename": "leave_policy.pdf",
                    "page": 2,
                    "document_id": "leave-policy",
                    "chunk_id": "p2",
                    "text": "Annual entitlement is 24 days.",
                }
            ]
        }
    )
    runtime = ThreadRuntime(
        tmp_path, db_path=employee_db, providers=clients, retrieve=retrieval
    )
    runtime.documents = Mock()
    runtime.documents.catalog.return_value = [
        {"document_id": "leave-policy", "available": True}
    ]
    runtime.documents.available.return_value = True
    try:
        tid = runtime.create_thread()["thread_id"]
        pending = runtime.start_turn(
            tid,
            "q",
            "Compare Engineering Q3 2025 annual leave taken and the annual policy entitlement",
        )
        assert pending["status"] == "awaiting_approval"
        assert not retrieval.called and not pending["result_references"]
        result = approve(runtime, pending)
        assert result["status"] == "completed"
        assert len(result["result_references"]) == 2
        assert retrieval.call_count == 1
        assert [role for role, _ in clients.gemini_chat.seen].count("parent") == 4
        assert any(
            source["url"].endswith("#page=2")
            for source in result["message_sources"]["3"]
        )
    finally:
        runtime.close()


@pytest.fixture(autouse=True)
def exercise_deep_agent_fallback(monkeypatch):
    """Keep coverage of delegated workflows and their checkpoint/guard hooks."""
    monkeypatch.setattr("app.runtime.supports_direct_reports", lambda state: False)
