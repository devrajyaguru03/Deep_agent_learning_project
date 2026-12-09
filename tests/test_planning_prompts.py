"""Model-visible request size, bounded regeneration and error diagnostics."""

import json
import logging
from time import perf_counter
from unittest.mock import Mock

import httpx
import pytest
from groq import APIStatusError
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field
from test_agents import ScriptedChat, approve, call, providers, tool_generation_error

from app.activity import ActivityCallback
from app.hr_agent import ToolGenerationRetry, planning_schema
from app.logging_config import JsonFormatter
from app.provider_runtime import provider_diagnostics, provider_error
from app.runtime import ThreadRuntime
from app.sql_tools import get_employee_schema


def oversized_error(status=413):
    return APIStatusError(
        "private request: secret-key and employee data",
        response=httpx.Response(
            status, request=httpx.Request("POST", "https://example.test")
        ),
        body={
            "error": {
                "code": "rate_limit_exceeded",
                "message": "private org and secret-key; Limit 8000, Requested 9584, reduce input",
            }
        },
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_oversized_provider_requests_are_actionable_and_not_retried(wrapped):
    error = oversized_error()
    if wrapped:
        outer = RuntimeError("private wrapper")
        outer.__cause__ = error
        error = outer
    result = provider_error("parent", error)
    assert result["code"] == "request_too_large"
    assert result["retryable"] is False
    assert "new conversation" in result["message"]
    assert "secret-key" not in json.dumps(result)
    assert provider_diagnostics(error)["provider_status"] == 413
    assert provider_diagnostics(error)["token_limit"] == 8000
    assert provider_diagnostics(error)["requested_tokens"] == 9584


def test_request_size_errors_are_not_tool_generation_retries():
    error = oversized_error()
    handler = Mock(side_effect=error)
    with pytest.raises(APIStatusError):
        ToolGenerationRetry().wrap_model_call(Mock(), handler)
    assert handler.call_count == 1


def test_tool_regeneration_does_not_accumulate_reminders_or_rejected_output():
    request = ModelRequest(
        model=Mock(), messages=[HumanMessage(content="Engineering headcount")]
    )
    handler = Mock(
        side_effect=[
            tool_generation_error(),
            AIMessage(content="done"),
        ]
    )
    assert ToolGenerationRetry().wrap_model_call(request, handler).content == "done"
    attempts = [item.args[0] for item in handler.call_args_list]
    assert [len(item.messages) for item in attempts] == [1, 2]
    assert "private model output" not in str(attempts)


def test_compact_schema_retains_decisions_without_storage_metadata(policy_db):
    full = get_employee_schema(db_path=policy_db)
    compact = planning_schema(full)
    assert compact["filter_values"] == full["filter_values"]
    assert compact["period"] == full["period"]
    assert compact["metrics"] == full["metrics"]
    assert "compensation" in compact["profiles"]
    assert "snapshot_date" in compact["dataset"]
    assert compact["profiles"] == full["profiles"]
    assert compact["value_lookup_fields"] == full["value_lookup_fields"]
    assert "balances" in str(compact["coverage_notes"])
    encoded = json.dumps(compact)
    assert "sha256" not in encoded and '"backup"' not in encoded
    assert len(encoded) < len(json.dumps(full)) / 2


@pytest.mark.parametrize("invalid", ["missing_fields", "duplicate", "invalid_filter"])
def test_associate_count_repairs_plan_before_approval(tmp_path, policy_db, invalid):
    plan = {
        "goal": "Count employees at Associate level",
        "steps": ["Count employees with grade G1"],
        "specialists": ["sql"],
        "employee_searches": [{"grade": "G1", "count_only": True}],
        "expected_output": "Exact Associate employee count",
    }
    bad = call("submit_plan", plan={"name": "headcount/directory", "parameters": {}})
    if invalid == "duplicate":
        bad = AIMessage(
            content="",
            tool_calls=[
                {"name": "submit_plan", "args": {"plan": plan}, "id": str(i)}
                for i in range(2)
            ],
        )
    elif invalid == "invalid_filter":
        bad = call(
            "submit_plan",
            plan=plan
            | {"employee_searches": [{"grade": "Associate", "count_only": True}]},
        )

    def corrected(messages):
        assert "Application execution check:" in str(messages[-1].content)
        return call("submit_plan", plan=plan)

    def answer(messages):
        payload = json.loads(messages[-1].content)
        report = payload["reports"][0]["result"]
        assert report["filters"]["grade"] == "G1"
        count = report["rows"][0]["employee_count"]
        assert count == 28
        return AIMessage(content=f"There are {count} employees at Associate level.")

    clients = providers({"parent": [bad, corrected, answer]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "give me no of employee are currently at associate level ?",
        )
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        assert len(state["pending_interrupt"]["payload"]["action_requests"]) == 1
        assert state["plan"]["employee_searches"][0]["grade"] == "G1"
        result = approve(runtime, state)
        assert result["status"] == "completed"
        assert "Associate level" in result["messages"][-1]["content"]
        assert len(clients.gemini_chat.seen) == 3
        assert not clients.groq_chat.scripts.get("sql")
    finally:
        runtime.close()


def test_failure_logging_preserves_safe_diagnostics_only(caplog):
    callback = ActivityCallback(Mock(), "thread", "run")
    with caplog.at_level(logging.WARNING, logger="app"):
        callback.on_llm_error(oversized_error())
    record = next(item for item in caplog.records if item.message == "llm_call_failed")
    event = json.loads(JsonFormatter().format(record))
    assert event["error_code"] == "request_too_large"
    assert event["exception_type"] == "APIStatusError"
    assert event["provider_status"] == 413
    assert event["token_limit"] == 8000 and event["requested_tokens"] == 9584
    assert "secret-key" not in json.dumps(event) and "private org" not in json.dumps(
        event
    )


class BudgetChat(ScriptedChat):
    tool_schemas: list[dict] = Field(default_factory=list)
    estimated_requests: list[int] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.tool_schemas = [convert_to_openai_tool(item) for item in tools]
        return super().bind_tools(tools, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # Regression budget, not a claim about the provider's exact tokenizer.
        estimated = (
            count_tokens_approximately(messages)
            + len(json.dumps(self.tool_schemas)) // 4
            + 2048
        )
        self.estimated_requests.append(int(estimated))
        assert estimated < 7500
        forbidden = {
            "ls",
            "read_file",
            "write_file",
            "edit_file",
            "glob",
            "grep",
            "execute",
        }
        assert not forbidden & {tool["function"]["name"] for tool in self.tool_schemas}
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.mark.parametrize("direct", [False, True])
def test_headcount_plan_and_execution_fit_small_model_budget(
    policy_db, tmp_path, monkeypatch, direct
):
    # Exercise the legacy flow for plans already awaiting approval at upgrade.
    monkeypatch.setattr("app.runtime.directory_request", lambda question: None)
    if not direct:
        monkeypatch.setattr("app.runtime._department_headcount", lambda state: False)
        monkeypatch.setattr("app.runtime.supports_direct_reports", lambda state: False)
    plan = {
        "goal": "Engineering headcount",
        "steps": ["Count Engineering employees"],
        "specialists": ["sql"],
        "employee_searches": [{"department": "Engineering", "count_only": True}],
        "expected_output": "Exact headcount",
    }
    clients = providers(
        {
            "parent": [
                call("get_employee_schema"),
                call("submit_plan", plan=plan),
                call(
                    "task",
                    subagent_type="sql",
                    description=json.dumps(plan["employee_searches"]),
                ),
                AIMessage(content="Engineering has 48 employees."),
            ],
            "sql": [
                call("find_employees", request=plan["employee_searches"][0]),
                AIMessage(
                    content="Engineering employee_count=48; exact count, not truncated."
                ),
            ],
        }
    )
    parent = BudgetChat(scripts=clients.gemini_chat.scripts, expected_roles=["parent"])
    clients.gemini_chat = parent
    runtime = ThreadRuntime(tmp_path / "runtime", db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Engineering headcount")
        assert state["status"] == "awaiting_approval"
        assert state["plan"]["employee_searches"][0]["count_only"] is True
        assert not state["result_references"]
        waiting = state
        started = perf_counter()
        state = approve(runtime, state)
        elapsed = perf_counter() - started
        print(f"Headcount direct={direct}, offline approval-to-answer={elapsed:.4f}s")
        assert state["status"] == "completed"
        assert "48" in state["messages"][-1]["content"]
        assert len(parent.estimated_requests) == (2 if direct else 4)
        assert len(clients.groq_chat.seen) == (0 if direct else 2)
        link = state["message_sources"]["3"][0]["url"]
        (report,) = runtime.metadata.read_report_source(tid, link.rsplit("/", 1)[1])
        assert report["rows"] == [{"employee_count": 48}]
        assert approve(runtime, waiting)["message_sources"] == state["message_sources"]
    finally:
        runtime.close()


def test_runtime_preserves_oversize_diagnosis(policy_db, tmp_path):
    clients = providers({"parent": [oversized_error()]})
    runtime = ThreadRuntime(tmp_path / "runtime", db_path=policy_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "Compare headcounts across departments",
        )
        assert state["status"] == "failed"
        assert state["error"]["code"] == "request_too_large"
        assert not state["error"]["retryable"]
        assert not state["result_references"]
    finally:
        runtime.close()
