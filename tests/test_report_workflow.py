"""Approved SQL execution skips model delegation and persists partial work."""

import json
import sqlite3
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from test_agents import approve, call, providers

from app.runtime import ThreadRuntime
from app.sql_tools import EmployeeSearchRequest, find_employees


def salary_plan(operation="avg_sum"):
    return {
        "goal": "Average and total annual fixed gross salaries for Finance in INR",
        "steps": ["Read Finance salary aggregates", "Answer"],
        "specialists": ["sql"],
        "employee_searches": [
            {"department": "Finance", "profile": "compensation", "operation": operation}
        ],
        "expected_output": "Average and total in INR",
    }


def test_salary_completes_in_two_calls_with_no_specialist(tmp_path, policy_db):
    def answer(messages):
        payload = json.loads(messages[-1].content)
        row = payload["reports"][0]["result"]["rows"][0]
        assert row["matched_employee_count"] == 8
        assert (
            row["total_annual_fixed_gross_inr"]
            == row["average_annual_fixed_gross_inr"] * 8
        )
        assert len(messages) == 2
        return AIMessage(
            content="Finance salary average and total are in the attached report, in INR/year."
        )

    clients = providers({"parent": [call("submit_plan", plan=salary_plan()), answer]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Finance salary average and total in INR?")
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        result = approve(runtime, state)
        assert result["status"] == "completed"
        assert result["execution_mode"] == "approved_reports"
        assert len(clients.gemini_chat.seen) == 2
        assert all(role == "parent" for role, _ in clients.gemini_chat.seen)
        assert len(result["result_references"]) == 1
        assert result["message_sources"]
        # Idempotent approval cannot replay reads or synthesis.
        assert approve(runtime, state) == result
        assert len(clients.gemini_chat.seen) == 2
    finally:
        runtime.close()


@pytest.mark.parametrize("group", [None, "department"])
def test_combined_aggregate_matches_individual_metrics(policy_db, group):
    args = {
        "profile": "compensation",
        "department": "Finance",
        "group_by": group,
        "limit": 1,
    }
    combined = find_employees(**args, operation="avg_sum")
    row = combined["rows"][0]
    for operation, column in (
        ("avg", "average_annual_fixed_gross_inr"),
        ("sum", "total_annual_fixed_gross_inr"),
    ):
        assert (
            row[column]
            == find_employees(**args, operation=operation)["rows"][0][
                "annual_fixed_gross_inr"
            ]
        )
    assert combined["units"]["total_annual_fixed_gross_inr"] == "INR/year"


def test_combined_empty_and_invalid_scope(policy_db):
    result = find_employees(
        profile="compensation", operation="avg_sum", name="No such employee"
    )
    row = result["rows"][0]
    assert row["matched_employee_count"] == 0
    assert row["average_annual_fixed_gross_inr"] is None
    assert row["total_annual_fixed_gross_inr"] is None
    with pytest.raises(ValueError):
        EmployeeSearchRequest(operation="avg_sum")


def test_partial_reads_and_answer_retry_survive_restart(
    tmp_path, policy_db, monkeypatch
):
    plan = salary_plan("avg")
    plan["employee_searches"].append(
        {**plan["employee_searches"][0], "operation": "sum"}
    )
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                TimeoutError(),
                AIMessage(content="Saved salary results."),
            ]
        }
    )
    original = find_employees
    attempts = []

    def read(**kwargs):
        attempts.append(kwargs["operation"])
        if attempts == ["avg", "sum"]:
            raise sqlite3.OperationalError("private diagnostic")
        return original(**kwargs)

    monkeypatch.setattr("app.sql_tools.find_employees", read)
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    tid = runtime.create_thread()["thread_id"]
    try:
        state = runtime.start_turn(tid, "q", "Finance salaries?")
        failed = approve(runtime, state)
        assert failed["status"] == "failed"
        assert len(failed["result_references"]) == 1
        assert "private" not in json.dumps(failed)
        # Simulate a saved SQL-only failure from before the direct route existed.
        failed["execution_mode"] = None
        runtime.save_agent_state(failed)
    finally:
        runtime.close()
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        failed = runtime.retry_agent(tid, "retry1")
        assert failed["error"]["code"] == "timeout"
        assert len(failed["result_references"]) == 2
        result = runtime.retry_agent(tid, "retry2")
        assert result["status"] == "completed"
        assert attempts == ["avg", "sum", "sum"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "response",
    [
        AIMessage(content=""),
        AIMessage(content='{"name":"submit_plan","parameters":{}}'),
        call("task", subagent_type="sql"),
    ],
)
def test_synthesis_rejects_empty_answers_and_tool_calls(tmp_path, policy_db, response):
    clients = providers({"parent": [call("submit_plan", plan=salary_plan()), response]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        result = approve(
            runtime, runtime.start_turn(tid, "q", "Finance salary summary?")
        )
        assert result["status"] == "failed"
        assert result["error"]["code"] == "invalid_answer"
        assert len(result["result_references"]) == 1
    finally:
        runtime.close()


def test_no_approval_never_executes_reads(tmp_path, policy_db, monkeypatch):
    clients = providers({"parent": [call("submit_plan", plan=salary_plan())]})
    read = Mock(side_effect=AssertionError("Unauthorized read"))
    monkeypatch.setattr("app.sql_tools.find_employees", read)
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Finance salaries?")
        state.update(status="running", execution_mode="approved_reports")
        runtime.save_agent_state(state)
        result = runtime._run_approved_reports(state)
        assert result["status"] == "failed"
        read.assert_not_called()
    finally:
        runtime.close()


def test_report_call_logging_contains_stage_usage_and_no_content(caplog):
    import logging

    from langchain_core.outputs import ChatGeneration, LLMResult

    from app.activity import ActivityCallback
    from app.logging_config import JsonFormatter

    callback = ActivityCallback(Mock(), "t", "r", stage="report_answer")
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="private salary evidence",
                        usage_metadata={
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "total_tokens": 120,
                        },
                    )
                )
            ]
        ]
    )
    with caplog.at_level(logging.INFO, logger="app"):
        callback.on_chat_model_start({}, [], run_id="call")
        callback.on_llm_end(response, run_id="call")
    event = json.loads(JsonFormatter().format(caplog.records[-1]))
    assert event["workflow_stage"] == "report_answer"
    assert event["input_tokens"] == 100 and event["output_tokens"] == 20
    assert event["total_tokens"] == 120 and event["duration_ms"] >= 0
    assert "private" not in json.dumps(event)


def test_local_answer_budget_stops_call_and_preserves_report(tmp_path, policy_db):
    clients = providers({"parent": [call("submit_plan", plan=salary_plan())]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Finance salaries?")
        clients.request_token_budget = 1
        result = approve(runtime, state)
        assert result["status"] == "failed"
        assert result["error"]["code"] == "request_too_large"
        assert len(result["result_references"]) == 1
        assert len(clients.gemini_chat.seen) == 1
    finally:
        runtime.close()
