"""Parent must execute approved reads instead of ending in an approval loop."""

import json
import re

import pytest
from langchain_core.messages import AIMessage
from test_agents import approve, call, providers

from app.runtime import ThreadRuntime


def count_plan():
    return {
        "goal": "Count all employees",
        "steps": ["Read employee records", "Report the count"],
        "specialists": ["sql"],
        "employee_searches": [{"limit": 100}],
        "expected_output": "Total employees with truncation noted",
    }


@pytest.mark.parametrize("filters", [{"city": "Gujarat"}, {"department": "Unknown"}])
def test_invalid_filter_requests_clarification_before_approval(
    tmp_path, employee_db, filters
):
    plan = count_plan()
    plan["employee_searches"] = [{**filters, "count_only": True}]

    def clarify(messages):
        assert "Application execution check: Unknown" in str(messages)
        assert "Do not silently" in str(messages)
        return call(
            "clarify", question="Which office city or department should I check?"
        )

    clients = providers({"parent": [call("submit_plan", plan=plan), clarify]})
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"], "q", "Count employees in Gujarat"
        )
        assert state["status"] == "needs_clarification"
        assert state["pending_interrupt"]["type"] == "clarification"
        assert state["plan"] is None
        assert not state["result_references"]
    finally:
        runtime.close()


def test_supported_city_filter_is_case_insensitive_and_requires_approval(
    tmp_path, employee_db
):
    plan = count_plan()
    plan["employee_searches"] = [{"city": "ahmedabad", "count_only": True}]
    clients = providers({"parent": [call("submit_plan", plan=plan)]})
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"], "q", "Count Ahmedabad employees"
        )
        assert state["status"] == "awaiting_approval"
        assert state["plan"]["employee_searches"][0]["city"] == "ahmedabad"
        assert not state["result_references"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "wrong_response", ["approval_text", "fabricated_count", "same_plan"]
)
def test_approved_count_requires_sql_and_a_conversational_answer(
    tmp_path, employee_db, wrong_response
):
    plan = count_plan()

    def delegate(messages):
        text = str(messages)
        assert "already approved" in text
        assert "Application execution check" in text
        return call("task", subagent_type="sql", description=json.dumps(plan))

    def synthesize(messages):
        assert "24" in str(messages)
        return AIMessage(content="There are **24 employees** in the database.")

    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                call("submit_plan", plan=plan)
                if wrong_response == "same_plan"
                else AIMessage(
                    content="Please confirm if you approve this plan so I can run the query."
                    if wrong_response == "approval_text"
                    else "There are 99 employees."
                ),
                delegate,
                synthesize,
            ],
            "sql": [
                call("find_employees", request={"limit": 100}),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Prepare an employee headcount report")
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        state = approve(runtime, state)
        assert state["status"] == "completed"
        assert (
            state["messages"][-1]["content"]
            == "There are **24 employees** in the database."
        )
        assert len(state["result_references"]) == 1
        assert next(iter(state["result_references"].values()))["row_count"] == 24
        assert len(state["messages"]) == 4
        assert state["messages"][1:3] == [
            {"role": "assistant", "content": "May I proceed?"},
            {"role": "user", "content": "Approved"},
        ]
        assert runtime.get(tid)["approval_decision"] == "approve"
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "text", ["Please approve this plan before I proceed.", "May I proceed?"]
)
def test_prose_approval_request_is_not_a_completed_answer(tmp_path, employee_db, text):
    clients = providers(
        {
            "parent": [
                AIMessage(content=text),
                call("submit_plan", plan=count_plan()),
            ]
        }
    )
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Count employees")
        assert state["status"] == "awaiting_approval"
        assert state["pending_interrupt"]["type"] == "approval"
        assert not state["result_references"]
        assert len(state["messages"]) == 1
    finally:
        runtime.close()


def test_repeated_premature_answers_fail_safely_with_bounded_model_calls(
    tmp_path, employee_db
):
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=count_plan()),
                *[
                    AIMessage(content="Please confirm this plan before I proceed.")
                    for _ in range(3)
                ],
            ]
        }
    )
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = approve(runtime, runtime.start_turn(tid, "q", "Count employees"))
        assert state["status"] == "failed"
        assert state["error"]["code"] == "execution_incomplete"
        assert not state["result_references"]
        assert len(state["messages"]) == 3
        assert state["messages"][-1] == {"role": "user", "content": "Approved"}
        assert len(clients.gemini_chat.seen) <= 4
    finally:
        runtime.close()


@pytest.mark.live
def test_live_employee_count_after_approval(tmp_path, employee_db, monkeypatch):
    from app import runtime as runtime_module
    from app.activity import ActivityCallback
    from app.agents import initialize_providers

    starts = []
    failures = []
    original = ActivityCallback.on_chat_model_start
    classify = runtime_module.provider_error

    def classify_failure(provider, error):
        failures.append(
            {
                "type": type(error).__name__,
                "token_limits": re.findall(
                    r"(?:Limit|Requested|Used)\s*[:=]?\s*\d+", str(error)
                ),
            }
        )
        return classify(provider, error)

    def track(self, serialized, messages, **kwargs):
        starts.append((serialized or {}).get("id", []))
        return original(self, serialized, messages, **kwargs)

    monkeypatch.setattr(ActivityCallback, "on_chat_model_start", track)
    monkeypatch.setattr(runtime_module, "provider_error", classify_failure)
    runtime = ThreadRuntime(
        tmp_path, db_path=employee_db, providers=initialize_providers()
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(
            tid,
            "q",
            "How many employees are in the database? Count all employees, with no filters.",
        )
        assert state["status"] == "awaiting_approval", (state.get("error"), failures)
        assert not state["result_references"]
        state = approve(runtime, state)
        print(
            json.dumps(
                {
                    "llm_calls": len(starts),
                    "provider_failures": failures,
                    "completed_tools": runtime.activity(tid)["completed_tools"],
                }
            )
        )
        assert state["status"] == "completed", state.get("error")
        assert "24" in state["messages"][-1]["content"]
        assert any(
            r.get("columns") == ["employee_count"]
            and r["rows"] == [{"employee_count": 24}]
            and r["row_count"] == 1
            and not r["truncated"]
            for r in state["result_references"].values()
        )
        assert len(starts) >= 4
        print(
            json.dumps(
                {
                    "answer": state["messages"][-1]["content"],
                    "llm_calls": len(starts),
                    "progress": runtime.activity(tid)["completed_tools"],
                }
            )
        )
    finally:
        runtime.close()


@pytest.fixture(autouse=True)
def exercise_deep_agent_fallback(monkeypatch):
    """Keep coverage of delegated workflows and their checkpoint/guard hooks."""
    monkeypatch.setattr("app.runtime.supports_direct_reports", lambda state: False)
