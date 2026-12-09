"""Text imitating a tool call must never bypass the approval workflow."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from test_agents import approve, call, providers

from app.planning import is_text_tool_call
from app.runtime import ThreadRuntime


def associate_plan():
    return {
        "goal": "List Associate employees across all departments",
        "steps": ["Read employee details filtered to grade G1"],
        "specialists": ["sql"],
        "employee_searches": [{"grade": "G1", "count_only": False}],
        "expected_output": "Employee details across all departments",
    }


@pytest.mark.parametrize("format", ["json", "fenced", "malformed", "blocks", "tag"])
def test_printed_plan_regenerates_native_call_and_waits_for_approval(
    tmp_path, policy_db, format
):
    raw = json.dumps({"name": "submit_plan", "parameters": {"plan": associate_plan()}})
    if format == "fenced":
        raw = "```json\n" + raw + "\n```"
    elif format == "malformed":
        raw = '{"name": "submit_plan", "parameters": {"plan": {"steps": "["Get employees"]"'
    elif format == "blocks":
        raw = [{"type": "text", "text": raw}]
    elif format == "tag":
        raw = '<function=submit_plan>{"plan": {}}</function>'

    def corrected(messages):
        assert "native tool call" in messages[-1].content
        assert "printed a tool call" in messages[-1].content
        return call("submit_plan", plan=associate_plan())

    def answer(messages):
        reports = json.loads(messages[-1].content)["reports"]
        assert reports[0]["result"]["filters"]["grade"] == "G1"
        assert reports[0]["result"]["rows"][0].get("employee_id")
        return AIMessage(content="The Associate employee details are in the report.")

    clients = providers({"parent": [AIMessage(content=raw), corrected, answer]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "Prepare a directory report for the Associate population",
        )
        assert state["status"] == "awaiting_approval"
        assert state["pending_interrupt"]["type"] == "approval"
        assert state["approval_decision"] is None
        assert not state["result_references"]
        assert not state["plan"]["employee_searches"][0]["count_only"]
        assert all('"name":' not in m["content"] for m in state["messages"])
        state = approve(runtime, state)
        assert state["status"] == "completed"
        assert len(state["result_references"]) == 1
    finally:
        runtime.close()


def test_repeated_printed_plans_fail_without_data_access(tmp_path, policy_db):
    raw = json.dumps({"name": "submit_plan", "parameters": {"plan": associate_plan()}})
    clients = providers({"parent": [AIMessage(content=raw) for _ in range(3)]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"], "q", "Associate details"
        )
        assert state["status"] == "failed"
        assert state["error"]["code"] == "invalid_plan"
        assert not state["pending_interrupt"]
        assert not state["result_references"]
        assert state["approval_decision"] is None
        assert len(clients.gemini_chat.seen) == 3
        assert all(m["role"] == "user" for m in state["messages"])
    finally:
        runtime.close()


def test_completion_boundary_rejects_printed_plan(tmp_path, employee_db):
    runtime = ThreadRuntime(tmp_path, db_path=employee_db)
    try:
        state = runtime.create_thread()
        state.update(turn_id="turn", run_id="run")
        snapshot = SimpleNamespace(
            tasks=[],
            values={
                "messages": [
                    AIMessage(content='{"name":"submit_plan","parameters":{}}')
                ]
            },
        )
        state = runtime._finish_agent(state, snapshot)
        assert state["status"] == "failed"
        assert state["error"]["code"] == "invalid_plan"
        assert state["messages"] == []
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "text",
    [
        "Hello! How can I help?",
        "I use submit_plan to request approval.",
        '{"employee_count": 28}',
    ],
)
def test_ordinary_answers_are_not_serialized_calls(text):
    assert not is_text_tool_call(text)
