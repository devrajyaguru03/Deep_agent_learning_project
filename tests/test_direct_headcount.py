import sqlite3
from unittest.mock import patch

import pytest
from test_agents import approve, call, providers

from app.runtime import ThreadRuntime, _department_headcount
from app.schemas import PlanProposal


def count_plan():
    return {
        "goal": "Count employees",
        "steps": ["Count employees"],
        "specialists": ["sql"],
        "employee_searches": [{"department": "Engineering", "count_only": True}],
        "expected_output": "Employee count",
    }


@pytest.mark.parametrize(
    "question,change",
    [
        ("How many employees are in Engineering and what is the policy?", {}),
        ("How many employees are in Finance?", {}),
        (
            "Engineering headcount",
            {"employee_searches": [{"department": "Engineering"}]},
        ),
        (
            "Engineering headcount",
            {
                "employee_searches": [
                    {"department": "Engineering", "count_only": True, "city": "Pune"}
                ]
            },
        ),
        (
            "Engineering headcount",
            {"specialists": ["sql", "documents"], "document_ids": ["policy"]},
        ),
    ],
)
def test_other_requests_keep_specialist_path(question, change):
    plan = PlanProposal.model_validate(count_plan() | change).model_dump()
    assert not _department_headcount(
        {
            "plan": plan,
            "plan_version": 1,
            "messages": [{"role": "user", "content": question}],
        }
    )


def test_failed_read_retries_after_restart(tmp_path, policy_db, monkeypatch):
    # Simulate a checkpoint created by the original approval-based planner.
    monkeypatch.setattr("app.runtime.directory_request", lambda question: None)
    clients = providers({"parent": [call("submit_plan", plan=count_plan())]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    tid = runtime.create_thread()["thread_id"]
    try:
        state = runtime.start_turn(tid, "q", "How many employees are in Engineering?")
        with patch(
            "app.sql_tools.find_employees", side_effect=sqlite3.OperationalError("busy")
        ):
            failure = approve(runtime, state)
        assert failure["status"] == "failed" and failure["error"]["recoverable"]
        assert not failure["result_references"]
    finally:
        runtime.close()
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        state = runtime.retry_agent(tid, "retry")
        assert state["messages"][-1]["content"] == "Engineering has 48 employees."
        assert state["status"] == "completed"
        assert len(clients.gemini_chat.seen) == 1
    finally:
        runtime.close()
