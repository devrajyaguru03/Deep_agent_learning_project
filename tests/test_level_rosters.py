import pytest
from test_agents import approve, providers

from app.directory_reads import level_action
from app.runtime import ThreadRuntime


@pytest.mark.parametrize(
    "question",
    [
        "give me details about all employees that associate level ?",
        "which employee at associates level in all departments?",
        "list employees at senior specialist level",
    ],
)
def test_level_roster_without_provider(tmp_path, policy_db, question):
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=providers({}))
    try:
        state = runtime.start_turn(runtime.create_thread()["thread_id"], "q", question)
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        state = approve(runtime, state)
        assert state["status"] == "completed"
        (report,) = state["result_references"].values()
        assert report["rows"]
        assert report["filters"]["grade"] == ("G3" if "senior" in question else "G1")
        assert report["rows"][0]["last_name"] in state["messages"][-1]["content"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "question",
    [
        "list employees at associate level in Finance",
        "list employees at imaginary level",
        "list employees at associate level and show salaries",
    ],
)
def test_roster_never_drops_additional_scope(policy_db, question):
    assert level_action(question, policy_db) is None


def test_ambiguous_level_asks_before_planning(tmp_path, policy_db):
    import sqlite3

    with sqlite3.connect(policy_db) as connection:
        connection.execute(
            "UPDATE employee_info SET job_title='Trainee' WHERE employee_id=(SELECT min(employee_id) FROM employee_policy_profile WHERE grade='G1')"
        )
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=providers({}))
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "list employees at associate level",
        )
        assert state["status"] == "needs_clarification"
        assert "G1" in state["pending_interrupt"]["payload"]["question"]
        assert not state["result_references"]
    finally:
        runtime.close()


def test_unavailable_lookup_can_retry(tmp_path, policy_db, monkeypatch):
    import sqlite3
    from unittest.mock import Mock, patch

    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=providers({}))
    try:
        tid = runtime.create_thread()["thread_id"]
        with patch(
            "app.directory_reads.describe_employee_values",
            Mock(side_effect=sqlite3.OperationalError("locked")),
        ):
            state = runtime.start_turn(tid, "q", "list employees at associate level")
        assert state["error"]["code"] == "database_unavailable"
        state = runtime.retry_agent(tid, "retry")
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
    finally:
        runtime.close()
