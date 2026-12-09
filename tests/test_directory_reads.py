import sqlite3
from unittest.mock import patch

import pytest

from app.directory_reads import directory_request
from app.runtime import ThreadRuntime


@pytest.mark.parametrize(
    "question,answer",
    [
        ("How many employees are there?", "employees"),
        (
            "How many employees are in the Engineering department?",
            "Engineering has 48 employees.",
        ),
        ("List employees in Engineering", "Employees in Engineering"),
        ("Please get user ID 1", "Work email"),
        ("Show employee 999999", "No employee found"),
    ],
)
def test_direct_read_completes_without_agent(tmp_path, policy_db, question, answer):
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=object())
    try:
        tid = runtime.create_thread()["thread_id"]
        with patch.object(
            runtime, "_run_agent", side_effect=AssertionError("unexpected agent call")
        ):
            state = runtime.start_turn(tid, "q", question)
            assert state == runtime.start_turn(tid, "q", question)
        assert state["status"] == "completed"
        assert (
            state["plan"]
            is state["pending_interrupt"]
            is state["approval_decision"]
            is None
        )
        assert answer in state["messages"][-1]["content"]
        link = state["message_sources"]["1"][0]["url"]
        (report,) = runtime.metadata.read_report_source(tid, link.rsplit("/", 1)[1])
        assert report == state["result_references"]["directory_read"]
        assert "annual_fixed_gross_inr" not in report["columns"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "question",
    [
        "Update employee 1",
        "Show employee 1 salary",
        "Get employee 1 and summarize leave policy",
        "Get user 0",
    ],
)
def test_unsupported_lookup_has_no_direct_query(question):
    assert directory_request(question) is None


def test_mixed_department_question_reaches_planner(tmp_path, employee_db):
    runtime = ThreadRuntime(tmp_path, db_path=employee_db)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "List employees in Engineering and explain the policy",
        )
        assert state["status"] == "planning"
        assert not state["result_references"]
    finally:
        runtime.close()


def test_direct_lookup_retries_without_provider_after_restart(tmp_path, employee_db):
    runtime = ThreadRuntime(tmp_path, db_path=employee_db)
    tid = runtime.create_thread()["thread_id"]
    try:
        with patch(
            "app.sql_tools.find_employees", side_effect=sqlite3.OperationalError("busy")
        ):
            state = runtime.start_turn(tid, "q", "count all employees")
        assert state["error"]["recoverable"]
    finally:
        runtime.close()
    runtime = ThreadRuntime(tmp_path, db_path=employee_db)
    try:
        state = runtime.retry_agent(tid, "retry")
        assert state["messages"][-1]["content"] == "The company has 24 employees."
    finally:
        runtime.close()
