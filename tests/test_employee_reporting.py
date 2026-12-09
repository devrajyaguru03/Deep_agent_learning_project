"""Population-wide reporting, guarded approval, and bounded model evidence."""

import json
import sqlite3
from unittest.mock import Mock

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError
from test_agents import approve, call, providers

from app.approval import ApprovalRequired
from app.hr_agent import RequestBudget, compact_sql_evidence
from app.provider_runtime import RequestBudgetExceeded, provider_error
from app.runtime import ThreadRuntime
from app.schemas import DecisionRequest
from app.sql_tools import find_employees


def salary(db, **kwargs):
    return find_employees(profile="compensation", db_path=db, **kwargs)


def test_extreme_includes_ties_beyond_first_hundred(policy_db):
    with sqlite3.connect(policy_db) as connection:
        connection.execute(
            "UPDATE employee_policy_profile SET annual_fixed_gross_inr=999999999 WHERE employee_id IN (119,120)"
        )
    result = salary(policy_db, operation="max")
    assert [r["employee_id"] for r in result["rows"]] == [119, 120]
    assert not result["truncated"]
    assert result["period"]["as_of"]
    capped = salary(policy_db, operation="max", limit=1)
    assert capped["truncated"] and capped["rows"][0]["employee_id"] == 119


@pytest.mark.parametrize("operation", ["max", "min", "avg", "sum"])
def test_salary_grouped_aggregates_cover_full_population(policy_db, operation):
    with sqlite3.connect(policy_db) as connection:
        expected = dict(
            connection.execute(
                f"SELECT e.department, {operation}(p.annual_fixed_gross_inr) FROM employee_info e JOIN employee_policy_profile p USING(employee_id) GROUP BY e.department"
            )
        )
    result = salary(policy_db, operation=operation, group_by="department")
    assert {
        r["department"]: r["annual_fixed_gross_inr"] for r in result["rows"]
    } == expected
    assert sum(r["matched_employee_count"] for r in result["rows"]) == 120
    assert result["units"]["annual_fixed_gross_inr"] == "INR/year"


@pytest.mark.parametrize("operation", ["avg", "sum"])
def test_empty_aggregate_is_null_not_zero(policy_db, operation):
    result = salary(policy_db, operation=operation, employee_id=999)
    assert result["rows"] == [
        {"annual_fixed_gross_inr": None, "matched_employee_count": 0}
    ]


def test_ranking_and_filters_run_before_limit(policy_db):
    with sqlite3.connect(policy_db) as connection:
        expected = [
            r[0]
            for r in connection.execute(
                "SELECT e.employee_id FROM employee_info e JOIN employee_policy_profile p USING(employee_id) WHERE e.department='Engineering' ORDER BY p.annual_fixed_gross_inr DESC, e.employee_id LIMIT 10"
            )
        ]
    result = salary(
        policy_db,
        department="engineering",
        sort_by="annual_fixed_gross_inr",
        sort_order="desc",
        limit=10,
    )
    assert [r["employee_id"] for r in result["rows"]] == expected
    assert result["truncated"]
    assert salary(policy_db, operation="max", employee_id=999)["rows"] == []


def test_grouped_count_without_reading_salary(policy_db):
    result = find_employees(
        db_path=policy_db, count_only=True, group_by="work_model", limit=100
    )
    assert sum(r["employee_count"] for r in result["rows"]) == 120
    assert "annual_fixed_gross_inr" not in str(result)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"operation": "median"},
        {"sort_by": "random()"},
        {"group_by": "department; DROP TABLE employee_info"},
        {"operation": "max", "count_only": True},
        {"group_by": "department"},
    ],
)
def test_reporting_rejects_unsupported_or_conflicting_requests(policy_db, kwargs):
    with pytest.raises(ValidationError):
        salary(policy_db, **kwargs)


def test_salary_scope_and_legacy_dataset_are_validated(employee_db):
    with pytest.raises(ValidationError, match="compensation"):
        find_employees(db_path=employee_db, operation="max")
    from app.sql_tools import ReportValidationError

    with pytest.raises(ReportValidationError, match="migration"):
        salary(employee_db, operation="max")


def test_model_preview_preserves_complete_original(policy_db):
    full = salary(policy_db, limit=100)
    original = json.dumps(full)
    preview = compact_sql_evidence(full)
    assert preview["model_preview"]
    assert len(json.dumps(preview)) < 7000
    assert preview["row_count"] == 100 and preview["preview_row_count"] <= 10
    assert json.dumps(full) == original
    small = salary(policy_db, operation="max")
    assert compact_sql_evidence(small) == small


def test_preflight_stops_large_request_before_calling_provider():
    request = ModelRequest(
        model=Mock(max_tokens=2048), messages=[HumanMessage(content="x " * 20000)]
    )
    handler = Mock()
    with pytest.raises(RequestBudgetExceeded):
        RequestBudget().wrap_model_call(request, handler)
    handler.assert_not_called()
    assert (
        provider_error("agent", RequestBudgetExceeded())["code"] == "request_too_large"
    )
    short = request.override(messages=[HumanMessage(content="hello")])
    RequestBudget().wrap_model_call(short, handler)
    handler.assert_called_once()


def test_preflight_compacts_old_tool_results_without_mutating_checkpoint():
    payload = {
        "rows": [{"employee_id": i, "details": "x" * 300} for i in range(100)],
        "row_count": 100,
        "truncated": False,
    }
    message = ToolMessage(content=json.dumps(payload), tool_call_id="read", id="saved")
    request = ModelRequest(
        model=Mock(max_tokens=2048),
        messages=[HumanMessage(content="List employees"), message],
    )
    handler = Mock()
    RequestBudget().wrap_model_call(request, handler)
    sent = handler.call_args.args[0].messages[-1]
    assert sent.tool_call_id == "read" and sent.id == "saved"
    assert json.loads(sent.content)["model_preview"]
    assert len(json.loads(message.content)["rows"]) == 100


def test_highest_salary_approved_agent_flow(policy_db, tmp_path):
    request = {"profile": "compensation", "operation": "max"}
    plan = {
        "goal": "Highest salary",
        "steps": ["Find maximum salary and ties"],
        "specialists": ["sql"],
        "employee_searches": [request],
        "expected_output": "Highest paid employees",
    }
    clients = providers(
        {
            "parent": [
                call("get_employee_schema"),
                call("submit_plan", plan=plan),
                AIMessage(
                    content="The highest annual fixed gross salary is shown in the report."
                ),
            ],
            "sql": [
                call("find_employees", request=request),
                AIMessage(
                    content="Maximum annual fixed gross salary and tied employees retrieved."
                ),
            ],
        }
    )
    runtime = ThreadRuntime(tmp_path / "runtime", db_path=policy_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Which employee has the highest salary?")
        assert state["status"] == "awaiting_approval"
        state = approve(runtime, state)
        assert state["status"] == "completed", state.get("error")
        evidence = next(iter(state["result_references"].values()))
        assert evidence["rows"] == salary(policy_db, operation="max")["rows"]
        for change in (
            {"operation": "min"},
            {"department": "Engineering"},
            {"sort_order": "desc"},
        ):
            # Approval changes must be rejected, even after the approved read.
            with pytest.raises(ApprovalRequired):
                runtime.tools(tid).find_employees(
                    state["turn_id"], state["plan_version"], **{**request, **change}
                )
    finally:
        runtime.close()


def test_approval_enforces_each_reporting_argument(policy_db, tmp_path):
    runtime = ThreadRuntime(tmp_path / "runtime", db_path=policy_db)
    request = {"profile": "compensation", "operation": "avg", "group_by": "department"}
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "Average salary by department")
        state = runtime.propose(
            tid,
            "p",
            {
                "goal": "Average salaries",
                "steps": ["Aggregate salaries"],
                "specialists": ["sql"],
                "employee_searches": [request],
                "expected_output": "Department averages",
            },
        )
        tools = runtime.tools(tid)
        with pytest.raises(ApprovalRequired):
            tools.find_employees(state["turn_id"], state["plan_version"], **request)
        state = runtime.decide(
            tid,
            DecisionRequest(
                client_request_id="approve",
                turn_id=state["turn_id"],
                interrupt_id=state["pending_interrupt"]["id"],
                plan_version=state["plan_version"],
                decision="approve",
            ),
        )
        assert tools.find_employees(state["turn_id"], 1, **request)["rows"]
        for change in (
            {"operation": "sum"},
            {"group_by": "grade"},
            {"sort_by": "annual_fixed_gross_inr"},
            {"sort_order": "desc"},
            {"limit": 100},
            {"department": "Engineering"},
        ):
            with pytest.raises(ApprovalRequired):
                tools.find_employees(state["turn_id"], 1, **{**request, **change})
    finally:
        runtime.close()
