"""Question-independent plan validation and categorical discovery."""

import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage
from test_agents import approve, call, proposal, providers

from app.planning import InvalidPlan, validate_plan_actions
from app.runtime import ThreadRuntime
from app.sql_tools import (
    ReportValidationError,
    describe_employee_values,
    get_employee_schema,
)


@pytest.mark.parametrize("kind", ["count", "salary", "leave", "mixed"])
@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "other_tool"])
def test_all_plan_types_repair_before_approval(tmp_path, policy_db, kind, fault):
    plan = proposal(["sql", "documents"] if kind == "mixed" else ["sql"])
    if kind == "count":
        plan.update(
            leave_reports=[],
            employee_searches=[{"count_only": True, "group_by": "department"}],
        )
    elif kind == "salary":
        plan.update(
            leave_reports=[],
            employee_searches=[{"profile": "compensation", "operation": "avg"}],
        )
    bad_plan = dict(plan)
    if fault == "missing":
        del bad_plan["expected_output"]
    elif fault == "extra":
        bad_plan["unsupported"] = True
    bad = call("submit_plan", plan=bad_plan)
    if fault in {"duplicate", "other_tool"}:
        bad.tool_calls.append(
            {
                "name": "submit_plan"
                if fault == "duplicate"
                else "get_employee_schema",
                "args": {"plan": plan} if fault == "duplicate" else {},
                "id": "extra",
            }
        )

    def repair(messages):
        assert "Application execution check:" in messages[-1].content
        return call("submit_plan", plan=plan)

    clients = providers({"parent": [bad, repair]})
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"], "q", "Prepare the requested report"
        )
        assert state["status"] == "awaiting_approval"
        assert len(state["pending_interrupt"]["payload"]["action_requests"]) == 1
        assert not state["result_references"]
        assert state["approval_decision"] is None
        assert len(clients.gemini_chat.seen) == 2
    finally:
        runtime.close()


def test_submission_envelope_and_error_diagnostics():
    plan = proposal(["sql"])
    with pytest.raises(InvalidPlan, match="extra_forbidden") as failure:
        validate_plan_actions(
            [
                {
                    "name": "submit_plan",
                    "args": {"plan": plan, "private": "sensitive-value"},
                }
            ]
        )
    assert "sensitive-value" not in str(failure.value)
    for actions in (None, [None], {"name": "submit_plan"}):
        with pytest.raises(InvalidPlan, match="exactly once"):
            validate_plan_actions(actions)
    with pytest.raises(InvalidPlan, match="exactly once"):
        validate_plan_actions([])
    with pytest.raises(InvalidPlan):
        validate_plan_actions([{"name": "submit_plan", "args": None}])


@pytest.mark.parametrize(
    "field,related",
    [
        ("job_title", "grade"),
        ("department", "office_city"),
        ("work_model", "probation_status"),
        ("employment_type", None),
    ],
)
def test_value_discovery_matches_database(policy_db, field, related):
    result = describe_employee_values(field, related_field=related, db_path=policy_db)
    fields = [field, *([related] if related else [])]
    with sqlite3.connect(policy_db) as connection:
        connection.row_factory = sqlite3.Row
        expected = [
            dict(row)
            for row in connection.execute(
                f"SELECT DISTINCT {', '.join(fields)} FROM employee_info e "
                f"JOIN employee_policy_profile p USING(employee_id) ORDER BY {', '.join(fields)}"
            )
        ]
    assert result["values"] == expected
    assert not result["truncated"]
    assert result["fields"] == fields
    assert "employee_id" not in json.dumps(result)


def test_value_discovery_is_dynamic_and_bounded(policy_db):
    with sqlite3.connect(policy_db) as connection:
        connection.execute(
            "UPDATE employee_info SET job_title = 'Custom Role ' || employee_id"
        )
    result = describe_employee_values(
        "job_title", related_field="job_title", db_path=policy_db
    )
    assert result["fields"] == ["job_title"]
    assert len(result["values"]) == 100
    assert result["truncated"]
    assert all(row["job_title"].startswith("Custom Role ") for row in result["values"])


@pytest.mark.parametrize(
    "field", ["work_email", "employee_id", "grade; DROP TABLE employee_info"]
)
def test_value_discovery_rejects_unlisted_fields(policy_db, field):
    with pytest.raises(ReportValidationError):
        describe_employee_values(field, db_path=policy_db)
    with pytest.raises(ReportValidationError):
        describe_employee_values("department", related_field=field, db_path=policy_db)


def test_legacy_metadata_only_offers_available_fields(employee_db):
    schema = get_employee_schema(db_path=employee_db)
    assert "job_title" in schema["value_lookup_fields"]
    assert "grade" not in schema["value_lookup_fields"]
    assert describe_employee_values("department", db_path=employee_db)["values"]
    with pytest.raises(ReportValidationError, match="unavailable"):
        describe_employee_values("grade", db_path=employee_db)


def test_agent_uses_general_metadata_lookup_before_planning(tmp_path, policy_db):
    with sqlite3.connect(policy_db) as connection:
        connection.execute(
            "UPDATE employee_info SET job_title='Custom junior role' WHERE employee_id IN (SELECT employee_id FROM employee_policy_profile WHERE grade='G1')"
        )
    plan = {
        "goal": "Count the requested role",
        "steps": ["Count matching employees"],
        "specialists": ["sql"],
        "employee_searches": [{"grade": "G1", "count_only": True}],
        "expected_output": "Exact count",
    }

    def propose(messages):
        result = json.loads(messages[-1].content)
        assert {"job_title": "Custom junior role", "grade": "G1"} in result["values"]
        return call("submit_plan", plan=plan)

    clients = providers(
        {
            "parent": [
                call("get_employee_schema"),
                call(
                    "describe_employee_values", field="job_title", related_field="grade"
                ),
                propose,
                AIMessage(content="The requested count is in the report."),
            ]
        }
    )
    clients.request_token_budget = 6144
    runtime = ThreadRuntime(tmp_path, db_path=policy_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "Count employees at the custom junior role level",
        )
        assert state["status"] == "awaiting_approval"
        assert not state["result_references"]
        assert (
            "Employee metadata checked"
            in runtime.activity(state["thread_id"])["completed_tools"]
        )
        result = approve(runtime, state)
        assert result["status"] == "completed"
        assert len(result["result_references"]) == 1
    finally:
        runtime.close()
