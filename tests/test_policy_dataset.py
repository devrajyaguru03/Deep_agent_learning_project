"""Policy-aligned sample data, safe migration and approved mixed-query execution."""

import json
import re
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError
from pypdf import PdfReader

from app.approval import ApprovalRequired
from app.policy_dataset import BANDS, DEPARTMENTS, POLICIES, migrate_policy_dataset
from app.runtime import ThreadRuntime
from app.schemas import ThreadResponse
from app.sql_tools import (
    CoverageClarificationRequired,
    DatasetValidationError,
    ReportValidationError,
    find_employees,
    get_employee_schema,
    run_leave_report,
    verify_employee_dataset,
)


def test_migration_preserves_history_backup_and_is_idempotent(employee_db):
    with sqlite3.connect(employee_db) as connection:
        history = connection.execute(
            "SELECT * FROM employee_leave_monthly ORDER BY employee_id,month"
        ).fetchall()
        identities = connection.execute(
            "SELECT employee_id,first_name,last_name,work_email,hire_date FROM employee_info ORDER BY employee_id"
        ).fetchall()
    result = migrate_policy_dataset(employee_db)
    with sqlite3.connect(result["backup"]) as backup:
        assert (
            backup.execute(
                "SELECT * FROM employee_leave_monthly ORDER BY employee_id,month"
            ).fetchall()
            == history
        )
        assert backup.execute("SELECT COUNT(*) FROM employee_info").fetchone()[0] == 24
    with sqlite3.connect(employee_db) as connection:
        assert (
            connection.execute(
                "SELECT employee_id,month,annual_leave_days,sick_leave_days,unpaid_leave_days FROM employee_leave_monthly WHERE month < '2026' ORDER BY employee_id,month"
            ).fetchall()
            == history
        )
        assert (
            connection.execute(
                "SELECT employee_id,first_name,last_name,work_email,hire_date FROM employee_info WHERE employee_id <= 24 ORDER BY employee_id"
            ).fetchall()
            == identities
        )
    before = employee_db.read_bytes()
    assert migrate_policy_dataset(employee_db)["status"] == "already_applied"
    assert employee_db.read_bytes() == before


def test_policy_scenario_contract(policy_db):
    result = verify_employee_dataset(db_path=policy_db)
    assert result["employee_count"] == 120
    assert result["leave_record_count"] == 1608
    assert result["period"] == {"start_month": "2025-01", "end_month": "2026-11"}
    with sqlite3.connect(policy_db) as connection:
        assert (
            dict(
                connection.execute(
                    "SELECT department,COUNT(*) FROM employee_info GROUP BY department"
                )
            )
            == DEPARTMENTS
        )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM employee_info WHERE employment_type='Full-time'"
            ).fetchone()[0]
            == 120
        )
        # Exactly one reporting root; no self-reporting or cycles.
        managers = dict(
            connection.execute("SELECT employee_id,manager_id FROM employee_info")
        )
        for employee in list(managers):
            visited = set()
            while employee is not None:
                assert employee not in visited
                visited.add(employee)
                employee = managers[employee]
        assert sum(manager is None for manager in managers.values()) == 1


def test_schema_describes_profiles_provenance_and_limits(policy_db):
    schema = get_employee_schema(db_path=policy_db)
    assert "employee_policy_profile" in schema["tables"]
    assert {"earned", "casual"} <= set(schema["metrics"])
    assert schema["filter_values"]["office_city"] == ["Bengaluru"]
    assert schema["dataset"]["fictional"] is True
    assert {source["filename"] for source in schema["dataset"]["sources"]} == set(
        POLICIES
    )
    assert all(len(source["sha256"]) == 64 for source in schema["dataset"]["sources"])
    assert "not stored" in " ".join(schema["dataset"]["notes"])


def test_policy_mappings_match_supplied_pdf_evidence():
    directory = Path(__file__).resolve().parents[1] / "output/pdf"
    structure = " ".join(
        PdfReader(directory / POLICIES[1]).pages[1].extract_text().split()
    )
    for department, count in DEPARTMENTS.items():
        assert re.search(
            re.escape(department) + r":\s*" + str(count) + r"\b", structure
        )
    salary = " ".join(
        PdfReader(directory / POLICIES[2]).pages[0].extract_text().split()
    )
    for grade, (low, high) in BANDS.items():
        assert re.search(grade + r"\b.*?INR " + f"{low:,}-{high:,}", salary)
    leave = PdfReader(directory / POLICIES[0]).pages[0].extract_text()
    assert "Earned leave: 18" in leave
    assert "Casual leave: 6" in leave and "Sick leave: 8" in leave


@pytest.mark.parametrize("department,count", DEPARTMENTS.items())
def test_exact_policy_headcounts(policy_db, department, count):
    assert find_employees(
        department=department, count_only=True, limit=1, db_path=policy_db
    )["rows"] == [{"employee_count": count}]


@pytest.mark.parametrize(
    "profile", ["compensation", "work", "lifecycle", "conduct", "security"]
)
def test_profiles_are_bounded_and_do_not_leak_other_sections(policy_db, profile):
    result = find_employees(profile=profile, limit=1, db_path=policy_db)
    assert result["row_count"] == 1 and result["truncated"]
    assert result["period"] == {"as_of": "2026-12-07"}
    assert ("annual_fixed_gross_inr" in result["columns"]) == (
        profile == "compensation"
    )
    assert ("device_asset_id" in result["columns"]) == (profile == "security")
    assert not find_employees(profile=profile, employee_id=999, db_path=policy_db)[
        "rows"
    ]


def test_salary_components_and_grade_filters(policy_db):
    for grade, (low, high) in BANDS.items():
        result = find_employees(
            profile="compensation", grade=grade, limit=100, db_path=policy_db
        )
        assert result["rows"]
        for row in result["rows"]:
            assert low <= row["annual_fixed_gross_inr"] <= high
            assert row["annual_fixed_gross_inr"] == sum(
                row[key]
                for key in (
                    "annual_basic_inr",
                    "annual_hra_inr",
                    "annual_special_allowance_inr",
                )
            )
            assert row["annual_fixed_gross_inr"] == row["monthly_fixed_gross_inr"] * 12
            assert 0 <= row["target_variable_percent"] <= 15
        assert "net_pay" not in result["columns"]
    directory = find_employees(db_path=policy_db)
    assert "annual_fixed_gross_inr" not in directory["columns"]
    assert directory["row_count"] == 50 and directory["truncated"]
    assert find_employees(count_only=True, db_path=policy_db)["rows"] == [
        {"employee_count": 120}
    ]


def test_work_and_probation_filters_are_consistent(policy_db):
    for model in ("Office", "Hybrid", "Remote"):
        rows = find_employees(
            profile="work", work_model=model, limit=100, db_path=policy_db
        )["rows"]
        for row in rows:
            assert row["work_model"] == model
            assert (
                row["remote_days_per_week"]
                == {"Office": 0, "Hybrid": 2, "Remote": 5}[model]
            )
            if model == "Remote":
                assert row["remote_exception_reason"] and row["remote_approval_date"]
    rows = find_employees(
        profile="lifecycle", probation_status="In probation", db_path=policy_db
    )["rows"]
    assert len(rows) == 8
    for row in rows:
        assert row["probation_end_date"] == "2027-01-01"
        assert row["onboarding_day30_date"] == "2026-10-31"
        assert row["onboarding_day60_date"] == "2026-11-30"
        assert row["onboarding_day90_date"] is None
        assert row["last_performance_rating"] is None


@pytest.mark.parametrize(
    "metric,column",
    [
        ("annual", "annual_leave_days"),
        ("earned", "annual_leave_days"),
        ("sick", "sick_leave_days"),
        ("unpaid", "unpaid_leave_days"),
        ("casual", "casual_leave_days"),
        (
            "total",
            "annual_leave_days+sick_leave_days+unpaid_leave_days+casual_leave_days",
        ),
    ],
)
def test_2026_leave_metrics_match_database(policy_db, metric, column):
    with sqlite3.connect(policy_db) as connection:
        expected = connection.execute(
            f"SELECT SUM({column}) FROM employee_leave_monthly WHERE month BETWEEN '2026-01' AND '2026-11'"
        ).fetchone()[0]
    result = run_leave_report(
        "2026-01", "2026-11", metric=metric, group_by="overall", db_path=policy_db
    )
    assert result["rows"] == [{"leave_days": expected}]


def test_leave_no_future_records_and_no_prejoining_absences(policy_db):
    with sqlite3.connect(policy_db) as connection:
        rows = connection.execute(
            "SELECT e.hire_date,l.month,l.annual_leave_days,l.sick_leave_days,l.casual_leave_days,l.unpaid_leave_days FROM employee_leave_monthly l JOIN employee_info e USING(employee_id) WHERE l.month >= '2026'"
        ).fetchall()
        for hire, month, *days in rows:
            assert month <= "2026-11"
            if month < hire[:7]:
                assert sum(days) == 0
        for employee_id, earned, sick, casual in connection.execute(
            "SELECT employee_id,SUM(annual_leave_days),SUM(sick_leave_days),SUM(casual_leave_days) FROM employee_leave_monthly WHERE month >= '2026' GROUP BY employee_id"
        ):
            assert earned <= (3 if employee_id > 112 else 16.5)
            assert sick <= 8 and casual <= 6
    with pytest.raises(CoverageClarificationRequired):
        run_leave_report("2026-01", "2026-12", db_path=policy_db)
    with pytest.raises(ReportValidationError, match="no verified"):
        run_leave_report("2025-01", "2025-12", metric="earned", db_path=policy_db)


@pytest.mark.parametrize(
    "kwargs", [{"profile": "compensation"}, {"grade": "G3"}, {"work_model": "Remote"}]
)
def test_new_queries_fail_cleanly_on_legacy_dataset(employee_db, kwargs):
    with pytest.raises(ReportValidationError, match="migration"):
        find_employees(db_path=employee_db, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profile": "all; DROP TABLE employee_info"},
        {"grade": "G7"},
        {"work_model": "Unapproved"},
    ],
)
def test_invalid_new_query_values_are_rejected(policy_db, kwargs):
    with pytest.raises(ValidationError):
        find_employees(db_path=policy_db, **kwargs)


def test_literal_search_and_filters_do_not_execute_sql(policy_db):
    assert find_employees(name="%' OR 1=1 --", db_path=policy_db)["rows"] == []
    assert (
        find_employees(name="_", profile="compensation", db_path=policy_db)["rows"]
        == []
    )
    with pytest.raises(ReportValidationError):
        find_employees(
            department="Engineering'; DROP TABLE employee_info;--", db_path=policy_db
        )
    assert verify_employee_dataset(db_path=policy_db)["employee_count"] == 120


def test_missing_policy_does_not_modify_database(employee_db, tmp_path):
    original = employee_db.read_bytes()
    with pytest.raises(FileNotFoundError):
        migrate_policy_dataset(employee_db, policy_dir=tmp_path / "missing")
    assert employee_db.read_bytes() == original


def test_non_seed_employee_identities_are_not_changed(employee_db):
    with sqlite3.connect(employee_db) as connection:
        connection.execute(
            "UPDATE employee_info SET first_name='Custom' WHERE employee_id=1"
        )
    before = employee_db.read_bytes()
    with pytest.raises(ValueError, match="identities differ"):
        migrate_policy_dataset(employee_db)
    assert employee_db.read_bytes() == before


@pytest.mark.parametrize(
    "mutation",
    [
        "DELETE FROM employee_policy_profile WHERE employee_id=1",
        "UPDATE employee_policy_profile SET annual_fixed_gross_inr=1 WHERE employee_id=1",
        "UPDATE employee_info SET manager_id=employee_id WHERE employee_id=1",
        "DELETE FROM employee_leave_monthly WHERE employee_id=120 AND month='2026-11'",
        "UPDATE employee_policy_profile SET snapshot_date='2025-12-07' WHERE employee_id=1",
    ],
)
def test_policy_validation_detects_corrupt_scenario(policy_db, mutation):
    with sqlite3.connect(policy_db) as connection:
        connection.execute(mutation)
    with pytest.raises(DatasetValidationError):
        verify_employee_dataset(db_path=policy_db)


def test_existing_backup_is_never_overwritten(employee_db):
    backup = (
        employee_db.parent / "backups" / f"{employee_db.stem}.before-asteria-v1.sqlite3"
    )
    backup.parent.mkdir()
    backup.write_bytes(b"existing-backup")
    original = employee_db.read_bytes()
    with pytest.raises(FileExistsError):
        migrate_policy_dataset(employee_db)
    assert (
        backup.read_bytes() == b"existing-backup"
        and employee_db.read_bytes() == original
    )


def test_failed_migration_rolls_back_schema_and_rows(employee_db, monkeypatch):
    from app import sql_tools

    original_verify = sql_tools.verify_employee_dataset

    def reject_final(**kwargs):
        if "existing_connection" in kwargs:
            raise DatasetValidationError("Injected final validation failure")
        return original_verify(**kwargs)

    monkeypatch.setattr(sql_tools, "verify_employee_dataset", reject_final)
    with pytest.raises(DatasetValidationError, match="Injected"):
        migrate_policy_dataset(employee_db)
    assert original_verify(db_path=employee_db)["employee_count"] == 24
    with sqlite3.connect(employee_db) as connection:
        assert (
            len(
                connection.execute(
                    "PRAGMA table_info(employee_leave_monthly)"
                ).fetchall()
            )
            == 5
        )


def test_profile_scope_cannot_be_expanded_after_approval(policy_db, tmp_path):
    from test_approval import decision

    runtime = ThreadRuntime(tmp_path / "runtime", db_path=policy_db)
    try:
        tid = runtime.create_thread()["thread_id"]
        runtime.start_turn(tid, "q", "Show the Engineering directory")
        plan = {
            "goal": "Directory",
            "steps": ["Read employees"],
            "specialists": ["sql"],
            "employee_searches": [{"department": "Engineering"}],
            "expected_output": "Directory",
        }
        state = runtime.propose(tid, "p", plan)
        state = runtime.decide(tid, decision(state))
        tools = runtime.tools(tid)
        for extra in (
            {"profile": "compensation"},
            {"grade": "G5"},
            {"work_model": "Remote"},
        ):
            with pytest.raises(ApprovalRequired):
                tools.find_employees(
                    state["turn_id"], 1, department="Engineering", **extra
                )
    finally:
        runtime.close()


def test_mixed_compensation_query_executes_both_specialists(policy_db, tmp_path):
    from test_agents import approve, call, providers

    request = {"employee_id": 1, "profile": "compensation"}
    plan = {
        "goal": "Compare sample salary and policy",
        "steps": ["Read approved salary", "Read pay policy"],
        "specialists": ["sql", "documents"],
        "employee_searches": [request],
        "document_ids": ["salary-policy"],
        "expected_output": "Salary and cited component split",
    }
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {
                                "subagent_type": role,
                                "description": json.dumps(plan),
                            },
                            "id": role,
                        }
                        for role in ("sql", "documents")
                    ],
                ),
                AIMessage(
                    content="Sample annual fixed gross is INR 3,000,000. Basic pay is 50% (03_salary_structure_and_benefits.pdf, PDF page 2)."
                ),
            ],
            "sql": [
                call("find_employees", request=request),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
            "documents": [
                call(
                    "search_policy_documents",
                    query="salary component split",
                    document_ids=["salary-policy"],
                ),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    retrieval = Mock(
        return_value={
            "excerpts": [
                {
                    "text": "Basic pay is 50% of annual fixed gross.",
                    "filename": POLICIES[2],
                    "page": 2,
                    "document_id": "salary-policy",
                    "chunk_id": "salary-p2",
                    "score": 0.9,
                }
            ]
        }
    )
    runtime = ThreadRuntime(
        tmp_path / "runtime", db_path=policy_db, providers=clients, retrieve=retrieval
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(
            tid,
            "q",
            "What is employee 1's fixed gross and what component split does the policy specify?",
        )
        assert state["status"] == "awaiting_approval" and not state["result_references"]
        state = approve(runtime, state)
        assert state["status"] == "completed"
        response = ThreadResponse.model_validate(state)
        assert response.sql_results[0].period == {"as_of": "2026-12-07"}
        assert response.sources[0].filename == POLICIES[2]
        results = list(state["result_references"].values())
        assert any(
            result.get("rows", [{}])[0].get("annual_fixed_gross_inr") == 3000000
            for result in results
            if result.get("rows")
        )
        assert any(result.get("excerpts") for result in results)
        retrieval.assert_called_once()
    finally:
        runtime.close()
