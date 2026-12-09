import sqlite3

import pytest
from pydantic import ValidationError

from app.sql_tools import (
    CoverageClarificationRequired,
    DatasetValidationError,
    ReportValidationError,
    _read_connection,
    find_employees,
    get_employee_schema,
    run_leave_report,
)


def report(employee_db, **kwargs):
    return run_leave_report("2025-07", "2025-09", db_path=employee_db, **kwargs)


def test_schema(employee_db):
    schema = get_employee_schema(db_path=employee_db)
    assert len(schema["tables"]["employee_info"]) == 10
    assert len(schema["tables"]["employee_leave_monthly"]) == 5
    assert [
        field["name"]
        for field in schema["tables"]["employee_leave_monthly"]
        if field["primary_key_position"]
    ] == ["employee_id", "month"]
    assert schema["join_rules"]
    assert schema["units"]["annual_leave_days"] == "days"
    assert schema["period"] == {"start_month": "2025-01", "end_month": "2025-12"}
    assert schema["filter_values"]["office_city"] == [
        "Ahmedabad",
        "Bengaluru",
        "Mumbai",
        "Pune",
    ]
    assert "Engineering" in schema["filter_values"]["department"]
    assert "residence and state are not stored" in schema["location_scope"]


@pytest.mark.parametrize(
    "filters",
    [{}, {"department": "Engineering"}, {"name": "no-match"}, {"employee_id": 1}],
)
def test_exact_employee_count_ignores_listing_limit(employee_db, filters):
    listing = find_employees(db_path=employee_db, limit=100, **filters)
    result = find_employees(db_path=employee_db, count_only=True, limit=1, **filters)
    assert result["rows"] == [{"employee_count": listing["row_count"]}]
    assert result["columns"] == ["employee_count"]
    assert result["row_count"] == 1
    assert not result["truncated"]
    assert result["units"] == {"employee_count": "employees"}
    assert result["period"] is None


def test_employee_count_rejects_unknown_filter(employee_db):
    with pytest.raises(ReportValidationError):
        find_employees(db_path=employee_db, count_only=True, department="unknown")


def test_q3_acceptance_and_response_contract(employee_db):
    result = report(employee_db)
    assert result["rows"][0] == {"department": "People", "leave_days": 13.5}
    assert result["row_count"] == 4
    assert not result["truncated"]
    assert result["columns"] == ["department", "leave_days"]
    assert result["units"] == {"leave_days": "days"}
    assert result["period"] == {"start_month": "2025-07", "end_month": "2025-09"}
    engineering = report(employee_db, department=" engineering ", group_by="overall")
    assert engineering["rows"] == [{"leave_days": 11.0}]
    assert engineering["filters"]["department"] == "Engineering"


@pytest.mark.parametrize("metric", ["annual", "sick", "unpaid", "total"])
@pytest.mark.parametrize("group_by", ["employee", "department", "month", "overall"])
def test_metrics_and_groups_match_raw_totals(employee_db, metric, group_by):
    columns = {
        "annual": "annual_leave_days",
        "sick": "sick_leave_days",
        "unpaid": "unpaid_leave_days",
        "total": "annual_leave_days + sick_leave_days + unpaid_leave_days",
    }
    with sqlite3.connect(employee_db) as connection:
        expected = connection.execute(
            f"SELECT SUM({columns[metric]}) FROM employee_leave_monthly"
        ).fetchone()[0]
    result = run_leave_report(
        "2025-01",
        "2025-12",
        metric=metric,
        group_by=group_by,
        db_path=employee_db,
    )
    assert sum(row["leave_days"] for row in result["rows"]) == expected


def test_single_employee_and_half_days(employee_db):
    result = run_leave_report(
        "2025-01",
        "2025-12",
        employee_id=1,
        group_by="month",
        db_path=employee_db,
    )
    assert result["row_count"] == 12
    assert any(row["leave_days"] == 0.5 for row in result["rows"])
    employees = run_leave_report(
        "2025-01",
        "2025-12",
        employee_id=1,
        group_by="employee",
        db_path=employee_db,
    )
    assert employees["rows"][0]["employee_id"] == 1
    assert (
        sum(row["leave_days"] for row in result["rows"])
        == employees["rows"][0]["leave_days"]
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"metric": "salary"},
        {"group_by": "work_email; DROP TABLE employee_info"},
        {"sort_by": "random()"},
        {"sort_order": "desc; DELETE"},
        {"limit": 0},
        {"limit": 101},
        {"limit": True},
        {"limit": 1.5},
        {"employee_id": 0},
        {"employee_id": "1"},
        {"department": " "},
    ],
)
def test_invalid_report_arguments(employee_db, arguments):
    with pytest.raises(ValidationError):
        report(employee_db, **arguments)


@pytest.mark.parametrize(
    "start,end",
    [
        ("2025-13", "2025-14"),
        ("2025-00", "2025-01"),
        ("2025-1", "2025-02"),
        ("0000-01", "2025-02"),
        ("２０２５-01", "2025-02"),
        ("2025-01-01", "2025-02-01"),
        ("nonsense", "2025-01"),
    ],
)
def test_invalid_dates(employee_db, start, end):
    with pytest.raises(ValidationError):
        run_leave_report(start, end, db_path=employee_db)


def test_reversed_period_and_conflicting_filters(employee_db):
    with pytest.raises(ReportValidationError, match="on or before"):
        run_leave_report("2025-09", "2025-07", db_path=employee_db)
    with pytest.raises(ReportValidationError, match="either"):
        report(employee_db, department="Engineering", employee_id=1)


@pytest.mark.parametrize(
    "start,end",
    [
        ("2026-01", "2026-12"),
        ("2024-12", "2025-02"),
        ("2025-12", "2026-01"),
    ],
)
def test_unavailable_period_requires_clarification(employee_db, start, end):
    with pytest.raises(
        CoverageClarificationRequired, match="2025-01 through 2025-12"
    ) as exc:
        run_leave_report(start, end, db_path=employee_db)
    assert exc.value.code == "needs_clarification"
    assert exc.value.available_period["start_month"] == "2025-01"
    assert exc.value.requested_period == {"start_month": start, "end_month": end}


def test_empty_results_are_valid(employee_db):
    assert report(employee_db, employee_id=999)["rows"] == []
    assert report(employee_db, employee_id=999, group_by="overall")["rows"] == [
        {"leave_days": 0.0},
    ]
    assert find_employees(name="Nobody", db_path=employee_db)["rows"] == []


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"department": "people"}, 6),
        ({"city": "bengaluru"}, 6),
        ({"name": "aIsHa meHta"}, 1),
        ({"employee_id": 1}, 1),
        ({"department": "Engineering", "city": "Mumbai"}, 0),
        ({"department": "Engineering", "name": "Mehta", "employee_id": 1}, 1),
        ({}, 24),
    ],
)
def test_employee_filters(employee_db, kwargs, expected):
    result = find_employees(db_path=employee_db, **kwargs)
    assert result["row_count"] == expected
    assert len(result["columns"]) == 10
    assert result["units"] == {}
    assert result["period"]["end_month"] == "2025-12"
    assert not result["truncated"]


@pytest.mark.parametrize("value", ["%", "_", "\\", "' OR 1=1 --"])
def test_names_are_literal_parameterized_text(employee_db, value):
    assert find_employees(name=value, db_path=employee_db)["rows"] == []


def test_unknown_filters_are_actionable(employee_db):
    with pytest.raises(ReportValidationError, match="Choose one of:.*Engineering"):
        report(employee_db, department="Unknown")
    with pytest.raises(ReportValidationError, match="Unknown office_city"):
        find_employees(city="Unknown", db_path=employee_db)
    with pytest.raises(ReportValidationError, match="Unknown department"):
        find_employees(department="' OR 1=1 --", db_path=employee_db)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": " "},
        {"employee_id": -1},
        {"limit": 101},
        {"limit": False},
        {"city": "x" * 101},
    ],
)
def test_invalid_employee_arguments(employee_db, kwargs):
    with pytest.raises(ValidationError):
        find_employees(db_path=employee_db, **kwargs)


def test_limit_sorting_and_ties(employee_db):
    result = report(employee_db, limit=1)
    assert result["truncated"] and result["row_count"] == 1
    assert result["rows"][0]["department"] == "People"
    result = report(employee_db, sort_by="group", sort_order="asc")
    departments = [row["department"] for row in result["rows"]]
    assert departments == sorted(departments)
    result = report(employee_db, sort_order="asc")
    totals = [row["leave_days"] for row in result["rows"]]
    assert totals == sorted(totals)
    assert not report(employee_db, limit=4)["truncated"]
    employees = find_employees(limit=2, db_path=employee_db)
    assert employees["truncated"] and employees["row_count"] == 2
    assert [row["employee_id"] for row in employees["rows"]] == [1, 2]
    assert not find_employees(limit=24, db_path=employee_db)["truncated"]


def test_reports_preserve_database_and_connections_are_read_only(employee_db):
    original = employee_db.read_bytes()
    report(employee_db)
    find_employees(db_path=employee_db)
    get_employee_schema(db_path=employee_db)
    with (
        _read_connection(employee_db) as connection,
        pytest.raises(sqlite3.OperationalError, match="readonly"),
    ):
        connection.execute("DELETE FROM employee_info")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
    with (
        pytest.raises(RuntimeError),
        _read_connection(employee_db) as failed_connection,
    ):
        raise RuntimeError("simulated query failure")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        failed_connection.execute("SELECT 1")
    assert employee_db.read_bytes() == original


def test_missing_database_is_not_created(tmp_path):
    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        get_employee_schema(db_path=missing)
    assert not missing.exists()


def test_no_date_coverage_is_a_dataset_error(employee_db):
    with sqlite3.connect(employee_db) as connection:
        connection.execute("DELETE FROM employee_leave_monthly")
    with pytest.raises(DatasetValidationError, match="no date coverage"):
        report(employee_db)


def test_coverage_comes_from_database(employee_db):
    with sqlite3.connect(employee_db) as connection:
        connection.execute(
            "UPDATE employee_leave_monthly SET month = '2024-' || substr(month, 6, 2)"
        )
    assert get_employee_schema(db_path=employee_db)["period"] == {
        "start_month": "2024-01",
        "end_month": "2024-12",
    }
    assert run_leave_report("2024-07", "2024-09", db_path=employee_db)["row_count"] == 4
    with pytest.raises(CoverageClarificationRequired, match="2024-01 through 2024-12"):
        report(employee_db)
