"""Validated, read-only employee reports. Periods use inclusive YYYY-MM months.

These functions deliberately expose no arbitrary SQL. Agent registration and
server-side approval enforcement are added in the runtime phases of the plan.
"""

import sqlite3
from contextlib import contextmanager, nullcontext
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from app.policy_dataset import BANDS, DEPARTMENTS, VERSION, read_policy_metadata
from app.settings import EMPLOYEE_DB_PATH


def _validate_month(value: str) -> str:
    date.fromisoformat(f"{value}-01")
    return value


Month = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$"),
    AfterValidator(_validate_month),
]
SearchText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
RowLimit = Annotated[int, Field(strict=True, ge=1, le=100)]
EmployeeID = Annotated[int, Field(strict=True, ge=1)]
Metric = Literal["annual", "earned", "casual", "sick", "unpaid", "total"]
Grouping = Literal["employee", "department", "month", "overall"]

EMPLOYEE_COLUMNS = (
    "employee_id",
    "first_name",
    "last_name",
    "work_email",
    "department",
    "job_title",
    "hire_date",
    "office_city",
    "employment_type",
    "manager_id",
)
LEAVE_COLUMNS = (
    "employee_id",
    "month",
    "annual_leave_days",
    "sick_leave_days",
    "unpaid_leave_days",
)
METRICS = {
    "annual": "l.annual_leave_days",
    "earned": "l.annual_leave_days",
    "casual": "l.casual_leave_days",
    "sick": "l.sick_leave_days",
    "unpaid": "l.unpaid_leave_days",
    "total": "(l.annual_leave_days + l.sick_leave_days + l.unpaid_leave_days)",
}
GROUPS = {
    "employee": "e.employee_id, e.first_name, e.last_name",
    "department": "e.department",
    "month": "l.month",
    "overall": "",
}
GROUP_SORTS = {
    "employee": "e.employee_id",
    "department": "e.department",
    "month": "l.month",
    "overall": "leave_days",
}

# Explicit projections prevent a directory lookup from implicitly reading pay data.
PROFILE_COLUMNS = {
    "directory": (),
    "compensation": ("grade", "annual_fixed_gross_inr", "target_variable_percent"),
    "work": (
        "work_model",
        "remote_days_per_week",
        "remote_approval_date",
        "remote_exception_reason",
        "backup_approver_id",
    ),
    "lifecycle": (
        "grade",
        "probation_end_date",
        "probation_status",
        "onboarding_day30_date",
        "onboarding_day60_date",
        "onboarding_day90_date",
        "last_performance_rating",
        "last_performance_review_date",
    ),
    "conduct": ("code_acknowledged_date",),
    "security": (
        "security_training_date",
        "device_asset_id",
        "mfa_enabled",
        "disk_encrypted",
        "screen_lock_minutes",
        "is_security_lead",
    ),
}
Profile = Literal[
    "directory", "compensation", "work", "lifecycle", "conduct", "security"
]
CategoricalField = Literal[
    "department",
    "office_city",
    "job_title",
    "employment_type",
    "grade",
    "work_model",
    "probation_status",
]
CATEGORICAL_COLUMNS = {
    "department": "e.department",
    "office_city": "e.office_city",
    "job_title": "e.job_title",
    "employment_type": "e.employment_type",
    "grade": "p.grade",
    "work_model": "p.work_model",
    "probation_status": "p.probation_status",
}


class ReportValidationError(ValueError):
    """A validly typed request cannot be answered as specified."""


class CoverageClarificationRequired(ReportValidationError):
    """The caller must clarify the period rather than silently clip it."""

    code = "needs_clarification"

    def __init__(self, requested_period: dict, available_period: dict):
        self.requested_period = requested_period
        self.available_period = available_period
        super().__init__(
            f"Requested period is unavailable. Available period: "
            f"{available_period['start_month']} through "
            f"{available_period['end_month']}. Ask for a period within this coverage."
        )


class DatasetValidationError(RuntimeError):
    """The employee dataset does not meet its seed contract."""


class LeaveReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_month: Month
    end_month: Month
    metric: Metric = "annual"
    group_by: Grouping = "department"
    department: SearchText | None = None
    employee_id: EmployeeID | None = None
    sort_by: Literal["leave_days", "group"] = "leave_days"
    sort_order: Literal["asc", "desc"] = "desc"
    limit: RowLimit = 50


class EmployeeSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: SearchText | None = None
    name: SearchText | None = None
    city: SearchText | None = None
    employee_id: EmployeeID | None = None
    limit: RowLimit = 50
    count_only: bool = False
    profile: Profile = "directory"
    grade: Literal["G1", "G2", "G3", "G4", "G5", "G6"] | None = None
    work_model: Literal["Office", "Hybrid", "Remote"] | None = None
    probation_status: Literal["Confirmed", "In probation"] | None = None
    operation: Literal["list", "max", "min", "avg", "sum", "avg_sum"] = "list"
    group_by: (
        Literal["department", "office_city", "grade", "work_model", "probation_status"]
        | None
    ) = None
    sort_by: Literal["employee_id", "annual_fixed_gross_inr"] = "employee_id"
    sort_order: Literal["asc", "desc"] = "asc"

    @model_validator(mode="after")
    def reporting_scope(self):
        if self.count_only:
            if self.operation != "list" or self.sort_by != "employee_id":
                raise ValueError(
                    "Counts cannot be combined with salary operations or sorting."
                )
        elif (
            self.operation != "list" or self.sort_by == "annual_fixed_gross_inr"
        ) and self.profile != "compensation":
            raise ValueError("Salary reporting requires profile=compensation.")
        if self.group_by and not (self.count_only or self.operation != "list"):
            raise ValueError("Grouping requires a count or salary aggregate.")
        return self


@contextmanager
def _read_connection(db_path: Path):
    # mode=ro also prevents accidentally creating a missing database.
    connection = sqlite3.connect(
        Path(db_path).resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    finally:
        connection.close()


def _coverage(connection: sqlite3.Connection) -> dict:
    row = connection.execute(
        "SELECT MIN(month), MAX(month) FROM employee_leave_monthly"
    ).fetchone()
    if row[0] is None:
        raise DatasetValidationError("The leave dataset has no date coverage.")
    return {"start_month": row[0], "end_month": row[1]}


def verify_employee_dataset(
    *, db_path: Path = EMPLOYEE_DB_PATH, existing_connection=None
) -> dict:
    """Validate either the legacy seed or the migrated policy scenario."""
    with (
        nullcontext(existing_connection)
        if existing_connection is not None
        else _read_connection(db_path)
    ) as connection:
        connection.row_factory = sqlite3.Row
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        }
        metadata = read_policy_metadata(connection)
        modern = metadata is not None
        expected_tables = {"employee_info", "employee_leave_monthly"}
        if modern:
            expected_tables |= {"employee_policy_profile", "policy_dataset_metadata"}
        if tables != expected_tables:
            raise DatasetValidationError("Unexpected tables for this dataset version.")
        for table, expected in (
            ("employee_info", EMPLOYEE_COLUMNS),
            (
                "employee_leave_monthly",
                LEAVE_COLUMNS + (("casual_leave_days",) if modern else ()),
            ),
        ):
            fields = connection.execute(f"PRAGMA table_info({table})").fetchall()
            if tuple(row["name"] for row in fields) != expected:
                raise DatasetValidationError(f"Unexpected fields in {table}.")
            primary_key = [
                row["name"]
                for row in sorted(fields, key=lambda row: row["pk"])
                if row["pk"]
            ]
            expected_key = (
                ["employee_id"]
                if table == "employee_info"
                else [
                    "employee_id",
                    "month",
                ]
            )
            if primary_key != expected_key:
                raise DatasetValidationError(f"Unexpected primary key in {table}.")
        if [row[0] for row in connection.execute("PRAGMA integrity_check")] != ["ok"]:
            raise DatasetValidationError("SQLite integrity check failed.")
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise DatasetValidationError("Employee dataset has foreign key violations.")
        employee_count = connection.execute(
            "SELECT COUNT(*) FROM employee_info"
        ).fetchone()[0]
        leave_count = connection.execute(
            "SELECT COUNT(*) FROM employee_leave_monthly"
        ).fetchone()[0]
        if modern:
            _verify_policy_scenario(connection, metadata, employee_count, leave_count)
            return {
                "tables": sorted(tables),
                "employee_count": employee_count,
                "leave_record_count": leave_count,
                "integrity": "ok",
                "foreign_key_violations": 0,
                "period": _coverage(connection),
                "dataset_version": metadata["version"],
                "snapshot_date": metadata["snapshot_date"],
            }
        if (employee_count, leave_count) != (24, 288):
            raise DatasetValidationError("Expected 24 employees and 288 leave records.")
        invalid = connection.execute(
            "SELECT e.employee_id FROM employee_info e "
            "LEFT JOIN employee_leave_monthly l ON e.employee_id = l.employee_id "
            "GROUP BY e.employee_id HAVING COUNT(l.month) != 12 "
            "OR COUNT(DISTINCT l.month) != 12"
        ).fetchall()
        months = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT month FROM employee_leave_monthly ORDER BY month"
            )
        ]
        if invalid or months != [f"2025-{month:02d}" for month in range(1, 13)]:
            raise DatasetValidationError(
                "Each employee must have all 12 months of 2025."
            )
        return {
            "tables": sorted(tables),
            "employee_count": employee_count,
            "leave_record_count": leave_count,
            "integrity": "ok",
            "foreign_key_violations": 0,
            "period": _coverage(connection),
        }


def _verify_policy_scenario(connection, metadata, employee_count, leave_count):
    if metadata.get("version") != VERSION or (employee_count, leave_count) != (
        120,
        1608,
    ):
        raise DatasetValidationError(
            "Expected the 120-person Asteria scenario with 1608 leave rows."
        )
    counts = dict(
        connection.execute(
            "SELECT department, COUNT(*) FROM employee_info GROUP BY department"
        )
    )
    if counts != DEPARTMENTS:
        raise DatasetValidationError("Department counts do not match AST-HR-002.")
    if (
        connection.execute("SELECT COUNT(*) FROM employee_policy_profile").fetchone()[0]
        != 120
    ):
        raise DatasetValidationError("Every employee needs a policy profile.")
    invalid = connection.execute(
        "SELECT e.employee_id FROM employee_info e JOIN employee_policy_profile p USING(employee_id) "
        "WHERE e.employment_type != 'Full-time' OR e.office_city != 'Bengaluru' "
        "OR p.snapshot_date != ? OR e.manager_id = e.employee_id "
        "OR (e.manager_id IS NULL AND e.job_title != 'Chief Executive Officer') "
        "OR e.hire_date > p.snapshot_date",
        (metadata["snapshot_date"],),
    ).fetchall()
    if invalid:
        raise DatasetValidationError(
            "Invalid employment, location, snapshot or reporting line."
        )
    for grade, fixed in connection.execute(
        "SELECT grade, annual_fixed_gross_inr FROM employee_policy_profile"
    ):
        if grade not in BANDS or not BANDS[grade][0] <= fixed <= BANDS[grade][1]:
            raise DatasetValidationError("Salary outside the fictional policy band.")
    for employee_id in range(1, 121):
        months = [
            r[0]
            for r in connection.execute(
                "SELECT month FROM employee_leave_monthly WHERE employee_id=? ORDER BY month",
                (employee_id,),
            )
        ]
        expected = (
            [f"2025-{m:02d}" for m in range(1, 13)] if employee_id <= 24 else []
        ) + [f"2026-{m:02d}" for m in range(1, 12)]
        if months != expected:
            raise DatasetValidationError("Unexpected employee leave coverage.")


def _employee_filter_values(connection):
    values = {
        field: [
            row[0]
            for row in connection.execute(
                f"SELECT DISTINCT {field} FROM employee_info ORDER BY {field}"
            )
            if row[0] is not None
        ]
        for field in ("office_city", "department")
    }
    if read_policy_metadata(connection):
        for field in ("grade", "work_model", "probation_status"):
            values[field] = [
                row[0]
                for row in connection.execute(
                    f"SELECT DISTINCT {field} FROM employee_policy_profile ORDER BY {field}"
                )
                if row[0] is not None
            ]
    return values


def get_employee_filter_values(*, db_path: Path = EMPLOYEE_DB_PATH) -> dict:
    """Read current routing values without building the report schema."""
    with _read_connection(db_path) as connection:
        return _employee_filter_values(connection)


def get_leave_coverage(*, db_path: Path = EMPLOYEE_DB_PATH) -> dict:
    """Read actual min/max leave months without building the full report schema."""
    with _read_connection(db_path) as connection:
        return _coverage(connection)


def describe_employee_values(
    field: CategoricalField,
    *,
    related_field: CategoricalField | None = None,
    db_path: Path = EMPLOYEE_DB_PATH,
) -> dict:
    """Read bounded categorical metadata on demand; never return personal records."""
    fields = list(dict.fromkeys([field, *([related_field] if related_field else [])]))
    if any(item not in CATEGORICAL_COLUMNS for item in fields):
        raise ReportValidationError(
            "Choose fields from value_lookup_fields in the schema."
        )
    with _read_connection(db_path) as connection:
        needs_profile = any(
            CATEGORICAL_COLUMNS[item].startswith("p.") for item in fields
        )
        if needs_profile and not read_policy_metadata(connection):
            raise ReportValidationError(
                "Requested fields are unavailable in this dataset."
            )
        projection = ", ".join(
            f"{CATEGORICAL_COLUMNS[item]} AS {item}" for item in fields
        )
        join = (
            " JOIN employee_policy_profile p ON p.employee_id = e.employee_id"
            if needs_profile
            else ""
        )
        rows = connection.execute(
            f"SELECT DISTINCT {projection} FROM employee_info e{join} "
            f"ORDER BY {', '.join(fields)} LIMIT 101"
        ).fetchall()
        return {
            "fields": fields,
            "values": [dict(row) for row in rows[:100]],
            "truncated": len(rows) > 100,
            "note": "Observed categorical relationships, not employee counts or universal equivalence.",
        }


def get_employee_schema(*, db_path: Path = EMPLOYEE_DB_PATH) -> dict:
    """Describe fields, joins, units, allowed queries, and actual date coverage."""
    with _read_connection(db_path) as connection:
        metadata = read_policy_metadata(connection)
        tables = {}
        for table in ("employee_info", "employee_leave_monthly") + (
            ("employee_policy_profile",) if metadata else ()
        ):
            tables[table] = [
                {
                    "name": row["name"],
                    "type": row["type"],
                    "nullable": not bool(row["notnull"] or row["pk"]),
                    "primary_key_position": row["pk"],
                }
                for row in connection.execute(f"PRAGMA table_info({table})")
            ]
        result = {
            "tables": tables,
            "join_rules": [
                "employee_leave_monthly.employee_id = employee_info.employee_id (many-to-one)",
                "employee_info.manager_id = employee_info.employee_id (optional manager)",
            ],
            "units": {column: "days" for column in LEAVE_COLUMNS[2:]},
            "period": _coverage(connection),
            "period_format": "YYYY-MM (inclusive)",
            "metrics": list(METRICS)
            if metadata
            else ["annual", "sick", "unpaid", "total"],
            "groupings": list(GROUPS),
            "max_rows": 100,
            "filter_values": _employee_filter_values(connection),
            "location_scope": "office_city records office location only; residence and state are not stored.",
            "value_lookup_fields": [
                field
                for field, column in CATEGORICAL_COLUMNS.items()
                if metadata or column.startswith("e.")
            ],
        }
        if metadata:
            result["dataset"] = metadata
            result["profiles"] = {
                name: list(columns) for name, columns in PROFILE_COLUMNS.items()
            }
            result["join_rules"].append(
                "employee_policy_profile.employee_id = employee_info.employee_id (one-to-one)"
            )
            result["units"]["casual_leave_days"] = "days"
            result["units"]["annual_fixed_gross_inr"] = (
                "INR/year, fixed gross before deductions"
            )
            result["employee_reporting"] = {
                "operations": ["list", "max", "min", "avg", "sum", "avg_sum"],
                "metric": "annual_fixed_gross_inr",
                "group_by": [
                    "department",
                    "office_city",
                    "grade",
                    "work_model",
                    "probation_status",
                ],
                "sort_by": ["employee_id", "annual_fixed_gross_inr"],
                "notes": "count_only supports grouping; ungrouped max/min returns employees tied at the extreme. All calculations run before the row limit.",
            }
        return result


def _canonical_filter(connection: sqlite3.Connection, field: str, value: str) -> str:
    # field is supplied only by fixed internal callers, never request input.
    values = [
        row[0]
        for row in connection.execute(
            f"SELECT DISTINCT {field} FROM employee_info ORDER BY {field}"
        )
    ]
    for candidate in values:
        if candidate.casefold() == value.casefold():
            return candidate
    raise ReportValidationError(
        f"Unknown {field}: {value!r}. Choose one of: {', '.join(values)}."
    )


def _result(cursor: sqlite3.Cursor, limit: int, **scope) -> dict:
    rows = cursor.fetchmany(limit + 1)
    return {
        "columns": [column[0] for column in cursor.description],
        "rows": [dict(row) for row in rows[:limit]],
        "row_count": min(len(rows), limit),
        "truncated": len(rows) > limit,
        **scope,
    }


def run_leave_report(
    start_month: Month,
    end_month: Month,
    metric: Metric = "annual",
    group_by: Grouping = "department",
    department: SearchText | None = None,
    employee_id: EmployeeID | None = None,
    sort_by: Literal["leave_days", "group"] = "leave_days",
    sort_order: Literal["asc", "desc"] = "desc",
    limit: RowLimit = 50,
    *,
    db_path: Path = EMPLOYEE_DB_PATH,
) -> dict:
    """Sum leave days for inclusive months; use one employee or department filter.

    Sort by leave_days or the group key. Missing employee IDs yield empty groups;
    an overall total over no matching rows is 0.0 days.
    """
    request = LeaveReportRequest.model_validate(
        {
            "start_month": start_month,
            "end_month": end_month,
            "metric": metric,
            "group_by": group_by,
            "department": department,
            "employee_id": employee_id,
            "sort_by": sort_by,
            "sort_order": sort_order,
            "limit": limit,
        }
    )
    if request.start_month > request.end_month:
        raise ReportValidationError("start_month must be on or before end_month.")
    if request.department is not None and request.employee_id is not None:
        raise ReportValidationError("Use either department or employee_id, not both.")
    period = {"start_month": request.start_month, "end_month": request.end_month}
    with _read_connection(db_path) as connection:
        metadata = read_policy_metadata(connection)
        if request.metric in ("earned", "casual") and not metadata:
            raise ReportValidationError(
                "Earned/casual categories require the Asteria policy dataset migration."
            )
        if request.metric in ("earned", "casual") and request.start_month < "2026-01":
            raise ReportValidationError(
                "Legacy 2025 leave has no verified earned/casual category mapping. Use annual or a period in 2026."
            )
        available = _coverage(connection)
        if (
            request.start_month < available["start_month"]
            or request.end_month > available["end_month"]
        ):
            raise CoverageClarificationRequired(period, available)
        clauses = ["l.month BETWEEN ? AND ?"]
        parameters = [request.start_month, request.end_month]
        if request.department is not None:
            request.department = _canonical_filter(
                connection, "department", request.department
            )
            clauses.append("e.department = ?")
            parameters.append(request.department)
        if request.employee_id is not None:
            clauses.append("e.employee_id = ?")
            parameters.append(request.employee_id)
        group_expression = GROUPS[request.group_by]
        selection = f"{group_expression}, " if group_expression else ""
        group_clause = f" GROUP BY {group_expression}" if group_expression else ""
        order = "ASC" if request.sort_order == "asc" else "DESC"
        sort = (
            "leave_days"
            if request.sort_by == "leave_days"
            else GROUP_SORTS[request.group_by]
        )
        # The tie breaker makes truncation deterministic even when totals match.
        ordering = f"{sort} {order}, {GROUP_SORTS[request.group_by]} ASC"
        metric_expression = METRICS[request.metric]
        if request.metric == "total" and metadata:
            metric_expression = "(l.annual_leave_days + l.sick_leave_days + l.unpaid_leave_days + l.casual_leave_days)"
        cursor = connection.execute(
            f"SELECT {selection}COALESCE(SUM({metric_expression}), 0.0) AS leave_days "
            "FROM employee_leave_monthly l "
            "JOIN employee_info e ON e.employee_id = l.employee_id "
            f"WHERE {' AND '.join(clauses)}{group_clause} ORDER BY {ordering} LIMIT ?",
            [*parameters, request.limit + 1],
        )
        return _result(
            cursor,
            request.limit,
            filters={
                "department": request.department,
                "employee_id": request.employee_id,
            },
            units={"leave_days": "days"},
            period=period,
            available_period=available,
            metric=request.metric,
            group_by=request.group_by,
            sort_by=request.sort_by,
            sort_order=request.sort_order,
        )


def find_employees(
    department: SearchText | None = None,
    name: SearchText | None = None,
    city: SearchText | None = None,
    employee_id: EmployeeID | None = None,
    limit: RowLimit = 50,
    count_only: bool = False,
    profile: Profile = "directory",
    grade: Literal["G1", "G2", "G3", "G4", "G5", "G6"] | None = None,
    work_model: Literal["Office", "Hybrid", "Remote"] | None = None,
    probation_status: Literal["Confirmed", "In probation"] | None = None,
    operation: Literal["list", "max", "min", "avg", "sum", "avg_sum"] = "list",
    group_by: Literal[
        "department", "office_city", "grade", "work_model", "probation_status"
    ]
    | None = None,
    sort_by: Literal["employee_id", "annual_fixed_gross_inr"] = "employee_id",
    sort_order: Literal["asc", "desc"] = "asc",
    *,
    db_path: Path = EMPLOYEE_DB_PATH,
) -> dict:
    """Find employees using approved filters and an explicit profile projection.

    directory returns ordinary employee details; compensation, work, lifecycle,
    conduct and security return only that profile in addition to the directory.
    count_only returns an exact count, independent of listing limits. Profile
    information is a fictional snapshot, not history or proof of policy compliance.
    """
    request = EmployeeSearchRequest.model_validate(
        {
            "department": department,
            "name": name,
            "city": city,
            "employee_id": employee_id,
            "limit": limit,
            "count_only": count_only,
            "profile": profile,
            "grade": grade,
            "work_model": work_model,
            "probation_status": probation_status,
            "operation": operation,
            "group_by": group_by,
            "sort_by": sort_by,
            "sort_order": sort_order,
        }
    )
    with _read_connection(db_path) as connection:
        metadata = read_policy_metadata(connection)
        needs_profile = (
            request.profile != "directory"
            or request.group_by in ("grade", "work_model", "probation_status")
            or any(
                getattr(request, field) is not None
                for field in ("grade", "work_model", "probation_status")
            )
        )
        if needs_profile and not metadata:
            raise ReportValidationError(
                "Employee profiles require the Asteria policy dataset migration."
            )
        clauses, parameters = [], []
        for attribute, column in (
            ("department", "department"),
            ("city", "office_city"),
        ):
            value = getattr(request, attribute)
            if value is not None:
                value = _canonical_filter(connection, column, value)
                setattr(request, attribute, value)
                clauses.append(f"e.{column} = ?")
                parameters.append(value)
        for field in ("grade", "work_model", "probation_status"):
            value = getattr(request, field)
            if value is not None:
                clauses.append(f"p.{field} = ?")
                parameters.append(value)
        if request.employee_id is not None:
            clauses.append("e.employee_id = ?")
            parameters.append(request.employee_id)
        if request.name is not None:
            # User text is a literal substring, never a LIKE pattern or SQL.
            literal = (
                request.name.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            clauses.append("(e.first_name || ' ' || e.last_name) LIKE ? ESCAPE '\\'")
            parameters.append(f"%{literal}%")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        source = "employee_info e"
        if needs_profile:
            source += " JOIN employee_policy_profile p ON p.employee_id = e.employee_id"
        filters = request.model_dump(
            exclude={
                "limit",
                "count_only",
                "operation",
                "group_by",
                "sort_by",
                "sort_order",
            }
        )
        # Keep directory response filters compatible with the original API.
        if not needs_profile:
            filters = {
                key: value
                for key, value in filters.items()
                if key not in {"profile", "grade", "work_model", "probation_status"}
            }
        order = "ASC" if request.sort_order == "asc" else "DESC"
        group = None
        if request.group_by:
            alias = "e" if request.group_by in ("department", "office_city") else "p"
            group = f"{alias}.{request.group_by}"
        if request.count_only or (
            request.operation != "list"
            and (group or request.operation in ("avg", "sum", "avg_sum"))
        ):
            # Expressions and identifiers come exclusively from validated allowlists.
            metric = (
                "employee_count" if request.count_only else "annual_fixed_gross_inr"
            )
            expression = (
                "COUNT(*)"
                if request.count_only
                else (f"{request.operation.upper()}(p.annual_fixed_gross_inr)")
            )
            if request.operation == "avg_sum":
                metric = "average_annual_fixed_gross_inr"
                expression = "AVG(p.annual_fixed_gross_inr)"
            selection = f"{group} AS {request.group_by}, " if group else ""
            population = (
                "" if request.count_only else ", COUNT(*) AS matched_employee_count"
            )
            if request.operation == "avg_sum":
                population += (
                    ", SUM(p.annual_fixed_gross_inr) AS total_annual_fixed_gross_inr"
                )
            grouping = f" GROUP BY {group}" if group else ""
            ordering = f"{metric} {order}" + (f", {group} ASC" if group else "")
            return _result(
                connection.execute(
                    f"SELECT {selection}{expression} AS {metric}{population} "
                    f"FROM {source}{where}{grouping} ORDER BY {ordering} LIMIT ?",
                    [*parameters, request.limit + 1],
                ),
                request.limit,
                filters=filters,
                units=(
                    {metric: "INR/year", "total_annual_fixed_gross_inr": "INR/year"}
                    if request.operation == "avg_sum"
                    else {metric: "employees" if request.count_only else "INR/year"}
                ),
                period={"as_of": metadata["snapshot_date"]}
                if metadata and not request.count_only
                else None,
                metric="count" if request.count_only else request.operation,
                group_by=request.group_by,
            )
        if request.operation in ("max", "min"):
            # Rank the complete filtered population. Keep all extreme ties, subject
            # to the explicit output cap and truthful truncation flag.
            direction = "DESC" if request.operation == "max" else "ASC"
            cursor = connection.execute(
                "WITH ranked AS (SELECT e.employee_id, e.first_name, e.last_name, e.department, "
                "p.annual_fixed_gross_inr, DENSE_RANK() OVER (ORDER BY "
                f"p.annual_fixed_gross_inr {direction}) AS salary_rank "
                f"FROM {source}{where}) SELECT employee_id, first_name, last_name, department, "
                "annual_fixed_gross_inr FROM ranked WHERE salary_rank = 1 "
                "ORDER BY employee_id LIMIT ?",
                [*parameters, request.limit + 1],
            )
            return _result(
                cursor,
                request.limit,
                filters=filters,
                units={"annual_fixed_gross_inr": "INR/year"},
                period={"as_of": metadata["snapshot_date"]},
                metric=request.operation,
            )
        selection = [f"e.{column}" for column in EMPLOYEE_COLUMNS]
        units = {}
        if request.profile != "directory":
            selection += ["p.snapshot_date"] + [
                f"p.{column}" for column in PROFILE_COLUMNS[request.profile]
            ]
        if request.profile == "compensation":
            selection += [
                "ROUND(p.annual_fixed_gross_inr / 12.0, 2) AS monthly_fixed_gross_inr",
                "ROUND(p.annual_fixed_gross_inr * 0.5, 2) AS annual_basic_inr",
                "ROUND(p.annual_fixed_gross_inr * 0.2, 2) AS annual_hra_inr",
                "ROUND(p.annual_fixed_gross_inr * 0.3, 2) AS annual_special_allowance_inr",
            ]
            units = {
                "annual_fixed_gross_inr": "INR/year",
                "monthly_fixed_gross_inr": "INR/month",
                "annual_basic_inr": "INR/year",
                "annual_hra_inr": "INR/year",
                "annual_special_allowance_inr": "INR/year",
                "target_variable_percent": "% of fixed gross, not guaranteed",
            }
        return _result(
            connection.execute(
                f"SELECT {', '.join(selection)} FROM {source}{where} ORDER BY "
                f"{'p.annual_fixed_gross_inr' if request.sort_by == 'annual_fixed_gross_inr' else 'e.employee_id'} {order}, e.employee_id ASC LIMIT ?",
                [*parameters, request.limit + 1],
            ),
            request.limit,
            filters=filters,
            units=units,
            period={"as_of": metadata["snapshot_date"]}
            if request.profile != "directory"
            else _coverage(connection),
        )
