import sqlite3

import pytest

from app.seed_employee_db import seed_database
from app.sql_tools import DatasetValidationError, verify_employee_dataset


def test_legacy_dataset_contract(employee_db):
    result = verify_employee_dataset(db_path=employee_db)
    assert result == {
        "tables": ["employee_info", "employee_leave_monthly"],
        "employee_count": 24,
        "leave_record_count": 288,
        "integrity": "ok",
        "foreign_key_violations": 0,
        "period": {"start_month": "2025-01", "end_month": "2025-12"},
    }


def test_seed_refuses_to_overwrite(employee_db):
    original = employee_db.read_bytes()
    with pytest.raises(FileExistsError):
        seed_database(employee_db)
    assert employee_db.read_bytes() == original


@pytest.mark.parametrize(
    "mutation",
    [
        "CREATE TABLE extra (id INTEGER)",
        "ALTER TABLE employee_info ADD COLUMN extra TEXT",
        "DELETE FROM employee_leave_monthly WHERE employee_id = 1 AND month = '2025-01'",
        "UPDATE employee_leave_monthly SET employee_id = 999 WHERE employee_id = 1",
        "UPDATE employee_info SET manager_id = 999 WHERE employee_id = 1",
        "UPDATE employee_leave_monthly SET month = '2026-01' WHERE month = '2025-01'",
        (
            "DELETE FROM employee_leave_monthly WHERE employee_id = 1; "
            "DELETE FROM employee_info WHERE employee_id = 1"
        ),
    ],
)
def test_dataset_detects_contract_violations(employee_db, mutation):
    with sqlite3.connect(employee_db) as connection:
        connection.executescript(mutation)
    with pytest.raises(DatasetValidationError):
        verify_employee_dataset(db_path=employee_db)
