"""Explicit, backed-up migration of the fictional seed to the Asteria scenario.

Run with ``uv run python -m app.policy_dataset``. Never called at server startup.
PDFs are reference evidence, not executable migration instructions.
"""

import hashlib
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from app.seed_employee_db import NAMES
from app.settings import EMPLOYEE_DB_PATH

VERSION = "asteria-v1"
SNAPSHOT = "2026-12-07"
DEPARTMENTS = {
    "Executive Office": 3,
    "Engineering": 48,
    "Product and Design": 14,
    "Sales and Marketing": 16,
    "Customer Success": 14,
    "People Operations": 7,
    "Finance": 8,
    "Business Operations": 10,
}
BANDS = {
    "G1": (360000, 600000),
    "G2": (600001, 1000000),
    "G3": (1000001, 1600000),
    "G4": (1600001, 2400000),
    "G5": (2400001, 3600000),
    "G6": (3600001, 6000000),
}
POLICIES = (
    "01_leave_and_attendance_policy.pdf",
    "02_company_structure_and_governance.pdf",
    "03_salary_structure_and_benefits.pdf",
    "04_employee_code_of_conduct.pdf",
    "05_recruitment_onboarding_and_performance.pdf",
    "06_remote_work_and_information_security.pdf",
)
PROFILE_SCHEMA = """
CREATE TABLE employee_policy_profile (
    employee_id INTEGER PRIMARY KEY REFERENCES employee_info(employee_id),
    snapshot_date TEXT NOT NULL,
    grade TEXT NOT NULL CHECK (grade IN ('G1','G2','G3','G4','G5','G6')),
    annual_fixed_gross_inr INTEGER NOT NULL CHECK (annual_fixed_gross_inr > 0),
    target_variable_percent INTEGER NOT NULL CHECK (target_variable_percent BETWEEN 0 AND 15),
    work_model TEXT NOT NULL CHECK (work_model IN ('Office','Hybrid','Remote')),
    remote_days_per_week INTEGER NOT NULL CHECK (remote_days_per_week BETWEEN 0 AND 5),
    remote_approval_date TEXT,
    remote_exception_reason TEXT,
    backup_approver_id INTEGER NOT NULL REFERENCES employee_info(employee_id),
    probation_end_date TEXT NOT NULL,
    probation_status TEXT NOT NULL CHECK (probation_status IN ('Confirmed','In probation')),
    onboarding_day30_date TEXT,
    onboarding_day60_date TEXT,
    onboarding_day90_date TEXT,
    last_performance_rating INTEGER CHECK (last_performance_rating BETWEEN 1 AND 5),
    last_performance_review_date TEXT,
    code_acknowledged_date TEXT NOT NULL,
    security_training_date TEXT NOT NULL,
    device_asset_id TEXT NOT NULL UNIQUE,
    mfa_enabled INTEGER NOT NULL CHECK (mfa_enabled IN (0,1)),
    disk_encrypted INTEGER NOT NULL CHECK (disk_encrypted IN (0,1)),
    screen_lock_minutes INTEGER NOT NULL CHECK (screen_lock_minutes BETWEEN 1 AND 5),
    is_security_lead INTEGER NOT NULL CHECK (is_security_lead IN (0,1)),
    CHECK (backup_approver_id != employee_id),
    CHECK (remote_days_per_week <= 2 OR remote_exception_reason IS NOT NULL)
);
CREATE TABLE policy_dataset_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def _calendar_months_after(value, months):
    start = date.fromisoformat(value)
    index = start.year * 12 + start.month - 1 + months
    # All generated joining days are <= 15.
    return date(index // 12, index % 12 + 1, start.day).isoformat()


def read_policy_metadata(connection):
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='policy_dataset_metadata'"
    ).fetchone()
    if not exists:
        return None
    return {
        key: json.loads(value)
        for key, value in connection.execute(
            "SELECT key, value FROM policy_dataset_metadata"
        )
    }


def migrate_policy_dataset(db_path=EMPLOYEE_DB_PATH, *, policy_dir=None):
    """Upgrade only the known 24-person seed, atomically; retain its leave history.

    SQLite backup is complete before any mutation. A repeated run is a no-op.
    Unsupported databases and missing/unreadable source PDFs are never changed.
    """
    from pypdf import PdfReader

    from app.sql_tools import verify_employee_dataset

    db_path = Path(db_path).resolve()
    policy_dir = Path(policy_dir or Path(__file__).resolve().parents[1] / "output/pdf")
    connection = sqlite3.connect(db_path.as_uri() + "?mode=rw", uri=True)
    try:
        metadata = read_policy_metadata(connection)
        if metadata:
            if metadata.get("version") != VERSION:
                raise ValueError("Unsupported policy dataset version.")
            verify_employee_dataset(db_path=db_path)
            return {"status": "already_applied", "backup": metadata["backup"]}
        verify_employee_dataset(db_path=db_path)
        identities = connection.execute(
            "SELECT employee_id, first_name, last_name FROM employee_info ORDER BY employee_id"
        ).fetchall()
        if identities != [(index, *name) for index, name in enumerate(NAMES, 1)]:
            raise ValueError(
                "Only the known fictional seed can be migrated; employee identities differ."
            )
        sources = []
        for filename in POLICIES:
            path = policy_dir / filename
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            if (
                "Asteria Technologies Private Limited" not in text
                or "FICTIONAL SAMPLE" not in text
            ):
                raise ValueError(f"Unexpected source document: {filename}")
            sources.append(
                {
                    "filename": filename,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        backup_dir = db_path.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        backup = backup_dir / f"{db_path.stem}.before-{VERSION}.sqlite3"
        # Never replace a previous backup.
        with backup.open("xb"):
            pass
        with sqlite3.connect(backup) as target:
            connection.backup(target)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        try:
            # executescript commits implicitly: execute each DDL statement inside our transaction.
            for statement in PROFILE_SCHEMA.split(";"):
                if statement.strip():
                    connection.execute(statement)
            connection.execute(
                "ALTER TABLE employee_leave_monthly ADD COLUMN casual_leave_days REAL NOT NULL DEFAULT 0 CHECK (casual_leave_days >= 0)"
            )
            connection.execute(
                "UPDATE employee_info SET department='People Operations' WHERE department='People'"
            )
            connection.execute(
                "UPDATE employee_info SET department='Business Operations' WHERE department='Operations'"
            )
            connection.execute(
                "UPDATE employee_info SET employment_type='Full-time', office_city='Bengaluru'"
            )
            employee_id = 24
            for department, target_count in DEPARTMENTS.items():
                existing = connection.execute(
                    "SELECT COUNT(*) FROM employee_info WHERE department=?",
                    (department,),
                ).fetchone()[0]
                for _ in range(target_count - existing):
                    employee_id += 1
                    first, last = NAMES[(employee_id - 1) % len(NAMES)]
                    hire_date = "2026-10-01" if employee_id > 112 else "2024-01-10"
                    connection.execute(
                        "INSERT INTO employee_info VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                        (
                            employee_id,
                            first,
                            f"{last} {employee_id}",
                            f"sample.{employee_id}@example.com",
                            department,
                            "Specialist",
                            hire_date,
                            "Bengaluru",
                            "Full-time",
                        ),
                    )
            # Executives are counted once, in Executive Office. CEO reports to the external board.
            ceo, cto, coo = 25, 26, 27
            heads = {}
            for department in DEPARTMENTS:
                if department != "Executive Office":
                    heads[department] = connection.execute(
                        "SELECT MIN(employee_id) FROM employee_info WHERE department=?",
                        (department,),
                    ).fetchone()[0]
            for employee_id, department, hire in connection.execute(
                "SELECT employee_id, department, hire_date FROM employee_info ORDER BY employee_id"
            ).fetchall():
                executive = employee_id in (ceo, cto, coo)
                head = employee_id == heads.get(department)
                grade = (
                    "G6"
                    if executive
                    else "G5"
                    if head
                    else ("G1", "G2", "G3", "G4")[(employee_id - 1) % 4]
                )
                if executive:
                    manager = None if employee_id == ceo else ceo
                    title = {
                        ceo: "Chief Executive Officer",
                        cto: "Chief Technology Officer",
                        coo: "Chief Operating Officer",
                    }[employee_id]
                else:
                    manager = (
                        (
                            cto
                            if department == "Engineering"
                            else coo
                            if department in ("Finance", "Business Operations")
                            else ceo
                        )
                        if head
                        else heads[department]
                    )
                    title = (
                        f"Head of {department}"
                        if head
                        else {
                            "G1": "Associate",
                            "G2": "Specialist",
                            "G3": "Senior Specialist",
                            "G4": "Lead",
                        }[grade]
                    )
                connection.execute(
                    "UPDATE employee_info SET job_title=?, manager_id=? WHERE employee_id=?",
                    (title, manager, employee_id),
                )
                work_model = (
                    "Remote"
                    if employee_id % 10 == 0
                    else "Office"
                    if executive
                    else "Hybrid"
                )
                probation_end = _calendar_months_after(hire, 3)
                recent = hire.startswith("2026")
                milestones = [
                    (date.fromisoformat(hire) + timedelta(days=days)).isoformat()
                    for days in (30, 60, 90)
                ]
                milestones = [
                    value if value <= SNAPSHOT else None for value in milestones
                ]
                # Components are derived at read time from fixed gross, never stored as net pay.
                low, high = BANDS[grade]
                fixed = ((low + high) // 2 // 1200) * 1200
                values = (
                    employee_id,
                    SNAPSHOT,
                    grade,
                    fixed,
                    10 if grade != "G1" else 0,
                    work_model,
                    {"Office": 0, "Hybrid": 2, "Remote": 5}[work_model],
                    "2026-12-07" if work_model != "Office" else None,
                    "Approved fully remote role" if work_model == "Remote" else None,
                    coo if employee_id == ceo else ceo,
                    probation_end,
                    "In probation" if probation_end > SNAPSHOT else "Confirmed",
                    *milestones,
                    None if recent else 3 + employee_id % 3,
                    None if recent else "2025-12-19",
                    SNAPSHOT,
                    SNAPSHOT,
                    f"AST-LT-{employee_id:04d}",
                    1,
                    1,
                    5,
                    int(employee_id == heads["Engineering"]),
                )
                connection.execute(
                    f"INSERT INTO employee_policy_profile VALUES ({','.join('?' for _ in values)})",
                    values,
                )
                for month in range(1, 12):
                    active = f"2026-{month:02d}" >= hire[:7]
                    connection.execute(
                        "INSERT INTO employee_leave_monthly VALUES (?,?,?,?,?,?)",
                        (
                            employee_id,
                            f"2026-{month:02d}",
                            (0, 0.5, 1)[(employee_id + month) % 3] if active else 0,
                            0.5 if active and (employee_id + month) % 3 == 0 else 0,
                            1 if active and (employee_id + month) % 29 == 0 else 0,
                            0.5 if active and (employee_id + month) % 2 == 0 else 0,
                        ),
                    )
            metadata = {
                "version": VERSION,
                "company": "Asteria Technologies Private Limited",
                "fictional": True,
                "snapshot_date": SNAPSHOT,
                "backup": str(backup),
                "departments": DEPARTMENTS,
                "salary_bands_inr": BANDS,
                "sources": sources,
                "policy_reference": {
                    "earned_days_year": 18,
                    "earned_accrual_month": 1.5,
                    "casual_days_year": 6,
                    "sick_days_year": 8,
                    "carry_forward_cap": 9,
                    "medical_cover_inr": 500000,
                    "learning_claim_cap_year_inr": 20000,
                    "connectivity_claim_cap_month_inr": 1000,
                },
                "notes": [
                    "All employee salaries, work arrangements, reviews, training and leave activity are generated fictional examples, not facts extracted from PDFs.",
                    "Policy documents are fictional samples issued 2026-12-07, not evidence of past policy applicability.",
                    "2025 leave rows for the original 24 employees are preserved; department and office filters use the current directory, not historical assignments.",
                    "2026 leave covers January-November; zero rows before a joining month mean not yet employed. December is not complete.",
                    "annual is an alias for earned leave for 2026 only. Legacy 2025 annual leave has no verified category mapping; 2025 casual leave was not collected (added zeros are placeholders). total includes casual where available.",
                    "Balances, carry-in, claims, net payroll, attendance events, complaints and incidents are not stored. Reimbursement caps are not payments or allowances.",
                    "Onboarding date columns represent recorded 30/60/90-day checkpoints; offer terms and checkpoint evidence are not modeled.",
                    "CEO has no employee manager because the board is outside the employee directory; CTO and COO belong only to Executive Office.",
                ],
            }
            connection.executemany(
                "INSERT INTO policy_dataset_metadata VALUES (?,?)",
                [(key, json.dumps(value)) for key, value in metadata.items()],
            )
            verify_employee_dataset(existing_connection=connection)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        return {"status": "applied", "backup": str(backup)}
    finally:
        connection.close()


if __name__ == "__main__":
    print(json.dumps(migrate_policy_dataset(), indent=2))
