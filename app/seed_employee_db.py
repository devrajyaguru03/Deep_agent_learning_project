"""Create the local, fictional employee dataset using Python's SQLite module."""

import sqlite3
from pathlib import Path

DATASET = Path(__file__).resolve().parent / "data_base" / "employees.sqlite3"
SAMPLE_YEAR = 2025

NAMES = (
    ("Aisha", "Mehta"),
    ("Arjun", "Shah"),
    ("Diya", "Iyer"),
    ("Ishaan", "Patel"),
    ("Kavya", "Rao"),
    ("Kiran", "Nair"),
    ("Meera", "Sethi"),
    ("Neel", "Joshi"),
    ("Nisha", "Reddy"),
    ("Om", "Desai"),
    ("Pari", "Sen"),
    ("Rahul", "Bose"),
    ("Riya", "Gupta"),
    ("Rohan", "Rana"),
    ("Sana", "Khan"),
    ("Sara", "Kapoor"),
    ("Tara", "Menon"),
    ("Varun", "Das"),
    ("Veer", "Sinha"),
    ("Zoya", "Ali"),
    ("Adil", "Roy"),
    ("Anika", "Jain"),
    ("Dev", "Verma"),
    ("Maya", "Singh"),
)
TEAMS = (
    ("Engineering", "Software Engineer", "Bengaluru"),
    ("People", "People Operations Specialist", "Mumbai"),
    ("Finance", "Financial Analyst", "Pune"),
    ("Operations", "Operations Associate", "Ahmedabad"),
)

SCHEMA = """
CREATE TABLE employee_info (
    employee_id INTEGER PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    work_email TEXT NOT NULL UNIQUE,
    department TEXT NOT NULL,
    job_title TEXT NOT NULL,
    hire_date TEXT NOT NULL,
    office_city TEXT NOT NULL,
    employment_type TEXT NOT NULL CHECK (employment_type IN ('Full-time', 'Part-time')),
    manager_id INTEGER REFERENCES employee_info(employee_id)
);

CREATE TABLE employee_leave_monthly (
    employee_id INTEGER NOT NULL REFERENCES employee_info(employee_id),
    month TEXT NOT NULL CHECK (month GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]'
                               AND substr(month, 6, 2) BETWEEN '01' AND '12'),
    annual_leave_days REAL NOT NULL CHECK (annual_leave_days >= 0),
    sick_leave_days REAL NOT NULL CHECK (sick_leave_days >= 0),
    unpaid_leave_days REAL NOT NULL CHECK (unpaid_leave_days >= 0),
    PRIMARY KEY (employee_id, month)
);

CREATE INDEX employee_leave_month_idx ON employee_leave_monthly(month);
"""


def seed_database(path: Path = DATASET) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb"):
        pass

    try:
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SCHEMA)
            with connection:
                for employee_id, (first_name, last_name) in enumerate(NAMES, start=1):
                    department, job_title, city = TEAMS[(employee_id - 1) % len(TEAMS)]
                    is_manager = employee_id <= len(TEAMS)
                    connection.execute(
                        "INSERT INTO employee_info VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            employee_id,
                            first_name,
                            last_name,
                            f"{first_name.lower()}.{last_name.lower()}@example.com",
                            department,
                            f"{department} Manager" if is_manager else job_title,
                            f"{2021 + employee_id % 4}-{1 + employee_id % 12:02d}-15",
                            city,
                            "Part-time" if employee_id % 7 == 0 else "Full-time",
                            None if is_manager else 1 + (employee_id - 1) % len(TEAMS),
                        ),
                    )
                    connection.executemany(
                        "INSERT INTO employee_leave_monthly VALUES (?, ?, ?, ?, ?)",
                        [
                            (
                                employee_id,
                                f"{SAMPLE_YEAR}-{month:02d}",
                                (0, 0, 0.5, 1, 2)[(employee_id * 3 + month) % 5],
                                (0, 0, 0, 0.5, 1, 1.5, 2)[
                                    (employee_id + month * 2) % 7
                                ],
                                1 if (employee_id + month) % 19 == 0 else 0,
                            )
                            for month in range(1, 13)
                        ],
                    )
        finally:
            connection.close()
    except Exception:
        path.unlink()
        raise


if __name__ == "__main__":
    try:
        seed_database()
    except FileExistsError:
        raise SystemExit(f"Dataset already exists at {DATASET}") from None
    print(f"Created {DATASET}")
