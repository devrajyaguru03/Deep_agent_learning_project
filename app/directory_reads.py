"""Standalone chat requests that can be answered by a fixed directory query."""

import re

from app.sql_tools import (
    EmployeeSearchRequest,
    ReportValidationError,
    describe_employee_values,
)


def requested_level(question):
    """Recognize a standalone level roster. Leave additional constraints to planning."""
    text = " ".join(question.casefold().split()).rstrip("?. ")
    match = re.fullmatch(
        r"(?:please )?(?:(?:give me|show me|show|list|find) (?:(?:all )?(?:details|data|info|information) (?:about|of|for) )?|which )?"
        r"(?:all )?employees? (?:(?:who |that )?(?:are |is )?(?:at |of |in )?(?:the )?)"
        r"([a-z][a-z -]{0,40}?)s? level(?: (?:in|across) all departments)?",
        text,
    )
    return match[1] if match else None


def level_action(question, db_path):
    level = requested_level(question)
    if not level:
        return None
    try:
        metadata = describe_employee_values(
            "job_title", related_field="grade", db_path=db_path
        )
    except ReportValidationError:
        return None
    rows = metadata["values"]
    grades = {r["grade"] for r in rows if r["job_title"].casefold() == level}
    if metadata["truncated"] or len(grades) != 1:
        return None
    grade = grades.pop()
    if any(r["grade"] == grade and r["job_title"].casefold() != level for r in rows):
        return (
            "clarify",
            {
                "question": f"Grade {grade} includes multiple job titles. Should I list everyone in {grade}?"
            },
        )
    return (
        "submit_plan",
        {
            "plan": {
                "goal": f"List employees at {level.title()} level",
                "steps": [
                    f"Read directory details for employees in grade {grade} across all departments"
                ],
                "specialists": ["sql"],
                "employee_searches": [{"grade": grade, "limit": 100}],
                "expected_output": "Matching employee directory records",
                "approval_message": f"List directory details for {level.title()} employees (grade {grade}) across all departments? Shall I go ahead?",
            }
        },
    )


_EXCLUDED_DIRECTORY_TERMS = re.compile(
    r"\b(?:salary|salaries|compensation|pay|wage|leave|leaves|policy|policies|entitlement|"
    r"allowance|probation|remote|hybrid|mfa|security|conduct|onboarding|performance|"
    r"rating|grade|level|levels|explain|compare|comparison|manager|average|avg|sum|"
    r"highest|lowest|max|min|top|bottom|update|edit|delete|remove|create|change)\b"
)


def directory_request(question):
    text = " ".join(question.casefold().split()).rstrip("?.! ")
    for prefix in ("please ", "can you please ", "can you ", "could you please ", "could you ", "kindly "):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if _EXCLUDED_DIRECTORY_TERMS.search(text):
        return None
    if re.fullmatch(
        (
            r"(?:how\s+many\s+employees\s+(?:are\s+there|are\s+in\s+(?:the\s+|my\s+)?database|in\s+(?:the\s+|my\s+)?database|do\s+we\s+have|work\s+here)|"
            r"count\s+all\s+employees(?:\s+in\s+(?:the\s+|my\s+)?database)?|"
            r"(?:total\s+)?(?:employee\s+)?headcount|"
            r"(?:(?:give|show)\s+me\s+|what\s+is\s+)?(?:the\s+)?(?:total\s+)?(?:numbers?|no\.?|count)\s+of\s+(?:all\s+)?employees(?:\s+in\s+(?:the\s+|my\s+)?database)?|"
            r"total\s+employees)"
        ),
        text,
    ):
        return EmployeeSearchRequest(count_only=True)
    match = re.fullmatch(
        (
            r"(?:(?:get|show|find|look\s+up|give\s+me)\s+(?:me\s+)?(?:(?:all\s+)?(?:details|data|info|information)\s+(?:for|of|about)\s+)?|"
            r"(?:all\s+)?(?:details|data|info|information)\s+(?:for|of|about)\s+|who\s+is\s+)"
            r"(?:user|employee)(?:\s+(?:id|number|no\.?))?\s*#?\s*([1-9][0-9]{0,17})(?:\s+(?:data|details|info))?"
        ),
        text,
    )
    if match:
        return EmployeeSearchRequest(employee_id=int(match[1]))
    for template, count in (
        (
            (
                r"(?:how\s+many\s+employees\s+(?:are\s+)?in|count\s+(?:all\s+)?employees\s+in|"
                r"(?:(?:give|show)\s+me\s+|what\s+is\s+)?(?:the\s+)?(?:total\s+)?(?:numbers?|no\.?|count)\s+of\s+employees\s+in)\s+(.+)"
            ),
            True,
        ),
        (r"(.+?)\s+(?:headcount|employee\s+count)", True),
        (
            r"(?:list|show|find|give\s+me)\s+(?:all\s+)?employees\s+(?:in|from)\s+(.+)",
            False,
        ),
        (r"(?:list|show)\s+(.+?)\s+employees", False),
    ):
        match = re.fullmatch(template, text)
        if match:
            department = match[1].strip().removeprefix("the ").removesuffix(" department").strip()
            if re.fullmatch(r"[a-z][a-z &-]{0,59}", department) and department not in {
                "all",
                "the",
                "my",
                "company",
                "database",
            }:
                return EmployeeSearchRequest(department=department, count_only=count)
    return None


def directory_answer(request, report):
    department = report["filters"].get("department")
    rows = report["rows"]
    if request.count_only:
        count = rows[0]["employee_count"]
        return f"{department or 'The company'} has {count} {'employee' if count == 1 else 'employees'}."
    if request.employee_id:
        if not rows:
            return f"No employee found with ID {request.employee_id}."
        row = rows[0]
        return "\n".join(
            f"- {key.replace('_', ' ').capitalize()}: {value if value is not None else '—'}"
            for key, value in row.items()
        )
    lines = [
        f"- {row['first_name']} {row['last_name']} (ID {row['employee_id']})"
        for row in rows
    ]
    heading = f"Employees in {department}"
    if report["truncated"]:
        heading += f" (first {len(rows)} shown)"
    return heading + ":\n" + "\n".join(lines)
