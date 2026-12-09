"""User-facing conversation text and readable evidence pages."""

import re
from html import escape

_GREETING_RE = re.compile(
    r"(?:hi+|hello+|hey+|hii+|heyy+|good\s+(?:morning|afternoon|evening)|namaste|greetings)"
    r"(?:\s+(?:there|assistant|bot|team|hr))?"
    r"(?:\s*,?\s*(?:how\s+are\s+you(?:\s+doing)?|what'?s\s+up))?"
)
_THANKS_RE = re.compile(
    r"(?:thanks?(?:\s+(?:a\s+lot|very\s+much|so\s+much))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?|thx|ty)"
)
_FAREWELL_RE = re.compile(r"(?:bye+|goodbye|see\s+you(?:\s+(?:later|soon))?)")
_CAPABILITIES_RE = re.compile(
    r"(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|what\s+do\s+you\s+do|"
    r"(?:how|what)\s+can\s+you\s+help(?:\s+(?:me|with))?|how\s+do\s+you\s+work|"
    r"what\s+are\s+your\s+capabilities)"
)


def conversational_response(question: str) -> str | None:
    """Reply directly to standalone greetings, gratitude, and capability questions."""
    normalized = " ".join(re.sub(r"[^\w\s']", " ", question.casefold()).split())
    if not normalized:
        return None
    if _GREETING_RE.fullmatch(normalized) or _CAPABILITIES_RE.fullmatch(normalized):
        return (
            "Hello! I'm your HR assistant. I can help you with:\n"
            "- **Employee directory & counts** (e.g., *“Engineering headcount”*, *“Get employee 1”*)\n"
            "- **Approved salary & leave reports** (e.g., *“Average salary in Finance”*, *“Engineering leave in Q3 2026”*)\n"
            "- **Company policy questions** with PDF citations (e.g., *“What is the leave policy?”*, *“Explain the remote-work policy”*)\n"
            "- **Calculations & public web lookups**\n\n"
            "What would you like to check?"
        )
    if _THANKS_RE.fullmatch(normalized):
        return "You're welcome! Let me know if you need any employee details, reports, or policy information."
    if _FAREWELL_RE.fullmatch(normalized):
        return "Goodbye! Feel free to start a conversation whenever you need help."
    return None


def answer_text(content):
    """Extract visible text, excluding provider reasoning and other blocks."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ).strip()


def approval_message(state):
    return (state.get("plan") or {}).get("approval_message") or "May I proceed?"


def evidence_page(reports):
    """Render saved report results without interpreting any content as HTML."""
    sections = []
    labels = {
        "employee_count": "Employees",
        "leave_days": "Leave taken (days)",
        "employee_id": "Employee number",
    }
    for report in reports:
        columns = report.get("columns", [])
        headers = "".join(
            f"<th>{escape(labels.get(c, c.replace('_', ' ').capitalize()))}</th>"
            for c in columns
        )
        rows = "".join(
            "<tr>"
            + "".join(f"<td>{escape(str(row.get(c, '')))}</td>" for c in columns)
            + "</tr>"
            for row in report.get("rows", [])
        )
        period = report.get("period") or {}
        if period.get("as_of"):
            scope = f"As of {period['as_of']}. "
        elif period.get("start_month") and period.get("end_month"):
            scope = f"From {period['start_month']} through {period['end_month']}. "
        else:
            scope = ""
        scope += ". ".join(
            f"{key.replace('_', ' ').capitalize()}: {value}"
            for key, value in report.get("filters", {}).items()
            if value is not None
        )
        sections.append(
            f"<section><p>{escape(scope)}</p><table><thead><tr>{headers}</tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            + (
                "<p>Only part of the matching records is shown.</p>"
                if report.get("truncated")
                else ""
            )
            + "</section>"
        )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Employee report</title><style>body{font:18px system-ui;max-width:960px;"
        "margin:40px auto;padding:20px}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:12px;text-align:left}section{margin:24px 0}"
        "</style><h1>Employee report</h1><p>The saved records used for this answer.</p>"
        + "".join(sections)
        + "</html>"
    )
