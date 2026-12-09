"""Conversational replies and citations backed by saved evidence."""

import pytest
from langchain_core.messages import AIMessage
from test_agents import approve, call, providers

from app import main
from app.conversation import approval_message, evidence_page
from app.runtime import ThreadRuntime
from app.schemas import DecisionRequest
from app.ui_client import APIClient, approval_reply


def test_profile_evidence_shows_snapshot_and_escapes_values():
    html = evidence_page(
        [
            {
                "columns": ["grade", "annual_fixed_gross_inr"],
                "rows": [
                    {"grade": "<script>bad</script>", "annual_fixed_gross_inr": 3000000}
                ],
                "period": {"as_of": "2026-12-07"},
                "filters": {"profile": "compensation"},
            }
        ]
    )
    assert "As of 2026-12-07" in html
    assert "From None" not in html
    assert "&lt;script&gt;" in html and "<script>" not in html


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("YES, go ahead!", "approve"),
        ("okay", "approve"),
        ("Yes, but only Engineering", "request_changes"),
        ("Don't approve yet", None),
        ("maybe", None),
        ("Use the whole year instead", "request_changes"),
        ("No, cancel it", "cancel"),
    ],
)
def test_natural_approval_preserves_explicit_consent(reply, expected):
    assert approval_reply(reply) == expected


def test_natural_clarification_and_plan_are_preserved(tmp_path, employee_db):
    plan = {
        "goal": "Count all employees",
        "steps": ["Count everyone"],
        "specialists": ["sql"],
        "employee_searches": [{"count_only": True}],
        "expected_output": "Employee total",
        "approval_message": "I'll count everyone in the employee records. Shall I go ahead?",
    }

    def plan_from_reply(messages):
        assert "all of them please" in str(messages)
        return call("submit_plan", plan=plan)

    runtime = ThreadRuntime(
        tmp_path / "runtime",
        db_path=employee_db,
        providers=providers(
            {
                "parent": [
                    call(
                        "clarify", question="Do you mean everyone, or one department?"
                    ),
                    plan_from_reply,
                    AIMessage(content="There are 24 employees in total."),
                ],
                "sql": [
                    call("find_employees", request={"count_only": True}),
                    lambda messages: AIMessage(content=messages[-1].content),
                ],
            }
        ),
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "How many people?")
        state = runtime.decide(
            tid,
            DecisionRequest(
                client_request_id="reply",
                turn_id=state["turn_id"],
                interrupt_id=state["pending_interrupt"]["id"],
                plan_version=state["plan_version"],
                decision="clarify",
                feedback="all of them please",
            ),
        )
        assert approval_message(state) == plan["approval_message"]
        assert state["messages"][-2:] == [
            {
                "role": "assistant",
                "content": "Do you mean everyone, or one department?",
            },
            {"role": "user", "content": "all of them please"},
        ]
        state = approve(runtime, state)
        assert state["status"] == "completed"
        assert state["messages"][-1]["content"] == "There are 24 employees in total."
        citations = state["message_sources"][str(len(state["messages"]) - 1)]
        assert citations[0]["label"] == "Employee report"
        assert state["messages"][-3]["content"] == plan["approval_message"]
    finally:
        runtime.close()


def test_report_citation_is_readable_scoped_and_survives_next_turn(client, employee_db):
    runtime = main.app.state.runtime
    runtime.db_path = employee_db
    tid = runtime.create_thread()["thread_id"]
    runtime.start_turn(tid, "q", "How many employees?")
    state = runtime.propose(
        tid,
        "plan",
        {
            "goal": "Count everyone",
            "steps": ["Count employees"],
            "specialists": ["sql"],
            "employee_searches": [{"count_only": True}],
            "expected_output": "Total",
        },
    )
    state = approve(runtime, state)
    runtime.execute_step(
        tid,
        state["turn_id"],
        1,
        "count",
        "sql",
        lambda tools: tools.find_employees(state["turn_id"], 1, count_only=True),
    )
    runtime.complete(tid, state["turn_id"], 1, "There are 24 employees.")
    public = client.get(f"/threads/{tid}").json()
    url = public["message_sources"][str(len(public["messages"]) - 1)][0]["url"]
    response = client.get(url)
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Employees" in response.text and ">24<" in response.text
    assert "employee_count" not in response.text
    runtime.start_turn(tid, "next", "Another question")
    assert client.get(url).text == response.text
    other = runtime.create_thread()["thread_id"]
    assert client.get(url.replace(tid, other)).status_code == 404
    assert client.get(f"/threads/{tid}/reports/missing").status_code == 404


def test_report_page_escapes_source_text_and_flags_partial_results():
    html = evidence_page(
        [
            {
                "columns": ["first_name"],
                "rows": [{"first_name": "<script>alert(1)</script>"}],
                "filters": {"name": "<b>"},
                "truncated": True,
            }
        ]
    )
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "&lt;b&gt;" in html
    assert "Only part" in html


def test_citation_url_accepts_only_backend_evidence_routes():
    api = APIClient("http://localhost:8000")
    assert (
        api.source_url("/threads/t/reports/r")
        == "http://localhost:8000/threads/t/reports/r"
    )
    assert api.source_url("https://example.com/threads/t/reports/r") is None
    assert api.source_url("/threads/t") is None
    assert api.source_url("/threads/t/reports/../secret") is None
