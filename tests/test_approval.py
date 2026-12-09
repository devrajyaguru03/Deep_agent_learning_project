"""Real persisted interrupts, guarded tools, and offline lifecycle contracts."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.approval import ApprovalRequired
from app.runtime import Conflict, ThreadRuntime
from app.schemas import DecisionRequest, PlanProposal


@pytest.fixture
def runtime(tmp_path, employee_db):
    instance = ThreadRuntime(tmp_path / "runtime", db_path=employee_db)
    yield instance
    instance.close()


@pytest.fixture
def proposal():
    return {
        "goal": "Q3 Engineering annual leave",
        "steps": ["Sum annual leave"],
        "specialists": ["sql"],
        "leave_reports": [
            {
                "start_month": "2025-07",
                "end_month": "2025-09",
                "department": "Engineering",
                "group_by": "overall",
            }
        ],
        "expected_output": "Days",
    }


def begin(runtime):
    thread = runtime.create_thread()["thread_id"]
    return runtime.start_turn(thread, "question", "How much leave?")


def decision(state, action="approve", request_id="decision", **kwargs):
    return DecisionRequest(
        client_request_id=request_id,
        turn_id=state["turn_id"],
        interrupt_id=state["pending_interrupt"]["id"],
        plan_version=state["plan_version"],
        decision=action,
        **kwargs,
    )


def test_approval_scope_and_completed_turn(runtime, proposal):
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "proposal", proposal)
    assert state["status"] == "awaiting_approval"
    call = Mock()
    tools = runtime.tools(tid)
    with pytest.raises(ApprovalRequired):
        tools.delegate(state["turn_id"], 1, "sql", call)
    assert call.call_count == 0
    state = runtime.decide(tid, decision(state))
    assert state["status"] == "running"
    args = proposal["leave_reports"][0]
    assert tools.run_leave_report(state["turn_id"], 1, **args)["rows"] == [
        {"leave_days": 11.0}
    ]
    for change in [
        {"department": "People"},
        {"metric": "sick"},
        {"start_month": "2025-01"},
    ]:
        with pytest.raises(ApprovalRequired):
            tools.run_leave_report(state["turn_id"], 1, **{**args, **change})
    for turn, version in [("other", 1), (state["turn_id"], 2)]:
        with pytest.raises(ApprovalRequired):
            tools.delegate(turn, version, "sql", call)
    runtime.complete(tid, state["turn_id"], 1, "11 days")
    fresh = runtime.start_turn(tid, "next", "Next question")
    assert fresh["turn_id"] != state["turn_id"] and fresh["plan"] is None
    assert fresh["approval_decision"] is None


def test_restart_clarification_and_approval(tmp_path, employee_db, proposal):
    path = tmp_path / "persistent"
    runtime = ThreadRuntime(path, db_path=employee_db)
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.clarify(tid, "clarification", "Which period?")
    assert state["status"] == "needs_clarification"
    runtime.close()
    runtime = ThreadRuntime(path, db_path=employee_db)
    assert runtime.get(tid)["pending_interrupt"] == state["pending_interrupt"]
    state = runtime.decide(tid, decision(state, "clarify", feedback="Q3 2025"))
    assert (
        state["status"] == "planning" and state["messages"][-1]["content"] == "Q3 2025"
    )
    state = runtime.propose(tid, "plan", proposal)
    runtime.close()
    runtime = ThreadRuntime(path, db_path=employee_db)
    assert runtime.get(tid)["pending_interrupt"] == state["pending_interrupt"]
    state = runtime.decide(tid, decision(state, request_id="approve"))
    assert state["status"] == "running"
    runtime.close()


def test_revise_cancel_stale_and_duplicate(runtime, proposal):
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p1", proposal)
    old = decision(state, request_id="old")
    request = decision(state, "request_changes", feedback="Use People")
    revised = runtime.decide(tid, request)
    assert revised["status"] == "planning"
    assert runtime.decide(tid, request) == revised
    with pytest.raises(Conflict):
        runtime.decide(tid, old)
    proposal["leave_reports"][0]["department"] = "People"
    state = runtime.propose(tid, "p2", proposal)
    assert state["plan_version"] == 2
    with pytest.raises(ApprovalRequired):
        runtime.tools(tid).run_leave_report(
            state["turn_id"], 2, **proposal["leave_reports"][0]
        )
    state = runtime.decide(tid, decision(state, "cancel", request_id="cancel"))
    assert (
        state["status"] == "cancelled" and runtime.get(tid)["pending_interrupt"] is None
    )
    with pytest.raises(Conflict):
        runtime.decide(tid, old)
    with pytest.raises(ApprovalRequired):
        runtime.tools(tid).delegate(state["turn_id"], 2, "sql", Mock())


def test_concurrent_double_click_and_steps(runtime, proposal):
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p", proposal)
    request = decision(state)

    def decide_once(_):
        try:
            return runtime.decide(tid, request)
        except Conflict:
            return (
                None  # An in-flight duplicate receives busy; replay after completion.
            )

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(decide_once, range(2)))
    completed = [result for result in results if result is not None]
    assert completed and all(result == completed[0] for result in completed)
    assert runtime.decide(tid, request) == completed[0]
    operation = Mock(return_value={"answer": 11})
    with ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(
                lambda _: runtime.execute_step(
                    tid, state["turn_id"], 1, "sql", "sql", operation
                ),
                range(2),
            )
        )
    assert operation.call_count == 1 and results == [{"answer": 11}] * 2
    with pytest.raises(Conflict):
        runtime.decide(tid, decision(state, request_id="different"))
    with pytest.raises(Conflict):
        runtime.start_turn(tid, "question", "Different question")


def test_threads_do_not_share_scope(runtime, proposal):
    first, second = begin(runtime), begin(runtime)
    first = runtime.propose(first["thread_id"], "p", proposal)
    runtime.decide(first["thread_id"], decision(first))
    with pytest.raises(ApprovalRequired):
        runtime.tools(second["thread_id"]).delegate(first["turn_id"], 1, "sql", Mock())
    assert runtime.get(second["thread_id"])["plan"] is None


def test_provider_retry_preserves_results(runtime, proposal):
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p", proposal)
    runtime.decide(tid, decision(state))
    runtime.execute_step(tid, state["turn_id"], 1, "first", "sql", lambda tools: 11)
    operation = Mock(side_effect=[TimeoutError("secret"), 12])
    assert (
        runtime.execute_step(tid, state["turn_id"], 1, "second", "sql", operation)
        is None
    )
    failed = runtime.get(tid)
    assert failed["status"] == "failed" and "secret" not in str(failed)
    assert (
        runtime.execute_step(tid, state["turn_id"], 1, "second", "sql", operation) == 12
    )
    assert len(runtime.get(tid)["result_references"]) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"specialists": ["documents"]},
        {"steps": []},
        {"goal": ""},
        {"approved": True},
        {"document_ids": ["policy"]},
    ],
)
def test_invalid_plan(proposal, changes):
    with pytest.raises(ValidationError):
        PlanProposal.model_validate({**proposal, **changes})


def test_document_and_employee_guards(runtime, proposal):
    proposal.update(
        specialists=["sql", "documents"],
        document_ids=["policy"],
        employee_searches=[{"department": "Engineering"}],
    )
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p", proposal)
    runtime.decide(tid, decision(state))
    retrieve = Mock(return_value={"excerpt": "Fictional policy"})
    tools = runtime.tools(tid, retrieve=retrieve)
    assert (
        tools.find_employees(state["turn_id"], 1, department="Engineering")["row_count"]
        > 0
    )
    with pytest.raises(ApprovalRequired):
        tools.find_employees(state["turn_id"], 1)
    with pytest.raises(ApprovalRequired):
        tools.retrieve_documents(state["turn_id"], 1, ["other"], "entitlement")
    retrieve.assert_not_called()
    assert tools.retrieve_documents(state["turn_id"], 1, ["policy"], "entitlement")[
        "excerpt"
    ]


def test_cancel_after_failure_blocks_retry(runtime, proposal):
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p", proposal)
    runtime.decide(tid, decision(state))
    runtime.execute_step(
        tid, state["turn_id"], 1, "step", "sql", Mock(side_effect=TimeoutError())
    )
    request = DecisionRequest(
        client_request_id="cancel",
        turn_id=state["turn_id"],
        plan_version=1,
        interrupt_id="",
        decision="cancel",
    )
    assert runtime.decide(tid, request)["status"] == "cancelled"
    operation = Mock()
    with pytest.raises(ApprovalRequired):
        runtime.execute_step(tid, state["turn_id"], 1, "step", "sql", operation)
    operation.assert_not_called()


def test_unavailable_coverage_requires_fresh_review(runtime, proposal):
    proposal["leave_reports"][0].update(start_month="2026-01", end_month="2026-03")
    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p", proposal)
    runtime.decide(tid, decision(state))
    runtime.execute_step(
        tid,
        state["turn_id"],
        1,
        "sql",
        "sql",
        lambda tools: tools.run_leave_report(
            state["turn_id"], 1, **proposal["leave_reports"][0]
        ),
    )
    state = runtime.get(tid)
    assert (
        state["status"] == "needs_clarification" and state["approval_decision"] is None
    )
    state = runtime.decide(
        tid, decision(state, "clarify", request_id="period", feedback="Use 2025")
    )
    assert state["status"] == "planning"


def test_interrupt_and_application_errors_propagate(runtime, proposal):
    from langgraph.errors import GraphInterrupt
    from langgraph.types import Interrupt

    state = begin(runtime)
    tid = state["thread_id"]
    state = runtime.propose(tid, "p", proposal)
    runtime.decide(tid, decision(state))
    for error in [
        ValueError("bug"),
        GraphInterrupt((Interrupt({"question": "period"}),)),
    ]:
        with pytest.raises(type(error)):
            runtime.execute_step(
                tid, state["turn_id"], 1, "step", "sql", Mock(side_effect=error)
            )
