"""Approved policy questions must produce visible answers or explicit failures."""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage, ToolMessage
from test_agents import approve, call, proposal, providers

from app.conversation import answer_text
from app.runtime import ThreadRuntime


@pytest.mark.parametrize(
    "content,expected",
    [
        ("  Answer  ", "Answer"),
        (" \n", ""),
        ([], ""),
        ([{"type": "reasoning", "text": "private reasoning"}], ""),
        ([{"type": "text", "text": " Policy answer "}], "Policy answer"),
    ],
)
def test_visible_answer_text(content, expected):
    assert answer_text(content) == expected


@pytest.mark.parametrize("empty_response", ["", " \n", []])
@pytest.mark.parametrize("has_evidence", [True, False])
def test_document_answer_recovers_empty_response_after_approval(
    tmp_path, employee_db, empty_response, has_evidence
):
    plan = proposal(["documents"])
    retrieval = Mock(
        return_value={
            "status": "ready" if has_evidence else "insufficient_evidence",
            "excerpts": [
                {
                    "filename": "leave_policy.pdf",
                    "page": 2,
                    "document_id": "leave-policy",
                    "chunk_id": "p2",
                    "score": 0.1,
                    "snippet": "Annual entitlement is 24 days.",
                }
            ]
            if has_evidence
            else [],
        }
    )
    answer = (
        "Annual entitlement is 24 days (leave_policy.pdf, PDF page 2)."
        if has_evidence
        else "I could not find enough evidence in the selected policy."
    )

    def corrected(messages):
        assert "response has no visible answer" in str(messages)
        return AIMessage(content=answer)

    runtime = ThreadRuntime(
        tmp_path,
        db_path=employee_db,
        retrieve=retrieval,
        providers=providers(
            {
                "parent": [
                    call("submit_plan", plan=plan),
                    call(
                        "task",
                        subagent_type="documents",
                        description="Read approved policy",
                    ),
                    AIMessage(content=empty_response),
                    corrected,
                ],
                "documents": [
                    call(
                        "search_policy_documents",
                        query="leave policy",
                        document_ids=["leave-policy"],
                    ),
                    lambda messages: AIMessage(content=messages[-1].content),
                ],
            }
        ),
    )
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"], "q", "What is the leave policy?"
        )
        assert state["status"] == "awaiting_approval"
        retrieval.assert_not_called()
        state = approve(runtime, state)
        assert state["status"] == "completed"
        assert state["messages"][-1]["content"] == answer
        assert state["messages"][-2]["content"] == "Approved"
        retrieval.assert_called_once()
    finally:
        runtime.close()


def test_document_rate_limit_retry_preserves_approval_and_evidence(
    tmp_path, employee_db
):
    plan = proposal(["documents"])
    retrieval = Mock(
        return_value={
            "status": "ready",
            "excerpts": [
                {
                    "filename": "policy.pdf",
                    "page": 1,
                    "document_id": "leave-policy",
                    "chunk_id": "p1",
                    "score": 0.1,
                    "snippet": "Annual leave: 24 days.",
                }
            ],
        }
    )
    error = RateLimitError(
        "rate limited",
        response=httpx.Response(
            429, request=httpx.Request("POST", "https://example.test")
        ),
        body={},
    )
    clients = providers(
        {
            "parent": [
                call("submit_plan", plan=plan),
                call(
                    "task",
                    subagent_type="documents",
                    description="Read approved policy",
                ),
                error,
                AIMessage(content="Annual leave is 24 days (policy.pdf, PDF page 1)."),
            ],
            "documents": [
                call(
                    "search_policy_documents",
                    query="leave policy",
                    document_ids=["leave-policy"],
                ),
                lambda messages: AIMessage(content=messages[-1].content),
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path, db_path=employee_db, providers=clients, retrieve=retrieval
    )
    try:
        state = approve(
            runtime,
            runtime.start_turn(
                runtime.create_thread()["thread_id"], "q", "Leave policy?"
            ),
        )
        assert state["status"] == "failed"
        assert state["error"]["code"] == "rate_limit"
        assert state["error"]["retryable"]
        assert state["approval_decision"] == "approve"
        state = runtime.retry_agent(state["thread_id"], "retry")
        assert state["status"] == "completed"
        assert "24 days" in state["messages"][-1]["content"]
        assert state["plan_version"] == 1
        retrieval.assert_called_once()
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "message",
    [AIMessage(content=""), ToolMessage(content="raw evidence", tool_call_id="read")],
)
def test_runtime_never_completes_without_a_final_answer(tmp_path, employee_db, message):
    runtime = ThreadRuntime(tmp_path, db_path=employee_db)
    try:
        state = runtime.create_thread()
        state.update(turn_id="turn", run_id="run")
        snapshot = SimpleNamespace(tasks=[], values={"messages": [message]})
        state = runtime._finish_agent(state, snapshot)
        assert state["status"] == "failed"
        assert state["error"]["code"] == "empty_answer"
        assert state["messages"] == []
    finally:
        runtime.close()


def test_repeated_empty_document_answers_fail_explicitly(tmp_path, employee_db):
    clients = providers({"parent": [AIMessage(content="") for _ in range(3)]})
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"], "q", "Leave policy?"
        )
        assert state["status"] == "failed"
        assert state["error"]["code"] == "execution_incomplete"
        assert len(clients.gemini_chat.seen) == 3
        assert all(m["role"] == "user" for m in state["messages"])
    finally:
        runtime.close()
