"""Policy-only turns bypass planning and preserve evidence across retries."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage

from app.document_rag import is_policy_question
from app.logging_config import JsonFormatter
from app.runtime import ThreadRuntime

QUESTION = "How many earned, casual and sick leave days do employees receive annually?"


@pytest.mark.parametrize(
    "question",
    [
        QUESTION,
        "What is the leave policy?",
        "Annual leave allowance?",
        "Explain the handbook",
    ],
)
def test_policy_routing(question):
    assert is_policy_question(question)


@pytest.mark.parametrize(
    "question",
    [
        "How many employees?",
        "Leave taken by employee 1 and the policy entitlement",
        "Compare department leave with policy",
        "List all employees",
        "What is my remaining leave balance?",
        "Calculate 2 + 2",
        "Find employee_id 12",
        "Policy and employee report",
    ],
)
def test_reports_and_other_requests_keep_existing_routing(question):
    assert not is_policy_question(question)


@pytest.fixture
def rag_runtime(tmp_path, employee_db):
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="Earned: 24 days (policy.pdf, PDF page 1)."
    )
    retrieval = Mock(
        return_value={
            "status": "ready",
            "excerpts": [
                {
                    "filename": "policy.pdf",
                    "page": 1,
                    "document_id": "policy",
                    "snippet": "Earned: 24 days",
                    "chunk_id": "one",
                    "score": 0.1,
                }
            ],
        }
    )
    runtime = ThreadRuntime(
        tmp_path,
        db_path=employee_db,
        providers=SimpleNamespace(gemini_chat=model),
        retrieve=retrieval,
    )
    runtime.documents = Mock()
    runtime.documents.catalog.return_value = [
        {"document_id": "policy", "available": True},
        {"document_id": "unindexed", "available": False},
    ]
    runtime.documents.available.return_value = True
    yield runtime, model, retrieval
    runtime.close()


def start(runtime, request="q"):
    return runtime.start_turn(runtime.create_thread()["thread_id"], request, QUESTION)


def test_policy_answer_uses_dedicated_document_client(rag_runtime):
    runtime, planner, _ = rag_runtime
    documents = Mock()
    documents.invoke.return_value = planner.invoke.return_value
    runtime.providers.document_chat = documents
    assert start(runtime)["status"] == "completed"
    documents.invoke.assert_called_once()
    planner.invoke.assert_not_called()


def test_policy_uses_one_call_no_plan_and_verified_citations(rag_runtime):
    runtime, model, retrieval = rag_runtime
    with patch(
        "app.hr_agent.create_hr_agent", side_effect=AssertionError("No planner")
    ):
        state = start(runtime)
    assert state["status"] == "completed"
    assert state["plan"] is None and state["pending_interrupt"] is None
    assert state["approval_decision"] is None
    model.invoke.assert_called_once()
    retrieval.assert_called_once_with(
        query=QUESTION,
        document_ids=["policy"],
        approved_document_ids=["policy"],
        top_k=5,
    )
    prompt = model.invoke.call_args.args[0]
    assert json.loads(prompt[1].content)["excerpts"][0]["snippet"] == "Earned: 24 days"
    assert state["message_sources"]["1"][0]["url"] == "/documents/policy/file#page=1"
    assert runtime.activity(state["thread_id"])["stage"] == "completed"
    runtime.start_turn(state["thread_id"], "next", "What is the leave policy?")
    assert retrieval.call_count == 2


@pytest.mark.parametrize("no_documents", [True, False])
def test_no_evidence_uses_zero_model_calls(rag_runtime, no_documents):
    runtime, model, retrieval = rag_runtime
    if no_documents:
        runtime.documents.catalog.return_value = []
    else:
        retrieval.return_value = {"status": "insufficient_evidence", "excerpts": []}
    state = start(runtime)
    assert state["status"] == "completed"
    model.invoke.assert_not_called()
    assert retrieval.call_count == (0 if no_documents else 1)


def test_rate_limit_retry_reuses_saved_chunks_even_after_restart(
    rag_runtime, tmp_path, employee_db
):
    runtime, model, retrieval = rag_runtime
    model.invoke.side_effect = RateLimitError(
        "private",
        response=httpx.Response(
            429, request=httpx.Request("POST", "https://example.test")
        ),
        body={},
    )
    state = start(runtime)
    assert state["error"]["code"] == "rate_limit"
    assert "private" not in json.dumps(state)
    model.invoke.side_effect = None
    restarted = ThreadRuntime(
        tmp_path, db_path=employee_db, providers=runtime.providers, retrieve=retrieval
    )
    restarted.documents = runtime.documents
    try:
        state = restarted.retry_agent(state["thread_id"], "retry")
        assert state["status"] == "completed"
        assert model.invoke.call_count == 2
        retrieval.assert_called_once()
    finally:
        restarted.close()


def test_removed_document_is_not_answered_from_cache(rag_runtime):
    runtime, model, _ = rag_runtime
    model.invoke.side_effect = TimeoutError()
    state = start(runtime)
    runtime.documents.available.return_value = False
    state = runtime.retry_agent(state["thread_id"], "retry")
    assert state["error"]["code"] == "document_removed"
    assert model.invoke.call_count == 1


@pytest.mark.parametrize(
    "response",
    [
        AIMessage(content='{"name":"submit_plan","parameters":{}}'),
        AIMessage(content=""),
        AIMessage(
            content="", tool_calls=[{"name": "submit_plan", "args": {}, "id": "x"}]
        ),
    ],
)
def test_invalid_answers_fail_without_another_model_call(rag_runtime, response):
    runtime, model, _ = rag_runtime
    model.invoke.return_value = response
    state = start(runtime)
    assert state["status"] == "failed"
    assert state["error"]["code"] == "empty_answer"
    model.invoke.assert_called_once()


def test_retrieval_failure_does_not_call_model(rag_runtime):
    runtime, model, retrieval = rag_runtime
    retrieval.side_effect = TimeoutError()
    state = start(runtime)
    assert state["error"]["code"] == "timeout"
    model.invoke.assert_not_called()
    retrieval.side_effect = None
    assert runtime.retry_agent(state["thread_id"], "retry")["status"] == "completed"


def test_model_lifecycle_logs_are_countable_and_private(rag_runtime, caplog):
    from app.activity import ActivityCallback

    runtime, _, _ = rag_runtime
    state = runtime.create_thread()
    callback = ActivityCallback(runtime.metadata, state["thread_id"], "run")
    with caplog.at_level(logging.INFO, logger="app"):
        callback.on_chat_model_start({}, [["private prompt"]])
        callback.on_llm_end(Mock())
        callback.on_llm_error(TimeoutError("private key"))
    records = [r for r in caplog.records if r.message.startswith("llm_call_")]
    assert [r.message for r in records] == [
        "llm_call_started",
        "llm_call_completed",
        "llm_call_failed",
    ]
    events = [json.loads(JsonFormatter().format(r)) for r in records]
    assert all(
        e["thread_id"] == state["thread_id"] and e["run_id"] == "run" for e in events
    )
    assert events[-1]["error_code"] == "timeout"
    assert "private" not in json.dumps(events)


def test_department_policy_mix_keeps_planner(rag_runtime):
    runtime, model, retrieval = rag_runtime
    with patch("app.hr_agent.create_hr_agent") as factory:
        factory.return_value.stream.return_value = []
        factory.return_value.get_state.return_value = SimpleNamespace(
            tasks=[], values={"messages": [AIMessage(content="Which period?")]}
        )
        state = runtime.start_turn(
            runtime.create_thread()["thread_id"],
            "q",
            "Engineering leave and entitlement?",
        )
    factory.assert_called_once()
    retrieval.assert_not_called()
    model.invoke.assert_not_called()
    assert state.get("execution_mode") is None


@pytest.mark.parametrize("question", [
    "what is remote work policy for company ?",
    "What is the hybrid work policy?",
    "Can I work from home?",
])
def test_work_model_words_in_policy_questions_bypass_planner(rag_runtime, question):
    runtime, model, retrieval = rag_runtime
    with patch("app.sql_tools.get_employee_filter_values", return_value={
        "office_city": ["Bengaluru"], "department": ["Engineering"],
        "work_model": ["Remote", "Hybrid", "Office"],
    }), patch("app.hr_agent.create_hr_agent", side_effect=AssertionError("Unexpected planner")):
        state = runtime.start_turn(runtime.create_thread()["thread_id"], "q", question)
    assert state["status"] == "completed"
    assert state["execution_mode"] == "document_rag"
    assert state["pending_interrupt"] is None
    retrieval.assert_called_once()
    model.invoke.assert_called_once()


def test_department_guard_still_applies_to_remote_policy(rag_runtime):
    runtime, _, _ = rag_runtime
    with patch("app.sql_tools.get_employee_filter_values", return_value={
        "department": ["Engineering"], "work_model": ["Remote"],
    }):
        assert runtime._mentions_employee_filter("Engineering remote work policy")
        assert not runtime._mentions_employee_filter("Remote work policy")
