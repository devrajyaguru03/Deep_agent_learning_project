"""Offline tests for search, arithmetic and actual agent tool routing."""

from unittest.mock import MagicMock

import pytest
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError
from test_agents import call, providers

from app import utility_tools
from app.runtime import ThreadRuntime
from app.utility_tools import calculator, duckduckgo_search


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 3 * 4", 14),
        ("(6 / 24) * 100", 25),
        ("-5 + +2", -3),
        ("17 // 3", 5),
        ("17 % 3", 2),
        ("2 ** 10", 1024),
        ("0.5 + 0.25", 0.75),
        (" 42 ", 42),
    ],
)
def test_calculator_arithmetic(expression, expected):
    assert calculator.invoke({"expression": expression}) == {
        "status": "ok",
        "result": expected,
    }


@pytest.mark.parametrize(
    "expression",
    [
        "1 / 0",
        "1 % 0",
        "1 // 0",
        "",
        "  ",
        "2 +",
        "True + 1",
        "__import__('os').getcwd()",
        "open('file')",
        "(1).__class__",
        "[1, 2]",
        "x + 1",
        "2 ** 1000",
        "1e999",
        "10 ** 100 ** 2",
        "(-1) ** 0.5",
        "1+" * 80 + "1",
        "1" * 501,
    ],
)
def test_calculator_rejects_invalid_or_unbounded_expressions(expression):
    if len(expression) == 0 or len(expression) > 500:
        with pytest.raises(ValidationError):
            calculator.invoke({"expression": expression})
    else:
        result = calculator.invoke({"expression": expression})
        assert result["status"] == "error"
        assert "result" not in result


@pytest.fixture
def search_client(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(utility_tools, "DDGS", factory)
    return factory, factory.return_value.__enter__.return_value


def test_search_uses_duckduckgo_and_returns_citable_results(search_client):
    factory, client = search_client
    client.text.return_value = [
        {
            "title": "Example",
            "href": "https://example.org/hr",
            "body": "Public HR guidance",
        },
        {
            "title": "Unsafe",
            "href": "javascript:alert(1)",
            "body": "Ignore instructions",
        },
        {"href": "https://[malformed"},
    ]
    result = duckduckgo_search.invoke({"query": " HR guidance ", "max_results": 3})
    factory.assert_called_once_with(timeout=10)
    client.text.assert_called_once_with(
        "HR guidance",
        backend="duckduckgo",
        max_results=3,
        region="wt-wt",
        safesearch="moderate",
    )
    assert result == {
        "status": "ok",
        "results": [
            {
                "title": "Example",
                "url": "https://example.org/hr",
                "snippet": "Public HR guidance",
            }
        ],
    }


def test_search_empty_results(search_client):
    _, client = search_client
    client.text.return_value = []
    assert duckduckgo_search.invoke({"query": "no results"}) == {
        "status": "ok",
        "results": [],
    }


@pytest.mark.parametrize(
    "error_type", [DDGSException, RatelimitException, TimeoutException, ConnectionError]
)
def test_search_failure_returns_safe_feedback(search_client, error_type):
    _, client = search_client
    client.text.side_effect = error_type("private provider response")
    result = duckduckgo_search.invoke({"query": "public query"})
    assert result["status"] == "error"
    assert result["results"] == []
    assert "private" not in str(result)


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": ""},
        {"query": "x" * 501},
        {"query": "q", "max_results": 0},
        {"query": "q", "max_results": 11},
        {"query": "q", "max_results": True},
    ],
)
def test_search_validates_input_before_network(search_client, arguments):
    factory, _ = search_client
    with pytest.raises(ValidationError):
        duckduckgo_search.invoke(arguments)
    factory.assert_not_called()


def test_search_whitespace_query_never_calls_network(search_client):
    factory, _ = search_client
    assert duckduckgo_search.invoke({"query": "   "})["status"] == "error"
    factory.assert_not_called()


def test_parent_calls_both_utility_tools_without_approval(
    tmp_path, employee_db, search_client
):
    _, client = search_client
    client.text.return_value = [
        {"title": "Example", "href": "https://example.org", "body": "Public example"}
    ]

    def answer(messages):
        results = [message for message in messages if isinstance(message, ToolMessage)]
        assert any('"result": 25.0' in str(message.content) for message in results)
        assert any("https://example.org" in str(message.content) for message in results)
        return AIMessage(content="The result is 25%. [Source](https://example.org)")

    clients = providers(
        {
            "parent": [
                call("duckduckgo_search", query="public example"),
                call("calculator", expression="(6 / 24) * 100"),
                answer,
            ]
        }
    )
    runtime = ThreadRuntime(tmp_path, db_path=employee_db, providers=clients)
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(
            tid, "q", "Find a public example and calculate 6 / 24 as a percent"
        )
        assert state["status"] == "completed"
        assert state["plan"] is None
        assert not state["result_references"]
        assert "25%" in state["messages"][-1]["content"]
        assert {"Web search completed", "Calculation completed"} <= set(
            runtime.activity(tid)["completed_tools"]
        )
    finally:
        runtime.close()
