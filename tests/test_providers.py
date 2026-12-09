"""Offline provider contracts; no real credentials or network requests."""

import json
from copy import deepcopy
from unittest.mock import Mock

import httpx
import pytest
from langchain.messages import AIMessage, ToolMessage
from langchain_core.exceptions import ModelAuthenticationError, ModelNotFoundError
from langgraph.types import interrupt
from pydantic import ValidationError

from app import agents, check_providers
from app.provider_runtime import execute_provider_step, provider_error
from app.settings import Settings


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        google_api_key="fake-google",
        groq_api_key="fake-groq",
        gemini_chat_model="sample-gemini",
        groq_chat_model="sample-groq",
        gemini_embedding_model="models/sample-embedding",
    )


@pytest.mark.parametrize(
    "factory,model,key",
    [
        ("create_gemini_chat", "gemini_chat_model", "google_api_key"),
        ("create_groq_chat", "groq_chat_model", "groq_api_key"),
    ],
)
def test_chat_factories(settings, factory, model, key):
    client = getattr(agents, factory)(settings)
    assert (getattr(client, "model", None) or client.model_name) == getattr(
        settings, model
    )
    assert (
        client.timeout == 30
        if factory == "create_gemini_chat"
        else client.request_timeout == 30
    )
    assert client.max_retries == (3 if factory == "create_gemini_chat" else 2)
    # ChatGroq normalizes zero to a near-zero positive value.
    assert client.temperature == pytest.approx(0, abs=1e-7)
    assert (
        client.max_output_tokens
        if factory == "create_gemini_chat"
        else client.max_tokens
    ) == 2048
    assert "fake-" not in repr(settings)


def test_initialization_loads_only_when_called(settings, monkeypatch):
    load = Mock(return_value=settings)
    monkeypatch.setattr("app.settings.load_settings", load)
    factories = [Mock(return_value=object()) for _ in range(3)]
    for name, factory in zip(
        ["create_gemini_chat", "create_groq_chat", "create_embeddings"],
        factories,
    ):
        monkeypatch.setattr(agents, name, factory)
    assert not load.called
    clients = agents.initialize_providers()
    load.assert_called_once_with()
    for factory in factories:
        factory.assert_called_once_with(settings)
    assert clients.embeddings is factories[2].return_value
    assert clients.document_chat is None


@pytest.mark.parametrize("dedicated_planner", [False, True])
def test_document_key_selects_groq_with_planner(settings, tmp_path, monkeypatch, dedicated_planner):
    path = tmp_path / ".env"
    path.write_text(
        "GROQ_DOCUMENT_API_KEY=fake-document\n"
        + ("GROQ_PLANNER_API_KEY=fake-planner\n" if dedicated_planner else "")
    )
    config = Settings(_env_file=path, **settings.model_dump(exclude={"groq_document_api_key", "groq_planner_api_key"}))
    monkeypatch.setattr(agents, "create_embeddings", Mock())
    clients = agents.initialize_providers(config)
    assert clients.document_chat.groq_api_key.get_secret_value() == "fake-document"
    assert clients.document_chat.model_name == settings.groq_chat_model
    assert clients.groq_chat.groq_api_key.get_secret_value() == "fake-groq"
    if dedicated_planner:
        assert clients.gemini_chat is None
        assert clients.planner_chat.groq_api_key.get_secret_value() == "fake-planner"
    else:
        assert clients.gemini_chat is not None
        assert clients.planner_chat is None
    assert "fake-document" not in repr(config)


def test_separate_groq_keys_from_env_file(settings, tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "GROQ_SQL_API_KEY=fake-sql\n"
        "GROQ_PLANNER_API_KEY=fake-planner\n"
        "GROQ_PLANNER_MODEL=sample-planner\n"
    )
    values = settings.model_dump(
        exclude={"groq_api_key", "groq_planner_api_key", "groq_planner_model"}
    )
    config = Settings(_env_file=path, **values)
    sql = agents.create_groq_chat(config)
    planner = agents.create_groq_planner(config)
    assert sql.groq_api_key.get_secret_value() == "fake-sql"
    assert planner.groq_api_key.get_secret_value() == "fake-planner"
    assert sql.model_name == "sample-groq"
    assert planner.model_name == "sample-planner"
    assert planner.request_timeout == config.provider_timeout_seconds
    assert planner.max_retries == config.provider_max_retries
    assert "fake-planner" not in repr(config)


def test_groq_planner_default_model_and_shared_key(settings):
    planner = agents.create_groq_planner(settings)
    assert planner.groq_api_key.get_secret_value() == "fake-groq"
    assert planner.model_name == settings.groq_chat_model
    config = Settings(
        _env_file=None,
        **{**settings.model_dump(), "groq_planner_api_key": "fake-planner"},
    )
    assert agents.create_groq_planner(config).model_name == config.groq_chat_model


@pytest.mark.parametrize(
    "field,value",
    [("groq_planner_api_key", ""), ("groq_planner_model", " ")],
)
def test_invalid_groq_planner_config(settings, field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{**settings.model_dump(), field: value})


def test_initialization_uses_groq_planner_without_gemini_chat(settings, monkeypatch):
    from pydantic import SecretStr

    settings.groq_planner_api_key = SecretStr("fake-planner")
    gemini = Mock(side_effect=AssertionError("Gemini chat must not be initialized"))
    monkeypatch.setattr(agents, "create_gemini_chat", gemini)
    monkeypatch.setattr(agents, "create_embeddings", Mock(return_value=object()))
    clients = agents.initialize_providers(settings)
    assert clients.gemini_chat is None
    assert clients.planner_chat.groq_api_key.get_secret_value() == "fake-planner"
    assert clients.groq_chat.groq_api_key.get_secret_value() == "fake-groq"
    gemini.assert_not_called()


@pytest.mark.parametrize(
    "google_key,gemini_model", [(None, None), (None, "sample-gemini"), ("fake", None)]
)
def test_shared_groq_initialization_without_gemini(
    settings, monkeypatch, google_key, gemini_model
):
    config = Settings(
        _env_file=None,
        **{
            **settings.model_dump(),
            "google_api_key": google_key,
            "gemini_chat_model": gemini_model,
            "groq_planner_api_key": None,
            "groq_planner_model": "sample-planner",
        },
    )
    gemini = Mock(side_effect=AssertionError("Gemini must not be initialized"))
    monkeypatch.setattr(agents, "create_gemini_chat", gemini)
    embeddings = Mock(return_value=object())
    monkeypatch.setattr(agents, "create_embeddings", embeddings)
    clients = agents.initialize_providers(config)
    assert clients.gemini_chat is None
    assert clients.planner_chat.model_name == "sample-planner"
    assert clients.planner_chat.groq_api_key.get_secret_value() == "fake-groq"
    assert clients.groq_chat.groq_api_key.get_secret_value() == "fake-groq"
    embeddings.assert_called_once_with(config)
    gemini.assert_not_called()


def test_groq_only_env_file_loads_without_google_settings(tmp_path, monkeypatch):
    from app import settings as settings_module

    for name in (
        "GOOGLE_API_KEY",
        "GEMINI_CHAT_MODEL",
        "GROQ_API_KEY",
        "GROQ_SQL_API_KEY",
        "GROQ_CHAT_MODEL",
        "GROQ_PLANNER_API_KEY",
        "GROQ_PLANNER_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / ".env"
    path.write_text(
        "GROQ_API_KEY=fake-groq\n"
        "GROQ_CHAT_MODEL=sample-groq\n"
        "EMBEDDING_MODEL=BAAI/bge-small-en-v1.5\n"
    )
    config = Settings(_env_file=path)
    assert config.google_api_key is None
    assert config.gemini_chat_model is None
    assert config.embedding_model == "BAAI/bge-small-en-v1.5"
    with pytest.raises(ValueError, match="GOOGLE_API_KEY and GEMINI_CHAT_MODEL"):
        agents.create_gemini_chat(config)
    path.write_text("GROQ_CHAT_MODEL=sample-groq\n")
    monkeypatch.setattr(settings_module, "Settings", lambda: Settings(_env_file=path))
    with pytest.raises(settings_module.ConfigurationError, match="GROQ_SQL_API_KEY"):
        settings_module.load_settings()


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_typed_tool_round_trip(provider):
    model = Mock()
    first = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "count_sample_days",
                "args": {"weeks": 6},
                "id": provider + "-call",
            }
        ],
    )
    model.bind_tools.return_value.invoke.side_effect = [first, AIMessage(content="42")]
    assert check_providers.check_chat(model) == "tool call and result verified"
    tools = model.bind_tools.call_args_list[0].args[0]
    assert (
        tools[0].args_schema.model_json_schema()["properties"]["weeks"]["type"]
        == "integer"
    )
    messages = model.bind_tools.return_value.invoke.call_args_list[1].args[0]
    assert messages[1] is first
    assert isinstance(messages[2], ToolMessage)
    assert messages[2].content == "42"
    assert messages[2].tool_call_id == provider + "-call"


@pytest.mark.parametrize(
    "first,answer",
    [
        (AIMessage(content="no call"), AIMessage(content="42")),
        (
            AIMessage(
                content="", tool_calls=[{"name": "wrong", "args": {}, "id": "1"}]
            ),
            AIMessage(content="42"),
        ),
        (
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "count_sample_days", "args": {"weeks": 5}, "id": "1"}
                ],
            ),
            AIMessage(content="42"),
        ),
        (
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "count_sample_days", "args": {"weeks": 6}, "id": "1"}
                ],
            ),
            AIMessage(content="41"),
        ),
    ],
)
def test_tool_check_rejects_bad_round_trip(first, answer):
    model = Mock()
    model.bind_tools.return_value.invoke.side_effect = [first, answer]
    with pytest.raises(RuntimeError):
        check_providers.check_chat(model)


def test_embedding_transport_and_dimensions(settings):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        body = requests[-1]
        count = len(body.get("requests", []))
        if count:
            return httpx.Response(
                200, json={"embeddings": [{"values": [0.1, 0.2, 0.3]}] * count}
            )
        return httpx.Response(200, json={"embedding": {"values": [0.1, 0.2, 0.3]}})

    client = agents.BoundedGeminiEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key="fake",
        vertexai=False,
        client_args={"transport": httpx.MockTransport(respond)},
    )
    assert check_providers.check_embeddings(settings, client).endswith("3 dimensions")
    assert requests[0]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert requests[-1]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_embedding_request_bounds(settings):
    settings.provider_timeout_seconds = 12
    settings.provider_max_retries = 0
    client = agents.create_gemini_embeddings(settings)
    config = client._build_config(task_type="retrieval_query")
    assert config.http_options.timeout == 12000
    assert config.http_options.retry_options.attempts == 1
    assert config.task_type == "RETRIEVAL_QUERY"


@pytest.mark.parametrize(
    "documents,query",
    [
        ([], [1.0]),
        ([[1.0], [1.0]], []),
        ([[1.0], [1.0, 2.0]], [1.0]),
        ([[float("nan")], [1.0]], [1.0]),
    ],
)
def test_invalid_embeddings(settings, documents, query):
    client = Mock()
    client.embed_documents.return_value = documents
    client.embed_query.return_value = query
    with pytest.raises(RuntimeError, match="incompatible dimensions"):
        check_providers.check_embeddings(settings, client)


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider_timeout_seconds", 0),
        ("provider_timeout_seconds", 301),
        ("provider_max_retries", -1),
        ("provider_max_retries", 6),
        ("provider_max_output_tokens", 255),
        ("provider_max_output_tokens", 8193),
    ],
)
def test_invalid_request_bounds(settings, field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{**settings.model_dump(), field: value})


@pytest.mark.parametrize(
    "error,code,retryable",
    [
        (ModelAuthenticationError("secret"), "authentication", False),
        (ModelNotFoundError("secret"), "model_unavailable", False),
        (TimeoutError("secret"), "timeout", True),
        (ConnectionError("secret"), "unavailable", True),
    ],
)
def test_safe_errors(error, code, retryable):
    result = provider_error("Gemini", error)
    assert result["code"] == code
    assert result["retryable"] is retryable
    assert "secret" not in json.dumps(result)


@pytest.mark.parametrize(
    "status,code",
    [
        (400, "invalid_request"),
        (401, "authentication"),
        (403, "authentication"),
        (404, "model_unavailable"),
        (413, "request_too_large"),
        (429, "rate_limit"),
        (503, "unavailable"),
    ],
)
def test_wrapped_sdk_status(status, code):
    inner = RuntimeError("secret")
    inner.code = status
    outer = RuntimeError("secret wrapper")
    outer.__cause__ = inner
    assert provider_error("Gemini", outer)["code"] == code


def test_failure_and_retry_preserve_scope_and_results():
    state = {
        "thread_id": "t1",
        "turn_id": "turn1",
        "plan_version": 1,
        "approved_scope": {"department": "Engineering"},
        "status": "running",
        "completed_results": {"sql": {"leave_days": 11.0}},
    }
    original = deepcopy(state)
    operation = Mock(side_effect=[TimeoutError("secret"), {"answer": "policy"}])
    failed = execute_provider_step(state, "policy", "Gemini", operation)
    assert state == original
    assert failed["status"] == "failed" and failed["error"]["recoverable"]
    assert failed["approved_scope"] == original["approved_scope"]
    assert failed["completed_results"] == original["completed_results"]
    recovered = execute_provider_step(failed, "policy", "Gemini", operation)
    assert recovered["error"] is None and recovered["status"] == "running"
    assert recovered["completed_results"]["sql"] == {"leave_days": 11.0}
    assert execute_provider_step(recovered, "policy", "Gemini", operation) == recovered
    assert operation.call_count == 2
    assert "secret" not in json.dumps(failed)


def test_application_errors_propagate():
    with pytest.raises(ValueError, match="bug"):
        execute_provider_step({}, "step", "Gemini", Mock(side_effect=ValueError("bug")))


def test_interrupt_propagates():
    # A real LangGraph interrupt must reach the graph rather than becoming a failure.
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import StateGraph

    graph = StateGraph(dict)
    graph.add_node(
        "step",
        lambda state: execute_provider_step(
            state, "policy", "Gemini", lambda: interrupt({"question": "period?"})
        ),
    )
    graph.set_entry_point("step")
    graph.set_finish_point("step")
    result = graph.compile(checkpointer=InMemorySaver()).invoke(
        {}, {"configurable": {"thread_id": "interrupt-test"}}
    )
    assert result["__interrupt__"][0].value == {"question": "period?"}


def test_cli_failure_is_sanitized(capsys):
    assert not check_providers.run_check(
        "Groq", Mock(side_effect=TimeoutError("secret"))
    )
    output = capsys.readouterr().out
    assert "timeout" in output and "secret" not in output


@pytest.mark.live
@pytest.mark.parametrize("provider", ["planner", "groq_chat", "embeddings"])
def test_live_provider(provider):
    from app.settings import load_settings

    settings = load_settings()
    clients = agents.initialize_providers(settings)
    if provider == "embeddings":
        result = check_providers.check_embeddings(settings, clients.embeddings)
    elif provider == "planner":
        result = check_providers.check_chat(
            clients.planner_chat
            if clients.planner_chat is not None
            else clients.gemini_chat
        )
    else:
        result = check_providers.check_chat(getattr(clients, provider))
    print(f"{provider}: {result}")


def test_backend_initializes_at_startup(settings, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path)
    clients = object()
    load = Mock(return_value=settings)
    initialize = Mock(return_value=clients)
    monkeypatch.setattr(main, "load_settings", load)
    monkeypatch.setattr(main, "initialize_providers", initialize)
    with TestClient(main.app):
        assert main.app.state.providers is clients
        assert main.app.state.settings is settings
        assert main.app.state.documents.config["model"] == settings.embedding_model
    load.assert_called_once_with()
    initialize.assert_called_once_with(settings)
    assert not hasattr(main.app.state, "providers")


def test_backend_safe_startup_error(settings, monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.settings import ConfigurationError

    monkeypatch.setattr(main, "load_settings", lambda: settings)
    monkeypatch.setattr(
        main,
        "initialize_providers",
        Mock(side_effect=ModelAuthenticationError("secret")),
    )
    with (
        pytest.raises(ConfigurationError, match="API key") as exc,
        TestClient(main.app),
    ):
        pass
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("status,expected_calls", [(401, 1), (404, 1), (503, 2)])
def test_embedding_sdk_retry_is_bounded(status, expected_calls):
    from langchain_google_genai._common import GoogleGenerativeAIError

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            status,
            json={
                "error": {
                    "code": status,
                    "message": "synthetic failure",
                    "status": "UNAVAILABLE",
                }
            },
        )

    client = agents.BoundedGeminiEmbeddings(
        model="models/sample",
        google_api_key="fake",
        vertexai=False,
        request_max_retries=1,
        client_args={"transport": httpx.MockTransport(respond)},
    )
    with pytest.raises(GoogleGenerativeAIError):
        client.embed_query("synthetic query")
    assert len(requests) == expected_calls


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_chat_sdk_tool_round_trip(provider):
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if provider == "gemini":
            part = (
                {"functionCall": {"name": "count_sample_days", "args": {"weeks": 6}}}
                if len(requests) == 1
                else {"text": "42"}
            )
            body = {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [part]},
                        "finishReason": "STOP",
                    }
                ]
            }
        else:
            message = {"role": "assistant", "content": "42"}
            if len(requests) == 1:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "count_sample_days",
                                "arguments": '{"weeks": 6}',
                            },
                        }
                    ],
                }
            body = {
                "id": "completion",
                "object": "chat.completion",
                "created": 0,
                "model": "sample",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if len(requests) == 1 else "stop",
                    }
                ],
            }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(respond)
    if provider == "gemini":
        client = ChatGoogleGenerativeAI(
            model="sample",
            google_api_key="fake",
            vertexai=False,
            client_args={"transport": transport},
        )
    else:
        client = ChatGroq(
            model="sample",
            api_key="fake",
            http_client=httpx.Client(transport=transport),
        )
    assert check_providers.check_chat(client) == "tool call and result verified"
    assert len(requests) == 2
    assert "42" in json.dumps(requests[1])


def test_gemini_invalid_key_has_clear_safe_error():
    from google.genai.errors import ClientError

    error = ClientError(
        400,
        {
            "error": {
                "code": 400,
                "message": "API key not valid: secret",
                "status": "INVALID_ARGUMENT",
            }
        },
    )
    failure = provider_error("Gemini", error)
    assert failure["code"] == "authentication"
    assert "API key" in failure["message"]
    assert "secret" not in json.dumps(failure)


def test_ollama_shares_one_client_without_cloud_credentials(monkeypatch):
    for name in ("GROQ_API_KEY", "GROQ_SQL_API_KEY", "GROQ_CHAT_MODEL", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = Settings(_env_file=None, chat_provider="ollama")
    monkeypatch.setattr(agents, "create_embeddings", Mock())
    for name in ("create_groq_chat", "create_groq_planner", "create_gemini_chat"):
        monkeypatch.setattr(agents, name, Mock(side_effect=AssertionError(name)))
    clients = agents.initialize_providers(config)
    chat = clients.planner_chat
    assert chat is clients.groq_chat is clients.document_chat
    assert chat.model == "llama3.2:3b"
    assert chat.base_url == "http://127.0.0.1:11434"
    assert chat.keep_alive == 0
    assert chat.num_ctx == clients.request_token_budget
    assert chat.num_predict == config.provider_max_output_tokens
    assert chat.bind_tools([check_providers.count_sample_days]).kwargs["tools"]


def test_ollama_model_missing_is_classified():
    from ollama import ResponseError

    from app.provider_runtime import PROVIDER_ERRORS

    error = ResponseError("model missing", 404)
    assert isinstance(error, PROVIDER_ERRORS)
    assert provider_error("ollama", error)["code"] == "model_unavailable"
