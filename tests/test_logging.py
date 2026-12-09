"""Offline logging configuration, HTTP correlation and privacy contracts."""

import asyncio
import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import logging_config, main
from app.logging_config import (
    JsonFormatter,
    LoggingSettings,
    RequestContextFilter,
    RequestLoggingMiddleware,
    configure_logging,
    request_id_context,
)


@pytest.fixture
def isolated_logger(monkeypatch):
    logger = logging.getLogger("backend_logging_tests")
    monkeypatch.setattr(logging_config, "logger", logger)
    yield logger
    for handler in logger.handlers[:]:
        if getattr(handler, "_backend_handler", False):
            logger.removeHandler(handler)
            handler.close()


def config(**kwargs):
    return LoggingSettings(_env_file=None, **kwargs)


def test_configuration_json_context_and_idempotency(tmp_path, isolated_logger):
    configure_logging(tmp_path, config())
    old_handlers = isolated_logger.handlers[:]
    configure_logging(tmp_path, config())
    assert len(isolated_logger.handlers) == len(old_handlers)
    assert (
        next(h for h in old_handlers if isinstance(h, RotatingFileHandler)).stream
        is None
    )
    token = request_id_context.set("correlation")
    try:
        isolated_logger.info("event")
    finally:
        request_id_context.reset(token)
    isolated_logger.debug("hidden")
    records = [
        json.loads(line) for line in (tmp_path / "backend.log").read_text().splitlines()
    ]
    assert len(records) == 1
    assert records[0]["message"] == "event"
    assert records[0]["request_id"] == "correlation"
    assert records[0]["level"] == "INFO"
    assert records[0]["timestamp"].endswith("+00:00")


def test_environment_configuration_and_rotation(tmp_path, isolated_logger, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("LOG_MAX_BYTES", "250")
    monkeypatch.setenv("LOG_BACKUP_COUNT", "2")
    settings = LoggingSettings(_env_file=None)
    configure_logging(tmp_path, settings)
    for _ in range(12):
        isolated_logger.debug("rotation_event")
    files = list(settings.dir.glob("backend.log*"))
    assert len(files) == 3
    assert any(path.name == "backend.log.2" for path in files)
    handler = next(
        h for h in isolated_logger.handlers if isinstance(h, RotatingFileHandler)
    )
    assert handler.maxBytes == 250 and handler.backupCount == 2


@pytest.mark.parametrize(
    "kwargs", [{"level": "INVALID"}, {"max_bytes": 0}, {"backup_count": 0}]
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValidationError):
        config(**kwargs)


def test_file_configuration_failure_is_visible(tmp_path, isolated_logger):
    blocked = tmp_path / "file"
    blocked.write_text("occupied")
    with pytest.raises(FileExistsError):
        configure_logging(blocked, config())
    assert not any(
        getattr(h, "_backend_handler", False) for h in isolated_logger.handlers
    )


@pytest.fixture
def captured_logs(client):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestContextFilter())
    main.logger.addHandler(handler)
    yield stream
    main.logger.removeHandler(handler)
    handler.close()


def records(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_http_success_validation_and_unmatched_route(client, captured_logs):
    responses = [
        client.get(
            "/threads?key=secret-query", headers={"Authorization": "secret-token"}
        ),
        client.post("/threads/missing/messages", json={"question": "private-question"}),
        client.get("/private-unknown-path"),
    ]
    assert [response.status_code for response in responses] == [200, 422, 404]
    events = records(captured_logs)
    assert [event["level"] for event in events] == ["INFO", "WARNING", "WARNING"]
    assert [event["route"] for event in events] == [
        "/threads",
        "/threads/{thread_id}/messages",
        "unmatched",
    ]
    for event, response in zip(events, responses):
        assert event["request_id"] == response.headers["x-request-id"]
        assert event["duration_ms"] >= 0
    assert len({event["request_id"] for event in events}) == 3
    assert all(
        secret not in captured_logs.getvalue()
        for secret in (
            "secret-query",
            "secret-token",
            "private-question",
            "private-unknown-path",
        )
    )


@pytest.mark.parametrize(
    "error,status",
    [(RuntimeError("private-error"), 500), (TimeoutError("private-error"), 502)],
)
def test_error_logs_have_safe_traceback_and_request_id(
    client, captured_logs, monkeypatch, error, status
):
    monkeypatch.setattr(
        main.app.state.runtime, "create_thread", Mock(side_effect=error)
    )
    isolated = TestClient(main.app, raise_server_exceptions=False)
    try:
        response = isolated.post("/threads")
    finally:
        isolated.close()
    assert response.status_code == status
    events = records(captured_logs)
    error_event = next(event for event in events if "exception_type" in event)
    assert error_event["exception_type"] == type(error).__name__
    assert error_event["traceback"]
    assert error_event["request_id"] == response.headers["x-request-id"]
    completion = next(
        event for event in events if event["message"] == "request_completed"
    )
    assert completion["status_code"] == status
    assert completion["level"] == "ERROR"
    assert "private-error" not in captured_logs.getvalue()
    assert request_id_context.get() is None


def test_concurrent_requests_keep_independent_ids(client, captured_logs):
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: client.get("/threads"), range(8)))
    ids = {response.headers["x-request-id"] for response in responses}
    assert len(ids) == 8
    assert {event["request_id"] for event in records(captured_logs)} == ids


def test_non_http_scope_passes_through_and_context_resets(isolated_logger):
    seen = []

    async def downstream(scope, receive, send):
        seen.append((scope["type"], request_id_context.get()))
        if scope["type"] == "http":
            raise RuntimeError("private")

    async def run():
        middleware = RequestLoggingMiddleware(downstream)
        await middleware({"type": "lifespan"}, None, None)
        with pytest.raises(RuntimeError):
            await middleware({"type": "http", "method": "GET"}, None, None)
        assert request_id_context.get() is None

    asyncio.run(run())
    assert seen[0] == ("lifespan", None)
    assert seen[1][0] == "http" and seen[1][1]


def test_console_is_readable_and_preserves_safe_exception_fields(
    tmp_path, isolated_logger, capsys
):
    configure_logging(tmp_path, config())
    try:
        raise RuntimeError("secret credentials")
    except RuntimeError:
        isolated_logger.exception("operation_failed")
    terminal = capsys.readouterr().err
    assert "ERROR" in terminal and "operation_failed" in terminal
    assert "RuntimeError" in terminal and "secret credentials" not in terminal
    assert (
        json.loads((tmp_path / "backend.log").read_text())["exception_type"]
        == "RuntimeError"
    )


def test_console_json_option(tmp_path, isolated_logger, capsys):
    configure_logging(tmp_path, config(console_format="json"))
    isolated_logger.info("event")
    assert json.loads(capsys.readouterr().err)["message"] == "event"


def test_recent_logs_handles_partial_records_bounds_and_rotation(
    tmp_path, isolated_logger, monkeypatch
):
    from app import log_viewer

    monkeypatch.setattr(log_viewer, "logger", isolated_logger)
    configure_logging(tmp_path, config(max_bytes=1000))
    path = tmp_path / "backend.log"
    path.write_bytes(
        b"x" * (600 * 1024)
        + b'\n{"message":"first"}\nnull\n{"message":"last"}\n{"partial":'
    )
    assert log_viewer.recent_logs(limit=1) == [{"message": "last"}]
    path.write_text("")
    assert log_viewer.recent_logs() == []
    for _ in range(20):
        isolated_logger.info("rotated")
    assert (tmp_path / "backend.log.1").exists()
    assert all(e["message"] == "rotated" for e in log_viewer.recent_logs())


def test_logs_dashboard_and_polling(client, captured_logs):
    page = client.get("/logs")
    assert page.status_code == 200
    assert "Pause" in page.text and "Export filtered JSON" in page.text
    assert "textContent" in page.text and "innerHTML" not in page.text
    client.get("/threads")
    before = records(captured_logs)
    response = client.get("/logs/data")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"]
    assert any(
        e["route"] == "/threads" for e in response.json()["events"] if "route" in e
    )
    assert records(captured_logs) == before


def test_log_read_failure_is_safe_and_retryable(client, monkeypatch):
    monkeypatch.setattr(
        main, "recent_logs", Mock(side_effect=PermissionError("secret path"))
    )
    response = client.get("/logs/data")
    assert response.status_code == 503
    assert response.json()["error"]["retryable"]
    assert "secret" not in response.text


def test_unconfigured_log_reader(monkeypatch):
    from app import log_viewer

    monkeypatch.setattr(log_viewer, "logger", logging.getLogger("unconfigured"))
    with pytest.raises(OSError, match="not been configured"):
        log_viewer.recent_logs()


@pytest.mark.parametrize("status,color", [(200, "32"), (404, "33"), (500, "31")])
def test_terminal_request_columns_and_colors(status, color):
    from app.logging_config import ConsoleFormatter

    record = logging.makeLogRecord(
        {
            "msg": "request_completed",
            "levelname": "INFO",
            "method": "POST",
            "route": "/threads",
            "status_code": status,
            "duration_ms": 12.5,
            "request_id": "correlation",
        }
    )
    output = ConsoleFormatter(color=True).format(record)
    assert f"\033[{color}m{status}\033[0m" in output
    assert "POST" in output and "/threads" in output and "12.50 ms" in output
    assert "request_id=correlation" in output
    assert "\033[" not in ConsoleFormatter().format(record)


@pytest.mark.parametrize(
    "mode,tty,no_color,expected",
    [
        ("auto", True, False, True),
        ("auto", False, False, False),
        ("auto", True, True, False),
        ("always", False, True, True),
        ("never", True, False, False),
    ],
)
def test_terminal_color_detection(
    tmp_path, isolated_logger, monkeypatch, mode, tty, no_color, expected
):
    monkeypatch.setattr(logging_config.sys.stderr, "isatty", lambda: tty)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "")
    configure_logging(tmp_path, config(color=mode))
    console = next(
        h
        for h in isolated_logger.handlers
        if getattr(h, "_backend_handler", False)
        and not isinstance(h, RotatingFileHandler)
    )
    assert console.formatter.color is expected


def test_terminal_escapes_control_characters():
    from app.logging_config import ConsoleFormatter

    record = logging.makeLogRecord({"msg": "event\nforged\033[2J", "levelname": "INFO"})
    output = ConsoleFormatter().format(record)
    assert "\n" not in output and "\033" not in output
    assert "forged" in output
