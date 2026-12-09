"""Application JSON logging and privacy-conscious HTTP request logging."""

import json
import logging
import os
import sys
import traceback
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from typing import ClassVar, Literal
from uuid import uuid4

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.settings import ENV_FILE

request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)
logger = logging.getLogger("app")


class LoggingSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_prefix="LOG_", extra="ignore", env_ignore_empty=True
    )

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    dir: Path | None = None
    max_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    backup_count: int = Field(default=3, ge=1)
    console_format: Literal["pretty", "json"] = "pretty"
    color: Literal["auto", "always", "never"] = "auto"


class ConsoleFormatter(logging.Formatter):
    """Terminal-friendly columns, status colors and safe exception locations."""

    COLORS: ClassVar[dict[str, str]] = {
        "DEBUG": "36",
        "INFO": "32",
        "WARNING": "33",
        "ERROR": "31",
        "CRITICAL": "1;31",
    }

    def __init__(self, *, color=False):
        super().__init__()
        self.color = color

    def paint(self, text, color):
        return f"\033[{color}m{text}\033[0m" if self.color else text

    @staticmethod
    def safe(value):
        # Prevent log messages from moving the terminal cursor or forging lines.
        return "".join(
            char if char.isprintable() else repr(char)[1:-1] for char in str(value)
        )

    def format(self, record: logging.LogRecord) -> str:
        event = json.loads(JsonFormatter().format(record))
        clock = event["timestamp"][11:23]
        level = self.paint(f"{event['level']:<8}", self.COLORS.get(event["level"], "0"))
        message = self.safe(event["message"])
        if message == "request_completed":
            status = event.get("status_code", 500)
            badge = self.paint(
                str(status), "31" if status >= 500 else "33" if status >= 400 else "32"
            )
            message = (
                f"{badge}  {self.safe(event.get('method', '')):<6} "
                f"{self.safe(event.get('route', ''))}  "
                f"{event.get('duration_ms', 0):.2f} ms"
            )
        else:
            labels = {
                "backend_starting": "Starting backend…",
                "backend_ready": "Backend ready — waiting for requests",
                "backend_stopped": "Backend stopped",
            }
            if message in labels:
                message = f"{labels[message]} ({message})"
        line = f"{self.paint(clock, '2')}  {level} │ {message}"
        if event.get("request_id"):
            line += self.paint(f"  request_id={self.safe(event['request_id'])}", "2")
        if event.get("error_code"):
            line += f"  error_code={self.safe(event['error_code'])}"
        if event.get("exception_type"):
            line += "\n           └─ " + self.paint(event["exception_type"], "31")
            for frame in event.get("traceback", []):
                line += f"\n              {self.safe(frame['file'])}:{frame['line']} in {self.safe(frame['function'])}"
        return line


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }
        for field in (
            "method",
            "route",
            "status_code",
            "duration_ms",
            "error_code",
            "thread_id",
            "run_id",
            "exception_type",
            "provider_status",
            "provider_code",
            "token_limit",
            "requested_tokens",
            "workflow_stage",
            "input_tokens",
            "output_tokens",
            "total_tokens",
        ):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            kind, _, tb = record.exc_info
            payload["exception_type"] = kind.__name__
            # Exception messages, source lines and locals may contain HR data or keys.
            payload["traceback"] = [
                {
                    "file": Path(frame.filename).name,
                    "line": frame.lineno,
                    "function": frame.name,
                }
                for frame in traceback.extract_tb(tb)
            ]
        return json.dumps(payload, ensure_ascii=True)


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_context.get()
        return True


def configure_logging(
    default_dir: Path, settings: LoggingSettings | None = None
) -> None:
    """Configure only our logger; repeated startup replaces and closes our handlers."""
    settings = settings or LoggingSettings()
    log_dir = settings.dir if settings.dir is not None else default_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_dir / "backend.log",
        maxBytes=settings.max_bytes,
        backupCount=settings.backup_count,
        encoding="utf-8",
    )
    handlers = [logging.StreamHandler(sys.stderr), file_handler]
    for handler in handlers:
        handler.setFormatter(JsonFormatter())
        handler.addFilter(RequestContextFilter())
    if settings.console_format == "pretty":
        color = settings.color == "always" or (
            settings.color == "auto"
            and sys.stderr.isatty()
            and "NO_COLOR" not in os.environ
            and os.environ.get("TERM") != "dumb"
        )
        handlers[0].setFormatter(ConsoleFormatter(color=color))
    for old_handler in logger.handlers[:]:
        if getattr(old_handler, "_backend_handler", False):
            logger.removeHandler(old_handler)
            old_handler.close()
    for handler in handlers:
        handler._backend_handler = True
        logger.addHandler(handler)
    logger.setLevel(settings.level)
    logger.propagate = False


class RequestLoggingMiddleware:
    """Pure ASGI middleware preserves context through streaming and error responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        # Generate internally rather than trusting arbitrary client header contents.
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_context.set(request_id)
        started = perf_counter()
        status = 500
        exception_info = None

        async def send_response(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"x-request-id"
                ]
                message = {
                    **message,
                    "headers": headers + [(b"x-request-id", request_id.encode())],
                }
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        except Exception:
            exception_info = sys.exc_info()
            raise
        finally:
            try:
                route = scope.get("route")
                # Keep request correlation but avoid logging dashboard polling.
                if scope.get("path") != "/logs/data":
                    logger.log(
                        logging.ERROR
                        if status >= 500 or exception_info
                        else (logging.WARNING if status >= 400 else logging.INFO),
                        "request_completed",
                        extra={
                            "method": scope["method"],
                            "route": getattr(route, "path", "unmatched"),
                            "status_code": status,
                            "duration_ms": round((perf_counter() - started) * 1000, 2),
                        },
                        exc_info=exception_info,
                    )
            finally:
                request_id_context.reset(token)
