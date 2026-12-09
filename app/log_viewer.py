"""Bounded, read-only access to the configured backend log and its live viewer."""

import json
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.logging_config import logger


def recent_logs(limit=500):
    handler = next(
        (h for h in logger.handlers if isinstance(h, RotatingFileHandler)), None
    )
    if handler is None:
        raise OSError("Logging has not been configured")
    # Read only a bounded tail, even when operators configure very large log files.
    with Path(handler.baseFilename).open("rb") as stream:
        stream.seek(0, 2)
        start = max(0, stream.tell() - 512 * 1024)
        stream.seek(start)
        if start:
            stream.readline()  # Discard a potentially partial first record.
        lines = stream.read(512 * 1024).splitlines()
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue  # A concurrent write may leave an incomplete final record.
        if isinstance(event, dict):
            events.append(event)
    return events[-limit:]


VIEWER_PATH = Path(__file__).with_name("log_viewer.html")
