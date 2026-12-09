"""Local metadata and request receipts, separate from graph checkpoints."""

import json
import sqlite3
from threading import RLock


class MetadataStore:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
        self.connection.execute("PRAGMA busy_timeout = 30000")
        self.lock = RLock()
        self.connection.executescript(
            "CREATE TABLE IF NOT EXISTS threads (id TEXT PRIMARY KEY, state TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS requests (thread_id TEXT, request_id TEXT, "
            "fingerprint TEXT NOT NULL, response TEXT NOT NULL, "
            "PRIMARY KEY(thread_id, request_id));"
            "CREATE TABLE IF NOT EXISTS activity (thread_id TEXT PRIMARY KEY, "
            "run_id TEXT, stage TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS run_progress (thread_id TEXT, run_id TEXT, "
            "summary TEXT NOT NULL, PRIMARY KEY(thread_id, run_id));"
            "CREATE TABLE IF NOT EXISTS report_sources (thread_id TEXT, source_id TEXT, "
            "reports TEXT NOT NULL, PRIMARY KEY(thread_id, source_id));"
            "CREATE TABLE IF NOT EXISTS conversation_messages ("
            "thread_id TEXT NOT NULL, message_index INTEGER NOT NULL, "
            "role TEXT NOT NULL, content TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')), "
            "PRIMARY KEY(thread_id, message_index));"
        )
        # Upgrade existing stores without changing public thread/checkpoint state.
        with self.lock, self.connection:
            for thread_id, serialized in self.connection.execute(
                "SELECT id, state FROM threads"
            ).fetchall():
                self._save_messages(
                    thread_id, json.loads(serialized).get("messages", [])
                )

    def _save_messages(self, thread_id, messages):
        """Mirror the ordered transcript in the caller's SQLite transaction."""
        self.connection.executemany(
            "INSERT INTO conversation_messages (thread_id, message_index, role, content) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(thread_id, message_index) DO UPDATE SET "
            "role = excluded.role, content = excluded.content",
            [
                (thread_id, index, message["role"], message["content"])
                for index, message in enumerate(messages)
            ],
        )
        self.connection.execute(
            "DELETE FROM conversation_messages WHERE thread_id = ? AND message_index >= ?",
            (thread_id, len(messages)),
        )

    def read(self, thread_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT state FROM threads WHERE id = ?", (thread_id,)
            ).fetchone()
        if row is None:
            raise KeyError(thread_id)
        return json.loads(row[0])

    def list_threads(self):
        with self.lock:
            return [
                json.loads(row[0])
                for row in self.connection.execute(
                    "SELECT state FROM threads ORDER BY rowid DESC"
                )
            ]

    def save(self, state):
        with self.lock, self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO threads VALUES (?, ?)",
                (state["thread_id"], json.dumps(state)),
            )
            self._save_messages(state["thread_id"], state.get("messages", []))

    def receipt(self, thread_id, request_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT fingerprint, response FROM requests "
                "WHERE thread_id = ? AND request_id = ?",
                (thread_id, request_id),
            ).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def record(self, thread_id, request_id, fingerprint, response):
        with self.lock, self.connection:
            self.connection.execute(
                "INSERT INTO requests VALUES (?, ?, ?, ?)",
                (thread_id, request_id, fingerprint, json.dumps(response)),
            )

    def save_activity(self, thread_id, run_id, stage):
        with self.lock, self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO activity VALUES (?, ?, ?)",
                (thread_id, run_id, stage),
            )

    def read_activity(self, thread_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT run_id, stage FROM activity WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return {"run_id": row[0], "stage": row[1]} if row else None

    def update_progress(self, thread_id, run_id, *, tool=None, todos=None):
        with self.lock, self.connection:
            summary = self.read_progress(thread_id, run_id)
            if tool and tool not in summary["completed_tools"]:
                summary["completed_tools"].append(tool)
            if todos is not None:
                summary["todos"] = todos
            self.connection.execute(
                "INSERT OR REPLACE INTO run_progress VALUES (?, ?, ?)",
                (thread_id, run_id, json.dumps(summary)),
            )

    def read_progress(self, thread_id, run_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT summary FROM run_progress WHERE thread_id = ? AND run_id = ?",
                (thread_id, run_id),
            ).fetchone()
        return json.loads(row[0]) if row else {"completed_tools": [], "todos": []}

    def stream_answer(self, thread_id, run_id, message_id, text):
        """Keep the current public answer separate from private agent messages."""
        with self.lock, self.connection:
            summary = self.read_progress(thread_id, run_id)
            previous = summary.get("answer_message_id")
            summary["answer_text"] = (
                summary.get("answer_text", "") if previous == message_id else ""
            ) + text
            summary["answer_message_id"] = message_id
            self.connection.execute(
                "INSERT OR REPLACE INTO run_progress VALUES (?, ?, ?)",
                (thread_id, run_id, json.dumps(summary)),
            )

    def clear_answer(self, thread_id, run_id):
        with self.lock, self.connection:
            summary = self.read_progress(thread_id, run_id)
            summary.pop("answer_text", None)
            summary.pop("answer_message_id", None)
            self.connection.execute(
                "INSERT OR REPLACE INTO run_progress VALUES (?, ?, ?)",
                (thread_id, run_id, json.dumps(summary)),
            )

    def close(self):
        self.connection.close()

    def save_report_source(self, thread_id, source_id, reports):
        with self.lock, self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO report_sources VALUES (?, ?, ?)",
                (thread_id, source_id, json.dumps(reports)),
            )

    def read_report_source(self, thread_id, source_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT reports FROM report_sources WHERE thread_id = ? AND source_id = ?",
                (thread_id, source_id),
            ).fetchone()
        if row is None:
            raise KeyError(source_id)
        return json.loads(row[0])
