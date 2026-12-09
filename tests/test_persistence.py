"""Queryable SQLite transcripts and conversation recovery without live services."""

import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage
from test_agents import providers

from app.metadata import MetadataStore
from app.runtime import Conflict, ThreadRuntime


def transcript(connection, thread_id):
    return connection.execute(
        "SELECT role, content FROM conversation_messages "
        "WHERE thread_id = ? ORDER BY message_index",
        (thread_id,),
    ).fetchall()


def test_conversation_survives_restart_and_supplies_followup_context(tmp_path):
    runtime = ThreadRuntime(
        tmp_path, providers=providers({"parent": [AIMessage(content="Hello Devraj.")]})
    )
    try:
        tid = runtime.create_thread()["thread_id"]
        other = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "first", "My name is Devraj.")
        assert runtime.start_turn(tid, "first", "My name is Devraj.") == state
        assert transcript(runtime.metadata.connection, other) == []
    finally:
        runtime.close()

    def followup(messages):
        assert "My name is Devraj." in str(messages)
        assert "Hello Devraj." in str(messages)
        return AIMessage(content="Your name is Devraj.")

    runtime = ThreadRuntime(tmp_path, providers=providers({"parent": [followup]}))
    try:
        assert runtime.get(tid)["messages"] == state["messages"]
        state = runtime.start_turn(tid, "second", "What is my name?")
        assert state["status"] == "completed"
        assert transcript(runtime.metadata.connection, tid) == [
            ("user", "My name is Devraj."),
            ("assistant", "Hello Devraj."),
            ("user", "What is my name?"),
            ("assistant", "Your name is Devraj."),
        ]
        assert {s["thread_id"] for s in runtime.list_threads()} == {tid, other}
    finally:
        runtime.close()


def test_existing_conversations_are_migrated_once(tmp_path):
    path = tmp_path / "application.sqlite3"
    state = {
        "thread_id": "legacy",
        "messages": [
            {"role": "user", "content": "नमस्ते 'quoted' \n question?"},
            {"role": "assistant", "content": "Hello!"},
        ],
    }
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE threads (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO threads VALUES (?, ?)", ("legacy", json.dumps(state))
        )
    for _ in range(2):
        store = MetadataStore(path)
        try:
            assert store.read("legacy") == state
            assert transcript(store.connection, "legacy") == [
                (m["role"], m["content"]) for m in state["messages"]
            ]
            timestamps = store.connection.execute(
                "SELECT created_at FROM conversation_messages ORDER BY message_index"
            ).fetchall()
            assert all(row[0].endswith("Z") for row in timestamps)
            if _ == 0:
                original = timestamps
            else:
                assert timestamps == original
        finally:
            store.close()


def test_failed_save_rolls_back_thread_and_transcript(tmp_path):
    store = MetadataStore(tmp_path / "application.sqlite3")
    state = {"thread_id": "one", "messages": [{"role": "user", "content": "Hi"}]}
    try:
        store.save(state)
        with pytest.raises(sqlite3.IntegrityError):
            store.save(
                {
                    **state,
                    "messages": [
                        *state["messages"],
                        {"role": "assistant", "content": None},
                    ],
                }
            )
        assert store.read("one") == state
        assert transcript(store.connection, "one") == [("user", "Hi")]
        store.save({**state, "messages": []})
        assert transcript(store.connection, "one") == []
    finally:
        store.close()


def test_failed_provider_and_conflicting_request_preserve_question(tmp_path):
    runtime = ThreadRuntime(tmp_path, providers=providers({"parent": [TimeoutError()]}))
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "request", "Save this question")
        assert state["status"] == "failed"
        with pytest.raises(Conflict):
            runtime.start_turn(tid, "request", "Different question")
        assert transcript(runtime.metadata.connection, tid) == [
            ("user", "Save this question")
        ]
    finally:
        runtime.close()


def test_api_messages_are_queryable_by_thread_id(client):
    from app import main

    tid = client.post("/threads").json()["thread_id"]
    client.post(
        f"/threads/{tid}/messages",
        json={
            "client_request_id": "request",
            "question": "Remember this conversation",
        },
    ).raise_for_status()
    assert client.get(f"/threads/{tid}").json()["messages"] == [
        {"role": "user", "content": "Remember this conversation"}
    ]
    assert transcript(main.app.state.runtime.metadata.connection, tid) == [
        ("user", "Remember this conversation")
    ]
