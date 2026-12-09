"""Synchronous API approval routes with temporary durable storage."""


def test_routes_and_conflicts(client):
    tid = client.post("/threads").json()["thread_id"]
    assert client.get(f"/threads/{tid}").status_code == 200
    assert client.get("/threads/missing").status_code == 404
    base = f"/threads/{tid}"
    state = client.post(
        base + "/turns", json={"client_request_id": "q", "question": "Policy?"}
    ).json()
    assert (
        client.post(
            base + "/turns", json={"client_request_id": "other", "question": "Another?"}
        ).status_code
        == 409
    )
    assert (
        client.post(
            base + "/plans",
            json={"client_request_id": "bad", "proposal": {"approved": True}},
        ).status_code
        == 422
    )
    from test_documents import LEAVE, FakeEmbeddings, pdf_bytes

    from app.main import app

    app.state.documents.embeddings = FakeEmbeddings()

    uploaded = client.post(
        "/documents", files={"files": ("policy.pdf", pdf_bytes([LEAVE]))}
    ).json()["documents"][0]
    plan = {
        "goal": "Read policy",
        "steps": ["Retrieve policy"],
        "specialists": ["documents"],
        "document_ids": [uploaded["document_id"]],
        "expected_output": "Rule and citation",
    }
    state = client.post(
        base + "/plans", json={"client_request_id": "p", "proposal": plan}
    ).json()
    request = {
        "client_request_id": "approve",
        "turn_id": state["turn_id"],
        "plan_version": 1,
        "interrupt_id": state["pending_interrupt"]["id"],
        "decision": "approve",
    }
    response = client.post(base + "/decisions", json=request)
    assert response.status_code == 200 and response.json()["status"] == "running"
    assert client.post(base + "/decisions", json=request).json() == response.json()
    request["client_request_id"] = "stale"
    assert client.post(base + "/decisions", json=request).status_code == 409


def test_clarification_route(client):
    tid = client.post("/threads").json()["thread_id"]
    base = f"/threads/{tid}"
    client.post(base + "/turns", json={"client_request_id": "q", "question": "Leave?"})
    state = client.post(
        base + "/clarifications",
        json={"client_request_id": "ask", "question": "Which period?"},
    ).json()
    assert state["status"] == "needs_clarification"
    response = client.post(
        base + "/decisions",
        json={
            "client_request_id": "answer",
            "turn_id": state["turn_id"],
            "plan_version": 0,
            "interrupt_id": state["pending_interrupt"]["id"],
            "decision": "clarify",
            "feedback": "Q3",
        },
    )
    assert response.json()["status"] == "planning"
