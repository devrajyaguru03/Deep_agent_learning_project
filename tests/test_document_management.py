"""Administrator-only immutable policies and retained, inactive vectors."""

from types import SimpleNamespace

import pytest
from test_documents import LEAVE, FakeEmbeddings, pdf_bytes

from app import main
from app.documents import DocumentService


@pytest.mark.parametrize("credential", [None, "wrong", "tést-wrong"])
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/documents"),
        ("POST", "/documents/missing/retry"),
        ("DELETE", "/documents/missing"),
    ],
)
def test_document_mutations_require_admin(client, credential, method, path):
    client.headers.pop("X-Document-Admin-Key")
    headers = {"X-Document-Admin-Key": credential.encode()} if credential else {}
    response = client.request(
        method,
        path,
        headers=headers,
        files={"files": ("policy.pdf", pdf_bytes([LEAVE]))}
        if path == "/documents"
        else None,
    )
    assert response.status_code == 403
    assert not main.app.state.documents.list()


def test_document_management_disabled_without_server_key(client):
    main.app.state.settings = SimpleNamespace()
    response = client.post(
        "/documents", files={"files": ("policy.pdf", pdf_bytes([LEAVE]))}
    )
    assert response.status_code == 503
    assert not main.app.state.documents.list()
    assert client.get("/documents").status_code == 200


def test_admin_ingestion_read_access_and_immutable_api(client):
    main.app.state.documents.embeddings = FakeEmbeddings()
    response = client.post(
        "/documents", files={"files": ("policy.pdf", pdf_bytes([LEAVE]))}
    )
    assert response.status_code == 200
    doc = response.json()["documents"][0]
    assert doc["status"] == "ready" and doc["active"]["chunk_count"] > 0
    did = doc["document_id"]
    assert (
        client.put(
            f"/documents/{did}",
            files={"file": ("new.pdf", pdf_bytes([LEAVE + " revised"]))},
        ).status_code
        == 405
    )
    client.headers.pop("X-Document-Admin-Key")
    assert client.get("/documents").status_code == 200
    assert client.get(f"/documents/{did}/file").content == pdf_bytes([LEAVE])
    assert main.app.state.documents.get(did)["active"] == doc["active"]


def test_deleted_document_vectors_persist_but_cannot_be_retrieved(client):
    service = main.app.state.documents
    service.embeddings = FakeEmbeddings()
    doc = client.post(
        "/documents", files={"files": ("policy.pdf", pdf_bytes([LEAVE]))}
    ).json()["documents"][0]
    did = doc["document_id"]
    path, _ = service.source(did)
    collection = service.vectors.collection(doc["active"]["collection"])
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert stored["ids"]
    assert client.delete(f"/documents/{did}").json() == {
        "document_id": did,
        "status": "removed",
        "vectors_retained": True,
    }
    assert not path.exists()
    assert collection.get()["ids"] == stored["ids"]
    assert client.get(f"/documents/{did}/file").status_code == 404
    assert (
        service.search_policy_documents("annual", [did], approved_document_ids=[did])[
            "excerpts"
        ]
        == []
    )
    reopened = DocumentService(
        service.directory, FakeEmbeddings(), model=service.config["model"]
    )
    try:
        assert reopened.list() == []
        assert reopened.vectors.collection(doc["active"]["collection"]).count() == len(
            stored["ids"]
        )
        assert (
            reopened.search_policy_documents(
                "annual", [did], approved_document_ids=[did]
            )["excerpts"]
            == []
        )
        new = reopened.upload("policy.pdf", pdf_bytes([LEAVE]))
        assert new["document_id"] != did
        excerpts = reopened.search_policy_documents(
            "annual",
            [did, new["document_id"]],
            approved_document_ids=[did, new["document_id"]],
        )["excerpts"]
        assert excerpts and {e["document_id"] for e in excerpts} == {new["document_id"]}
    finally:
        reopened.close()
