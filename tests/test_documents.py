"""Real PDF parsing and persistent Chroma with deterministic offline embeddings."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.approval import ApprovalRequired
from app.documents import DocumentService
from app.runtime import Conflict, ThreadRuntime
from app.schemas import DecisionRequest


class FakeEmbeddings:
    def __init__(self):
        self.calls = []
        self.fail = False

    def embed_documents(self, texts):
        if self.fail:
            raise RuntimeError("SECRET must not escape")
        self.calls.append(texts)
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        if "annual" in text.lower() or "entitlement" in text.lower():
            return [1.0, 0.0, 0.0]
        if "attendance" in text.lower():
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def pdf_bytes(pages, *, password=None):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): writer._add_object(font)}
                    )
                }
            )
            stream = DecodedStreamObject()
            lines = (
                text.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
                .splitlines()
            )
            stream.set_data(
                (
                    "BT /F1 12 Tf 50 740 Td "
                    + " 0 -18 Td ".join(f"({line}) Tj" for line in lines)
                    + " ET"
                ).encode()
            )
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.fixture
def service(tmp_path):
    service = DocumentService(tmp_path, FakeEmbeddings(), model="fake", batch_size=2)
    yield service
    service.close()


LEAVE = "FICTIONAL TEST POLICY\nAnnual entitlement is 24 days per year.\nCarry-forward is capped at 5 days."
ATTENDANCE = (
    "FICTIONAL TEST POLICY\nAttendance requires checking in by 09:30 each working day."
)


def test_known_passages_duplicates_scope_and_restart(service):
    leave = service.upload(
        "../../leave.pdf", pdf_bytes([LEAVE, LEAVE + "\nSecond page rule."])
    )
    attendance = service.upload("attendance.pdf", pdf_bytes([ATTENDANCE]))
    assert leave["status"] == attendance["status"] == "ready"
    assert leave["filename"] == "leave.pdf"
    count = service.vectors.collection(leave["active"]["collection"]).count()
    assert service.upload(
        "copy.pdf", pdf_bytes([LEAVE, LEAVE + "\nSecond page rule."])
    )["duplicate"]
    assert service.vectors.collection(leave["active"]["collection"]).count() == count
    ids = [leave["document_id"], attendance["document_id"]]
    result = service.search_policy_documents(
        "annual entitlement", ids, approved_document_ids=[ids[0]]
    )
    assert len(result["excerpts"]) == 2
    assert {e["document_id"] for e in result["excerpts"]} == {ids[0]}
    assert {e["page"] for e in result["excerpts"]} == {1, 2}
    excerpt = result["excerpts"][0]
    path, filename = service.source(ids[0])
    assert (
        excerpt["snippet"] in PdfReader(path).pages[excerpt["page"] - 1].extract_text()
    )
    assert filename == excerpt["filename"]
    assert (
        service.search_policy_documents("astronomy", ids, approved_document_ids=ids)[
            "status"
        ]
        == "insufficient_evidence"
    )
    reopened = DocumentService(service.directory, FakeEmbeddings(), model="fake")
    try:
        assert reopened.search_policy_documents(
            "annual", ids, approved_document_ids=ids
        )["excerpts"]
    finally:
        reopened.close()
    service.remove(ids[0])
    assert not service.search_policy_documents(
        "annual", ids, approved_document_ids=ids
    )["excerpts"]
    with pytest.raises(KeyError):
        service.source(ids[0])


@pytest.mark.parametrize(
    ("content", "status"),
    [
        (b"broken", "failed"),
        (pdf_bytes([]), "empty"),
        (pdf_bytes([""]), "needs_ocr"),
        (pdf_bytes([LEAVE], password="secret"), "encrypted"),
    ],
)
def test_invalid_pdfs_have_safe_status(service, content, status):
    doc = service.upload("bad.pdf", content)
    assert doc["status"] == status and doc["error"]
    assert doc["active"] is None and "SECRET" not in str(doc)


def test_partial_and_page_bounded_chunks(service):
    service.config.update(chunk_size=80, overlap=20)
    doc = service.upload("partial.pdf", pdf_bytes([LEAVE, "", LEAVE * 5]))
    assert doc["status"] == "ready_with_warnings" and doc["ocr_pages"] == [2]
    assert "excluded" in doc["warning"]
    stored = service.vectors.collection(doc["active"]["collection"]).get(
        include=["documents", "metadatas"]
    )
    assert all(len(t) <= 80 for t in stored["documents"])
    assert {m["page"] for m in stored["metadatas"]} == {1, 3}
    assert all(len(batch) <= 2 for batch in service.embeddings.calls)


def test_policy_content_is_immutable_and_retry_is_idempotent(service):
    doc = service.upload("old.pdf", pdf_bytes([LEAVE]))
    old = doc["active"]
    with pytest.raises(ValueError, match="immutable"):
        service.upload(
            "new.pdf", pdf_bytes([LEAVE + " revised"]), document_id=doc["document_id"]
        )
    assert service.get(doc["document_id"])["active"] == old
    assert service.source(doc["document_id"])[1] == "old.pdf"
    before = service.vectors.collection(old["collection"]).count()
    assert service.retry(doc["document_id"])["active"] == old
    assert service.vectors.collection(old["collection"]).count() == before


def test_failed_batch_never_activates_partial_vectors(service):
    original = service.embeddings.embed_documents
    calls = 0

    def fail_second(texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("failed")
        return original(texts)

    service.embeddings.embed_documents = fail_second
    doc = service.upload("long.pdf", pdf_bytes([LEAVE] * 5))
    assert doc["status"] == "failed" and doc["active"] is None
    assert not service.search_policy_documents(
        "annual", [doc["document_id"]], approved_document_ids=[doc["document_id"]]
    )["excerpts"]
    service.embeddings.embed_documents = original
    doc = service.retry(doc["document_id"])
    assert doc["active"]["chunk_count"] == 5
    assert service.vectors.collection(doc["active"]["collection"]).count() == 5


def test_limits_configuration_rebuild_and_validation(service):
    service.max_bytes = 3
    assert service.upload("large.pdf", b"1234")["status"] == "rejected"
    service.max_bytes = 100000
    doc = service.upload("leave.pdf", pdf_bytes([LEAVE]))
    rebuilt = DocumentService(service.directory, FakeEmbeddings(), model="new-fake")
    try:
        assert (
            rebuilt.rebuild_changed()[0]["active"]["configuration"]["model"]
            == "new-fake"
        )
        assert (
            rebuilt.get(doc["document_id"])["active"]["generation"]
            != doc["active"]["generation"]
        )
        with pytest.raises(ValueError):
            rebuilt.search_policy_documents("", [], approved_document_ids=[])
        with pytest.raises(ValueError):
            rebuilt.search_policy_documents(
                "annual", [], top_k=21, approved_document_ids=[]
            )
    finally:
        rebuilt.close()


def test_remove_invalidates_pending_approval(service, employee_db):
    doc = service.upload("leave.pdf", pdf_bytes([LEAVE]))
    runtime = ThreadRuntime(service.directory, db_path=employee_db)
    runtime.documents = service
    runtime.retrieve = service.search_policy_documents
    try:
        tid = runtime.create_thread()["thread_id"]
        runtime.start_turn(tid, "q", "Annual policy?")
        state = runtime.propose(
            tid,
            "p",
            {
                "goal": "Read policy",
                "steps": ["Retrieve"],
                "specialists": ["documents"],
                "document_ids": [doc["document_id"]],
                "expected_output": "Citation",
            },
        )
        decision = DecisionRequest(
            client_request_id="d",
            turn_id=state["turn_id"],
            plan_version=1,
            interrupt_id=state["pending_interrupt"]["id"],
            decision="approve",
        )
        with pytest.raises(ApprovalRequired):
            runtime.tools(tid).retrieve_documents(
                state["turn_id"], 1, [doc["document_id"]], "annual"
            )
        service.remove(doc["document_id"])
        runtime.invalidate_document(doc["document_id"])
        assert runtime.get(tid)["error"]["code"] == "document_removed"
        with pytest.raises(Conflict):
            runtime.decide(tid, decision)
    finally:
        runtime.close()


def test_document_api_batch_sources_replacement_and_removal(client):
    from app.main import app

    app.state.documents.embeddings = FakeEmbeddings()
    response = client.post(
        "/documents",
        files=[
            ("files", ("leave.pdf", pdf_bytes([LEAVE]), "application/pdf")),
            ("files", ("bad.pdf", b"bad", "application/pdf")),
        ],
    )
    docs = response.json()["documents"]
    assert [d["status"] for d in docs] == ["ready", "failed"]
    did = docs[0]["document_id"]
    assert len(client.get("/documents").json()["documents"]) == 2
    assert client.get(f"/documents/{did}/file").content.startswith(b"%PDF")
    assert client.get("/documents/missing/file").status_code == 404
    assert client.get(f"/documents/{docs[1]['document_id']}/file").status_code == 409
    assert (
        client.put(
            f"/documents/{did}", files={"file": ("new.pdf", pdf_bytes([LEAVE]))}
        ).status_code
        == 405
    )
    assert client.post(f"/documents/{did}/retry").json()["status"] == "ready"
    assert client.delete(f"/documents/{did}").status_code == 200
    assert client.delete(f"/documents/{did}").status_code == 404


def test_direct_document_answer_consumes_chroma_evidence(service, employee_db):
    from langchain_core.messages import AIMessage
    from test_agents import providers

    fixture = Path(__file__).parent / "fixtures" / "leave_policy.pdf"
    service.upload("leave_policy.pdf", fixture.read_bytes())

    def synthesize(messages):
        evidence = str(messages[-1].content)
        assert "24 days" in evidence and '"page": 2' in evidence
        assert "leave_policy.pdf" in evidence and "chunk_id" in evidence
        return AIMessage(
            content="Annual entitlement is 24 days (leave_policy.pdf, PDF page 2)."
        )

    clients = providers({"parent": [synthesize]})
    runtime = ThreadRuntime(service.directory, db_path=employee_db, providers=clients)
    runtime.documents, runtime.retrieve = service, service.search_policy_documents
    query = Mock(wraps=service.embeddings.embed_query)
    service.embeddings.embed_query = query
    try:
        tid = runtime.create_thread()["thread_id"]
        state = runtime.start_turn(tid, "q", "What is the entitlement?")
        assert state["status"] == "completed" and query.call_count == 1
        assert state["plan"] is None and state["pending_interrupt"] is None
        assert len(clients.gemini_chat.seen) == 1
        assert "PDF page 2" in state["messages"][-1]["content"]
        assert state["result_references"]
    finally:
        runtime.close()


def test_interrupted_index_and_invalid_embeddings_remain_retryable(service):
    doc = service.upload("leave.pdf", pdf_bytes([LEAVE]))
    active = doc["active"]
    doc["status"] = "indexing"
    service._save(doc)
    reopened = DocumentService(service.directory, FakeEmbeddings(), model="fake")
    try:
        recovered = reopened.get(doc["document_id"])
        assert recovered["status"] == "failed" and recovered["active"] == active
        reopened.embeddings.embed_documents = Mock(return_value=[[float("nan")]])
        assert reopened.retry(doc["document_id"])["active"] == active
        assert reopened.get(doc["document_id"])["status"] == "failed"
        reopened.embeddings = FakeEmbeddings()
        assert reopened.retry(doc["document_id"])["status"] == "ready"
    finally:
        reopened.close()


def test_overlapping_candidates_preserve_complete_rule(service):
    document = service.upload('remote.pdf', pdf_bytes([LEAVE]))
    active = document['active']
    text = 'Remote work is allowed. Manager approval required. HR approval during onboarding.'
    metadata = dict(document_id=document['document_id'], generation=active['generation'],
                    filename='remote.pdf', page=1)
    service.vectors.search = Mock(return_value={
        'documents': [[text[:60], text[20:]]],
        'metadatas': [[dict(metadata, start=0, end=60, chunk_id='a'),
                       dict(metadata, start=20, end=len(text), chunk_id='b')]],
        'distances': [[0.1, 0.2]],
    })
    ids = [document['document_id']]
    result = service.search_policy_documents('remote work', ids, top_k=1,
                                             approved_document_ids=ids)
    assert result['excerpts'][0]['snippet'] == text
    assert result['excerpts'][0]['source_url'].endswith('/file#page=1')
    assert service.vectors.search.call_args.args[-1] == 3
