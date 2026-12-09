"""Synchronous PDF ingestion with durable, atomically activated generations.

Readable pages in partial PDFs are indexed; short/blank pages are excluded with
explicit OCR warnings. A failed candidate never replaces the active source.
"""

import hashlib
import json
import math
import re
import sqlite3
from io import BytesIO
from pathlib import Path
from threading import RLock
from uuid import uuid4

from pypdf import PdfReader

from app.vector_store import PolicyVectors


def page_chunks(text, size, overlap):
    """Yield exact page spans, preferring paragraphs, lines and sentences."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Avoid tiny chunks and keep short headings with their following rule.
            minimum = start + size // 2
            for pattern in (r"\n\s*\n", r"(?<=[.!?])\s+", r"\n", r"\s+"):
                boundaries = [m.end() for m in re.compile(pattern).finditer(text, start, end)
                              if m.end() >= minimum]
                if boundaries:
                    end = boundaries[-1]
                    break
        yield start, end
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def collapse_overlapping_excerpts(excerpts):
    """Merge overlapping page spans while retaining their distinct qualifications."""
    selected = []
    for excerpt in excerpts:
        for previous in selected:
            same_page = all(previous.get(key) == excerpt.get(key)
                            for key in ("document_id", "generation", "page"))
            if not same_page or "start" not in previous or "start" not in excerpt:
                continue
            overlap = min(previous["end"], excerpt["end"]) - max(previous["start"], excerpt["start"])
            shorter = min(previous["end"] - previous["start"], excerpt["end"] - excerpt["start"])
            if overlap < shorter * 0.5:
                continue
            left, right = sorted((previous, excerpt), key=lambda item: item["start"])
            snippet = left["snippet"] + right["snippet"][max(0, left["end"] - right["start"]):]
            previous.update(snippet=snippet, start=left["start"], end=max(left["end"], right["end"]))
            break
        else:
            selected.append(dict(excerpt))
    return selected


class DocumentService:
    def __init__(
        self,
        directory,
        embeddings,
        *,
        model,
        max_bytes=20 * 1024 * 1024,
        chunk_size=800,
        overlap=120,
        batch_size=32,
        min_text=30,
        max_distance=0.45,
    ):
        if not (0 <= overlap < chunk_size) or batch_size < 1 or max_bytes < 1:
            raise ValueError("Invalid ingestion settings.")
        self.directory = Path(directory)
        self.uploads = self.directory / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            self.directory / "application.sqlite3",
            check_same_thread=False,
            timeout=30.0,
        )
        self.connection.execute("PRAGMA busy_timeout = 30000")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        self.connection.commit()
        self.lock = RLock()
        self.embeddings = embeddings
        self.vectors = PolicyVectors(self.directory / "chroma")
        self.max_bytes, self.batch_size, self.min_text = max_bytes, batch_size, min_text
        self.max_distance = max_distance
        self.config = {
            "model": model,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "min_text": min_text,
            "format": 2,
        }
        self.fingerprint = hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode()
        ).hexdigest()
        # Interrupted candidates remain retryable after restart.
        for doc in self.list():
            if doc["status"] == "indexing":
                doc.update(
                    status="failed",
                    error="Indexing was interrupted. Retry this document.",
                )
                self._save(doc)

    def close(self):
        self.connection.close()

    def _save(self, doc):
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?)",
                (doc["document_id"], json.dumps(doc)),
            )

    def list(self):
        with self.lock:
            return [
                json.loads(r[0])
                for r in self.connection.execute(
                    "SELECT data FROM documents ORDER BY id"
                )
            ]

    def get(self, document_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT data FROM documents WHERE id=?", (document_id,)
            ).fetchone()
            if not row:
                raise KeyError(document_id)
            return json.loads(row[0])

    def catalog(self):
        """Metadata only: safe for planning before approval."""
        return [
            {
                k: d.get(k)
                for k in (
                    "document_id",
                    "filename",
                    "status",
                    "page_count",
                    "ocr_pages",
                    "error",
                )
            }
            | {"available": bool(d.get("active"))}
            for d in self.list()
        ]

    def available(self, ids):
        with self.lock:
            return all(
                any(d["document_id"] == i and d.get("active") for d in self.list())
                for i in ids
            )

    def upload(self, filename, content, *, document_id=None):
        with self.lock:
            if document_id is not None:
                raise ValueError(
                    "Policy documents are immutable. Add a new document instead."
                )
            if len(content) > self.max_bytes:
                return {
                    "filename": filename,
                    "status": "rejected",
                    "error": "PDF exceeds the configured file size limit.",
                }
            digest = hashlib.sha256(content).hexdigest()
            for doc in self.list():
                if doc["candidate"]["content_hash"] == digest or (
                    doc.get("active") and doc["active"]["content_hash"] == digest
                ):
                    return {**doc, "duplicate": True}
            doc = {"document_id": uuid4().hex, "active": None}
            path = self.uploads / f"{digest}.pdf"
            path.write_bytes(content)
            doc.setdefault("filename", filename.replace("\\", "/").split("/")[-1])
            doc["candidate"] = {
                "filename": filename.replace("\\", "/").split("/")[-1] or "policy.pdf",
                "content_hash": digest,
            }
            self._save(doc)
            return self._index(doc)

    def retry(self, document_id):
        with self.lock:
            return self._index(self.get(document_id))

    def rebuild_changed(self):
        return [
            self.retry(d["document_id"])
            for d in self.list()
            if d.get("active") and d["active"]["configuration"] != self.config
        ]

    def _index(self, doc):
        candidate = doc["candidate"]
        doc.update(status="indexing", error=None)
        self._save(doc)
        try:
            reader = PdfReader(
                BytesIO(
                    (self.uploads / f"{candidate['content_hash']}.pdf").read_bytes()
                )
            )
            if reader.is_encrypted:
                doc.update(
                    status="encrypted",
                    error="Encrypted PDF: upload an unencrypted copy.",
                )
                return doc
            doc["page_count"] = len(reader.pages)
            if not reader.pages:
                doc.update(status="empty", error="PDF has no pages.")
                return doc
            generation = hashlib.sha256(
                (
                    doc["document_id"] + candidate["content_hash"] + self.fingerprint
                ).encode()
            ).hexdigest()
            chunks, ocr = [], []
            for number, page in enumerate(reader.pages, 1):
                text = (page.extract_text() or "").strip()
                if len(text) < self.min_text:
                    ocr.append(number)
                    continue
                for start, end in page_chunks(text, self.config["chunk_size"], self.config["overlap"]):
                    chunks.append(
                        {
                            "text": text[start:end],
                            "start": start,
                            "end": end,
                            "document_id": doc["document_id"],
                            "filename": candidate["filename"],
                            "page": number,
                            "chunk_id": f"{generation}:{number}:{start}",
                            "content_hash": candidate["content_hash"],
                            "generation": generation,
                        }
                    )
            doc["ocr_pages"] = ocr
            if not chunks:
                doc.update(
                    status="needs_ocr",
                    error="No readable text. OCR is required before indexing.",
                )
                return doc
            dimensions, collection = None, None
            for offset in range(0, len(chunks), self.batch_size):
                batch = chunks[offset : offset + self.batch_size]
                # The configured Gemini client owns bounded retries and provider delays.
                vectors = self.embeddings.embed_documents([c["text"] for c in batch])
                if len(vectors) != len(batch) or any(
                    not v or any(not math.isfinite(x) for x in v) for v in vectors
                ):
                    raise ValueError("Invalid embedding response")
                dimensions = dimensions or len(vectors[0])
                if any(len(v) != dimensions for v in vectors):
                    raise ValueError("Inconsistent embedding dimensions")
                collection = f"policies-{self.fingerprint[:24]}-{dimensions}"
                self.vectors.upsert(collection, batch, vectors)
            doc["active"] = {
                **candidate,
                "generation": generation,
                "collection": collection,
                "dimensions": dimensions,
                "configuration": self.config,
                "page_count": len(reader.pages),
                "ocr_pages": ocr,
                "chunk_count": len(chunks),
            }
            doc.update(
                filename=candidate["filename"],
                status="ready_with_warnings" if ocr else "ready",
                warning=f"Pages {ocr} require OCR and are excluded from search."
                if ocr
                else None,
            )
        except Exception:  # noqa: BLE001 - sanitize parser, vector-store, and provider failures at the per-file boundary
            doc.update(
                status="failed",
                error="PDF extraction or indexing failed. Check the PDF and provider configuration, then retry.",
            )
        finally:
            self._save(doc)
        return doc

    def remove(self, document_id):
        with self.lock:
            doc = self.get(document_id)
            # Retain Chroma vectors by policy; removing the active manifest
            # excludes this document from future retrieval. Keep shared PDFs.
            remaining_hashes = {
                generation["content_hash"]
                for other in self.list()
                if other["document_id"] != document_id
                for generation in (other.get("candidate"), other.get("active"))
                if generation
            }
            for generation in (doc.get("candidate"), doc.get("active")):
                if generation and generation["content_hash"] not in remaining_hashes:
                    (self.uploads / f"{generation['content_hash']}.pdf").unlink(
                        missing_ok=True
                    )
            with self.connection:
                self.connection.execute(
                    "DELETE FROM documents WHERE id=?", (document_id,)
                )
            return doc

    def source(self, document_id):
        doc = self.get(document_id)
        active = doc.get("active")
        if not active:
            raise KeyError(document_id)
        return self.uploads / f"{active['content_hash']}.pdf", active["filename"]

    _QUERY_STOPWORDS = frozenset(
        {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "what",
            "when",
            "where",
            "which",
            "who",
            "how",
            "are",
            "does",
            "can",
            "may",
            "about",
            "company",
            "policy",
            "policies",
            "employee",
            "employees",
            "asteria",
        }
    )

    def search_policy_documents(
        self, query, document_ids, top_k=5, *, approved_document_ids
    ):
        if not query.strip() or not 1 <= top_k <= 20:
            raise ValueError("Supply a query and top_k between 1 and 20.")
        ids = set(document_ids) & set(approved_document_ids)
        query_terms = {
            term
            for term in re.findall(r"[a-z0-9]{2,}", query.casefold())
            if term not in self._QUERY_STOPWORDS
        }
        with self.lock:
            groups = {}
            for doc in self.list():
                active = doc.get("active")
                if (
                    doc["document_id"] in ids
                    and active
                    and active["configuration"]["model"] == self.config["model"]
                ):
                    groups.setdefault(active["collection"], []).append(
                        active["generation"]
                    )
            excerpts = []
            if groups:
                vector = self.embeddings.embed_query(query)
                candidate_limit = (
                    min(top_k * 3, 60)
                    if top_k <= 1
                    else min(max(top_k * 5, 25), 60)
                )
                for collection, generations in groups.items():
                    # Never query a collection with incompatible vector dimensions.
                    dimension = int(collection.rsplit("-", 1)[1])
                    if len(vector) != dimension:
                        continue
                    result = self.vectors.search(
                        collection, generations, vector, candidate_limit
                    )
                    docs = (result.get("documents") or [[]])[0]
                    metas = (result.get("metadatas") or [[]])[0]
                    dists = (result.get("distances") or [[]])[0]
                    for text, metadata, distance in zip(docs, metas, dists):
                        if distance <= self.max_distance:
                            text_lower = text.casefold()
                            matches = (
                                sum(
                                    1
                                    for term in query_terms
                                    if re.search(
                                        r"\b" + re.escape(term) + r"\b", text_lower
                                    )
                                    or (len(term) >= 4 and term in text_lower)
                                )
                                if query_terms
                                else 0
                            )
                            lexical_bonus = (
                                0.14 * (matches / len(query_terms))
                                if query_terms
                                else 0.0
                            )
                            excerpts.append(
                                {
                                    **metadata,
                                    "snippet": text,
                                    "score": float(distance),
                                    "_rank": float(distance) - lexical_bonus,
                                    "source_url": f"/documents/{metadata['document_id']}/file#page={metadata['page']}",
                                }
                            )
            excerpts.sort(key=lambda c: (c["_rank"], c["score"]))
            for item in excerpts:
                item.pop("_rank", None)
            return {
                "status": "ready" if excerpts else "insufficient_evidence",
                "excerpts": collapse_overlapping_excerpts(excerpts)[:top_k],
                "score_type": "cosine_distance",
                "message": None
                if excerpts
                else "Insufficient evidence in the selected policies.",
            }
