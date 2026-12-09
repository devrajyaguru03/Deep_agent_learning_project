"""Persistent Chroma vectors; embedding calls always use the configured provider."""

import chromadb


class PolicyVectors:
    def __init__(self, directory):
        self.client = chromadb.PersistentClient(path=str(directory))

    def collection(self, name):
        return self.client.get_or_create_collection(
            name=name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, name, chunks, vectors):
        self.collection(name).upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{k: v for k, v in c.items() if k != "text"} for c in chunks],
            embeddings=vectors,
        )

    def search(self, name, generations, vector, top_k):
        collection = self.collection(name)
        count = collection.count()
        if not generations or count == 0 or top_k < 1:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        return collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, count),
            where={"generation": {"$in": generations}},
            include=["documents", "metadatas", "distances"],
        )

    def remove(self, name, document_id):
        self.collection(name).delete(where={"document_id": document_id})
