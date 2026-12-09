"""Local BGE embeddings for document indexing and policy retrieval."""

from langchain_core.embeddings import Embeddings

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class BgeEmbeddings(Embeddings):
    """Adapt SentenceTransformer to the document/query embedding interface."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        # Import and load only at provider initialization, never at module import.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(
            QUERY_INSTRUCTION + text,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
