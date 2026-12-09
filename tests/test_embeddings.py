"""Offline contracts for the local SentenceTransformer embedding adapter."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from app import agents, check_providers
from app.embeddings import QUERY_INSTRUCTION, BgeEmbeddings
from app.settings import Settings


@pytest.fixture
def sentence_transformer(monkeypatch):
    factory = Mock()
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    return factory


def test_bge_default_model_and_document_query_vectors(sentence_transformer):
    sentence_transformer.return_value.encode.side_effect = [
        np.array([[0.6, 0.8], [0.8, 0.6]]),
        np.array([0.6, 0.8]),
    ]
    embeddings = BgeEmbeddings()
    sentence_transformer.assert_called_once_with("BAAI/bge-small-en-v1.5")
    assert embeddings.embed_documents(["first", "second"]) == [[0.6, 0.8], [0.8, 0.6]]
    assert embeddings.embed_query("question") == [0.6, 0.8]
    calls = sentence_transformer.return_value.encode.call_args_list
    assert calls[0].args == (["first", "second"],)
    assert calls[1].args == (QUERY_INSTRUCTION + "question",)
    assert all(
        call.kwargs == {"normalize_embeddings": True, "show_progress_bar": False}
        for call in calls
    )


def test_empty_document_batch_does_not_encode(sentence_transformer):
    assert BgeEmbeddings().embed_documents([]) == []
    sentence_transformer.return_value.encode.assert_not_called()


def test_model_loading_failure_propagates(sentence_transformer):
    sentence_transformer.side_effect = OSError("Model is unavailable")
    with pytest.raises(OSError, match="Model is unavailable"):
        BgeEmbeddings()


def test_encoding_failure_propagates(sentence_transformer):
    embeddings = BgeEmbeddings()
    sentence_transformer.return_value.encode.side_effect = RuntimeError("Encoding failed")
    with pytest.raises(RuntimeError, match="Encoding failed"):
        embeddings.embed_documents(["document"])
    with pytest.raises(RuntimeError, match="Encoding failed"):
        embeddings.embed_query("query")


def test_embedding_configuration_and_factory(sentence_transformer, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    settings = Settings(
        _env_file=None,
        google_api_key="fake",
        groq_api_key="fake",
        gemini_chat_model="sample",
        groq_chat_model="sample",
    )
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert isinstance(agents.create_embeddings(settings), BgeEmbeddings)
    sentence_transformer.assert_called_once_with(settings.embedding_model)
    monkeypatch.setenv("EMBEDDING_MODEL", "sample-local-model")
    configured = Settings(
        _env_file=None, **settings.model_dump(exclude={"embedding_model"})
    )
    assert configured.embedding_model == "sample-local-model"
    agents.create_embeddings(configured)
    sentence_transformer.assert_called_with("sample-local-model")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{**settings.model_dump(), "embedding_model": " "})


def test_provider_check_defaults_to_local_embeddings(monkeypatch):
    embeddings = Mock()
    embeddings.embed_documents.return_value = [[0.6, 0.8], [0.8, 0.6]]
    embeddings.embed_query.return_value = [0.6, 0.8]
    create = Mock(return_value=embeddings)
    monkeypatch.setattr(check_providers, "create_embeddings", create)
    settings = object()
    assert check_providers.check_embeddings(settings).endswith("2 dimensions")
    create.assert_called_once_with(settings)
