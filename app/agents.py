"""Create the provider clients used by the HR agents."""

from dataclasses import dataclass

from google.genai.types import HttpOptions, HttpRetryOptions
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from pydantic import SecretStr

from app.embeddings import BgeEmbeddings
from app.settings import Settings


def create_gemini_chat(settings: Settings) -> ChatGoogleGenerativeAI:
    """Build the chat client for the parent and document agents."""
    if settings.google_api_key is None or settings.gemini_chat_model is None:
        raise ValueError(
            "GOOGLE_API_KEY and GEMINI_CHAT_MODEL are required for Gemini chat."
        )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=settings.google_api_key,
        vertexai=False,
        timeout=settings.provider_timeout_seconds,
        # The locked Gemini SDK counts attempts, including the initial request.
        max_retries=settings.provider_max_retries + 1,
        temperature=0,
        max_output_tokens=settings.provider_max_output_tokens,
    )


def create_groq_chat(
    settings: Settings, *, api_key: SecretStr | None = None
) -> ChatGroq:
    """Build a shared-model Groq client with the supplied key or the SQL default."""
    return ChatGroq(
        model=settings.groq_chat_model,
        api_key=api_key or settings.groq_api_key,
        timeout=settings.provider_timeout_seconds,
        max_retries=settings.provider_max_retries,
        temperature=0,
        max_tokens=settings.provider_max_output_tokens,
    )


def create_groq_planner(settings: Settings) -> ChatGroq:
    """Use a dedicated planning key when supplied, otherwise the shared Groq key."""
    return ChatGroq(
        model=settings.groq_planner_model or settings.groq_chat_model,
        api_key=settings.groq_planner_api_key or settings.groq_api_key,
        timeout=settings.provider_timeout_seconds,
        max_retries=settings.provider_max_retries,
        temperature=0,
        max_tokens=settings.provider_max_output_tokens,
    )


class BoundedGeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    """Apply request bounds to sync and async document/query embedding calls.

    The locked integration does not forward its request_options field. Attach
    HTTP options to the shared request config instead.
    """

    request_timeout_seconds: float = 30
    request_max_retries: int = 2

    def _build_config(self, **kwargs):
        config = super()._build_config(**kwargs)
        config.http_options = HttpOptions(
            timeout=int(self.request_timeout_seconds * 1000),
            retry_options=HttpRetryOptions(attempts=self.request_max_retries + 1),
        )
        return config


def create_gemini_embeddings(settings: Settings) -> BoundedGeminiEmbeddings:
    """Build the text embedding client for policy retrieval."""
    return BoundedGeminiEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
        vertexai=False,
        request_timeout_seconds=settings.provider_timeout_seconds,
        request_max_retries=settings.provider_max_retries,
    )


def create_embeddings(settings: Settings) -> BgeEmbeddings:
    """Load the local SentenceTransformer used for policy retrieval."""
    return BgeEmbeddings(settings.embedding_model)


@dataclass(frozen=True)
class ProviderClients:
    gemini_chat: ChatGoogleGenerativeAI | None
    groq_chat: BaseChatModel  # SQL client (legacy field name)
    embeddings: BgeEmbeddings
    planner_chat: BaseChatModel | None = None
    document_chat: BaseChatModel | None = None
    request_token_budget: int = 7500


def initialize_providers(settings: Settings | None = None) -> ProviderClients:
    """Call once during backend startup; importing modules creates no clients."""
    from app.settings import load_settings

    settings = settings if settings is not None else load_settings()
    if settings.chat_provider == "ollama":
        chat = ChatOllama(
            model=settings.ollama_chat_model,
            base_url=str(settings.ollama_base_url).rstrip("/"),
            temperature=0,
            keep_alive=0,
            num_ctx=settings.provider_request_token_budget,
            num_predict=settings.provider_max_output_tokens,
            client_kwargs={"timeout": settings.provider_timeout_seconds},
        )
        return ProviderClients(
            gemini_chat=None,
            groq_chat=chat,
            planner_chat=chat,
            document_chat=chat,
            embeddings=create_embeddings(settings),
            request_token_budget=settings.provider_request_token_budget,
        )
    use_groq_planner = (
        settings.groq_planner_api_key is not None
        or settings.google_api_key is None
        or settings.gemini_chat_model is None
    )
    return ProviderClients(
        None if use_groq_planner else create_gemini_chat(settings),
        create_groq_chat(settings),
        create_embeddings(settings),
        create_groq_planner(settings) if use_groq_planner else None,
        document_chat=create_groq_chat(settings, api_key=settings.groq_document_api_key)
        if settings.groq_document_api_key is not None
        else None,
        request_token_budget=settings.provider_request_token_budget,
    )
