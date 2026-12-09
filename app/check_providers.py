"""Run live checks with synthetic input and report only check results."""

import logging
import math
from collections.abc import Callable

from langchain.chat_models import BaseChatModel
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool

from app.agents import create_embeddings, initialize_providers
from app.provider_runtime import PROVIDER_ERRORS, provider_error
from app.settings import ConfigurationError, Settings, load_settings


@tool
def count_sample_days(weeks: int) -> int:
    """Return the number of days in the given number of weeks."""
    return weeks * 7


def check_chat(model: BaseChatModel) -> str:
    prompt = HumanMessage(
        content="Call count_sample_days for six weeks, then reply with only the result."
    )
    request = model.bind_tools([count_sample_days], tool_choice=count_sample_days.name)
    response = request.invoke([prompt])
    if len(response.tool_calls) != 1:
        raise RuntimeError("Expected one tool call")
    call = response.tool_calls[0]
    if call["name"] != count_sample_days.name or call["args"] != {"weeks": 6}:
        raise RuntimeError("Unexpected tool arguments")
    result = ToolMessage(
        content=str(count_sample_days.invoke(call["args"])), tool_call_id=call["id"]
    )
    answer = model.bind_tools([count_sample_days]).invoke([prompt, response, result])
    if answer.text.strip().rstrip(".") != "42" or answer.tool_calls:
        raise RuntimeError("Expected the model to return the tool result")
    return "tool call and result verified"


def check_embeddings(settings: Settings, embeddings=None) -> str:
    embeddings = (
        embeddings if embeddings is not None else create_embeddings(settings)
    )
    documents = embeddings.embed_documents(
        ["The sample office opens on Monday.", "The sample office closes on Friday."]
    )
    query = embeddings.embed_query("When does the sample office open?")
    if (
        len(documents) != 2
        or not query
        or any(len(vector) != len(query) for vector in documents)
        or any(
            not math.isfinite(value)
            for vector in [*documents, query]
            for value in vector
        )
    ):
        raise RuntimeError("Document and query vectors have incompatible dimensions")
    return f"document and query vectors verified at {len(query)} dimensions"


def run_check(label: str, check: Callable[[], str]) -> bool:
    try:
        result = check()
    except Exception as error:  # noqa: BLE001 - SDK errors can contain request details.
        failure = provider_error(label, error)
        print(f"{label} failed ({failure['code']}): {failure['message']}")
        return False
    print(f"{label} passed ({result}).")
    return True


def main() -> int:
    # SDK diagnostics can include request details. Print only the summaries above.
    logging.disable(logging.CRITICAL)
    try:
        settings = load_settings()
        providers = initialize_providers(settings)
    except ConfigurationError as error:
        print(error)
        return 1
    except PROVIDER_ERRORS as error:
        print(
            f"Provider initialization failed: {provider_error('providers', error)['message']}"
        )
        return 1
    if settings.chat_provider == "ollama":
        chat_ok = run_check(
            "Ollama shared chat", lambda: check_chat(providers.planner_chat)
        )
        embeddings_ok = run_check(
            "BGE embeddings", lambda: check_embeddings(settings, providers.embeddings)
        )
        return 0 if chat_ok and embeddings_ok else 1
    results = [
        run_check(
            "Groq planner" if providers.planner_chat is not None else "Gemini chat",
            lambda: check_chat(
                providers.planner_chat
                if providers.planner_chat is not None
                else providers.gemini_chat
            ),
        ),
        run_check("Groq SQL", lambda: check_chat(providers.groq_chat)),
        run_check(
            "BGE embeddings",
            lambda: check_embeddings(settings, providers.embeddings),
        ),
    ]
    if providers.document_chat is not None:
        results.append(run_check("Groq documents", lambda: check_chat(providers.document_chat)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
