"""Frontend configuration must work independently of provider credentials."""

import pytest
from pydantic import ValidationError

from app.settings import ConfigurationError, FrontendSettings, Settings, load_settings


@pytest.fixture
def clear_frontend_environment(monkeypatch):
    for name in ("API_BASE_URL", "HR_API_URL", "GROQ_API_KEY", "GROQ_SQL_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_frontend_defaults_without_provider_credentials(clear_frontend_environment):
    assert (
        str(FrontendSettings(_env_file=None).api_base_url) == "http://127.0.0.1:8000/"
    )


def test_frontend_reads_env_file_and_environment_override(
    clear_frontend_environment, tmp_path, monkeypatch
):
    env = tmp_path / ".env"
    env.write_text("API_BASE_URL=http://127.0.0.1:8001\nUNRELATED_SETTING=ignored\n")
    assert str(FrontendSettings(_env_file=env).api_base_url) == "http://127.0.0.1:8001/"
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8002")
    assert str(FrontendSettings(_env_file=env).api_base_url) == "http://127.0.0.1:8002/"
    monkeypatch.setenv("HR_API_URL", "http://127.0.0.1:8003")
    assert str(FrontendSettings(_env_file=env).api_base_url) == "http://127.0.0.1:8003/"


@pytest.mark.parametrize("address", ["not-a-url", "ftp://localhost:8000"])
def test_frontend_rejects_invalid_backend_address(
    clear_frontend_environment, monkeypatch, address
):
    monkeypatch.setenv("API_BASE_URL", address)
    with pytest.raises(ValidationError):
        FrontendSettings(_env_file=None)


@pytest.mark.parametrize("output,budget", [(8192, 6144), (2048, 2048)])
def test_output_limit_must_leave_room_for_input(monkeypatch, output, budget):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")
    monkeypatch.setenv("PROVIDER_MAX_OUTPUT_TOKENS", str(output))
    monkeypatch.setenv("PROVIDER_REQUEST_TOKEN_BUDGET", str(budget))
    with pytest.raises(ValidationError, match="must be smaller"):
        Settings(_env_file=None)
    with pytest.raises(ConfigurationError, match="must be smaller") as failure:
        load_settings()
    assert "PROVIDER_MAX_OUTPUT_TOKENS" in str(failure.value)
    assert "PROVIDER_REQUEST_TOKEN_BUDGET" in str(failure.value)


@pytest.mark.parametrize("output,budget", [(2048, 6144), (8192, 16384), (256, 1024)])
def test_valid_token_budgets_preserve_configured_limits(monkeypatch, output, budget):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")
    monkeypatch.setenv("PROVIDER_MAX_OUTPUT_TOKENS", str(output))
    monkeypatch.setenv("PROVIDER_REQUEST_TOKEN_BUDGET", str(budget))
    settings = Settings(_env_file=None)
    assert settings.provider_max_output_tokens == output
    assert settings.provider_request_token_budget == budget


def test_default_budget_is_valid(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")
    monkeypatch.delenv("PROVIDER_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.delenv("PROVIDER_REQUEST_TOKEN_BUDGET", raising=False)
    settings = Settings(_env_file=None)
    assert settings.provider_max_output_tokens < settings.provider_request_token_budget
