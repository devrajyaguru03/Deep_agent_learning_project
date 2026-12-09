"""Load application configuration from the environment and app/.env."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent
ENV_FILE = APP_DIR / ".env"
EMPLOYEE_DB_PATH = APP_DIR / "data_base" / "employees.sqlite3"
STORAGE_DIR = APP_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
CHROMA_DIR = STORAGE_DIR / "chroma"
CHECKPOINT_DB_PATH = STORAGE_DIR / "agent_checkpoints.sqlite3"
APPLICATION_DB_PATH = STORAGE_DIR / "application.sqlite3"

ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ConfigurationError(RuntimeError):
    """Configuration is missing or invalid."""


class FrontendSettings(BaseSettings):
    """Load the UI address without requiring backend provider credentials."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    api_base_url: HttpUrl = Field(
        default="http://127.0.0.1:8000",
        validation_alias=AliasChoices("HR_API_URL", "API_BASE_URL"),
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
        populate_by_name=True,
    )

    document_admin_api_key: SecretStr | None = Field(
        default=None, min_length=1, repr=False
    )

    chat_provider: Literal["cloud", "ollama"] = "cloud"
    ollama_chat_model: ModelName = "llama3.2:3b"
    ollama_base_url: HttpUrl = "http://127.0.0.1:11434"

    google_api_key: SecretStr | None = Field(default=None, min_length=1, repr=False)
    groq_api_key: SecretStr | None = Field(
        default=None,
        min_length=1,
        repr=False,
        validation_alias=AliasChoices("GROQ_SQL_API_KEY", "GROQ_API_KEY"),
    )
    groq_planner_api_key: SecretStr | None = Field(
        default=None, min_length=1, repr=False
    )
    groq_document_api_key: SecretStr | None = Field(
        default=None, min_length=1, repr=False
    )
    groq_planner_model: ModelName | None = None
    gemini_chat_model: ModelName | None = None
    groq_chat_model: ModelName | None = None
    embedding_model: ModelName = "BAAI/bge-small-en-v1.5"
    gemini_embedding_model: ModelName = "models/gemini-embedding-001"
    api_base_url: HttpUrl = "http://127.0.0.1:8000"
    pdf_max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    pdf_embedding_batch_size: int = Field(default=32, ge=1, le=100)
    policy_max_cosine_distance: float = Field(default=0.45, ge=0, le=2)
    provider_timeout_seconds: float = Field(default=30, gt=0, le=300)
    graph_step_timeout_seconds: float = Field(default=120, gt=0, le=1800)
    graph_recursion_limit: int = Field(default=100, ge=1, le=1000)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    provider_max_output_tokens: int = Field(default=2048, ge=256, le=8192)
    provider_request_token_budget: int = Field(default=7500, ge=1024, le=1000000)

    @field_validator("provider_request_token_budget")
    @classmethod
    def require_input_capacity(cls, value, info: ValidationInfo):
        output = info.data.get("provider_max_output_tokens")
        if output is not None and output >= value:
            raise ValueError(
                "PROVIDER_MAX_OUTPUT_TOKENS must be smaller than "
                "PROVIDER_REQUEST_TOKEN_BUDGET so input messages and tools can fit. "
                "Lower the output limit or raise the total budget within the model's context capacity."
            )
        return value

    @field_validator("groq_api_key", "groq_chat_model")
    @classmethod
    def require_cloud_configuration(cls, value, info: ValidationInfo):
        if info.data.get("chat_provider") == "cloud" and value is None:
            raise ValueError("Required for cloud chat")
        return value


def load_settings() -> Settings:
    """Validate settings at startup with messages safe to put in logs."""
    try:
        return Settings()
    except ValidationError as error:
        invalid_variables = [
            (
                "GROQ_SQL_API_KEY or GROQ_API_KEY"
                if item["loc"][0] == "groq_api_key"
                else str(item["loc"][0]).upper()
            )
            for item in error.errors()
        ]
        raise ConfigurationError(
            f"Missing or invalid configuration in app/.env or the environment: "
            f"{', '.join(invalid_variables)}"
            + (
                ". PROVIDER_MAX_OUTPUT_TOKENS must be smaller than "
                "PROVIDER_REQUEST_TOKEN_BUDGET to leave room for input messages and tools."
                if any(
                    item["loc"] == ("provider_request_token_budget",)
                    and item["type"] == "value_error"
                    for item in error.errors()
                )
                else ""
            )
        ) from None


def main() -> int:
    try:
        load_settings()
    except ConfigurationError as error:
        print(error)
        return 1
    print("Configuration is valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
