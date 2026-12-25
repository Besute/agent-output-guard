from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MAI-Agent Backend"
    app_env: str = "development"
    database_url: str = Field(
        default="postgresql+psycopg://mai_agent:***@localhost:5432/mai_backend"
    )
    acp_transport: str = "stdio"
    hermes_command: str = "hermes-acp"
    hermes_cwd: str = "."
    hermes_run_as: str | None = None
    acp_startup_timeout_seconds: int = 60
    acp_prompt_timeout_seconds: int = 600
    hermes_max_processes: int = Field(default=8, ge=1)
    hermes_idle_timeout_seconds: int = Field(default=900, ge=1)
    mcp_public_url: str = "http://localhost:8000/mcp"
    llm_base_url: str | None = Field(
        default=None, validation_alias=AliasChoices("LLM_BASE_URL", "QWEN_BASE_URL")
    )
    llm_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("LLM_API_KEY", "QWEN_API_KEY")
    )
    document_model: str | None = Field(
        default=None, validation_alias=AliasChoices("DOCUMENT_MODEL", "QWEN_MODEL")
    )
    ai_api_ca_bundle: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_model: str = "bge-m3"
    max_upload_size_bytes: int = 10 * 1024 * 1024
    max_image_size_bytes: int = 10 * 1024 * 1024
    embedding_dimensions: int = 1024
    official_source_domains: str = "mai.ru,priem.mai.ru"
    official_source_root_urls: str = "https://mai.ru,https://priem.mai.ru"
    telegram_bot_token: str | None = None
    telegram_polling_timeout_seconds: int = 10
    guard_level: Literal["auto", "1", "2", "3"] = "auto"
    guard_translation_enabled: bool = False
    guard_translation_model_dir: str = "/app/guard-models"
    guard_translation_max_chars: int = Field(default=4000, ge=256, le=20000)
    guard_semantic_api_key: SecretStr | None = None
    guard_semantic_base_url: str = ""
    guard_semantic_model: str = ""
    guard_semantic_auth: str = ""
    guard_semantic_options: str = ""
    guard_max_leak_risk: Decimal = Field(default=Decimal("0.09"), ge=0, le=1, allow_inf_nan=False)
    # Incident delivery is restricted to the authorized human on-call webhook.
    security_incident_webhook_url: str = ""
    security_incident_webhook_token: SecretStr | None = None
    # Fernet key for the encrypted blocked-output evidence envelope. Keep it
    # separate from all Hermes and Guard credentials.
    security_incident_evidence_key: SecretStr | None = None
    security_incident_share_blocked_output: bool = False
    # Data architecture: three independent databases on the same Postgres
    # server. The service DB stores operational data and public chat messages,
    # not the agent's private transcript. The agent's own database
    # (applicants, applications, ege_scores, ratings,
    # knowledge_*) is reachable through the sql_query MCP tool, and the
    # synthetic ФИС ГИА database (EGE results source) through the ФИС MCP
    # tools. The names below are swapped into the database_url path.
    own_db_name: str = "mai_agent"
    fis_db_name: str = "mai_fis_gia"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def output_guard_level(self) -> int:
        if self.guard_level != "auto":
            return int(self.guard_level)
        key = self.guard_semantic_api_key
        if (key and key.get_secret_value().strip()) or self.guard_semantic_auth.strip().lower() == "none":
            return 3
        return 2 if self.guard_translation_enabled else 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
