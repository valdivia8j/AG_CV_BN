"""Configuración tipada del servicio. Los secretos son SecretStr y nunca se imprimen."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

MIN_SIGNING_KEY_CHARS = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        hide_input_in_errors=True,  # un secreto inválido nunca debe aparecer en el error
    )

    # --- LLM ---
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    llm_effort: Literal["low", "medium", "high"] = "low"
    llm_max_output_tokens: int = 4096
    model_aliases: dict[str, str] = {"cv-agent": "anthropic:claude-sonnet-5-5"}
    anthropic_api_key: SecretStr | None = None

    # --- Embeddings / retrieval ---
    embedding_model: str = "voyage-4"
    voyage_api_key: SecretStr | None = None
    voyage_timeout_s: float = 3.0
    index_dir: str = "index"
    knowledge_dir: str = "knowledge"

    # --- Agente ---
    max_tool_iterations: int = 4
    turn_timeout_s: float = 60.0

    # --- Seguridad ---
    agent_api_key_hashes: Annotated[list[str], NoDecode] = []
    session_signing_key: SecretStr | None = None
    web_chat_enabled: bool = True
    session_ttl_s: int = 1800
    session_max_turns: int = 20
    rate_limit_api_per_min: int = 30
    rate_limit_web_per_min: int = 10
    max_body_bytes: int = 262_144
    # Sesiones web (anónimas): topes más estrictos que los de una API key (control de costo).
    web_max_body_bytes: int = 131_072
    web_max_output_tokens: int = 2048
    max_input_items: int = 50
    max_text_chars: int = 8000
    allowed_contact_emails: list[str] = ["contacto@example.com"]
    # La suite de conformidad se sirve desde el subdominio www (se vio en el Referer de las
    # peticiones reales); sin él el preflight devuelve 400.
    cors_allow_origins: Annotated[list[str], NoDecode] = [
        "https://openresponses.org",
        "https://www.openresponses.org",
    ]

    # --- Estado ---
    state_backend: Literal["memory", "firestore"] = "memory"
    gcp_project: str | None = None
    response_ttl_hours: int = 24
    state_timeout_s: float = 4.0  # tope por llamada a Firestore (get/put)

    # --- Observabilidad ---
    otel_exporter: Literal["none", "console", "gcp"] = "none"
    log_level: str = "INFO"
    cost_per_mtok_input_usd: float = 2.0
    cost_per_mtok_output_usd: float = 10.0

    # --- Evals ---
    eval_judge_model: str = "claude-opus-5-5"

    @field_validator("session_signing_key", mode="after")
    @classmethod
    def _signing_key_min_length(cls, value: SecretStr | None) -> SecretStr | None:
        # Vacío o None = chat web sin sesiones. Si se define, debe resistir fuerza bruta/forja.
        if value is not None and 0 < len(value.get_secret_value()) < MIN_SIGNING_KEY_CHARS:
            raise ValueError(
                f"SESSION_SIGNING_KEY debe tener al menos {MIN_SIGNING_KEY_CHARS} caracteres"
            )
        return value

    @field_validator("cors_allow_origins", mode="after")
    @classmethod
    def _no_wildcard_origin(cls, value: list[str]) -> list[str]:
        if any(origin.strip() == "*" for origin in value):
            raise ValueError("CORS_ALLOW_ORIGINS no admite '*': lista los orígenes permitidos")
        return value

    @field_validator("agent_api_key_hashes", "cors_allow_origins", mode="before")
    @classmethod
    def _parse_hashes(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("["):
                return json.loads(value)
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def secret_values(self) -> list[str]:
        """Valores de secretos presentes (para redactarlos de los logs)."""
        secrets = (self.anthropic_api_key, self.voyage_api_key, self.session_signing_key)
        return [s.get_secret_value() for s in secrets if s is not None and s.get_secret_value()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
