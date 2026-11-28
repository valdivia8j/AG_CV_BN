"""Request de POST /v1/responses. Servidor 'superset': tolera campos desconocidos."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CreateResponseRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[dict[str, Any]] | None = None
    instructions: str | None = None
    previous_response_id: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    stream: bool = False
    store: bool | None = None
    background: bool | None = None
    max_output_tokens: int | None = Field(default=None, ge=1, le=64000)
    max_tool_calls: int | None = Field(default=None, ge=0)
    metadata: dict[str, str] | None = None
    parallel_tool_calls: bool | None = None
    truncation: Literal["auto", "disabled"] | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    top_logprobs: int | None = None
    text: dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None
    service_tier: str | None = None
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None

    @field_validator("metadata")
    @classmethod
    def _metadata_limits(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return value
        if len(value) > 16:
            raise ValueError("metadata supports at most 16 key-value pairs")
        for key, val in value.items():
            if len(key) > 64 or len(val) > 512:
                raise ValueError("metadata keys must be <= 64 chars and values <= 512 chars")
        return value

    def unknown_fields(self) -> list[str]:
        return sorted((self.model_extra or {}).keys())


class CompactRequest(BaseModel):
    """Request de POST /v1/responses/compact (CompactResponseMethodPublicBody)."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)  # requerido: sin él, 400 con param "model"
    input: str | list[dict[str, Any]] | None = None
    previous_response_id: str | None = None
    instructions: str | None = None
    prompt_cache_key: str | None = Field(default=None, max_length=64)
