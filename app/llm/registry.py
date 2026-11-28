"""Resolución de alias de modelo y registro de proveedores (portabilidad)."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass

from app.llm.base import LLMProvider

logger = logging.getLogger("cv-agent")

DEFAULT_ALIAS = "cv-agent"


async def aclose_quietly(resource: object, label: str) -> None:
    """Cierra un cliente si expone aclose()/close(); un fallo se registra y no se propaga."""
    for method in ("aclose", "close"):
        closer = getattr(resource, method, None)
        if callable(closer):
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.warning("close_failed", extra={"resource": label}, exc_info=True)
            return


@dataclass(frozen=True)
class ResolvedModel:
    alias: str
    provider: str
    model: str


def parse_target(target: str) -> tuple[str, str]:
    provider, sep, model = target.partition(":")
    if not sep or not provider or not model:
        raise ValueError(f"Destino de alias inválido (se espera 'proveedor:modelo'): {target!r}")
    return provider, model


class ModelResolver:
    def __init__(self, aliases: dict[str, str], default_provider: str, default_model: str) -> None:
        self._aliases = {alias: parse_target(target) for alias, target in aliases.items()}
        self._default = ResolvedModel(DEFAULT_ALIAS, default_provider, default_model)

    def resolve(self, requested: str | None) -> tuple[ResolvedModel, bool]:
        if requested and requested in self._aliases:
            provider, model = self._aliases[requested]
            return ResolvedModel(requested, provider, model), False
        fell_back = requested is not None and requested != DEFAULT_ALIAS
        return self._default, fell_back


class ProviderRegistry:
    def __init__(self, factories: dict[str, Callable[[], LLMProvider]]) -> None:
        self._factories = dict(factories)
        self._instances: dict[str, LLMProvider] = {}

    def get(self, name: str) -> LLMProvider:
        if name not in self._instances:
            if name not in self._factories:
                raise ValueError(f"Proveedor LLM desconocido: {name}")
            self._instances[name] = self._factories[name]()
        return self._instances[name]

    async def aclose(self) -> None:
        for name, instance in list(self._instances.items()):
            await aclose_quietly(instance, f"provider:{name}")
