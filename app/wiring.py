"""Ensamblado de componentes reales a partir de Settings (Anthropic + RAG + prompt de CV)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr

from app.agent.orchestrator import AgentConfig, Orchestrator
from app.agent.prompts import CVPromptBuilder
from app.api.service import ResponseService
from app.config import Settings
from app.guardrails.output import StreamRedactor
from app.knowledge.loader import load_knowledge
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMProvider
from app.llm.fake_provider import FakeProvider
from app.llm.registry import (
    DEFAULT_ALIAS,
    ModelResolver,
    ProviderRegistry,
    aclose_quietly,
    parse_target,
)
from app.observability.logging import log_event
from app.retrieval.embedder import Embedder, VoyageEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index import Index, load_index
from app.state.firestore_store import FirestoreStore
from app.state.memory_store import MemoryStore
from app.state.store import ResponseStore
from app.tools.profile_tools import build_profile_tools
from app.tools.registry import ToolRegistry

logger = logging.getLogger("cv-agent")

ProviderFactories = dict[str, Callable[[], LLMProvider]]


@dataclass
class Components:
    service: ResponseService
    settings: Settings
    index: Index | None = None
    embedder: Embedder | None = None

    async def aclose(self) -> None:
        """Cierra los clientes (proveedores LLM, embedder y store) al apagar el servicio."""
        await self.service.providers.aclose()
        close_store = getattr(self.service.store, "close", None)
        if callable(close_store):
            close_store()
        if self.embedder is not None:
            await aclose_quietly(self.embedder, "embedder")


def _require(secret: SecretStr | None, name: str) -> str:
    """Desenvuelve un secreto solo al construir el cliente; el mensaje nombra la variable."""
    if secret is None or not secret.get_secret_value():
        raise RuntimeError(f"Falta la variable de entorno {name}")
    return secret.get_secret_value()


def _on_degraded(reason: str) -> None:
    log_event("retrieval.degraded", logging.WARNING, reason=reason)


def _validate_index(index: Index, embedder: Embedder | None) -> None:
    """El índice debe haberse construido con el mismo modelo (y dimensión) que el embedder."""
    if embedder is None:
        return
    built_with = index.manifest["embedding_model"]
    if built_with != embedder.model:
        raise RuntimeError(
            f"El índice fue construido con {built_with} pero el embedder usa "
            f"{embedder.model}. Reconstruye el índice con scripts/build_index.py."
        )
    dim = getattr(embedder, "dim", None)
    if isinstance(dim, int) and dim != index.manifest["dim"]:
        raise RuntimeError(
            f"El índice tiene dimensión {index.manifest['dim']} pero el embedder produce {dim}. "
            "Reconstruye el índice con scripts/build_index.py."
        )


def _build_store(settings: Settings) -> ResponseStore:
    """Elige el store por STATE_BACKEND. El cliente de Firestore solo se crea si se pide."""
    if settings.state_backend == "firestore":
        if not settings.gcp_project:
            raise RuntimeError("Falta la variable de entorno GCP_PROJECT (STATE_BACKEND=firestore)")
        return FirestoreStore(
            project=settings.gcp_project,
            ttl_hours=settings.response_ttl_hours,
            timeout_s=settings.state_timeout_s,
        )
    return MemoryStore(ttl_s=settings.response_ttl_hours * 3600)


def _build_factories(settings: Settings, injected: ProviderFactories | None) -> ProviderFactories:
    factories: ProviderFactories = {
        "anthropic": lambda: AnthropicProvider(
            _require(settings.anthropic_api_key, "ANTHROPIC_API_KEY")
        ),
    }
    # El proveedor fake solo es alcanzable si se elige explícitamente o se inyecta (tests).
    if settings.llm_provider == "fake":
        factories["fake"] = FakeProvider
    factories.update(injected or {})
    return factories


def _validate_model_config(
    settings: Settings, factories: ProviderFactories, injected: ProviderFactories | None
) -> None:
    """Falla al arrancar (no en la primera petición) si la configuración de modelos es inválida."""
    default_target = f"{settings.llm_provider}:{settings.llm_model}"
    try:
        targets = {alias: parse_target(t) for alias, t in settings.model_aliases.items()}
    except ValueError as exc:
        raise RuntimeError(f"MODEL_ALIASES inválido: {exc}") from exc
    declared = settings.model_aliases.get(DEFAULT_ALIAS)
    if declared is not None and declared != default_target:
        raise RuntimeError(
            f"El alias {DEFAULT_ALIAS} apunta a {declared!r} pero LLM_PROVIDER/LLM_MODEL "
            f"indican {default_target!r}; deben coincidir."
        )
    used = {provider for provider, _ in targets.values()} | {settings.llm_provider}
    for provider in sorted(used):
        if provider not in factories:
            raise RuntimeError(
                f"Proveedor LLM desconocido o no habilitado: {provider!r} "
                f"(disponibles: {', '.join(sorted(factories))})"
            )
    # Falla pronto por credencial faltante del proveedor real (si no se inyectó otro).
    if "anthropic" in used and "anthropic" not in (injected or {}):
        _require(settings.anthropic_api_key, "ANTHROPIC_API_KEY")


def build_components(
    settings: Settings,
    *,
    provider_factories: ProviderFactories | None = None,
    store: ResponseStore | None = None,
    embedder: Embedder | None = None,
    knowledge_dir: Path | None = None,
    index_dir: Path | None = None,
) -> Components:
    kb = load_knowledge(Path(knowledge_dir or settings.knowledge_dir))
    index = load_index(Path(index_dir or settings.index_dir))

    if embedder is None and settings.voyage_api_key is not None:
        embedder = VoyageEmbedder(
            settings.voyage_api_key.get_secret_value(),
            settings.embedding_model,
            timeout_s=settings.voyage_timeout_s,
        )
    _validate_index(index, embedder)
    if embedder is None:
        logger.warning("Sin VOYAGE_API_KEY: la búsqueda funcionará solo con BM25")

    factories = _build_factories(settings, provider_factories)
    _validate_model_config(settings, factories, provider_factories)

    retriever = HybridRetriever(
        index, embedder, timeout_s=settings.voyage_timeout_s, on_degraded=_on_degraded
    )
    orchestrator = Orchestrator(
        tools=ToolRegistry(build_profile_tools(kb, retriever)),
        prompt=CVPromptBuilder(kb.cv, [(p.id, p.title) for p in kb.projects]),
        config=AgentConfig(
            max_tool_iterations=settings.max_tool_iterations,
            turn_timeout_s=settings.turn_timeout_s,
            max_output_tokens=settings.llm_max_output_tokens,
            effort=settings.llm_effort,
        ),
        # Instancia nueva por turno: el redactor tiene estado (buffer) y no se comparte.
        redactor_factory=lambda: StreamRedactor(
            allowed_emails=settings.allowed_contact_emails,
            private_terms=index.private_terms,
            secrets=settings.secret_values(),
        ),
    )
    service = ResponseService(
        orchestrator=orchestrator,
        resolver=ModelResolver(settings.model_aliases, settings.llm_provider, settings.llm_model),
        providers=ProviderRegistry(factories),
        store=store or _build_store(settings),
        settings=settings,
    )
    return Components(service=service, settings=settings, index=index, embedder=embedder)
