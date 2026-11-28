import json
import logging

import pytest
from pydantic import SecretStr

from app.agent.prompts import CVPromptBuilder
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.fake_provider import FakeProvider, FakeTurn
from app.retrieval.embedder import FakeEmbedder
from app.security.auth import hash_key
from app.wiring import build_components
from tests.conftest import REPO, TEST_API_KEY
from tests.helpers import parse_sse

FAKE_SETTINGS = {
    "llm_provider": "fake",
    "llm_model": "fake-model",
    "model_aliases": {"cv-agent": "fake:fake-model"},
    "agent_api_key_hashes": [hash_key(TEST_API_KEY)],
}


def test_agent_uses_rag_tool_and_streams_trace(app_factory):
    client, fake = app_factory(
        [
            FakeTurn(
                tool_calls=[
                    ("search_profile", {"query": "OCR avalúos inmobiliarios", "section": "any"})
                ]
            ),
            FakeTurn(text="Desarrollé un modelo OCR para avalúos."),
        ]
    )
    with client.stream(
        "POST", "/v1/responses", json={"input": "¿Qué hiciste con OCR?", "stream": True}
    ) as r:
        events = parse_sse(r.read().decode("utf-8"))
    done = next(e for e in events if e["type"] == "cvagent:tool_call.done")
    assert done["name"] == "search_profile"
    assert any(
        i == "highlight:EmpresaEjemplo-junior:proyecto-6" or i.startswith("project:proyecto-6:")
        for i in done["result_ids"]
    )
    assert events[-1]["type"] == "response.completed"
    system_text = fake.requests[0].system[0].text
    assert "Nombre Ejemplo" in system_text
    tool_result = fake.requests[1].messages[-1].parts[0]
    assert "proyecto-6" in json.loads(tool_result.content)["results"][0]["chunk_id"]
    assert {t.name for t in fake.requests[0].tools} == {
        "search_profile",
        "get_timeline",
        "get_project",
    }


def test_client_tool_name_conflict_is_rejected(app_factory):
    client, _ = app_factory()
    tools = [{"type": "function", "name": "search_profile", "parameters": {"type": "object"}}]
    r = client.post("/v1/responses", json={"input": "x", "tools": tools})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "tool_name_conflict"


def test_embedding_model_mismatch_fails_fast(settings_factory, fake_index_dir):
    class OtherEmbedder(FakeEmbedder):
        model = "voyage-4"

    with pytest.raises(RuntimeError, match="Reconstruye el índice"):
        build_components(
            settings_factory(llm_provider="fake"),
            embedder=OtherEmbedder(),
            knowledge_dir=REPO / "knowledge",
            index_dir=fake_index_dir,
        )


def test_embedding_dim_mismatch_fails_fast(settings_factory, fake_index_dir):
    with pytest.raises(RuntimeError, match="dimensión"):
        build_components(
            settings_factory(**FAKE_SETTINGS),
            embedder=FakeEmbedder(dim=128),
            knowledge_dir=REPO / "knowledge",
            index_dir=fake_index_dir,
        )


def test_matching_embedder_is_accepted(settings_factory, fake_index_dir):
    components = build_components(
        settings_factory(**FAKE_SETTINGS),
        embedder=FakeEmbedder(),
        knowledge_dir=REPO / "knowledge",
        index_dir=fake_index_dir,
    )
    assert components.index is not None


def test_orchestrator_uses_cv_prompt_builder(settings_factory):
    components = build_components(
        settings_factory(**FAKE_SETTINGS), provider_factories={"fake": FakeProvider}
    )
    assert isinstance(components.service.orchestrator._prompt, CVPromptBuilder)


def test_without_voyage_key_search_is_bm25_only(settings_factory, caplog):
    fake = FakeProvider(
        [
            FakeTurn(tool_calls=[("search_profile", {"query": "OCR avalúos"})]),
            FakeTurn(text="ok"),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        components = build_components(
            settings_factory(**FAKE_SETTINGS), provider_factories={"fake": lambda: fake}
        )
    assert any("BM25" in r.getMessage() for r in caplog.records)

    from fastapi.testclient import TestClient

    from app.main import create_app

    client = TestClient(
        create_app(components.settings, components),
        headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    )
    with client.stream("POST", "/v1/responses", json={"input": "ocr?", "stream": True}) as r:
        events = parse_sse(r.read().decode("utf-8"))
    assert events[-1]["type"] == "response.completed"
    tool_result = fake.requests[1].messages[-1].parts[0]
    assert json.loads(tool_result.content)["mode"] == "bm25_only"


# --- Validación de configuración al arranque ---


def test_cv_agent_alias_must_match_env_default(settings_factory):
    settings = settings_factory(
        llm_provider="anthropic",
        llm_model="claude-sonnet-5-5",
        model_aliases={"cv-agent": "anthropic:otro-modelo"},
        anthropic_api_key=SecretStr("sk-test"),
    )
    with pytest.raises(RuntimeError, match="cv-agent"):
        build_components(settings)


def test_alias_target_with_unknown_provider_fails_at_startup(settings_factory):
    settings = settings_factory(
        anthropic_api_key=SecretStr("sk-test"),
        model_aliases={
            "cv-agent": "anthropic:claude-sonnet-5-5",
            "extra": "openai:gpt-x",
        },
    )
    with pytest.raises(RuntimeError, match="openai"):
        build_components(settings)


def test_fake_provider_is_not_registered_in_production(settings_factory):
    settings = settings_factory(
        anthropic_api_key=SecretStr("sk-test"),
        model_aliases={
            "cv-agent": "anthropic:claude-sonnet-5-5",
            "sneaky": "fake:m",
        },
    )
    with pytest.raises(RuntimeError, match="fake"):
        build_components(settings)


def test_fake_provider_registered_when_selected_by_env(settings_factory):
    components = build_components(settings_factory(**FAKE_SETTINGS))
    assert isinstance(components.service.providers.get("fake"), FakeProvider)


def test_missing_anthropic_key_fails_at_startup_naming_the_variable(settings_factory):
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        build_components(settings_factory())


def test_anthropic_provider_is_built_from_secret(settings_factory):
    secret = "sk-ant-super-secret"  # noqa: S105
    components = build_components(settings_factory(anthropic_api_key=SecretStr(secret)))
    provider = components.service.providers.get("anthropic")
    assert isinstance(provider, AnthropicProvider)
    assert secret not in repr(components.settings)


def test_injected_anthropic_factory_needs_no_key(settings_factory):
    fake = FakeProvider()
    components = build_components(
        settings_factory(), provider_factories={"anthropic": lambda: fake}
    )
    assert components.service.providers.get("anthropic") is fake


# --- Cierre de clientes HTTP al apagar ---


class _Closable(FakeProvider):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _ClosableEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _Exploding(FakeProvider):
    async def aclose(self) -> None:
        raise RuntimeError("boom")


def test_shutdown_closes_provider_and_embedder(settings_factory):
    from fastapi.testclient import TestClient

    from app.main import create_app

    provider, embedder = _Closable(), _ClosableEmbedder()
    settings = settings_factory(**FAKE_SETTINGS)
    components = build_components(
        settings, provider_factories={"fake": lambda: provider}, embedder=embedder
    )
    with TestClient(create_app(settings, components)) as client:
        components.service.providers.get("fake")  # instanciado de forma perezosa
        assert client.get("/healthz").status_code == 200
        assert not provider.closed and not embedder.closed
    assert provider.closed and embedder.closed


def test_shutdown_swallows_close_errors(settings_factory, caplog):
    from fastapi.testclient import TestClient

    from app.main import create_app

    settings = settings_factory(**FAKE_SETTINGS)
    components = build_components(settings, provider_factories={"fake": _Exploding})
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        with TestClient(create_app(settings, components)):
            components.service.providers.get("fake")
    assert any("close" in r.getMessage().lower() for r in caplog.records)
