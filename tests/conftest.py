import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm.fake_provider import FakeProvider
from app.main import create_app
from app.retrieval.embedder import FakeEmbedder
from app.retrieval.index import build_index, save_index
from app.security.auth import hash_key
from app.wiring import build_components

REPO = Path(__file__).resolve().parents[1]
TEST_API_KEY = "cvk_live_test-key-for-pytest-only-000000000000"
TEST_SIGNING_KEY = "test-signing-key-32-bytes-long!!"


@pytest.fixture(scope="session")
def fake_index_dir(tmp_path_factory):
    """Índice del conocimiento real, embebido con FakeEmbedder (sin red, $0)."""
    out = tmp_path_factory.mktemp("index")
    save_index(asyncio.run(build_index(REPO / "knowledge", FakeEmbedder())), out)
    return out


@pytest.fixture
def settings_factory(fake_index_dir) -> Callable[..., Settings]:
    """Crea Settings sin leer .env ni secretos del shell (tests independientes del entorno).

    Apunta por defecto al conocimiento real y al índice fake de la sesión.
    """

    def _make(**overrides: Any) -> Settings:
        base: dict[str, Any] = {
            "anthropic_api_key": None,
            "voyage_api_key": None,
            "session_signing_key": None,
            "knowledge_dir": str(REPO / "knowledge"),
            "index_dir": str(fake_index_dir),
        }
        return Settings(_env_file=None, **{**base, **overrides})

    return _make


@pytest.fixture
def app_factory(settings_factory, fake_index_dir):
    """Crea (TestClient, FakeProvider) con el alias cv-agent apuntando al proveedor fake."""
    from fastapi.testclient import TestClient

    def _make(script=None, **overrides):
        fake = FakeProvider(script)
        settings = settings_factory(
            llm_provider="fake",
            llm_model="fake-model",
            model_aliases={"cv-agent": "fake:fake-model"},
            agent_api_key_hashes=[hash_key(TEST_API_KEY)],
            session_signing_key=SecretStr(TEST_SIGNING_KEY),
            **overrides,
        )
        components = build_components(
            settings,
            provider_factories={"fake": lambda: fake},
            knowledge_dir=REPO / "knowledge",
            index_dir=fake_index_dir,
        )
        client = TestClient(
            create_app(settings, components),
            headers={"Authorization": f"Bearer {TEST_API_KEY}"},
        )
        return client, fake

    return _make


# --- Añadido por la exportación pública ---------------------------------------------------
def pytest_collection_modifyitems(config, items):  # noqa: ANN001
    """Omite los tests que dependen del perfil original mientras knowledge/ sea el ejemplo."""
    import pathlib

    import pytest

    cv = pathlib.Path(__file__).resolve().parents[1] / "knowledge" / "cv.yaml"
    if "Perfil de EJEMPLO" not in cv.read_text(encoding="utf-8"):
        return
    skip = pytest.mark.skip(reason="requiere el perfil real en knowledge/ (aquí hay un ejemplo)")
    private = (
        "tests/agent/test_prompts.py::test_core_contains_rules_and_profile_facts",
        "tests/evals/test_checks.py::test_golden_expectations_match_real_profile",
        "tests/evals/test_run_evals.py::test_judge_gates_case_and_receives_retrieved_sources",
        "tests/knowledge/test_loader.py::test_real_knowledge_base_is_valid",
        "tests/observability/test_privacy_hardening.py::test_request_received_masks_pii_in_every_log_and_span",
        "tests/observability/test_tracing.py::test_turn_produces_nested_spans_with_genai_attributes",
        "tests/observability/test_tracing.py::test_spans_never_carry_user_text_chunk_text_or_keys",
        "tests/test_e2e_agent.py::test_agent_uses_rag_tool_and_streams_trace",
        "tests/tools/test_profile_tools.py::test_timeline_is_reverse_chronological_with_current_flag",
        "tests/tools/test_profile_tools.py::test_timeline_keeps_structured_dates_verbatim",
        "tests/tools/test_profile_tools.py::test_get_project_valid_and_invalid",
    )
    for item in items:
        if item.nodeid.replace("\\", "/") in private:
            item.add_marker(skip)
