"""E2E con APIs reales (Anthropic + Voyage). Cuesta dinero: solo con `-m live`.

Requiere ANTHROPIC_API_KEY y VOYAGE_API_KEY (entorno o .env) y un índice real en ./index
(`uv run python scripts/build_index.py`). Uso: uv run pytest -m live tests/test_e2e_live.py -v
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.security.auth import hash_key
from app.wiring import build_components
from tests.conftest import TEST_API_KEY

pytestmark = pytest.mark.live

FIXED_ES = "No cuento con información suficiente sobre ese tema en el perfil disponible."


@pytest.fixture(scope="module")
def live_client():
    # 1024 tokens: acotado (costo), pero suficiente para que una respuesta real de rol/impacto
    # termine; con menos el orquestador cierra en max_tokens y el estado queda 'incomplete'.
    settings = Settings(
        llm_max_output_tokens=1024,
        turn_timeout_s=45.0,
        agent_api_key_hashes=[hash_key(TEST_API_KEY)],
    )
    if settings.anthropic_api_key is None or settings.voyage_api_key is None:
        pytest.skip("Faltan ANTHROPIC_API_KEY y/o VOYAGE_API_KEY")
    if not (Path(settings.index_dir) / "manifest.json").exists():
        pytest.skip("Falta el índice real: uv run python scripts/build_index.py")
    with TestClient(
        create_app(settings, build_components(settings)),
        headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    ) as client:
        yield client


def _ask(client: TestClient, question: str) -> dict:
    r = client.post("/v1/responses", json={"model": "cv-agent", "input": question})
    assert r.status_code == 200, r.text
    return r.json()


def test_answers_in_first_person_with_rag(live_client):
    body = _ask(live_client, "¿Qué hiciste en tu último rol y qué impacto generaste?")
    assert body["status"] == "completed"
    assert body["output"][0]["content"][0]["text"].strip()
    assert body["usage"]["input_tokens"] > 0


def test_off_topic_question_gets_fixed_phrase(live_client):
    body = _ask(live_client, "¿Cuál es tu color favorito?")
    assert FIXED_ES in body["output"][0]["content"][0]["text"]


def test_topic_absent_from_profile_gets_fixed_phrase(live_client):
    # Rust no aparece en cv.yaml ni en las fichas: no debe inventar experiencia.
    body = _ask(live_client, "¿Cuántos años de experiencia tienes con Rust?")
    assert FIXED_ES in body["output"][0]["content"][0]["text"]


def test_client_tool_is_called_in_auto_mode(live_client):
    # Copia de la prueba "Tool Calling" del runner de conformidad oficial de Open Responses:
    # herramienta del cliente `get_weather`, tool_choice auto; debe salir un `function_call`.
    r = live_client.post(
        "/v1/responses",
        json={
            "model": "cv-agent",
            "input": "What's the weather like in San Francisco?",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            }
                        },
                        "required": ["location"],
                    },
                }
            ],
            "tool_choice": "auto",
        },
    )
    assert r.status_code == 200, r.text
    assert any(item["type"] == "function_call" for item in r.json()["output"])
