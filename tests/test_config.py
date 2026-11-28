from pydantic import SecretStr

from app.config import Settings


def test_defaults(settings_factory):
    s = settings_factory()
    assert s.llm_provider == "anthropic"
    assert s.llm_model == "claude-sonnet-5-5"
    assert s.llm_effort == "low"
    assert s.model_aliases == {"cv-agent": "anthropic:claude-sonnet-5-5"}
    assert s.embedding_model == "voyage-4"
    assert s.max_tool_iterations == 4
    assert s.turn_timeout_s == 60.0
    assert s.max_body_bytes == 262_144
    assert s.state_backend == "memory"
    assert s.allowed_contact_emails == ["contacto@example.com"]


def test_hashes_from_json_env(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY_HASHES", '["aa", "bb"]')
    assert Settings(_env_file=None).agent_api_key_hashes == ["aa", "bb"]


def test_hashes_from_csv_env(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY_HASHES", "aa, bb")
    assert Settings(_env_file=None).agent_api_key_hashes == ["aa", "bb"]


def test_model_aliases_from_json_env(monkeypatch):
    monkeypatch.setenv("MODEL_ALIASES", '{"cv-agent": "fake:demo"}')
    assert Settings(_env_file=None).model_aliases == {"cv-agent": "fake:demo"}


def test_empty_env_var_is_ignored(monkeypatch):
    monkeypatch.setenv("SESSION_SIGNING_KEY", "")
    assert Settings(_env_file=None).session_signing_key is None


def test_secrets_are_masked(settings_factory):
    s = settings_factory(anthropic_api_key=SecretStr("sk-ant-xyz"))
    assert "sk-ant-xyz" not in repr(s)
    assert s.secret_values() == ["sk-ant-xyz"]
