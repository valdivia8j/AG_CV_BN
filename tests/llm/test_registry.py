import pytest

from app.llm.fake_provider import FakeProvider
from app.llm.registry import ModelResolver, ProviderRegistry, ResolvedModel


def test_resolves_known_alias():
    r = ModelResolver({"cv-agent": "anthropic:claude-sonnet-5-5"}, "anthropic", "claude-sonnet-5-5")
    assert r.resolve("cv-agent") == (
        ResolvedModel("cv-agent", "anthropic", "claude-sonnet-5-5"),
        False,
    )


def test_none_uses_default_without_fallback_flag():
    r = ModelResolver({}, "fake", "x")
    assert r.resolve(None) == (ResolvedModel("cv-agent", "fake", "x"), False)


def test_unknown_alias_falls_back():
    r = ModelResolver({"cv-agent": "fake:x"}, "fake", "x")
    resolved, fell_back = r.resolve("gpt-9")
    assert resolved.alias == "cv-agent"
    assert fell_back is True


def test_invalid_target_rejected():
    with pytest.raises(ValueError):
        ModelResolver({"a": "sin-proveedor"}, "fake", "x")


def test_provider_registry_caches_instances():
    reg = ProviderRegistry({"fake": FakeProvider})
    assert reg.get("fake") is reg.get("fake")
    with pytest.raises(ValueError):
        reg.get("otro")
