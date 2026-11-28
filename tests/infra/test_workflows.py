"""Políticas de seguridad de .github/ verificables sin red (no deben desfasarse en silencio)."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
FILES = sorted(WORKFLOWS.glob("*.yml"))


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # PyYAML parsea la clave `on` como True
    return data


def _text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def test_expected_workflows_exist():
    assert {p.name for p in FILES} == {"ci.yml", "deploy.yml", "evals.yml"}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_least_privilege_and_no_dangerous_triggers(path):
    wf = _load(path)
    assert wf["permissions"] == {"contents": "read"}  # tope global mínimo
    assert "pull_request_target" not in wf["on"]
    for job in wf["jobs"].values():
        assert "timeout-minutes" in job
        perms = job.get("permissions", {})
        assert perms.get("contents", "read") == "read"
        assert not (set(perms) - {"contents", "id-token"})


def test_id_token_only_in_jobs_that_authenticate_with_wif():
    for path in FILES:
        for name, job in _load(path)["jobs"].items():
            uses_wif = any(
                str(s.get("uses", "")).startswith("google-github-actions/auth@")
                for s in job["steps"]
            )
            has_token = job.get("permissions", {}).get("id-token") == "write"
            assert has_token == uses_wif, f"{path.name}:{name}"


def test_ci_has_no_secrets_vars_or_wif():
    text = _text("ci.yml")
    assert not re.search(r"\$\{\{\s*(secrets|vars)\.", text) and "id-token" not in text
    wf = _load(WORKFLOWS / "ci.yml")
    assert set(wf["on"]) == {"pull_request", "push"}
    for needle in ("ruff check", "ruff format --check", "mypy app", "pytest -q", "pip-audit"):
        assert needle in text
    assert "--fake" in text and "--mode bm25 --threshold 0.70" in text and "gitleaks" in text


def test_deploy_triggers_concurrency_and_gates():
    wf = _load(WORKFLOWS / "deploy.yml")
    assert wf["on"]["push"]["branches"] == ["main"] and "workflow_dispatch" in wf["on"]
    assert wf["concurrency"]["cancel-in-progress"] is False
    text = _text("deploy.yml")
    assert "--mode hybrid --threshold 0.85" in text
    assert "--to-tags" in text and "scripts/deploy.sh" in text and "smoke_test.py" in text
    assert wf["jobs"]["deploy"]["needs"] == "test"
    # La promoción es el último paso: si el smoke falla, nunca se ejecuta.
    names = [s.get("name", "") for s in wf["jobs"]["deploy"]["steps"]]
    assert names.index(next(n for n in names if n.startswith("Smoke"))) < names.index(
        next(n for n in names if n.startswith("Promover"))
    )
    assert names[-1].startswith("Promover")


def test_wif_variables_match_bootstrap_output():
    bootstrap = (ROOT / "infra" / "bootstrap.sh").read_text(encoding="utf-8")
    for var in ("GCP_PROJECT_ID", "GCP_WIF_PROVIDER", "GCP_DEPLOYER_SA"):
        assert f"{var}=" in bootstrap
    for name in ("deploy.yml", "evals.yml"):
        text = _text(name)
        assert "vars.GCP_WIF_PROVIDER" in text and "vars.GCP_DEPLOYER_SA" in text
        assert "credentials_json" not in text  # nada de llaves JSON


def test_secrets_only_referenced_as_expressions_and_never_echoed():
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        for secret in re.findall(r"\$\{\{\s*secrets\.(\w+)\s*\}\}", text):
            assert secret == "SMOKE_API_KEY"
        assert not re.search(r"(echo|printf)[^\n]*\$\{\{\s*secrets", text)
        # Las entradas controladas por el usuario nunca se interpolan dentro de `run:`.
        for step in (s for j in _load(path)["jobs"].values() for s in j["steps"]):
            assert "inputs." not in step.get("run", "")


def test_evals_is_manual_guarded_and_main_only():
    wf = _load(WORKFLOWS / "evals.yml")
    assert set(wf["on"]) == {"workflow_dispatch"}  # `schedule` lo rechaza la condición de WIF
    text = _text("evals.yml")
    assert "test -f evals/run_evals.py" in text
    assert wf["jobs"]["evals"]["if"] == "github.ref == 'refs/heads/main'"


def test_third_party_actions_use_versions_and_dependabot_covers_ecosystems():
    for path in FILES:
        for step in (s for j in _load(path)["jobs"].values() for s in j["steps"]):
            uses = step.get("uses")
            if uses:
                assert "@" in uses and not uses.endswith(("@main", "@master", "@latest")), uses
    cfg = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    assert {u["package-ecosystem"] for u in cfg["updates"]} == {"uv", "github-actions", "docker"}


def test_tag_url_is_gitignored():
    assert ".tag_url" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_uv_lock_must_be_current(path):
    assert _load(path)["env"]["UV_LOCKED"] == "1"
    assert "--frozen" not in path.read_text(encoding="utf-8")  # --frozen ignoraría un lock viejo


def test_deploy_has_no_environment_and_takes_min_instances_from_vars():
    wf = _load(WORKFLOWS / "deploy.yml")
    assert all("environment" not in job for job in wf["jobs"].values())
    step = next(s for s in wf["jobs"]["deploy"]["steps"] if s.get("name", "").startswith("Deploy"))
    assert step["env"]["MIN_INSTANCES"] == "${{ vars.MIN_INSTANCES || '0' }}"
    assert "MIN_INSTANCES" not in step["run"]  # llega por entorno, no interpolada


def _evals_url_regex() -> str:
    match = re.search(r"grep -Eq '([^']+)'", _text("evals.yml"))
    assert match
    return match.group(1)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://cv-agent-abc123-uc.a.run.app", True),
        ("https://cv-agent-123456789.us-central1.run.app/", True),
        ("https://cv-agent-abc.a.run.app/v1/responses", True),
        ("http://cv-agent.a.run.app", False),
        ("https://evil.example.com", False),
        ("https://evil.example.com/.run.app", False),
        ("https://cv-agent.a.run.app@evil.com", False),
        ("https://cv-agent.a.run.app.evil.com", False),
        ("https://localhost:8080", False),
        ("", False),
    ],
)
def test_evals_url_allowlist(url, allowed):
    assert bool(re.search(_evals_url_regex(), url)) is allowed
