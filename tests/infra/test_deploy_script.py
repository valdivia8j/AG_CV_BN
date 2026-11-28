"""Prueba scripts/deploy.sh con un `gcloud` falso (sin red, $0): flags, orden y .tag_url."""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="requiere bash")

IMAGE = "us-central1-docker.pkg.dev/proj/cv-agent/cv-agent:abc"
SERVICE_JSON = {
    "status": {
        "traffic": [
            {"percent": 100, "revisionName": "cv-agent-00001"},
            {"tag": "sha-abc1234", "url": "https://sha-abc1234---cv-agent-x-uc.a.run.app"},
        ]
    }
}
LISTING = {
    "exists": "echo cv-agent",  # el servicio existe
    "absent": "true",  # comando exitoso y lista vacía: primer despliegue
    "error": "echo 'ERROR: (gcloud.run.services.list) PERMISSION_DENIED' >&2; exit 1",
}


def _run(
    tmp_path: Path,
    *,
    mode: str = "exists",
    min_instances: str | None = None,
    tag: str = "sha-abc1234",
    image: str = IMAGE,
):
    """`mode`: exists | absent | error (`list` falla con error de gcloud)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "gcloud.log"
    gcloud = bindir / "gcloud"
    svc = tmp_path / "svc.json"
    gcloud.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> "{log.as_posix()}"\n'
        'case "$1 $2 $3" in\n'
        f'  "run services list") {LISTING[mode]};;\n'
        f'  "run services describe") cat "{svc.as_posix()}";;\n'
        "esac\n"
    )
    gcloud.chmod(gcloud.stat().st_mode | stat.S_IEXEC)
    svc.write_text(json.dumps(SERVICE_JSON))
    env = {
        **os.environ,
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "GCP_PROJECT_ID": "proj",
        "PYTHON_BIN": Path(sys.executable).as_posix(),
    }
    if min_instances is not None:
        env["MIN_INSTANCES"] = min_instances
    assert BASH
    proc = subprocess.run(
        [BASH, str(ROOT / "scripts" / "deploy.sh"), image, tag],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    return proc, log


def _deploy_lines(log: Path) -> list[str]:
    if not log.exists():
        return []
    return [ln for ln in log.read_text().splitlines() if ln.startswith("run deploy")]


def _deploy_line(log: Path) -> str:
    return _deploy_lines(log)[0]


def test_existing_service_deploys_without_traffic(tmp_path):
    proc, log = _run(tmp_path, mode="exists")
    assert proc.returncode == 0, proc.stderr
    line = _deploy_line(log)
    for flag in (
        "--no-traffic",
        "--tag sha-abc1234",
        "--cpu-boost",
        "--no-cpu-throttling",
        "--concurrency 60",
        "--min-instances 0",
        "--max-instances 3",
        "--timeout 120",
        "--service-account cv-agent-runtime@proj.iam.gserviceaccount.com",
        "AGENT_API_KEY_HASHES=agent-api-keys:latest",
        "SESSION_SIGNING_KEY=session-signing-key:latest",
        "STATE_BACKEND=firestore",
        "OTEL_EXPORTER=gcp",
        "OTEL_TRACES_SAMPLER=always_on",
        "GCP_PROJECT=proj",
    ):
        assert flag in line, flag
    assert "--allow-unauthenticated" not in line
    assert (tmp_path / ".tag_url").read_text().strip() == (
        "https://sha-abc1234---cv-agent-x-uc.a.run.app"
    )


def test_first_deploy_has_no_no_traffic_flag(tmp_path):
    proc, log = _run(tmp_path, mode="absent")
    assert proc.returncode == 0, proc.stderr
    assert "--no-traffic" not in _deploy_line(log)
    assert (tmp_path / ".tag_url").exists()


def test_lookup_failure_aborts_without_deploying(tmp_path):
    """Fail closed: un error de gcloud NO se interpreta como "el servicio no existe"."""
    proc, log = _run(tmp_path, mode="error")
    assert proc.returncode == 1
    assert "PERMISSION_DENIED" in proc.stderr and "sin desplegar" in proc.stderr
    assert _deploy_lines(log) == []
    assert not (tmp_path / ".tag_url").exists()


def test_min_instances_is_configurable(tmp_path):
    proc, log = _run(tmp_path, min_instances="1")
    assert proc.returncode == 0, proc.stderr
    assert "--min-instances 1" in _deploy_line(log)


def test_rejects_non_numeric_min_instances(tmp_path):
    proc, log = _run(tmp_path, min_instances="1; rm -rf /")
    assert proc.returncode == 1
    assert not log.exists()


@pytest.mark.parametrize(
    ("tag", "image"),
    [("Bad Tag", IMAGE), ("sha-abc1234", "img; rm -rf /")],
)
def test_rejects_unsafe_arguments(tmp_path, tag, image):
    proc, log = _run(tmp_path, mode="exists", tag=tag, image=image)
    assert proc.returncode == 1
    assert not log.exists()


def test_deploy_script_has_no_secret_values():
    text = (ROOT / "scripts" / "deploy.sh").read_text()
    assert "--set-env-vars" in text and "cvk_live_" not in text


def test_always_on_sampler_records_even_with_an_unsampled_remote_parent(monkeypatch):
    # Cloud Run propaga o=0 en la mayoría de las peticiones: con el sampler por defecto
    # (parentbased) esos turnos quedarían sin spans. El SDK lee OTEL_TRACES_SAMPLER del entorno.
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider

    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    parent = trace.NonRecordingSpan(
        trace.SpanContext(
            trace_id=1,
            span_id=2,
            is_remote=True,
            trace_flags=trace.TraceFlags(trace.TraceFlags.DEFAULT),
        )
    )
    ctx = trace.set_span_in_context(parent)
    span = TracerProvider().get_tracer("t").start_span("agent.turn", context=ctx)
    assert span.is_recording()
    monkeypatch.delenv("OTEL_TRACES_SAMPLER")
    unsampled = TracerProvider().get_tracer("t").start_span("agent.turn", context=ctx)
    assert not unsampled.is_recording()  # documenta por qué hace falta la variable
