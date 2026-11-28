"""Valida que los archivos de infra/ parseen y que no se desfasen del código de la app."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
INFRA = ROOT / "infra"
METRICS = sorted((INFRA / "metrics").glob("*.yaml"))
POLICIES = sorted((INFRA / "policies").glob("*.json"))


def _app_source() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "app").rglob("*.py"))


def _events_in(filter_text: str) -> set[str]:
    """Nombres citados en `jsonPayload.event="x"` o `jsonPayload.event=("a" OR "b")`."""
    found: set[str] = set()
    for m in re.finditer(r"jsonPayload\.event=(\([^)]*\)|\"[^\"]*\")", filter_text):
        found.update(re.findall(r"\"([^\"]+)\"", m.group(1)))
    return found


@pytest.mark.parametrize("path", METRICS, ids=lambda p: p.name)
def test_metric_yaml_is_well_formed(path: Path) -> None:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert 'resource.labels.service_name="cv-agent"' in cfg["filter"]
    assert cfg["metricDescriptor"]["metricKind"] == "DELTA"
    if cfg["metricDescriptor"]["valueType"] == "DISTRIBUTION":
        assert "bucketOptions" in cfg and cfg["valueExtractor"].startswith("EXTRACT(jsonPayload.")


def test_metric_events_exist_in_app_code() -> None:
    src = _app_source()
    events: set[str] = set()
    for path in METRICS:
        events |= _events_in(yaml.safe_load(path.read_text(encoding="utf-8"))["filter"])
    assert "response.completed" in events and "response.failed" in events
    for event in events:
        assert f'"{event}"' in src, f"evento {event} sin emisor en app/"


def test_extracted_fields_are_emitted_by_response_completed() -> None:
    service = (ROOT / "app" / "api" / "service.py").read_text(encoding="utf-8")
    for path in METRICS:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        for field in re.findall(r"jsonPayload\.(\w+)", cfg.get("valueExtractor", "")):
            assert re.search(rf"\b{field}=", service), f"campo {field} no se emite"


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.name)
def test_policy_json_is_promql_with_placeholders(path: Path) -> None:
    policy = json.loads(path.read_text(encoding="utf-8"))
    assert policy["notificationChannels"] == ["CHANNEL_PLACEHOLDER"]
    for cond in policy["conditions"]:
        assert 'service_name="cv-agent"' in cond["conditionPrometheusQueryLanguage"]["query"] or (
            "logging_googleapis_com:user_cv_agent_"
            in cond["conditionPrometheusQueryLanguage"]["query"]
        )


def _promql_queries() -> list[str]:
    queries = [
        c["conditionPrometheusQueryLanguage"]["query"]
        for p in POLICIES
        for c in json.loads(p.read_text(encoding="utf-8"))["conditions"]
    ]
    dash = json.loads((INFRA / "dashboard.json").read_text(encoding="utf-8"))
    for tile in dash["mosaicLayout"]["tiles"]:
        for ds in tile["widget"]["xyChart"]["dataSets"]:
            queries.append(ds["timeSeriesQuery"]["prometheusQuery"])
    return queries


def test_promql_metric_names_match_log_based_metrics() -> None:
    defined = {f"cv_agent_{p.stem}" for p in METRICS}
    for query in _promql_queries():
        for name in re.findall(
            r"logging_googleapis_com:user_(cv_agent_\w+?)(?:_bucket|_sum|_count)?\b", query
        ):
            assert name in defined, f"{name} no está definida en infra/metrics"


def test_dashboard_has_six_tiles() -> None:
    dash = json.loads((INFRA / "dashboard.json").read_text(encoding="utf-8"))
    assert dash["displayName"] == "cv-agent"
    assert len(dash["mosaicLayout"]["tiles"]) == 6
