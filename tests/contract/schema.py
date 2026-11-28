"""Valida instancias contra tests/contract/openapi.json (spec oficial de Open Responses)."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

OPENAPI_PATH = Path(__file__).parent / "openapi.json"
RESPONSE_SCHEMA = "ResponseResource"  # nombre confirmado en openapi.json (2026-04-24)


def _normalize_nullable(node: Any) -> Any:
    """Convierte 'nullable: true' (OpenAPI 3.0) a la forma JSON Schema 2020-12."""
    if isinstance(node, dict):
        node = {k: _normalize_nullable(v) for k, v in node.items()}
        if node.pop("nullable", False):
            if isinstance(node.get("type"), str):
                node["type"] = [node["type"], "null"]
            else:
                node = {"anyOf": [node, {"type": "null"}]}
        return node
    if isinstance(node, list):
        return [_normalize_nullable(v) for v in node]
    return node


@lru_cache
def _registry() -> tuple[dict[str, Any], Registry]:
    doc = _normalize_nullable(json.loads(OPENAPI_PATH.read_text(encoding="utf-8")))
    resource = Resource.from_contents(doc, default_specification=DRAFT202012)
    return doc, Registry().with_resource("urn:openresponses", resource)


def assert_valid(schema_name: str, instance: Any) -> None:
    doc, registry = _registry()
    assert schema_name in doc["components"]["schemas"], (
        f"Esquema {schema_name} no existe en openapi.json"
    )
    validator = Draft202012Validator(
        {"$ref": f"urn:openresponses#/components/schemas/{schema_name}"}, registry=registry
    )
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    assert not errors, "\n".join(f"{list(e.path)}: {e.message}" for e in errors[:10])


@lru_cache
def _streaming_schemas() -> dict[str, str]:
    """Mapa type -> nombre del esquema *StreamingEvent, leído del enum de 'type'."""
    doc, _ = _registry()
    out: dict[str, str] = {}
    for name, schema in doc["components"]["schemas"].items():
        if name.endswith("StreamingEvent"):
            for type_ in schema.get("properties", {}).get("type", {}).get("enum", []):
                out[type_] = name
    return out


def streaming_event_schema(type_: str) -> str | None:
    """Esquema oficial de un evento SSE; None para extensiones (p. ej. 'cvagent:')."""
    return _streaming_schemas().get(type_)
