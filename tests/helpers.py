import json
from typing import Any


def parse_sse(text: str) -> list[dict[str, Any]]:
    """Parsea un cuerpo SSE. Verifica que 'event:' coincida con 'type' (regla de la spec)."""
    events: list[dict[str, Any]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        event_name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = line[len("data:") :].strip()
        if data is None or data == "[DONE]":
            continue
        payload = json.loads(data)
        assert event_name == payload["type"], f"event '{event_name}' != type '{payload['type']}'"
        events.append(payload)
    return events
