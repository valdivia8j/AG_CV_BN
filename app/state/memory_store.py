"""Store en memoria (dev/tests). Serializa como Firestore para detectar errores temprano."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from app.state.serde import message_from_dict, message_to_dict
from app.state.store import StoredResponse

MAX_ENTRIES = 10_000


class MemoryStore:
    def __init__(self, ttl_s: int = 86_400, clock: Callable[[], float] = time.time) -> None:
        self._ttl_s = ttl_s
        self._clock = clock
        self._data: dict[str, tuple[float, dict[str, Any]]] = {}

    async def get(self, response_id: str) -> StoredResponse | None:
        item = self._data.get(response_id)
        if item is None:
            return None
        expires_at, data = item
        if expires_at < self._clock():
            self._data.pop(response_id, None)
            return None
        return StoredResponse(
            id=response_id,
            messages=[message_from_dict(m) for m in data["messages"]],
            created_at=data["created_at"],
        )

    async def put(self, record: StoredResponse) -> None:
        now = self._clock()
        if len(self._data) >= MAX_ENTRIES:
            self._data = {k: v for k, v in self._data.items() if v[0] >= now}
        self._data[record.id] = (
            now + self._ttl_s,
            {
                "messages": [message_to_dict(m) for m in record.messages],
                "created_at": record.created_at,
            },
        )
