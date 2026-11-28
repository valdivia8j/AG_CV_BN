from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.llm.base import Message

# Formato de los ids de respuesta (usar fullmatch: sin anclas ni salto de línea final).
RESPONSE_ID_RE = re.compile(r"resp_[0-9a-f]{24}")


@dataclass
class StoredResponse:
    id: str
    messages: list[Message]
    created_at: int


class ResponseStore(Protocol):
    async def get(self, response_id: str) -> StoredResponse | None: ...

    async def put(self, record: StoredResponse) -> None: ...
