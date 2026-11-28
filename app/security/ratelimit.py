"""Token bucket en memoria por instancia (límite efectivo <= instancias x rate; ver ADR-020)."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable


class TokenBucketLimiter:
    """Un bucket por clave. Memoria acotada: nunca más de ``max_keys`` buckets.

    Al superar el tope se descarta solo la cabeza LRU (O(1)): es el bucket inactivo desde hace más
    tiempo, o sea el más recargado. Una clave activa se mueve al final y no se evicta por churn.
    """

    def __init__(
        self,
        rate_per_min: int,
        *,
        burst: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 50_000,
    ) -> None:
        self._rate = rate_per_min / 60.0
        self._capacity = float(burst or rate_per_min)
        self._clock = clock
        self._max_keys = max_keys
        # clave -> (tokens, instante); el orden es LRU (el más reciente al final).
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(self, key: str) -> bool:
        now = self._clock()
        tokens, last = self._buckets.get(key, (self._capacity, now))
        tokens = min(self._capacity, tokens + (now - last) * self._rate)
        allowed = tokens >= 1.0
        self._buckets[key] = (tokens - 1.0 if allowed else tokens, now)
        self._buckets.move_to_end(key)
        if len(self._buckets) > self._max_keys:
            self._buckets.popitem(last=False)
        return allowed

    def retry_after(self, key: str) -> int:
        """Segundos (entero, >= 1) hasta que la clave tenga un token disponible."""
        entry = self._buckets.get(key)
        if entry is None or self._rate <= 0:
            return 1
        tokens, last = entry
        tokens = min(self._capacity, tokens + (self._clock() - last) * self._rate)
        return max(1, math.ceil((1.0 - tokens) / self._rate))
