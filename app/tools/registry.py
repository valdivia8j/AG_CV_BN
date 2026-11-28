"""Registro de tools internas. execute() nunca lanza: los errores vuelven al modelo."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.llm.base import ToolSpec


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False
    result_ids: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


class InternalTool(Protocol):
    spec: ToolSpec

    async def run(self, args: dict[str, Any]) -> ToolResult: ...


class ToolRegistry:
    def __init__(self, tools: Sequence[InternalTool]) -> None:
        self._tools = {t.spec.name: t for t in tools}

    def specs(self) -> list[ToolSpec]:
        return [self._tools[name].spec for name in sorted(self._tools)]

    def names(self) -> set[str]:
        return set(self._tools)

    def has(self, name: str) -> bool:
        return name in self._tools

    async def execute(self, name: str, args: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(content=f"Herramienta desconocida: {name}", is_error=True)
        try:
            return await tool.run(args)
        except Exception as exc:  # el error se devuelve al modelo, no al cliente
            return ToolResult(
                content=f"Error al ejecutar {name}: {type(exc).__name__}", is_error=True
            )
