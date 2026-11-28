"""Traduce AgentEvents a eventos Open Responses y acumula el ResponseResource final."""

from __future__ import annotations

import copy
import time
from typing import Any

from app.agent.events import (
    AgentClientToolCall,
    AgentDone,
    AgentEvent,
    AgentTextDelta,
    AgentToolDone,
    AgentToolStarted,
)
from app.api.errors import APIError
from app.api.resource import (
    ResponseContext,
    build_resource,
    function_call_item,
    message_item,
    new_id,
    output_text_part,
)
from app.api.sse import SSEWriter
from app.llm.base import Message, Usage


class ResponseBuilder:
    def __init__(self, ctx: ResponseContext) -> None:
        self.ctx = ctx
        self._sse = SSEWriter()
        self._output: list[dict[str, Any]] = []
        self._msg_index: int | None = None
        self._status = "in_progress"
        self._usage: Usage | None = None
        self._error: dict[str, Any] | None = None
        self._incomplete: str | None = None
        self._completed_at: int | None = None
        self.final_message: Message | None = None
        self.done: AgentDone | None = None

    @property
    def resource(self) -> dict[str, Any]:
        return build_resource(
            self.ctx,
            status=self._status,
            output=copy.deepcopy(self._output),
            usage=self._usage,
            error=self._error,
            incomplete_reason=self._incomplete,
            completed_at=self._completed_at,
        )

    def start(self) -> list[str]:
        snapshot = self.resource
        return [
            self._sse.event("response.created", response=snapshot),
            self._sse.event("response.in_progress", response=snapshot),
        ]

    @property
    def _terminal(self) -> bool:
        # Tras completed/incomplete/failed no se emite nada más (un solo evento terminal).
        return self.done is not None or self._status in ("completed", "incomplete", "failed")

    def on_event(self, ev: AgentEvent) -> list[str]:
        if self._terminal:
            return []
        if isinstance(ev, AgentTextDelta):
            return self._on_text(ev.text)
        if isinstance(ev, AgentToolStarted):
            return [
                self._sse.event(
                    "cvagent:tool_call.started",
                    call_id=ev.call_id,
                    name=ev.name,
                    args_summary=ev.args_summary,
                )
            ]
        if isinstance(ev, AgentToolDone):
            return [
                self._sse.event(
                    "cvagent:tool_call.done",
                    call_id=ev.call_id,
                    name=ev.name,
                    result_ids=list(ev.result_ids),
                    latency_ms=ev.latency_ms,
                    is_error=ev.is_error,
                )
            ]
        if isinstance(ev, AgentClientToolCall):
            return self._close_message("completed") + self._on_client_call(ev)
        if isinstance(ev, AgentDone):
            return self._on_done(ev)
        return []

    def fail(self, err: APIError) -> list[str]:
        if self._terminal:
            return []
        # Un mensaje abierto se cierra como incomplete antes del error: el recurso fallido no
        # debe contener items in_progress.
        out = self._close_message("incomplete")
        self._status = "failed"
        self._error = {"code": err.code or err.type.value, "message": err.message}
        return out + [
            self._sse.event(
                "error",
                error={
                    "type": err.type.value,
                    "code": err.code,
                    "message": err.message,
                    "param": err.param,
                },
            ),
            self._sse.event("response.failed", response=self.resource),
        ]

    # --- internos ---
    def _on_text(self, text: str) -> list[str]:
        out: list[str] = []
        if self._msg_index is None:
            item = message_item(new_id("msg"), "", status="in_progress")
            item["content"] = []
            self._output.append(item)
            self._msg_index = len(self._output) - 1
            out.append(
                self._sse.event(
                    "response.output_item.added",
                    output_index=self._msg_index,
                    item=copy.deepcopy(item),
                )
            )
            part = output_text_part("")
            item["content"].append(part)
            out.append(
                self._sse.event(
                    "response.content_part.added",
                    item_id=item["id"],
                    output_index=self._msg_index,
                    content_index=0,
                    part=copy.deepcopy(part),
                )
            )
        item = self._output[self._msg_index]
        item["content"][0]["text"] += text
        out.append(
            self._sse.event(
                "response.output_text.delta",
                item_id=item["id"],
                output_index=self._msg_index,
                content_index=0,
                delta=text,
                logprobs=[],
            )
        )
        return out

    def _close_message(self, status: str) -> list[str]:
        if self._msg_index is None:
            return []
        idx, item = self._msg_index, self._output[self._msg_index]
        self._msg_index = None
        item["status"] = status
        text = item["content"][0]["text"]
        return [
            self._sse.event(
                "response.output_text.done",
                item_id=item["id"],
                output_index=idx,
                content_index=0,
                text=text,
                logprobs=[],
            ),
            self._sse.event(
                "response.content_part.done",
                item_id=item["id"],
                output_index=idx,
                content_index=0,
                part=copy.deepcopy(item["content"][0]),
            ),
            self._sse.event(
                "response.output_item.done", output_index=idx, item=copy.deepcopy(item)
            ),
        ]

    def _on_client_call(self, ev: AgentClientToolCall) -> list[str]:
        item = function_call_item(new_id("fc"), ev.call_id, ev.name, "", status="in_progress")
        self._output.append(item)
        idx = len(self._output) - 1
        out = [
            self._sse.event(
                "response.output_item.added", output_index=idx, item=copy.deepcopy(item)
            ),
            self._sse.event(
                "response.function_call_arguments.delta",
                item_id=item["id"],
                output_index=idx,
                delta=ev.arguments_json,
            ),
            self._sse.event(
                "response.function_call_arguments.done",
                item_id=item["id"],
                output_index=idx,
                arguments=ev.arguments_json,
            ),
        ]
        item["arguments"] = ev.arguments_json
        item["status"] = "completed"
        out.append(
            self._sse.event("response.output_item.done", output_index=idx, item=copy.deepcopy(item))
        )
        return out

    def _on_done(self, ev: AgentDone) -> list[str]:
        completed = ev.status == "completed"
        out = self._close_message("completed" if completed else "incomplete")
        self.done = ev
        self.final_message = ev.final_message
        self._usage = ev.usage
        self._status = ev.status
        self._incomplete = ev.incomplete_reason
        self._completed_at = int(time.time()) if completed else None
        out.append(
            self._sse.event(
                "response.completed" if completed else "response.incomplete",
                response=self.resource,
            )
        )
        return out
