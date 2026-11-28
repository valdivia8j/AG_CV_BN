from app.llm.base import ToolSpec
from app.tools.registry import ToolRegistry, ToolResult

_EMPTY = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


class EchoTool:
    spec = ToolSpec("echo", "eco", _EMPTY)

    async def run(self, args):
        return ToolResult(content=f"eco:{args.get('x')}", result_ids=("a",))


class BrokenTool:
    spec = ToolSpec("broken", "falla", {"type": "object"})

    async def run(self, args):
        raise KeyError("x")


async def test_execute_and_specs_sorted():
    reg = ToolRegistry([EchoTool(), BrokenTool()])
    assert [s.name for s in reg.specs()] == ["broken", "echo"]
    assert reg.names() == {"broken", "echo"}
    assert reg.has("echo") and not reg.has("nope")
    assert (await reg.execute("echo", {"x": 1})).content == "eco:1"


async def test_execute_never_raises():
    reg = ToolRegistry([BrokenTool()])
    res = await reg.execute("broken", {})
    assert res.is_error is True
    assert "broken" in res.content
    res2 = await reg.execute("missing", {})
    assert res2.is_error is True
