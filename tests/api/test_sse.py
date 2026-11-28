import json

from app.api.sse import SSEWriter


def test_event_format_and_sequence():
    w = SSEWriter()
    first = w.event("response.created", response={"id": "r"})
    second = w.event("response.in_progress", response={"id": "r"})
    assert first.startswith("event: response.created\ndata: ")
    assert first.endswith("\n\n")
    assert json.loads(first.split("data: ", 1)[1])["sequence_number"] == 0
    assert json.loads(second.split("data: ", 1)[1])["sequence_number"] == 1
    assert SSEWriter.done() == "data: [DONE]\n\n"


def test_unicode_line_separators_are_escaped():
    # httpx.iter_lines (str.splitlines) corta en U+0085, U+2028 y U+2029: no pueden ir crudos.
    text = "a b c\u0085d"
    chunk = SSEWriter().event("response.output_text.delta", delta=text)
    for raw in (" ", " ", "\u0085"):
        assert raw not in chunk
    assert chunk.count("\n") == 3  # solo los separadores propios del framing SSE
    lines = [ln for ln in chunk.splitlines() if ln]
    assert len(lines) == 2  # 'event:' y 'data:' (el JSON no se partió)
    assert json.loads(lines[1][len("data: ") :])["delta"] == text
