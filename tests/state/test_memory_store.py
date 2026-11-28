from app.llm.base import ImagePart, Message, TextPart, ToolCallPart, ToolResultPart
from app.state.memory_store import MemoryStore
from app.state.serde import message_from_dict, message_to_dict
from app.state.store import StoredResponse


def test_serde_roundtrip_and_image_drop():
    m = Message("assistant", [TextPart("hola"), ToolCallPart("c", "f", {"a": 1})])
    assert message_from_dict(message_to_dict(m)) == Message(
        "assistant", [TextPart("hola"), ToolCallPart("c", "f", {"a": 1})]
    )
    u = Message("user", [ImagePart("data:image/png;base64,AAA"), ToolResultPart("c", "ok", True)])
    restored = message_from_dict(message_to_dict(u))
    assert restored.parts[0] == TextPart("[imagen omitida]")
    assert restored.parts[1] == ToolResultPart("c", "ok", True)


def test_serde_keeps_images_when_asked():
    u = Message("user", [ImagePart("https://x/y.png")])
    assert message_from_dict(message_to_dict(u, drop_images=False)) == u


async def test_put_get_and_expiry():
    now = [1000.0]
    store = MemoryStore(ttl_s=10, clock=lambda: now[0])
    rec = StoredResponse(
        id="resp_" + "a" * 24, messages=[Message("user", [TextPart("x")])], created_at=1
    )
    await store.put(rec)
    got = await store.get(rec.id)
    assert got is not None and got.messages[0].text() == "x"
    now[0] += 11
    assert await store.get(rec.id) is None


async def test_get_missing_and_eviction_of_expired_when_full(monkeypatch):
    import app.state.memory_store as mod

    monkeypatch.setattr(mod, "MAX_ENTRIES", 2)
    now = [0.0]
    store = MemoryStore(ttl_s=10, clock=lambda: now[0])
    assert await store.get("resp_" + "0" * 24) is None
    for i in range(2):
        await store.put(StoredResponse(f"resp_{i:024x}", [Message("user", [TextPart("x")])], 1))
    now[0] = 100.0
    await store.put(StoredResponse("resp_" + "f" * 24, [Message("user", [TextPart("y")])], 1))
    assert len(store._data) == 1
