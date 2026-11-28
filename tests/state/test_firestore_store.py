import asyncio
import copy
import json
import logging
from datetime import UTC, datetime, timedelta

import pytest

from app.llm.base import Message, TextPart, ToolCallPart, ToolResultPart
from app.state.firestore_store import FirestoreStore
from app.state.memory_store import MemoryStore
from app.state.serde import message_to_dict
from app.state.store import StoredResponse

RID = "resp_" + "b" * 24
NOW = datetime(2026, 11, 26, tzinfo=UTC)


def validate_like_firestore(value, *, in_array=False, path="doc"):
    """Reglas reales de Firestore que importan aquí: sin arreglos dentro de arreglos, sin claves
    vacías o `__x__`, y strings en UTF-8 válido."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "" or (key.startswith("__") and key.endswith("__") and len(key) > 4):
                raise ValueError(f"invalid field name {key!r} at {path}")
            validate_like_firestore(item, path=f"{path}.{key}")
    elif isinstance(value, list | tuple):
        if in_array:
            raise ValueError(f"nested array at {path}")
        for item in value:
            validate_like_firestore(item, in_array=True, path=path + "[]")
    elif isinstance(value, str):
        value.encode("utf-8")  # un surrogate suelto falla igual que en el cliente real


class FakeSnapshot:
    def __init__(self, data):
        self._data = copy.deepcopy(data)  # como el cliente real: una copia, no el almacén
        self.exists = data is not None

    def to_dict(self):
        return self._data


class FakeDocRef:
    def __init__(self, client, doc_id):
        self._client, self._id = client, doc_id

    async def get(self):
        await self._client.hook()
        return FakeSnapshot(self._client.db.get(self._id))

    async def set(self, data):
        await self._client.hook()
        validate_like_firestore(data)
        self._client.db[self._id] = copy.deepcopy(data)


class FakeClient:
    """Solo la superficie usada: collection().document().get()/set()."""

    def __init__(self, delay=0.0, error=None):
        self.db = {}
        self.collections = []
        self.document_ids = []
        self.delay, self.error = delay, error
        self.closed = 0

    def close(self):
        self.closed += 1

    async def hook(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error

    def collection(self, name):
        self.collections.append(name)
        client = self

        class Col:
            def document(self, doc_id):
                client.document_ids.append(doc_id)
                return FakeDocRef(client, doc_id)

        return Col()


def _rec(n=1, size=10, rid=RID):
    msgs = [
        Message("user" if i % 2 == 0 else "assistant", [TextPart("x" * size)]) for i in range(n)
    ]
    return StoredResponse(id=rid, messages=msgs, created_at=1)


def _store(client=None, **kw):
    kw.setdefault("clock", lambda: NOW)
    return FirestoreStore(client or FakeClient(), **kw)


def _kept(client):
    return json.loads(client.db[RID]["messages_json"])


def _sized(messages):
    compact = (",", ":")
    return sum(
        len(json.dumps(message_to_dict(m), ensure_ascii=False, separators=compact).encode()) + 1
        for m in messages
    )


async def test_put_get_roundtrip_with_ttl_field():
    client = FakeClient()
    store = _store(client, ttl_hours=24)
    await store.put(_rec())
    saved = client.db[RID]
    assert saved["expire_at"] == NOW + timedelta(hours=24)
    assert saved["expire_at"].tzinfo is not None
    assert saved["created_at"] == 1
    assert client.collections == ["responses"]
    assert client.document_ids == [RID]
    got = await store.get(RID)
    assert got is not None and got.id == RID and got.created_at == 1
    assert got.messages[0].text() == "x" * 10


async def test_roundtrip_matches_memory_store_serde_with_tools():
    msgs = [
        Message("user", [TextPart("hola")]),
        Message("assistant", [ToolCallPart("c1", "f", {"a": 1})]),
        Message("user", [ToolResultPart("c1", "ok", False)]),
        Message("assistant", [TextPart("listo")]),
    ]
    rec = StoredResponse(id=RID, messages=msgs, created_at=5)
    fs, mem = _store(), MemoryStore()
    await fs.put(rec)
    await mem.put(rec)
    a, b = await fs.get(RID), await mem.get(RID)
    assert a is not None and b is not None and a.messages == b.messages == msgs


async def test_custom_collection_name():
    client = FakeClient()
    await _store(client, collection="other").put(_rec())
    assert client.collections == ["other"]


async def test_expired_and_missing_return_none():
    now = [NOW]
    store = FirestoreStore(FakeClient(), ttl_hours=1, clock=lambda: now[0])
    await store.put(_rec())
    assert await store.get(RID) is not None
    now[0] += timedelta(hours=2)
    assert await store.get(RID) is None
    assert await store.get("resp_" + "c" * 24) is None


async def test_not_expired_just_before_deadline():
    now = [NOW]
    store = FirestoreStore(FakeClient(), ttl_hours=1, clock=lambda: now[0])
    await store.put(_rec())
    now[0] += timedelta(hours=1) - timedelta(seconds=1)
    assert await store.get(RID) is not None


async def test_doc_without_expire_at_is_treated_as_expired():
    client = FakeClient()
    client.db[RID] = {"messages_json": "[]", "created_at": 1}
    assert await _store(client).get(RID) is None


async def test_corrupt_doc_returns_none_and_logs(caplog):
    client = FakeClient()
    future = NOW + timedelta(days=1)
    for bad in ('[{"nope": 1}]', "not json", "{}", 7, None):
        client.db[RID] = {"messages_json": bad, "created_at": 1, "expire_at": future}
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="cv-agent"):
            assert await _store(client).get(RID) is None
        assert any(r.message == "state.corrupt" for r in caplog.records), bad
    client.db[RID] = {"created_at": 1, "expire_at": future}  # sin messages_json
    assert await _store(client).get(RID) is None


async def test_overwrite_replaces_document():
    client = FakeClient()
    store = _store(client)
    await store.put(_rec(n=1, size=5))
    await store.put(_rec(n=3, size=7))
    got = await store.get(RID)
    assert got is not None and len(got.messages) == 3 and got.messages[0].text() == "x" * 7


@pytest.mark.parametrize(
    "bad", ["", "resp_", "resp_" + "B" * 24, "resp_" + "b" * 23, "x/y", "resp_" + "b" * 24 + "/z"]
)
async def test_invalid_id(bad):
    client = FakeClient()
    store = _store(client)
    assert await store.get(bad) is None  # jamás consulta Firestore con un id arbitrario
    assert client.document_ids == []
    with pytest.raises(ValueError, match="response id"):
        await store.put(_rec(rid=bad))
    assert client.db == {}


# ---- JSON arbitrario del cliente ----


async def test_stored_doc_has_single_json_string_and_scalars():
    client = FakeClient()
    await _store(client).put(_rec())
    doc = client.db[RID]
    assert set(doc) == {"messages_json", "created_at", "expire_at"}
    assert isinstance(doc["messages_json"], str)


def test_fake_rejects_what_firestore_rejects():
    for bad in ({"a": [[1]]}, {"__x__": 1}, {"": 1}, {"a": {"b": "\ud800"}}):
        with pytest.raises((ValueError, UnicodeEncodeError)):
            validate_like_firestore(bad)


def _tool_chain(args):
    return [
        Message("user", [TextPart("hola")]),
        Message("assistant", [ToolCallPart("c1", "f", args)]),
        Message("user", [ToolResultPart("c1", "ok")]),
        Message("assistant", [TextPart("listo")]),
    ]


@pytest.mark.parametrize(
    "args",
    [
        {"points": [[1, 2], [3, 4]]},  # arreglo dentro de arreglo
        {"__x__": 1, "": 2, "nested": {"__y__": [1, {"": 3}]}},  # claves reservadas y vacías
        {"text": "canción 日本語 \U0001f600"},  # multibyte exacto
    ],
)
async def test_arbitrary_tool_arguments_roundtrip_through_strict_firestore(args):
    msgs = _tool_chain(args)
    client = FakeClient()
    store = _store(client)
    await store.put(StoredResponse(id=RID, messages=msgs, created_at=1))
    got = await store.get(RID)
    assert got is not None and got.messages == msgs


async def test_lone_surrogate_is_replaced_and_put_succeeds():
    client = FakeClient()
    store = _store(client)
    await store.put(StoredResponse(id=RID, messages=_tool_chain({"s": "a\ud800b"}), created_at=1))
    got = await store.get(RID)
    assert got is not None
    assert got.messages[1].parts[0].arguments == {"s": "a?b"}  # type: ignore[union-attr]
    client.db[RID]["messages_json"].encode("utf-8")  # UTF-8 válido


async def test_multibyte_is_measured_in_utf8_bytes_and_boundary_is_exact():
    text = "canción 日本語 \U0001f600 " * 20
    rec = StoredResponse(
        id=RID,
        messages=[Message("user", [TextPart(text)]), Message("assistant", [TextPart(text)])],
        created_at=1,
    )
    client = FakeClient()
    await _store(client).put(rec)
    exact = len(client.db[RID]["messages_json"].encode())
    assert exact < len(client.db[RID]["messages_json"]) * 3  # no es solo ASCII
    got = await _store(client).get(RID)
    assert got is not None and got.messages == rec.messages
    fits = FakeClient()
    await _store(fits, max_bytes=exact).put(rec)  # cabe justo
    assert len(fits.db[RID]["messages_json"].encode()) == exact
    over = FakeClient()
    await _store(over, max_bytes=exact - 1).put(rec)  # un byte menos: ya no cabe completo
    assert over.db == {}  # el sufijo mínimo (solo el turno de usuario inicial) tampoco cabe


# ---- recorte ----


async def test_large_history_is_trimmed_from_oldest():
    client = FakeClient()
    store = _store(client, max_bytes=5_000)
    await store.put(_rec(n=20, size=1_000))
    kept = _kept(client)
    assert 0 < len(kept) < 20
    assert kept[0]["role"] == "user"
    assert kept[-1]["parts"][0]["text"] == "x" * 1000


async def test_no_trim_when_under_limit(caplog):
    client = FakeClient()
    rec = _rec(n=6, size=100)
    store = _store(client, max_bytes=_sized(rec.messages) + 100)
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        await store.put(rec)
    assert len(_kept(client)) == 6
    assert not [r for r in caplog.records if r.message.startswith("state.")]


async def test_trim_just_over_limit_stays_under_limit():
    rec = _rec(n=6, size=1_000)
    limit = _sized(rec.messages) - 1  # apenas por encima: debe recortar
    client = FakeClient()
    await _store(client, max_bytes=limit).put(rec)
    kept = _kept(client)
    assert 0 < len(kept) < 6
    assert kept[0]["role"] == "user"
    assert len(client.db[RID]["messages_json"].encode()) <= limit


async def test_trim_preserves_tool_pairing_and_latest_user_turn(caplog):
    big = "y" * 1_000
    msgs = [
        Message("user", [TextPart(big)]),
        Message("assistant", [ToolCallPart("c1", "f", {})]),
        Message("user", [ToolResultPart("c1", big)]),  # cortar justo aquí rompería el par
        Message("assistant", [TextPart(big)]),
        Message("user", [TextPart("ultima pregunta")]),
        Message("assistant", [TextPart("respuesta")]),
    ]
    rec = StoredResponse(id=RID, messages=msgs, created_at=1)
    client = FakeClient()
    store = _store(client, max_bytes=1_500)
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        await store.put(rec)
    kept = _kept(client)
    assert [m["role"] for m in kept] == ["user", "assistant"]
    assert kept[0]["parts"][0]["text"] == "ultima pregunta"
    trimmed = [r for r in caplog.records if r.message == "state.trimmed"]
    assert len(trimmed) == 1
    fields = trimmed[0].fields
    assert fields["dropped_messages"] == 4 and fields["kept_messages"] == 2
    assert fields["original_bytes"] > fields["kept_bytes"]
    assert "ultima pregunta" not in str(fields) and big not in str(fields)


async def test_trim_never_starts_on_orphan_tool_result():
    big = "y" * 400
    msgs = [
        Message("user", [TextPart(big)]),
        Message("assistant", [ToolCallPart("c1", "f", {})]),
        Message("user", [ToolResultPart("c1", "res")]),
        Message("assistant", [TextPart("fin")]),
    ]
    client = FakeClient()
    # cabe el sufijo [2:] pero no el [0:]: el recorte no puede dejarlo como inicio
    store = _store(client, max_bytes=_sized(msgs[2:]) + 10)
    await store.put(StoredResponse(id=RID, messages=msgs, created_at=1))
    assert client.db == {}  # no hay inicio válido que quepa: no se persiste


async def test_trim_keeps_whole_tool_chain_of_latest_turn():
    big = "y" * 300
    msgs = [
        Message("user", [TextPart(big)]),
        Message("assistant", [TextPart(big)]),
        Message("user", [TextPart("pregunta")]),
        Message("assistant", [ToolCallPart("c1", "f", {})]),
        Message("user", [ToolResultPart("c1", "res")]),
        Message("assistant", [TextPart("fin")]),
    ]
    client = FakeClient()
    store = _store(client, max_bytes=_sized(msgs[2:]) + 50)
    await store.put(StoredResponse(id=RID, messages=msgs, created_at=1))
    kept = _kept(client)
    assert len(kept) == 4 and kept[0]["parts"][0]["text"] == "pregunta"


async def test_minimal_doc_over_limit_skips_persist_with_warning(caplog):
    rec = StoredResponse(
        id=RID,
        messages=[Message("user", [TextPart("z" * 5_000)]), Message("assistant", [TextPart("ok")])],
        created_at=1,
    )
    client = FakeClient()
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        await _store(client, max_bytes=1_000).put(rec)
    assert client.db == {}
    skipped = [r for r in caplog.records if r.message == "state.too_large"]
    assert len(skipped) == 1 and "z" * 50 not in str(skipped[0].fields)
    assert await _store(client).get(RID) is None


# ---- fallos y timeouts ----


async def test_put_timeout_raises_timeout_error():
    store = _store(FakeClient(delay=1.0), timeout_s=0.05)
    with pytest.raises(TimeoutError):
        await store.put(_rec())


async def test_get_timeout_raises_not_none():
    store = _store(FakeClient(delay=1.0), timeout_s=0.05)
    with pytest.raises(TimeoutError):  # 5xx, no un 404 engañoso
        await store.get(RID)


async def test_get_and_put_propagate_backend_errors():
    store = _store(FakeClient(error=RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        await store.get(RID)
    with pytest.raises(RuntimeError):
        await store.put(_rec())


# ---- cierre ----


def test_close_closes_client_and_tolerates_missing_close():
    client = FakeClient()
    _store(client).close()
    assert client.closed == 1

    class NoClose:
        def collection(self, _name):
            return None

    FirestoreStore(NoClose()).close()  # no falla

    class Boom(FakeClient):
        def close(self):
            raise RuntimeError("x")

    _store(Boom()).close()  # el error de cierre se registra, no se propaga


async def test_components_aclose_closes_store(settings_factory, fake_index_dir):
    import app.wiring as wiring
    from tests.conftest import REPO

    client = FakeClient()
    comps = wiring.build_components(
        settings_factory(**_FAKE_LLM),
        store=_store(client),
        knowledge_dir=REPO / "knowledge",
        index_dir=fake_index_dir,
    )
    await comps.aclose()
    assert client.closed == 1


async def test_components_aclose_with_memory_store(settings_factory, fake_index_dir):
    import app.wiring as wiring
    from tests.conftest import REPO

    comps = wiring.build_components(
        settings_factory(**_FAKE_LLM),
        knowledge_dir=REPO / "knowledge",
        index_dir=fake_index_dir,
    )
    await comps.aclose()  # MemoryStore no tiene close


# ---- wiring ----

_FAKE_LLM = {
    "llm_provider": "fake",
    "llm_model": "fake-model",
    "model_aliases": {"cv-agent": "fake:fake-model"},
}


def test_wiring_selects_firestore(monkeypatch, settings_factory, fake_index_dir):
    import app.wiring as wiring
    from tests.conftest import REPO

    monkeypatch.setattr(wiring, "FirestoreStore", lambda **kw: ("firestore", kw))
    comps = wiring.build_components(
        settings_factory(
            **_FAKE_LLM,
            state_backend="firestore",
            gcp_project="p",
            response_ttl_hours=6,
            state_timeout_s=2.5,
        ),
        knowledge_dir=REPO / "knowledge",
        index_dir=fake_index_dir,
    )
    assert comps.service.store[0] == "firestore"
    assert comps.service.store[1] == {"project": "p", "ttl_hours": 6, "timeout_s": 2.5}


def test_wiring_firestore_requires_gcp_project(settings_factory, fake_index_dir):
    import app.wiring as wiring
    from tests.conftest import REPO

    with pytest.raises(RuntimeError, match="GCP_PROJECT"):
        wiring.build_components(
            settings_factory(**_FAKE_LLM, state_backend="firestore"),
            knowledge_dir=REPO / "knowledge",
            index_dir=fake_index_dir,
        )


def test_wiring_default_is_memory(settings_factory, fake_index_dir):
    import app.wiring as wiring
    from tests.conftest import REPO

    comps = wiring.build_components(
        settings_factory(**_FAKE_LLM),
        knowledge_dir=REPO / "knowledge",
        index_dir=fake_index_dir,
    )
    assert isinstance(comps.service.store, MemoryStore)
