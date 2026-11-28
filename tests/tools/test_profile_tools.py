import json
from pathlib import Path

import pytest

from app.knowledge.loader import load_knowledge
from app.retrieval.embedder import FakeEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index import build_index
from app.tools.profile_tools import (
    SEARCH_SECTIONS,
    GetProjectTool,
    GetTimelineTool,
    SearchProfileTool,
    build_profile_tools,
)
from app.tools.registry import ToolRegistry

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"
REAL = Path(__file__).parents[2] / "knowledge"


@pytest.fixture
async def kb_and_retriever():
    kb = load_knowledge(FIXTURES)
    index = await build_index(FIXTURES, FakeEmbedder())
    return kb, HybridRetriever(index, None)


async def test_search_profile_returns_traceable_results(kb_and_retriever):
    _, retriever = kb_and_retriever
    res = await SearchProfileTool(retriever).run({"query": "pipeline Python", "section": "any"})
    data = json.loads(res.content)
    assert res.result_ids[0] == "highlight:rol-a:hl-a"
    assert data["results"][0]["chunk_id"] == "highlight:rol-a:hl-a"
    assert res.meta["retrieval.mode"] == "bm25_only"


async def test_search_profile_does_not_expose_rrf_score(kb_and_retriever):
    _, retriever = kb_and_retriever
    res = await SearchProfileTool(retriever).run({"query": "pipeline Python", "section": "any"})
    data = json.loads(res.content)
    assert data["results"]
    for item in data["results"]:
        assert "score" not in item
        assert {"chunk_id", "source", "title", "text"} <= set(item)


async def test_search_profile_invalid_section_and_no_results(kb_and_retriever):
    _, retriever = kb_and_retriever
    res = await SearchProfileTool(retriever).run({"query": "zzzz", "section": "inventada"})
    data = json.loads(res.content)
    assert data["results"] == []
    assert "No inventes" in data["note"]
    assert res.meta["retrieval.section"] == "any"


async def test_search_profile_respects_section_and_truncates_query(kb_and_retriever):
    _, retriever = kb_and_retriever
    res = await SearchProfileTool(retriever).run(
        {"query": "Python " + "x" * 800, "section": "education"}
    )
    assert res.meta["retrieval.section"] == "education"
    assert len(res.meta["retrieval.query"]) == 500
    for item in json.loads(res.content)["results"]:
        assert item["chunk_id"].startswith("education")


async def test_search_profile_never_raises_on_bad_args(kb_and_retriever):
    _, retriever = kb_and_retriever
    registry = ToolRegistry(build_profile_tools(*kb_and_retriever))
    for args in ({}, {"query": None, "section": 3}):
        res = await registry.execute("search_profile", args)
        assert res.is_error is False
        assert json.loads(res.content)["results"] == []


async def test_timeline_is_reverse_chronological_with_current_flag():
    kb = load_knowledge(REAL)
    data = json.loads((await GetTimelineTool(kb).run({})).content)
    roles = data["roles"]
    assert [r["role_id"] for r in roles] == [
        "EmpresaEjemplo-senior",
        "EmpresaEjemplo-junior",
        "ti-capital-humano",
    ]
    assert roles[0]["is_current"] is True
    assert roles[1]["period"] == "junio 2023 – enero 2026"


async def test_timeline_keeps_structured_dates_verbatim():
    kb = load_knowledge(REAL)
    res = await GetTimelineTool(kb).run({})
    roles = {r["role_id"]: r for r in json.loads(res.content)["roles"]}
    assert (roles["EmpresaEjemplo-senior"]["start"], roles["EmpresaEjemplo-senior"]["end"]) == (
        "2026-01",
        None,
    )
    assert (roles["EmpresaEjemplo-junior"]["start"], roles["EmpresaEjemplo-junior"]["end"]) == (
        "2023-06",
        "2026-01",
    )
    assert roles["EmpresaEjemplo-junior"]["is_current"] is False
    assert res.result_ids == (
        "role:EmpresaEjemplo-senior",
        "role:EmpresaEjemplo-junior",
        "role:ti-capital-humano",
    )


async def test_get_project_valid_and_invalid():
    kb = load_knowledge(REAL)
    tool = GetProjectTool(kb)
    ok = await tool.run({"project_id": "proyecto-6"})
    assert json.loads(ok.content)["title"].startswith("Modelo OCR")
    assert "project:proyecto-6:contribucion" in ok.result_ids
    bad = await tool.run({"project_id": "no-existe"})
    assert bad.is_error is True
    assert "proyecto-6" in json.loads(bad.content)["available"]


async def test_private_content_never_reaches_tools(kb_and_retriever):
    kb, retriever = kb_and_retriever
    res = await SearchProfileTool(retriever).run(
        {"query": "Cliente Secreto SA 9 millones", "section": "any"}
    )
    for item in json.loads(res.content)["results"]:
        blob = json.dumps(item, ensure_ascii=False)
        assert "Secreto" not in blob and "9 millones" not in blob

    tool = GetProjectTool(kb)
    enum = tool.spec.parameters["properties"]["project_id"]["enum"]
    assert "proj-a" in enum and "proj-secreto" not in enum and "_plantilla" not in enum
    content = (await tool.run({"project_id": "proj-a"})).content
    assert "Secreto" not in content and "9 millones" not in content
    assert "Problema público" in content
    hidden = await tool.run({"project_id": "proj-secreto"})
    assert hidden.is_error is True
    assert "Halcón" not in hidden.content


async def test_specs_are_strict_compatible(kb_and_retriever):
    kb, retriever = kb_and_retriever
    tools = build_profile_tools(kb, retriever)
    assert {t.spec.name for t in tools} == {"search_profile", "get_timeline", "get_project"}
    for tool in tools:
        params = tool.spec.parameters
        assert params["additionalProperties"] is False
        assert set(params["required"]) == set(params["properties"])
        assert tool.spec.strict is True
    search = next(t for t in tools if t.spec.name == "search_profile")
    assert search.spec.parameters["properties"]["section"]["enum"] == SEARCH_SECTIONS
