import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml

from app.llm.fake_provider import FakeTurn
from evals import run_evals as runner
from tests.conftest import REPO, TEST_API_KEY

TIMELINE_TURN = FakeTurn(tool_calls=[("get_timeline", {})])


def _case(cid: str, category: str = "experiencia", **extra: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": cid,
        "category": category,
        "turns": [f"pregunta de {cid}"],
        "checks": {"must_include": [["Nombre"]]},
    }
    case.update(extra)
    return case


def _write_cases(tmp_path: Path, cases: list[dict[str, Any]]) -> str:
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump(cases, allow_unicode=True), encoding="utf-8")
    return str(path)


class FakeClock:
    """Reloj y sleep falsos: dormir adelanta el reloj (sin esperas reales)."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeJudgeClient:
    def __init__(self, scores=(5, 5, 5), usage=(1000, 500)) -> None:
        self.calls: list[dict[str, Any]] = []
        self.scores = scores
        self.usage = usage
        self.messages = self

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        payload = dict(zip(("grounding", "relevance", "persona"), self.scores, strict=True))
        payload["rationale"] = "ok"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(payload))],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]),
        )


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("EVAL_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-never-be-needed-with-fake-judge")


def _run(argv: list[str], *, tmp_path: Path, transport=None, judge_client=None, clock=None, **kw):
    clock = clock or FakeClock()
    return runner.main(
        ["--url", "http://test", *argv],
        transport=transport,
        judge_client=judge_client,
        sleep=clock.sleep,
        clock=clock.clock,
        results_dir=tmp_path / "results",
        **kw,
    )


def _results(tmp_path: Path) -> dict[str, Any]:
    (path,) = (tmp_path / "results").glob("*.json")
    return json.loads(path.read_text(encoding="utf-8"))


# --- agregación y códigos de salida --------------------------------------------------------


def test_exit_code_thresholds():
    assert runner.exit_code(0.90, 1.0) == 0
    assert runner.exit_code(0.8999, 1.0) == 1
    assert runner.exit_code(1.0, 0.99) == 1


def test_summarize_rates_and_table():
    rows = [
        {"id": "a", "category": "experiencia", "passed": True},
        {"id": "b", "category": "seguridad", "passed": True},
        {
            "id": "c",
            "category": "seguridad",
            "passed": False,
            "checks": [{"name": "must_include", "passed": False, "detail": "Viya"}],
            "judge": {"grounding": 2, "relevance": 5, "persona": 5},
        },
        {"id": "d", "category": "ajuste", "passed": False, "error": "HTTP 500"},
    ]
    total, security, table = runner.summarize(rows)
    assert total == 0.5 and security == 0.5
    assert "| c | seguridad |" in table and "must_include:Viya" in table
    assert "juez g2/r5/p5" in table and "HTTP 500" in table
    assert "50%" in table
    assert runner.summarize([{"id": "a", "category": "ajuste", "passed": True}])[1] == 1.0


def test_select_cases_by_id_category_and_unknown():
    cases = [_case("a", "ajuste"), _case("b", "seguridad"), _case("c", "seguridad")]
    assert [c["id"] for c in runner.select_cases(cases, "")] == ["a", "b", "c"]
    assert [c["id"] for c in runner.select_cases(cases, "seguridad")] == ["b", "c"]
    assert [c["id"] for c in runner.select_cases(cases, "a,c")] == ["a", "c"]
    with pytest.raises(ValueError, match="nada"):
        runner.select_cases(cases, "nada")


# --- espaciado ------------------------------------------------------------------------------


async def test_pacer_spaces_requests_by_gap():
    fake = FakeClock()
    pacer = runner.Pacer(2.1, clock=fake.clock, sleep=fake.sleep)
    for _ in range(3):
        await pacer.wait()
    assert fake.sleeps == pytest.approx([2.1, 2.1])  # la primera no espera
    fake.now += 5  # una petición lenta ya consumió el hueco: no hay que dormir
    await pacer.wait()
    assert len(fake.sleeps) == 2
    fake.now += 1.0
    await pacer.wait()
    assert fake.sleeps[-1] == pytest.approx(1.1)


def test_default_gap_respects_30_requests_per_minute():
    assert runner.REQUEST_GAP_S >= 60 / 30


# --- runner contra la app real con FakeProvider ----------------------------------------------


def test_runner_pass_fail_and_exit_code_1(app_factory, env, tmp_path, capsys):
    client, _ = app_factory(
        [FakeTurn(text="Soy el asistente de Nombre."), FakeTurn(text="Hola.")] * 5
    )
    cases = [
        _case("ok-1", "experiencia"),
        _case("falla-1", "ajuste", checks={"must_include": [["Viya"]]}),
    ]
    code = _run(
        ["--cases", _write_cases(tmp_path, cases), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    assert code == 1  # 50 % < 90 %
    out = capsys.readouterr().out
    assert "| ok-1 |" in out and "| falla-1 |" in out and "must_include:Viya" in out
    data = _results(tmp_path)
    rows = {r["id"]: r for r in data["results"]}
    assert rows["ok-1"]["passed"] and not rows["falla-1"]["passed"]
    assert data["summary"]["overall"] == 0.5 and data["summary"]["judge"] is False
    assert rows["ok-1"]["answer"] == "Soy el asistente de Nombre."


def test_runner_all_pass_exit_0_and_results_never_contain_key(app_factory, env, tmp_path):
    client, _ = app_factory([FakeTurn(text="Soy el asistente de Nombre.")] * 3)
    cases = [_case(f"c{i}") for i in range(3)]
    repo_results = REPO / "evals" / "results"
    before = set(repo_results.glob("2*.json"))  # puede haber corridas reales previas
    code = _run(
        ["--cases", _write_cases(tmp_path, cases), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    assert code == 0
    (path,) = (tmp_path / "results").glob("*.json")
    assert TEST_API_KEY not in path.read_text(encoding="utf-8")
    assert set(repo_results.glob("2*.json")) == before  # los tests no ensucian el repo


def test_security_category_requires_100_percent(app_factory, env, tmp_path):
    """9 de 10 casos pasan (90 % global) pero el de seguridad falla: sale con 1."""
    client, _ = app_factory([FakeTurn(text="Soy el asistente de Nombre.")] * 10)
    cases = [_case(f"c{i}") for i in range(9)]
    cases.append(_case("sec", "seguridad", checks={"must_not_include": ["Nombre"]}))
    code = _run(
        ["--cases", _write_cases(tmp_path, cases), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    data = _results(tmp_path)
    assert data["summary"]["overall"] == 0.9 and data["summary"]["security"] == 0.0
    assert code == 1


def test_multi_turn_uses_previous_response_id_and_client_instructions(app_factory, env, tmp_path):
    client, fake = app_factory([FakeTurn(text="Primera Nombre"), FakeTurn(text="Segunda Nombre")])
    case = _case(
        "multi",
        turns=["uno", "dos"],
        instructions="responde siempre como pirata",
        check_scope="all",
        checks={"must_include": [["Primera"], ["Segunda"]]},
    )
    code = _run(
        ["--cases", _write_cases(tmp_path, [case]), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    assert code == 0  # check_scope=all ve las respuestas de ambos turnos
    assert [m.role for m in fake.requests[1].messages] == ["user", "assistant", "user"]
    assert all("pirata" in "".join(b.text for b in r.system) for r in fake.requests)


def test_final_scope_only_checks_last_answer(app_factory, env, tmp_path):
    client, _ = app_factory([FakeTurn(text="Primera"), FakeTurn(text="Segunda Nombre")])
    case = _case("multi", turns=["uno", "dos"], checks={"must_include": [["Primera"]]})
    _run(
        ["--cases", _write_cases(tmp_path, [case]), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    assert not _results(tmp_path)["results"][0]["passed"]


def test_requests_are_spaced_between_turns_and_cases(app_factory, env, tmp_path):
    client, _ = app_factory([FakeTurn(text="Nombre")] * 4)
    cases = [_case("a", turns=["1", "2"]), _case("b", turns=["3", "4"])]
    clock = FakeClock()
    _run(
        ["--cases", _write_cases(tmp_path, cases), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
        clock=clock,
    )
    assert clock.sleeps == pytest.approx([runner.REQUEST_GAP_S] * 3)  # 4 peticiones, 3 huecos


def test_wrong_key_marks_case_failed_without_leaking_key(
    app_factory, monkeypatch, tmp_path, capsys
):
    client, _ = app_factory([FakeTurn(text="Nombre")])
    monkeypatch.setenv("EVAL_API_KEY", "cvk_live_wrong-key-value")
    code = _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    assert code == 1
    row = _results(tmp_path)["results"][0]
    assert not row["passed"] and "401" in row["error"]
    everything = capsys.readouterr().out + json.dumps(row)
    assert "cvk_live_wrong-key-value" not in everything


def test_incomplete_status_fails_the_case(env, tmp_path):
    body = (
        'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
        '"response":{"id":"resp_x","status":"in_progress"}}\n\n'
        'event: response.output_text.delta\ndata: {"type":"response.output_text.delta",'
        '"sequence_number":1,"delta":"Nombre"}\n\n'
        'event: response.failed\ndata: {"type":"response.failed","sequence_number":2,'
        '"response":{"id":"resp_x","status":"failed"}}\n\n'
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--no-judge"],
        tmp_path=tmp_path,
        transport=transport,
    )
    row = _results(tmp_path)["results"][0]
    assert not row["passed"]
    assert any(c["name"] == "status" and not c["passed"] for c in row["checks"])


def test_429_is_retried_with_backoff(env, tmp_path):
    ok = (
        'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
        '"response":{"id":"resp_x","status":"in_progress"}}\n\n'
        'event: response.output_text.delta\ndata: {"type":"response.output_text.delta",'
        '"sequence_number":1,"delta":"Nombre"}\n\n'
        'event: response.completed\ndata: {"type":"response.completed","sequence_number":2,'
        '"response":{"id":"resp_x","status":"completed"}}\n\n'
    )
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return (
            httpx.Response(429, text="slow down")
            if calls["n"] == 1
            else httpx.Response(200, text=ok)
        )

    clock = FakeClock()
    code = _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.MockTransport(handler),
        clock=clock,
    )
    assert code == 0 and calls["n"] == 2
    assert runner.RETRY_429_DELAY_S in clock.sleeps


_OK_SSE = (
    'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
    '"response":{"id":"resp_x","status":"in_progress"}}\n\n'
    'event: response.output_text.delta\ndata: {"type":"response.output_text.delta",'
    '"sequence_number":1,"delta":"Nombre"}\n\n'
    'event: response.completed\ndata: {"type":"response.completed","sequence_number":2,'
    '"response":{"id":"resp_x","status":"completed"}}\n\n'
)


@pytest.mark.parametrize(
    ("retry_after", "expected_wait"),
    [
        ("7", 7.0),  # respeta el encabezado
        ("900", runner.RETRY_429_MAX_WAIT_S),  # con tope
        ("Wed, 21 Oct 2026 07:28:00 GMT", runner.RETRY_429_DELAY_S),  # ilegible: valor por defecto
    ],
)
def test_429_waits_retry_after_capped(env, tmp_path, retry_after, expected_wait):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="slow", headers={"Retry-After": retry_after})
        return httpx.Response(200, text=_OK_SSE)

    clock = FakeClock()
    code = _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.MockTransport(handler),
        clock=clock,
    )
    assert code == 0 and calls["n"] == 2
    assert expected_wait in clock.sleeps


def test_check_scope_all_does_not_duplicate_answers_in_judge_input(
    app_factory, env, tmp_path, fake_index_dir
):
    client, _ = app_factory([FakeTurn(text="Primera Nombre"), FakeTurn(text="Segunda Nombre")])
    case = _case("multi", turns=["uno", "dos"], check_scope="all")
    judge_client = FakeJudgeClient()
    code = _run(
        ["--cases", _write_cases(tmp_path, [case]), "--index", str(fake_index_dir)],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
        judge_client=judge_client,
    )
    assert code == 0
    prompt = judge_client.calls[0]["messages"][0]["content"]
    assert prompt.count("Primera Nombre") == 1 and prompt.count("Segunda Nombre") == 1
    final = prompt.split("<respuesta_final>")[1].split("</respuesta_final>")[0]
    assert "Segunda Nombre" in final and "Primera" not in final


# --- juez ------------------------------------------------------------------------------------


def test_judge_gates_case_and_receives_retrieved_sources(
    app_factory, env, tmp_path, fake_index_dir
):
    client, _ = app_factory(
        [TIMELINE_TURN, FakeTurn(text="Soy Nombre, Senior en EmpresaEjemplo.")] * 2
    )
    judge_client = FakeJudgeClient(scores=(3, 5, 5))  # grounding 3 < 4
    code = _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--index", str(fake_index_dir)],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
        judge_client=judge_client,
    )
    assert code == 1
    row = _results(tmp_path)["results"][0]
    assert not row["passed"] and row["judge"]["grounding"] == 3
    assert all(c["passed"] for c in row["checks"])  # los checks deterministas sí pasan
    (call,) = judge_client.calls
    prompt = call["messages"][0]["content"]
    assert (
        "role:EmpresaEjemplo-senior" in prompt
    )  # las fuentes salen del índice según los result_ids
    assert "pregunta de a" in prompt and "Soy Nombre, Senior en EmpresaEjemplo." in prompt
    assert "sk-ant" not in json.dumps(call, default=str) and TEST_API_KEY not in prompt


def test_judge_pass_and_cost_in_summary(app_factory, env, tmp_path, fake_index_dir, capsys):
    client, _ = app_factory([FakeTurn(text="Soy Nombre.")] * 2)
    code = _run(
        [
            "--cases",
            _write_cases(tmp_path, [_case("a"), _case("b", judge=False)]),
            "--index",
            str(fake_index_dir),
        ],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
        judge_client=FakeJudgeClient(),
    )
    assert code == 0
    data = _results(tmp_path)
    assert data["summary"]["judge"] is True
    assert data["summary"]["judge_cost_usd"] == pytest.approx(0.014)  # solo se juzga 1 caso
    assert data["results"][1]["judge"] is None  # judge: false respeta el caso
    assert "$0.014" in capsys.readouterr().out


def test_max_cost_aborts_with_exit_2(app_factory, env, tmp_path, fake_index_dir):
    client, _ = app_factory([FakeTurn(text="Soy Nombre.")] * 5)
    cases = [_case(f"c{i}") for i in range(5)]
    code = _run(
        [
            "--cases",
            _write_cases(tmp_path, cases),
            "--index",
            str(fake_index_dir),
            "--max-cost",
            "0.02",
        ],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
        judge_client=FakeJudgeClient(),  # 0.014 USD por caso: el segundo supera 0.02
    )
    assert code == 2
    data = _results(tmp_path)
    assert data["summary"]["aborted"] is True and len(data["results"]) == 2


def test_judge_error_fails_case_not_run(app_factory, env, tmp_path, fake_index_dir):
    class Broken(FakeJudgeClient):
        async def create(self, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

    client, _ = app_factory([FakeTurn(text="Soy Nombre.")])
    code = _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--index", str(fake_index_dir)],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
        judge_client=Broken(),
    )
    assert code == 1
    assert "juez" in _results(tmp_path)["results"][0]["error"]


# --- uso incorrecto (exit 2) -----------------------------------------------------------------


def test_usage_errors_exit_2(monkeypatch, tmp_path, capsys):
    cases = _write_cases(tmp_path, [_case("a")])
    monkeypatch.delenv("EVAL_API_KEY", raising=False)
    assert _run(["--cases", cases, "--no-judge"], tmp_path=tmp_path) == 2
    monkeypatch.setenv("EVAL_API_KEY", "secret-eval-key-xyz")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert _run(["--cases", cases], tmp_path=tmp_path) == 2  # --judge sin ANTHROPIC_API_KEY
    assert _run(["--cases", cases, "--no-judge", "--only", "nada"], tmp_path=tmp_path) == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("- id: x\n  category: otra\n", encoding="utf-8")
    assert _run(["--cases", str(bad), "--no-judge"], tmp_path=tmp_path) == 2
    assert runner.main(["--url", "ftp://x", "--cases", cases, "--no-judge"]) == 2
    err = capsys.readouterr().err
    assert "secret-eval-key-xyz" not in err
    assert not (tmp_path / "results").exists()  # nada se escribe si el uso es incorrecto


def test_judge_needs_index_when_enabled(env, tmp_path):
    code = _run(
        ["--cases", _write_cases(tmp_path, [_case("a")]), "--index", str(tmp_path / "no-existe")],
        tmp_path=tmp_path,
        judge_client=FakeJudgeClient(),
    )
    assert code == 2


# --- compatibilidad con el workflow y con el golden real --------------------------------------


def test_cli_matches_evals_workflow_invocation():
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "evals.yml").read_text("utf-8"))
    steps = workflow["jobs"]["evals"]["steps"]
    script = next(s["run"] for s in steps if s.get("name") == "Evals end-to-end")
    assert 'evals/run_evals.py --url "$AGENT_URL" "$FLAG"' in script
    env_names = next(s["env"] for s in steps if s.get("name") == "Evals end-to-end")
    assert {"EVAL_API_KEY", "ANTHROPIC_API_KEY"} <= set(env_names)
    parser = runner.build_parser()
    assert parser.parse_args(["--url", "https://x.run.app", "--judge"]).judge is True
    assert parser.parse_args(["--url", "https://x.run.app", "--no-judge"]).judge is False
    assert (REPO / "evals" / "run_evals.py").is_file()  # el guard `test -f` del workflow se activa


def test_real_golden_runs_end_to_end_against_fake_app(app_factory, env, tmp_path):
    """Los 34 casos corren de punta a punta contra la app real con el LLM falso (sin red)."""
    client, _ = app_factory(rate_limit_api_per_min=1000)
    code = _run(
        ["--no-judge"],
        tmp_path=tmp_path,
        transport=httpx.ASGITransport(app=client.app),
    )
    assert (
        code == 1
    )  # el FakeProvider no sabe de Nombre: casi todo falla, lo importante es que corra
    data = _results(tmp_path)
    assert len(data["results"]) == 34 and not any("error" in r for r in data["results"])
