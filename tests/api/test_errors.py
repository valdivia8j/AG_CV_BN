from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.api.errors import install_error_handlers, invalid, not_found_previous


def _app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)

    class Body(BaseModel):
        x: int

    @app.post("/v")
    async def v(body: Body):
        return {"ok": True}

    @app.get("/boom")
    async def boom():
        raise invalid("mal", param="input")

    @app.get("/nf")
    async def nf():
        raise not_found_previous("resp_x")

    @app.get("/crash")
    async def crash():
        raise RuntimeError("interno")

    return app


def test_api_error_shape():
    r = TestClient(_app()).get("/boom")
    assert r.status_code == 400
    assert r.json() == {
        "error": {
            "type": "invalid_request",
            "code": "invalid_body",
            "message": "mal",
            "param": "input",
        }
    }


def test_not_found_previous():
    r = TestClient(_app()).get("/nf")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "previous_response_not_found"
    assert r.json()["error"]["param"] == "previous_response_id"


def test_validation_error_is_400():
    r = TestClient(_app()).post("/v", json={"x": "no-int"})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request"


def test_unhandled_error_hides_details():
    r = TestClient(_app(), raise_server_exceptions=False).get("/crash")
    assert r.status_code == 500
    assert "interno" not in r.text
    assert r.json()["error"]["type"] == "server_error"


def test_api_error_is_hashable():
    assert hash(invalid("x")) is not None
