import pytest
from pydantic import ValidationError

from app.api.schemas import CreateResponseRequest


def test_accepts_string_input_and_unknown_fields():
    req = CreateResponseRequest.model_validate({"model": "cv-agent", "input": "hola", "foo": 1})
    assert req.input == "hola"
    assert req.stream is False
    assert req.unknown_fields() == ["foo"]


def test_metadata_limits():
    with pytest.raises(ValidationError):
        CreateResponseRequest.model_validate(
            {"input": "x", "metadata": {f"k{i}": "v" for i in range(17)}}
        )
    with pytest.raises(ValidationError):
        CreateResponseRequest.model_validate({"input": "x", "metadata": {"k": "v" * 513}})


def test_metadata_key_too_long():
    with pytest.raises(ValidationError):
        CreateResponseRequest.model_validate({"input": "x", "metadata": {"k" * 65: "v"}})
    CreateResponseRequest.model_validate({"input": "x", "metadata": {"k" * 64: "v" * 512}})
