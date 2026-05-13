"""Hugging Face local helpers (no model load)."""

from agents.hf_local import parse_json_from_model_text


def test_parse_json_from_fence():
    raw = 'Here is JSON:\n```json\n{"foods": [{"name": "rice", "estimated_grams": 100}]}\n```'
    d = parse_json_from_model_text(raw)
    assert d["foods"][0]["name"] == "rice"


def test_parse_json_plain_object():
    d = parse_json_from_model_text('  {"a": 2}  ')
    assert d["a"] == 2
