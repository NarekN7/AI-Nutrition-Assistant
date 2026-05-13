"""Bundled FDC-shaped seed files parse like live FDC responses."""

from __future__ import annotations

import json
from pathlib import Path

from rag.fdc_nutrients import extract_per_100g

ROOT = Path(__file__).resolve().parents[1]


def test_seed_rice_nutrients():
    path = ROOT / "data" / "fdc_seed" / "food_991001.json"
    food = json.loads(path.read_text(encoding="utf-8"))
    per = extract_per_100g(food)
    assert per["calories_kcal"] == 130.0
    assert per["protein_g"] == 2.7
