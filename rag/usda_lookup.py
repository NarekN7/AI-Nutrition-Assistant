"""Resolve a food name to USDA per-100g data via Chroma or live FDC API search."""

from __future__ import annotations

import json
import os
from typing import Any

from rag.chroma_store import get_usda_collection, query_usda
from rag.fdc_client import get_food, search_foods
from rag.fdc_nutrients import extract_per_100g, format_usda_chunk_text


def _parse_per_100g_meta(meta: dict[str, Any]) -> dict[str, float | None]:
    raw = meta.get("per_100g_json")
    if not raw:
        return {}
    try:
        d = json.loads(raw)
        return {k: (float(v) if v is not None else None) for k, v in d.items()}
    except (json.JSONDecodeError, TypeError):
        return {}


def lookup_via_rag(food_name: str) -> tuple[int | None, str, dict[str, float | None], str] | None:
    """Return (fdc_id, description, per_100g, chunk_text) from best Chroma hit."""
    try:
        col = get_usda_collection()
        n = col.count()
        if n == 0:
            return None
    except Exception:
        return None

    res = query_usda(food_name, n_results=3)
    ids = res.get("ids") or [[]]
    metas = res.get("metadatas") or [[]]
    docs = res.get("documents") or [[]]
    if not ids[0]:
        return None
    meta = metas[0][0]
    doc = (docs[0][0] if docs[0] else "") or ""
    fdc_id = meta.get("fdc_id")
    if fdc_id is not None:
        fdc_id = int(fdc_id)
    desc = str(meta.get("description") or "")
    per = _parse_per_100g_meta(meta)
    if not per:
        return None
    return fdc_id, desc, per, doc


def lookup_via_api(food_name: str) -> tuple[int, str, dict[str, float | None], str] | None:
    """Live FDC search + detail when Chroma is empty or poor match."""
    try:
        res = search_foods(food_name.strip(), page_size=5)
    except Exception:
        return None
    foods = res.get("foods") or []
    if not foods:
        return None
    fdc_id = foods[0].get("fdcId")
    if fdc_id is None:
        return None
    fdc_id = int(fdc_id)
    try:
        food = get_food(fdc_id)
    except Exception:
        return None
    desc = food.get("description") or food.get("lowercaseDescription") or food_name
    per = extract_per_100g(food)
    text = format_usda_chunk_text(desc, per, fdc_id)
    return fdc_id, desc, per, text


def resolve_food(
    food_name: str,
    prefer_rag: bool = True,
) -> tuple[int | None, str, dict[str, float | None], str, str]:
    """
    Returns (fdc_id, description, per_100g, citation_text, source)
    where source is 'rag' or 'api' or 'none'.
    """
    if prefer_rag:
        hit = lookup_via_rag(food_name)
        if hit is not None:
            fid, desc, per, doc = hit
            return fid, desc, per, doc, "rag"

    if os.environ.get("FDC_API_KEY"):
        api_hit = lookup_via_api(food_name)
        if api_hit is not None:
            fid, desc, per, doc = api_hit
            return fid, desc, per, doc, "api"

    return None, food_name, {}, "", "none"


def scale_nutrients(per_100g: dict[str, float | None], grams: float) -> dict[str, float]:
    """Scale per-100g values to `grams` portion."""
    factor = grams / 100.0
    out: dict[str, float] = {}
    for k in ("calories_kcal", "protein_g", "carbs_g", "fat_g", "fiber_g"):
        v = per_100g.get(k)
        if v is not None:
            out[k] = round(float(v) * factor, 2)
        else:
            out[k] = 0.0
    return out
