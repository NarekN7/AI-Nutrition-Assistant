"""USDA FoodData Central API client with JSON file cache."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

FDC_BASE = "https://api.nal.usda.gov/fdc/v1"


def _cache_dir() -> Path:
    d = os.environ.get("FDC_CACHE_DIR", "data/cache")
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _api_key() -> str:
    key = os.environ.get("FDC_API_KEY", "").strip()
    if not key:
        raise RuntimeError("FDC_API_KEY is not set. Get a free key at https://api.data.gov/signup/")
    return key


def search_foods(
    query: str,
    page_size: int = 10,
    data_types: list[str] | None = None,
) -> dict[str, Any]:
    """POST /foods/search."""
    if data_types is None:
        data_types = ["Foundation", "SR Legacy", "Survey (FNDDS)"]
    payload = {
        "query": query,
        "pageSize": page_size,
        "dataType": data_types,
    }
    url = f"{FDC_BASE}/foods/search?api_key={_api_key()}"
    with httpx.Client(timeout=60.0) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        return r.json()


def get_food(fdc_id: int, use_cache: bool = True) -> dict[str, Any]:
    """GET /food/{fdcId}; cache raw JSON under data/cache."""
    cache_path = _cache_dir() / f"food_{fdc_id}.json"
    if use_cache and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = f"{FDC_BASE}/food/{fdc_id}?api_key={_api_key()}"
    with httpx.Client(timeout=60.0) as client:
        r = client.get(url)
        r.raise_for_status()
        data = r.json()
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
