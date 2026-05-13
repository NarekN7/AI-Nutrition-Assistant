"""Chroma collections for USDA foods and diet guidance."""

from __future__ import annotations

import json
import os
from typing import Any

from rag.embeddings import default_chroma_client, get_embedding_function

USDA_COLLECTION = "usda_foods"
DIET_COLLECTION = "diet_guidance"


def get_usda_collection():
    client = default_chroma_client()
    emb = get_embedding_function()
    return client.get_or_create_collection(name=USDA_COLLECTION, embedding_function=emb)


def get_diet_collection():
    client = default_chroma_client()
    emb = get_embedding_function()
    return client.get_or_create_collection(name=DIET_COLLECTION, embedding_function=emb)


def metadata_for_usda(
    fdc_id: int,
    description: str,
    per_100g: dict[str, float | None],
) -> dict[str, Any]:
    """Flatten numeric metadata for filtering and display."""
    return {
        "fdc_id": int(fdc_id),
        "description": description[:500],
        "per_100g_json": json.dumps({k: (v if v is not None else None) for k, v in per_100g.items()}),
    }


def upsert_usda_food(
    fdc_id: int,
    description: str,
    per_100g: dict[str, float | None],
    chunk_text: str,
) -> None:
    col = get_usda_collection()
    _id = f"fdc_{fdc_id}"
    col.upsert(
        ids=[_id],
        documents=[chunk_text],
        metadatas=[metadata_for_usda(fdc_id, description, per_100g)],
    )


def query_usda(query: str, n_results: int = 5) -> dict[str, Any]:
    col = get_usda_collection()
    return col.query(query_texts=[query], n_results=n_results)


def upsert_diet_chunk(chunk_id: str, text: str, source: str, section: str = "") -> None:
    col = get_diet_collection()
    col.upsert(
        ids=[chunk_id],
        documents=[text],
        metadatas=[{"source": source[:200], "section": section[:200]}],
    )


def query_diet(query: str, n_results: int = 6) -> dict[str, Any]:
    col = get_diet_collection()
    return col.query(query_texts=[query], n_results=n_results)
