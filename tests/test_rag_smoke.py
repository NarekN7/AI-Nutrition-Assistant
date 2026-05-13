"""Optional Chroma retrieval smoke test when a local store exists."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _chroma_nonempty() -> bool:
    rel = os.environ.get("CHROMA_PERSIST_DIR", "data/chroma")
    base = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
    if not base.is_dir():
        return False
    return any(base.iterdir())


@pytest.mark.skipif(not _chroma_nonempty(), reason="No data/chroma store; run build_knowledge.py --offline")
def test_usda_chroma_returns_hits_for_rice() -> None:
    from rag.chroma_store import query_usda

    res = query_usda("rice white cooked", n_results=2)
    ids = res.get("ids") or [[]]
    assert ids[0], "expected at least one USDA chunk after knowledge build"


@pytest.mark.skipif(not _chroma_nonempty(), reason="No data/chroma store")
def test_diet_chroma_returns_hits() -> None:
    from rag.chroma_store import query_diet

    res = query_diet("fiber vegetables whole grains", n_results=2)
    ids = res.get("ids") or [[]]
    assert ids[0], "expected diet guidance chunks"
