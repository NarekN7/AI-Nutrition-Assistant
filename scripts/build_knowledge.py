#!/usr/bin/env python3
"""Build Chroma stores: USDA foods (via FDC API) + diet guidance chunks."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

# Project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from rag.chroma_store import upsert_diet_chunk, upsert_usda_food
from rag.fdc_client import get_food, search_foods
from rag.fdc_nutrients import extract_per_100g, format_usda_chunk_text

# Curated search terms → diverse common foods (Foundation / SR / FNDDS)
DEFAULT_SEED_QUERIES = [
    "rice white cooked",
    "chicken breast roasted",
    "banana raw",
    "broccoli cooked",
    "egg whole scrambled",
    "bread white",
    "milk whole 3.25",
    "olive oil",
    "apple raw",
    "salmon Atlantic baked",
    "potato baked flesh",
    "cheese cheddar",
    "pasta cooked enriched",
    "yogurt Greek plain",
    "avocado raw",
    "tuna light canned water",
    "black beans cooked",
    "oatmeal cooked",
    "lettuce raw",
    "tomato raw",
]


def collect_fdc_ids(max_per_query: int = 2) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for q in DEFAULT_SEED_QUERIES:
        try:
            res = search_foods(q, page_size=max_per_query + 5)
        except Exception as e:
            print(f"[warn] search failed for {q!r}: {e}")
            continue
        for f in (res.get("foods") or [])[:max_per_query]:
            fid = f.get("fdcId")
            if fid is None:
                continue
            fid = int(fid)
            if fid not in seen:
                seen.add(fid)
                ordered.append(fid)
    return ordered


def _fdc_cache_dir() -> Path:
    d = os.environ.get("FDC_CACHE_DIR", "data/cache")
    p = ROOT / d if not Path(d).is_absolute() else Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ingest_usda_from_seed(seed_dir: Path) -> int:
    """Copy bundled `food_{id}.json` into FDC cache and ingest (no API key)."""
    if not seed_dir.is_dir():
        print(f"[warn] seed dir missing: {seed_dir}")
        return 0
    cache = _fdc_cache_dir()
    ids: list[int] = []
    for path in sorted(seed_dir.glob("food_*.json")):
        m = re.match(r"food_(\d+)\.json$", path.name, re.I)
        if not m:
            continue
        fid = int(m.group(1))
        dest = cache / f"food_{fid}.json"
        shutil.copy2(path, dest)
        ids.append(fid)
        print(f"  seed -> cache: {path.name}")
    if not ids:
        print("[warn] no food_*.json files in seed dir")
        return 0
    return ingest_usda(fdc_ids=ids)


def ingest_usda(fdc_ids: list[int] | None = None) -> int:
    if fdc_ids is None:
        fdc_ids = collect_fdc_ids()
    n = 0
    for fid in fdc_ids:
        try:
            food = get_food(fid)
        except Exception as e:
            print(f"[warn] skip fdc {fid}: {e}")
            continue
        desc = food.get("description") or food.get("lowercaseDescription") or "Unknown"
        per = extract_per_100g(food)
        text = format_usda_chunk_text(desc, per, fid)
        upsert_usda_food(fid, desc, per, text)
        n += 1
        print(f"  USDA: {fid} {desc[:60]}...")
    return n


def chunk_markdown(text: str, max_chars: int = 900) -> list[str]:
    """Split on blank lines; merge small paragraphs."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in parts:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = (buf + "\n\n" + p).strip() if buf else p
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


def ingest_diet_markdown_dir(diet_dir: Path) -> int:
    n = 0
    for path in sorted(diet_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        base = path.stem
        chunks = chunk_markdown(text)
        for i, ch in enumerate(chunks):
            cid = f"{base}_{i}_{hashlib.md5(ch.encode()).hexdigest()[:8]}"
            upsert_diet_chunk(cid, ch, source=base, section=str(i))
            n += 1
        print(f"  Diet: {path.name} -> {len(chunks)} chunks")
    return n


def ingest_pdf_optional(pdf_path: Path) -> int:
    try:
        import fitz  # pymupdf
    except ImportError:
        print("[warn] pymupdf not available, skipping PDF")
        return 0
    if not pdf_path.is_file():
        print(f"[warn] PDF not found: {pdf_path}")
        return 0
    doc = fitz.open(pdf_path)
    full = ""
    for page in doc:
        full += page.get_text()
    doc.close()
    n = 0
    base = pdf_path.stem
    for i, ch in enumerate(chunk_markdown(full, max_chars=800)):
        cid = f"pdf_{base}_{i}_{hashlib.md5(ch.encode()).hexdigest()[:8]}"
        upsert_diet_chunk(cid, ch, source=base, section=f"page_chunk_{i}")
        n += 1
    print(f"  PDF: {pdf_path.name} -> {n} chunks")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Build USDA + diet Chroma collections")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Ingest USDA from data/fdc_seed/ (no FDC API) plus diet markdown; implies no live USDA API pull",
    )
    parser.add_argument("--skip-usda", action="store_true")
    parser.add_argument("--skip-diet", action="store_true")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional Dietary Guidelines PDF path")
    args = parser.parse_args()

    os.chdir(ROOT)
    print("Building knowledge (Chroma persist:", os.environ.get("CHROMA_PERSIST_DIR", "data/chroma"), ")")

    total = 0
    if args.offline:
        seed_dir = ROOT / "data" / "fdc_seed"
        print("Offline mode: USDA from bundled seed JSON + diet markdown...")
        total += ingest_usda_from_seed(seed_dir)
    elif not args.skip_usda:
        print("Ingesting USDA foods via FDC API...")
        total += ingest_usda()
    if not args.skip_diet:
        diet_dir = ROOT / "data" / "diet_sources"
        if diet_dir.is_dir():
            print("Ingesting diet markdown...")
            total += ingest_diet_markdown_dir(diet_dir)
        pdf = args.pdf or (ROOT / "data" / "diet_sources" / "dietary_guidelines.pdf")
        if pdf and pdf.is_file():
            print("Ingesting optional PDF...")
            total += ingest_pdf_optional(pdf)

    print(f"Done. Total chunks upserted (approx): {total}")


if __name__ == "__main__":
    main()
