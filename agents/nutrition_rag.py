"""Agent 2: RAG + deterministic scaling + LLM explanation; optional LLM-only comparison."""

from __future__ import annotations

import json
from typing import Any

from agents.llm_client import chat_json, text_model
from agents.schemas import FoodItem, NutritionAgentOutput, NutritionTotals, PerFoodNutrients
from rag.usda_lookup import resolve_food, scale_nutrients


SYSTEM_EXPLAIN = """You are a nutrition analyst. You receive per-item macro totals that were computed from USDA FoodData Central per-100g values scaled by portion grams.
Write a short, clear explanation (2-4 sentences) referencing the retrieved food descriptions. Do not invent different numbers.
Output ONLY JSON: {"explanation": string}
"""


SYSTEM_LLM_ONLY = """You are estimating meal macros from food names and grams only (no database). Provide rough educational estimates.
Output ONLY JSON with this schema:
{
  "items": [
    {
      "name": string,
      "grams": number,
      "calories_kcal": number,
      "protein_g": number,
      "carbs_g": number,
      "fat_g": number,
      "fiber_g": number
    }
  ],
  "explanation": string
}
Use reasonable typical values for home-cooked/generic foods."""


def _sum_totals(items: list[PerFoodNutrients]) -> NutritionTotals:
    t = NutritionTotals()
    for it in items:
        t.calories_kcal += it.calories_kcal
        t.protein_g += it.protein_g
        t.carbs_g += it.carbs_g
        t.fat_g += it.fat_g
        t.fiber_g += it.fiber_g
    t.calories_kcal = round(t.calories_kcal, 1)
    t.protein_g = round(t.protein_g, 2)
    t.carbs_g = round(t.carbs_g, 2)
    t.fat_g = round(t.fat_g, 2)
    t.fiber_g = round(t.fiber_g, 2)
    return t


def run_nutrition_rag(
    foods: list[FoodItem],
    rag_enabled: bool = True,
    llm_only_compare: bool = False,
    text_model_name: str | None = None,
    temperature: float = 0.2,
    normalize_names_for_retrieval: bool = False,
) -> NutritionAgentOutput:
    """Compute macros from USDA-backed retrieval + math; optional LLM explanation."""
    items: list[PerFoodNutrients] = []
    for line in foods:
        query_name = line.name.lower().strip() if normalize_names_for_retrieval else line.name
        fid, desc, per_100g, cite, src = resolve_food(query_name, prefer_rag=rag_enabled)
        scaled = scale_nutrients(per_100g, line.estimated_grams) if per_100g else {
            "calories_kcal": 0.0,
            "protein_g": 0.0,
            "carbs_g": 0.0,
            "fat_g": 0.0,
            "fiber_g": 0.0,
        }
        if not per_100g:
            cite = f"No USDA match for '{line.name}'. Try renaming (e.g., 'Chicken breast, cooked, roasted')."

        items.append(
            PerFoodNutrients(
                name=line.name,
                grams=line.estimated_grams,
                fdc_id=fid,
                food_description=desc,
                calories_kcal=scaled["calories_kcal"],
                protein_g=scaled["protein_g"],
                carbs_g=scaled["carbs_g"],
                fat_g=scaled["fat_g"],
                fiber_g=scaled["fiber_g"],
                per_100g_calories_kcal=per_100g.get("calories_kcal") if per_100g else None,
                per_100g_protein_g=per_100g.get("protein_g") if per_100g else None,
                per_100g_carbs_g=per_100g.get("carbs_g") if per_100g else None,
                per_100g_fat_g=per_100g.get("fat_g") if per_100g else None,
                per_100g_fiber_g=per_100g.get("fiber_g") if per_100g else None,
                citation_snippet=f"[{src}] {cite[:1200]}",
            )
        )

    totals = _sum_totals(items)
    evidence = json.dumps(
        [
            {
                "name": i.name,
                "grams": i.grams,
                "fdc_id": i.fdc_id,
                "kcal": i.calories_kcal,
                "protein": i.protein_g,
                "carbs": i.carbs_g,
                "fat": i.fat_g,
                "fiber": i.fiber_g,
            }
            for i in items
        ],
        indent=2,
    )
    try:
        expl_raw = chat_json(
            SYSTEM_EXPLAIN,
            f"Computed totals: {totals.model_dump_json()}\nPer-item:\n{evidence}",
            temperature=temperature,
            model=text_model_name or text_model(),
        )
        explanation = str(expl_raw.get("explanation") or "")
    except Exception as e:
        explanation = f"(Explanation unavailable: {e})"

    out = NutritionAgentOutput(
        items=items,
        totals=totals,
        explanation=explanation,
        rag_enabled=rag_enabled,
    )

    if llm_only_compare:
        # Second pass: rough LLM-only estimate for comparison
        try:
            foods_lines = "\n".join(f"- {f.name}: {f.estimated_grams} g" for f in foods)
            lo = chat_json(
                SYSTEM_LLM_ONLY,
                f"Foods:\n{foods_lines}",
                temperature=0.4,
                model=text_model_name or text_model(),
            )
            out.explanation += "\n\n--- LLM-only comparison (not USDA-grounded) ---\n"
            out.explanation += json.dumps(lo, indent=2)
        except Exception:
            pass

    return out


def run_nutrition_llm_only(
    foods: list[FoodItem],
    text_model_name: str | None = None,
) -> NutritionAgentOutput:
    """Force LLM-only path (no RAG) for ablation — less reliable."""
    foods_lines = "\n".join(f"- {f.name}: {f.estimated_grams} g" for f in foods)
    raw = chat_json(
        SYSTEM_LLM_ONLY,
        f"Foods:\n{foods_lines}",
        temperature=0.4,
        model=text_model_name or text_model(),
    )
    items: list[PerFoodNutrients] = []
    for it in raw.get("items") or []:
        items.append(
            PerFoodNutrients(
                name=str(it.get("name", "")),
                grams=float(it.get("grams", 0)),
                fdc_id=None,
                food_description="LLM estimate",
                calories_kcal=float(it.get("calories_kcal", 0)),
                protein_g=float(it.get("protein_g", 0)),
                carbs_g=float(it.get("carbs_g", 0)),
                fat_g=float(it.get("fat_g", 0)),
                fiber_g=float(it.get("fiber_g", 0)),
                citation_snippet="LLM-only (no USDA)",
            )
        )
    totals = _sum_totals(items)
    return NutritionAgentOutput(
        items=items,
        totals=totals,
        explanation=str(raw.get("explanation") or ""),
        rag_enabled=False,
    )
