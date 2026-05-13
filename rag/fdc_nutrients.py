"""Map USDA FoodData Central nutrient IDs to kcal and macros per 100 g."""

from __future__ import annotations

from typing import Any

# Standard FDC nutrient IDs (see FoodData Central nutrient table)
NUTRIENT_ENERGY_KCAL = 1008
NUTRIENT_PROTEIN = 1003
NUTRIENT_CARBS = 1005
NUTRIENT_FAT = 1004
NUTRIENT_FIBER = 1079


def _find_amount(food_nutrients: list[dict[str, Any]], nutrient_id: int) -> float | None:
    for fn in food_nutrients:
        nutrient = fn.get("nutrient") or {}
        nid = nutrient.get("id") or fn.get("nutrientId")
        if nid == nutrient_id:
            amt = fn.get("amount")
            if amt is not None:
                return float(amt)
    return None


def _find_energy_kcal(food_nutrients: list[dict[str, Any]]) -> float | None:
    """Energy can appear under multiple nutrient IDs depending on data type."""
    for nid in (NUTRIENT_ENERGY_KCAL, 208, 957, 958):
        v = _find_amount(food_nutrients, nid)
        if v is not None:
            return v
    for fn in food_nutrients:
        nutrient = fn.get("nutrient") or {}
        name = (nutrient.get("name") or "").lower()
        if "energy" in name and "kj" not in name:
            amt = fn.get("amount")
            if amt is not None:
                return float(amt)
    return None


def extract_per_100g(food_json: dict[str, Any]) -> dict[str, float | None]:
    """Extract per-100g values from /food/{fdcId} JSON response."""
    nutrients = food_json.get("foodNutrients") or []
    cal = _find_energy_kcal(nutrients)
    return {
        "calories_kcal": cal,
        "protein_g": _find_amount(nutrients, NUTRIENT_PROTEIN),
        "carbs_g": _find_amount(nutrients, NUTRIENT_CARBS),
        "fat_g": _find_amount(nutrients, NUTRIENT_FAT),
        "fiber_g": _find_amount(nutrients, NUTRIENT_FIBER),
    }


def format_usda_chunk_text(description: str, per_100g: dict[str, float | None], fdc_id: int) -> str:
    """Human-readable chunk for embedding and LLM context."""
    lines = [
        f"USDA FoodData Central ID: {fdc_id}",
        f"Food: {description}",
        "Nutrients per 100 g edible portion:",
    ]
    labels = {
        "calories_kcal": "Energy (kcal)",
        "protein_g": "Protein (g)",
        "carbs_g": "Carbohydrate (g)",
        "fat_g": "Total lipid / fat (g)",
        "fiber_g": "Fiber, total dietary (g)",
    }
    for key, label in labels.items():
        v = per_100g.get(key)
        if v is not None:
            lines.append(f"  {label}: {v:.2f}")
        else:
            lines.append(f"  {label}: not available")
    return "\n".join(lines)
