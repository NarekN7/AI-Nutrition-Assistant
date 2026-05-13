"""Schema and helper smoke tests."""

from agents.schemas import FoodItem, NutritionTotals, VisionAgentOutput, VisionFoodLine
from rag.fdc_nutrients import extract_per_100g
from rag.usda_lookup import scale_nutrients


def test_food_item():
    f = FoodItem(name="Apple", estimated_grams=100)
    assert f.name == "Apple"


def test_scale_nutrients():
    per = {
        "calories_kcal": 50.0,
        "protein_g": 0.5,
        "carbs_g": 12.0,
        "fat_g": 0.2,
        "fiber_g": 2.0,
    }
    s = scale_nutrients(per, 200.0)
    assert s["calories_kcal"] == 100.0
    assert s["protein_g"] == 1.0


def test_extract_per_100g_minimal():
    food = {
        "foodNutrients": [
            {"nutrient": {"id": 1008, "name": "Energy"}, "amount": 52},
            {"nutrient": {"id": 1003, "name": "Protein"}, "amount": 0.3},
            {"nutrient": {"id": 1005, "name": "Carbohydrate"}, "amount": 14.0},
            {"nutrient": {"id": 1004, "name": "Total lipid (fat)"}, "amount": 0.2},
            {"nutrient": {"id": 1079, "name": "Fiber"}, "amount": 2.0},
        ]
    }
    p = extract_per_100g(food)
    assert p["calories_kcal"] == 52.0
    assert p["fiber_g"] == 2.0


def test_vision_output_roundtrip():
    v = VisionAgentOutput(
        foods=[VisionFoodLine(name="Rice", estimated_grams=150, confidence=0.7, reasoning="visible bowl")],
        assumptions=["cooked rice"],
    )
    d = v.model_dump()
    assert d["foods"][0]["name"] == "Rice"


def test_nutrition_totals():
    t = NutritionTotals(calories_kcal=400, protein_g=30, carbs_g=40, fat_g=12, fiber_g=8)
    assert t.protein_g == 30
