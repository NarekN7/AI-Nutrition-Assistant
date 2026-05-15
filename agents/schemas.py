"""Shared Pydantic models for agent inputs/outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FoodItem(BaseModel):
    """Single food line used across agents and UI."""

    name: str = Field(..., description="Food name (common English)")
    estimated_grams: float = Field(..., ge=0, description="Portion size in grams")


class VisionFoodLine(BaseModel):
    """One detected food from Agent 1."""

    name: str
    estimated_grams: float = Field(..., ge=0)
    confidence: float = Field(..., ge=0, le=1)
    reasoning: str = ""


class VisionAgentOutput(BaseModel):
    """Structured JSON from the vision agent."""

    foods: list[VisionFoodLine] = Field(default_factory=list)
    assumptions: list[str] = Field(
        default_factory=list,
        description="Visible context, e.g. plate size, cooking method",
    )
    notes: str = ""
    user_total_meal_grams: float | None = Field(
        default=None,
        description="Optional user anchor: all line grams scaled to this meal total",
    )
    grams_sum_before_anchor: float | None = None
    grams_sum_after_anchor: float | None = None
    portion_anchor_applied: bool = False


class PerFoodNutrients(BaseModel):
    """Scaled nutrients for one food line."""

    name: str
    grams: float
    fdc_id: int | None = None
    food_description: str = ""
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    per_100g_calories_kcal: float | None = None
    per_100g_protein_g: float | None = None
    per_100g_carbs_g: float | None = None
    per_100g_fat_g: float | None = None
    per_100g_fiber_g: float | None = None
    citation_snippet: str = ""


class NutritionTotals(BaseModel):
    calories_kcal: float = 0.0
    protein_g: float = 0.0
    carbs_g: float = 0.0
    fat_g: float = 0.0
    fiber_g: float = 0.0


class NutritionAgentOutput(BaseModel):
    """Agent 2 output: per-item rows + totals + LLM narrative."""

    items: list[PerFoodNutrients] = Field(default_factory=list)
    totals: NutritionTotals = Field(default_factory=NutritionTotals)
    explanation: str = ""
    rag_enabled: bool = True


class CoachSuggestion(BaseModel):
    text: str
    principle: str = Field(
        default="",
        description="Which retrieved guideline or pattern this follows",
    )


class CoachAgentOutput(BaseModel):
    suggestions: list[CoachSuggestion] = Field(default_factory=list)
    retrieved_excerpts: list[str] = Field(default_factory=list)
    narrative: str = ""


class UserGoal(BaseModel):
    """Optional goal for Agent 3."""

    text: str = ""
    calorie_target_kcal: float | None = None
    focus: Literal["balanced", "high_protein", "more_fiber", "lower_fat"] = "balanced"
