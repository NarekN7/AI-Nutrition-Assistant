"""Agent 3: diet-guidance RAG + suggestion LLM."""

from __future__ import annotations

import json

from agents.llm_client import chat_json, text_model
from agents.schemas import CoachAgentOutput, CoachSuggestion, NutritionTotals, UserGoal
from rag.chroma_store import query_diet


SYSTEM_COACH = """You are a supportive meal coach. Use ONLY the provided guideline excerpts and the meal summary to suggest improvements.
Output ONLY valid JSON:
{
  "suggestions": [ {"text": string, "principle": string} ],
  "narrative": string
}
Each suggestion must cite which guideline idea it follows in "principle" (short phrase).
Do not diagnose disease. Keep suggestions practical for home cooking."""


def run_coach_agent(
    foods_summary: str,
    totals: NutritionTotals,
    goal: UserGoal | None = None,
    model: str | None = None,
    temperature: float = 0.35,
) -> CoachAgentOutput:
    """Retrieve diet chunks and generate grounded suggestions."""
    q_parts = [foods_summary, f"Totals kcal {totals.calories_kcal}, protein {totals.protein_g}g, carbs {totals.carbs_g}g, fat {totals.fat_g}g, fiber {totals.fiber_g}g"]
    if goal and goal.text:
        q_parts.append(goal.text)
    if goal and goal.focus:
        q_parts.append(f"Focus: {goal.focus}")
    query = " ".join(q_parts)

    excerpts: list[str] = []
    try:
        res = query_diet(query, n_results=8)
        docs = (res.get("documents") or [[]])[0]
        excerpts = [d for d in docs if d]
    except Exception:
        excerpts = []

    excerpts_text = "\n---\n".join(excerpts[:12]) if excerpts else "(No diet chunks retrieved; build knowledge base with scripts/build_knowledge.py)"

    goal_blob = ""
    if goal:
        goal_blob = json.dumps(goal.model_dump(), indent=2)

    user_msg = f"""Meal summary:
{foods_summary}

Computed totals (from USDA-scaled estimates):
{totals.model_dump_json()}

User goal (optional):
{goal_blob}

Guideline excerpts:
{excerpts_text}
"""

    raw = chat_json(
        SYSTEM_COACH,
        user_msg,
        temperature=temperature,
        model=model or text_model(),
    )
    sug_raw = raw.get("suggestions") or []
    suggestions: list[CoachSuggestion] = []
    for s in sug_raw:
        suggestions.append(
            CoachSuggestion(
                text=str(s.get("text", "")),
                principle=str(s.get("principle", "")),
            )
        )
    return CoachAgentOutput(
        suggestions=suggestions,
        retrieved_excerpts=excerpts[:8],
        narrative=str(raw.get("narrative") or ""),
    )
