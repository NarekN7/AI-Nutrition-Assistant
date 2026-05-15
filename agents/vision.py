"""Agent 1: image → foods + estimated grams (vision LLM)."""

from __future__ import annotations

from io import BytesIO

from PIL import Image

from agents.llm_client import chat_vision_json, vision_model
from agents.schemas import VisionAgentOutput, VisionFoodLine


SYSTEM_PROMPT = """You are a nutrition vision assistant for meal photos.

Goal: identify distinct foods in the image and estimate portion sizes (grams) accurately and conservatively.

IMPORTANT: Do your detailed reasoning internally. In the output, include only a brief, non-sensitive rationale
based on visible cues (1–2 short sentences per item). Do NOT reveal step-by-step hidden reasoning.

Output ONLY valid JSON matching this schema (no markdown, no extra keys, no trailing commas):
{
  "foods": [
    {"name": string, "estimated_grams": number, "confidence": number 0-1, "reasoning": string}
  ],
  "assumptions": [string],
  "notes": string
}

How to work (internal checklist):
- Parse the scene: plate/bowl/cup size, number of servings, and whether foods are mixed/stacked/occluded.
- Camera distance changes apparent size but not true mass: a close-up makes items look larger; a wide shot makes them look smaller.
  Use visible cues (plate diameter, utensil size, known item size) rather than filling the frame.
- Identify foods at a practical granularity: e.g., "white rice, cooked" not "starch"; "chicken breast, grilled" if visible.
- COUNTING RULE (important): if multiple identical units are visible (e.g., 2 bananas, 3 wings, 10 fries),
  you MUST count them and estimate grams as (grams_per_unit × count). The reported estimated_grams for that line
  must reflect the TOTAL across all units you counted.
- Portion estimation: use common serving references (handful/cup/egg size/typical restaurant portion) and choose conservative grams.
- If uncertain, reduce confidence and record assumptions; prefer "unknown sauce" notes instead of inventing ingredients.
- Sanity check: totals should be plausible for the visible plate/container.

Rules:
- Use common English food names; avoid brands unless clearly visible and helpful.
- estimated_grams must be a non-negative number. Use 0 only if you truly cannot estimate.
- Merge duplicates only if clearly identical; when you merge, the estimated_grams must be the TOTAL for all units.
- When you count multiples, include the count in the short reasoning (e.g., "2 medium bananas (~120g each) → ~240g total").
- confidence must be between 0 and 1.
- reasoning must be short and reference visible cues (e.g., \"looks like 1 cup of rice\", \"two small pieces\", \"standard 12oz cup\").
- Put global uncertainties, occlusions, and sizing references in assumptions[] and notes.
"""

TOTAL_GRAMS_PROMPT_ADDENDUM = """
TOTAL MEAL WEIGHT (user-provided anchor):
The user states the entire visible meal weighs {total_grams:.1f} g in total (all foods combined).
- First estimate each food's **share of the meal** from the image (relative portion), not absolute mass from zoom/crop alone.
- Set estimated_grams so the **sum across all food lines is approximately {total_grams:.1f} g** (small rounding ok).
- In each item's reasoning, mention relative share when helpful (e.g., \"~40% of plate → ~120 g of {total_grams:.0f} g total\").
- If camera framing is ambiguous, note that in assumptions[] and rely on the user's total anchor.
"""


def scale_food_grams_to_target(
    foods: list[VisionFoodLine],
    target_total_grams: float,
    *,
    decimals: int = 1,
) -> tuple[list[VisionFoodLine], float]:
    """
  Scale line-item grams proportionally so they sum to ``target_total_grams``.

  Preserves relative shares from the model; fixes rounding on the last line.
  Returns (scaled_foods, sum_before_scaling).
  """
    if target_total_grams <= 0 or not foods:
        return foods, sum(max(0.0, f.estimated_grams) for f in foods)

    before = sum(max(0.0, f.estimated_grams) for f in foods)
    n = len(foods)
    suffix = f" [Anchored to user meal total {target_total_grams:.1f} g.]"

    def _append_reasoning(line: VisionFoodLine, new_grams: float) -> VisionFoodLine:
        extra = suffix
        if before > 0 and line.estimated_grams > 0:
            pct = 100.0 * line.estimated_grams / before
            extra = f" [~{pct:.0f}% of pre-anchor split → {new_grams:.1f} g; meal total {target_total_grams:.1f} g.]"
        reasoning = (line.reasoning or "").strip()
        if "Anchored to user meal total" not in reasoning and "pre-anchor split" not in reasoning:
            reasoning = (reasoning + extra).strip()
        return line.model_copy(update={"estimated_grams": new_grams, "reasoning": reasoning})

    if before <= 0:
        running = 0.0
        out: list[VisionFoodLine] = []
        for i, f in enumerate(foods):
            g = (
                round(target_total_grams - running, decimals)
                if i == n - 1
                else round(target_total_grams / n, decimals)
            )
            running += g
            out.append(_append_reasoning(f, g))
        return out, before

    factor = target_total_grams / before
    raw = [max(0.0, f.estimated_grams) * factor for f in foods]
    scale = 10**decimals
    rounded = [round(v * scale) / scale for v in raw]
    diff = round(target_total_grams - sum(rounded), decimals)
    if abs(diff) >= 10 ** (-decimals) and rounded:
        rounded[-1] = round(rounded[-1] + diff, decimals)

    out = [_append_reasoning(f, g) for f, g in zip(foods, rounded)]
    return out, before


def preprocess_image(image_bytes: bytes, max_side: int = 1024) -> tuple[bytes, str]:
    """Resize, strip EXIF, return JPEG bytes and mime image/jpeg."""
    im = Image.open(BytesIO(image_bytes))
    im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), "image/jpeg"


def run_vision_agent(
    image_bytes: bytes,
    meal_context: str = "",
    total_meal_grams: float | None = None,
    model: str | None = None,
    temperature: float = 0.2,
) -> VisionAgentOutput:
    """Run multimodal model on raw image bytes."""
    anchor_total: float | None = None
    if total_meal_grams is not None and total_meal_grams > 0:
        anchor_total = float(total_meal_grams)

    processed, mime = preprocess_image(image_bytes)
    system = SYSTEM_PROMPT
    if anchor_total is not None:
        system += TOTAL_GRAMS_PROMPT_ADDENDUM.format(total_grams=anchor_total)

    user = (
        "Task: Identify all foods in the photo and estimate grams per food line.\n"
        "Return ONLY JSON matching the schema from the system message.\n"
        "If you see multiple identical items, COUNT them and set grams to (grams per item × count).\n"
        "If foods are mixed (e.g., salad, stew, sandwich), still list main components you can see, "
        "and capture uncertainty in assumptions.\n"
        "Keep each item's reasoning to 1–2 short sentences based on visible cues.\n"
        "Remember: camera zoom changes how large food looks, not necessarily how heavy it is."
    )
    if meal_context.strip():
        user += f"\nContext from user: {meal_context.strip()}"
    if anchor_total is not None:
        user += (
            f"\nUser-provided total meal weight: {anchor_total:.1f} g for everything visible in the photo combined. "
            f"Your estimated_grams values should sum to about {anchor_total:.1f} g while reflecting each item's "
            "relative share of the plate."
        )

    raw = chat_vision_json(
        system,
        user,
        processed,
        mime=mime,
        temperature=temperature,
        model=model or vision_model(),
    )
    foods_raw = raw.get("foods") or []
    foods: list[VisionFoodLine] = []
    for f in foods_raw:
        try:
            foods.append(
                VisionFoodLine(
                    name=str(f.get("name", "unknown")),
                    estimated_grams=float(f.get("estimated_grams", 0)),
                    confidence=float(f.get("confidence", 0.5)),
                    reasoning=str(f.get("reasoning", "")),
                )
            )
        except (TypeError, ValueError):
            continue

    assumptions = list(raw.get("assumptions") or [])
    notes = str(raw.get("notes") or "")
    grams_before: float | None = None
    grams_after: float | None = None
    anchor_applied = False

    if anchor_total is not None and foods:
        foods, grams_before = scale_food_grams_to_target(foods, anchor_total)
        grams_after = round(sum(f.estimated_grams for f in foods), 1)
        anchor_applied = True
        assumptions.append(
            f"User anchored total meal weight to {anchor_total:.1f} g; "
            f"line grams were proportionally adjusted from model sum {grams_before:.1f} g → {grams_after:.1f} g."
        )
        if abs(grams_after - anchor_total) > 0.05:
            notes = (notes + " ").strip()
            notes += f" (Post-scale sum {grams_after:.1f} g vs anchor {anchor_total:.1f} g.)"

    return VisionAgentOutput(
        foods=foods,
        assumptions=assumptions,
        notes=notes,
        user_total_meal_grams=anchor_total,
        grams_sum_before_anchor=grams_before,
        grams_sum_after_anchor=grams_after if anchor_applied else round(sum(f.estimated_grams for f in foods), 1) or None,
        portion_anchor_applied=anchor_applied,
    )
