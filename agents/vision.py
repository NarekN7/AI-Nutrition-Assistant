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
    model: str | None = None,
    temperature: float = 0.2,
) -> VisionAgentOutput:
    """Run multimodal model on raw image bytes."""
    data = image_bytes
    processed, mime = preprocess_image(data)
    user = (
        "Task: Identify all foods in the photo and estimate grams per food line.\n"
        "Return ONLY JSON matching the schema from the system message.\n"
        "If you see multiple identical items, COUNT them and set grams to (grams per item × count).\n"
        "If foods are mixed (e.g., salad, stew, sandwich), still list main components you can see, "
        "and capture uncertainty in assumptions.\n"
        "Keep each item's reasoning to 1–2 short sentences based on visible cues."
    )
    if meal_context.strip():
        user += f"\nContext from user: {meal_context.strip()}"

    raw = chat_vision_json(
        SYSTEM_PROMPT,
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
    return VisionAgentOutput(
        foods=foods,
        assumptions=list(raw.get("assumptions") or []),
        notes=str(raw.get("notes") or ""),
    )
