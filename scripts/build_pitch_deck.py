#!/usr/bin/env python3
"""
Build an editable PowerPoint deck for the AI Food Calorie Estimator / Nutrition Assistant
final project. Opens in Microsoft PowerPoint, LibreOffice Impress, or Google Slides (import).

Run:
  pip install -r presentations/requirements-deck.txt
  python scripts/build_pitch_deck.py

Output:
  presentations/FCE_Final_Project_Deck.pptx
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentations" / "FCE_Final_Project_Deck.pptx"

# --- Design tokens (RGB) ---
INK = (17, 24, 39)  # #111827
MUTED = (71, 85, 105)  # #475569
LINE = (226, 232, 240)  # #E2E8F0
SURFACE = (248, 250, 252)  # #F8FAFC
ACCENT = (15, 118, 110)  # teal #0F766E
ACCENT2 = (22, 101, 52)  # green #166534
BLUE = (30, 64, 175)


def _rgb(t: tuple[int, int, int]):
    from pptx.dml.color import RGBColor

    return RGBColor(*t)


def main() -> int:
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
    except ImportError:
        print("Install: pip install -r presentations/requirements-deck.txt", file=sys.stderr)
        return 1

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def slide():
        return prs.slides.add_slide(blank)

    def bar_left(s, rgb=ACCENT, w_in=0.12):
        sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(w_in), prs.slide_height)
        sh.fill.solid()
        sh.fill.fore_color.rgb = _rgb(rgb)
        sh.line.fill.background()

    def title(s, text: str, top_in=0.55, left_in=0.55, w_in=12.0, h_in=0.85, size_pt=36):
        box = s.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(size_pt)
        p.font.bold = True
        p.font.color.rgb = _rgb(INK)
        p.alignment = PP_ALIGN.LEFT
        return box

    def subtitle(s, text: str, top_in, left_in=0.55, w_in=11.5, size_pt=15):
        box = s.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(0.55))
        p = box.text_frame.paragraphs[0]
        p.text = text
        p.font.size = Pt(size_pt)
        p.font.color.rgb = _rgb(MUTED)
        return box

    def bullets(s, lines: list[str], top_in, left_in=0.55, w_in=11.8, size_pt=17):
        box = s.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(4.5))
        tf = box.text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.font.size = Pt(size_pt)
            p.font.color.rgb = _rgb(INK)
            p.space_after = Pt(10)
            p.level = 0
        return box

    def kicker(s, text: str, top_in=0.5, left_in=0.55):
        box = s.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(6), Inches(0.35))
        p = box.text_frame.paragraphs[0]
        p.text = text.upper()
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = _rgb(ACCENT)
        p.font.name = "Calibri"
        return box

    def flow_box(
        s,
        left_in,
        top_in,
        w_in,
        h_in,
        text: str,
        fill: tuple[int, int, int],
        font_pt=13,
        bold_title_line: bool = True,
    ):
        sh = s.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(left_in),
            Inches(top_in),
            Inches(w_in),
            Inches(h_in),
        )
        sh.fill.solid()
        sh.fill.fore_color.rgb = _rgb(fill)
        sh.line.color.rgb = _rgb(LINE)
        sh.line.width = Pt(0.5)
        tf = sh.text_frame
        tf.margin_left = Inches(0.12)
        tf.margin_top = Inches(0.1)
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        parts = text.split("\n", 1)
        p0 = tf.paragraphs[0]
        p0.text = parts[0]
        p0.font.size = Pt(font_pt + 1 if bold_title_line else font_pt)
        p0.font.bold = bold_title_line
        p0.font.color.rgb = _rgb((255, 255, 255))
        if len(parts) > 1:
            p1 = tf.add_paragraph()
            p1.text = parts[1]
            p1.font.size = Pt(font_pt - 1)
            p1.font.color.rgb = _rgb((241, 245, 249))
            p1.space_before = Pt(4)
        return sh

    def arrow_h(s, x_in, y_in, w_in):
        sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x_in), Inches(y_in), Inches(w_in), Inches(0.28))
        sh.fill.solid()
        sh.fill.fore_color.rgb = _rgb(MUTED)
        sh.line.fill.background()
        return sh

    def screenshot_placeholder(s, left_in, top_in, w_in, h_in, caption: str):
        sh = s.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(left_in),
            Inches(top_in),
            Inches(w_in),
            Inches(h_in),
        )
        sh.fill.solid()
        sh.fill.fore_color.rgb = _rgb(SURFACE)
        sh.line.color.rgb = _rgb(MUTED)
        sh.line.width = Pt(1)
        try:
            from pptx.enum.dml import MSO_LINE

            sh.line.dash_style = MSO_LINE.DASH
        except Exception:
            pass
        tf = sh.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = caption
        p.font.size = Pt(14)
        p.font.color.rgb = _rgb(MUTED)
        p.alignment = PP_ALIGN.CENTER
        return sh

    def notes(s, text: str):
        ns = s.notes_slide
        ns.notes_text_frame.text = text.strip()

    # ----- Slide 1: Title -----
    s = slide()
    bar_left(s)
    title(s, "AI Food Calorie Estimator", top_in=2.1, size_pt=40)
    subtitle(
        s,
        "Photo → foods & grams → USDA-style macros → coaching",
        2.95,
    )
    subtitle(s, "[Your name] · [Course] · [Date]", 3.55, size_pt=13)
    # Simple hero: three soft circles (editable shapes)
    for i, (x, r) in enumerate([(9.2, 1.1), (10.5, 0.75), (8.8, 0.55)]):
        c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(1.0), Inches(r), Inches(r))
        c.fill.solid()
        c.fill.fore_color.rgb = _rgb(ACCENT if i == 0 else (ACCENT2 if i == 1 else BLUE))
        c.fill.transparency = 0.55
        c.line.fill.background()
    notes(
        s,
        "Open with one line: what it is and that you will demo the live app. "
        "Replace bracketed fields on slide.",
    )

    # ----- Slide 2: Problem -----
    s = slide()
    bar_left(s, ACCENT2)
    kicker(s, "Problem", 0.48)
    title(s, "Logging a meal is still too hard", top_in=0.85, size_pt=32)
    bullets(
        s,
        [
            "Manual entry is slow and easy to abandon",
            "Portion sizes are guesswork without a scale",
            "People want a fast snapshot, not a spreadsheet",
            "Accuracy matters—but so does friction",
        ],
        top_in=1.75,
    )
    notes(
        s,
        "One idea: tracking fails because of effort and uncertainty. "
        "Do not read every bullet—pick two and expand verbally.",
    )

    # ----- Slide 3: Solution (pipeline) -----
    s = slide()
    bar_left(s)
    kicker(s, "Solution", 0.48)
    title(s, "One upload. One guided flow.", top_in=0.82, size_pt=30)
    y = 2.05
    w, h, gap = 2.05, 1.05, 0.38
    x0 = 0.55
    steps = [
        ("Upload\nphoto", ACCENT2),
        ("Detect\nfoods + g", ACCENT),
        ("USDA-style\nlookup", BLUE),
        ("Macros /\nkcal", (30, 41, 59)),
        ("Coach\nhints", ACCENT),
    ]
    xi = x0
    for i, (txt, col) in enumerate(steps):
        flow_box(s, xi, y, w, h, txt, col, font_pt=12)
        if i < len(steps) - 1:
            arrow_h(s, xi + w + 0.05, y + h / 2 - 0.12, gap + 0.05)
        xi += w + gap + 0.18
    subtitle(s, "User can edit foods/grams before macros and coaching.", 3.35, size_pt=14)
    notes(
        s,
        "Walk left to right once. Emphasize editability between vision and numbers.",
    )

    # ----- Slide 4: System overview -----
    s = slide()
    bar_left(s, BLUE)
    kicker(s, "System overview", 0.48)
    title(s, "Architecture at a glance", top_in=0.82, size_pt=30)
    # Vertical stack of editable boxes
    stack = [
        "Streamlit UI",
        "Vision agent — image → structured foods + grams",
        "Nutrition RAG — match foods to nutrient records (FDC-style index)",
        "Macro engine — scale per 100 g using your grams",
        "Coach agent — goal + totals + diet excerpts",
    ]
    y = 1.55
    for line in stack:
        flow_box(s, 0.55, y, 12.15, 0.72, line, (51, 65, 85), font_pt=12, bold_title_line=False)
        y += 0.82
    notes(
        s,
        "High level only. If asked for detail, point to repo modules: vision, nutrition_rag, coach_rag, Streamlit.",
    )

    # ----- Slide 5: App workflow -----
    s = slide()
    bar_left(s, ACCENT)
    kicker(s, "In-app workflow", 0.48)
    title(s, "Four steps users actually follow", top_in=0.82, size_pt=30)
    y = 2.0
    w, h, gap = 2.65, 1.15, 0.35
    x0 = 0.75
    labels = [
        "Photo",
        "Foods & grams",
        "Macros",
        "Coach",
    ]
    cols = [ACCENT2, (190, 24, 93), BLUE, ACCENT]
    xi = x0
    for lab, col in zip(labels, cols):
        flow_box(s, xi, y, w, h, lab + "\nTap to switch anytime", col, font_pt=12)
        if lab != labels[-1]:
            arrow_h(s, xi + w + 0.06, y + h / 2 - 0.12, gap)
        xi += w + gap + 0.2
    subtitle(s, "Session state keeps edits when jumping between steps.", 3.45, size_pt=14)
    notes(s, "Mirror the live UI. Then say: I will show this in the demo.")

    # ----- Slide 6: Methods & stack -----
    s = slide()
    bar_left(s)
    kicker(s, "Methods", 0.48)
    title(s, "Models & stack (high level)", top_in=0.82, size_pt=28)
    left = (
        "Vision\n"
        "• Multimodal model (local HF)\n"
        "• Outputs food lines + estimated grams\n\n"
        "Nutrition\n"
        "• Retrieval over embedded FDC-style records\n"
        "• Gram-based scaling to meal totals"
    )
    right = (
        "Coach\n"
        "• RAG over diet guideline chunks\n"
        "• Structured suggestions + narrative\n\n"
        "Product\n"
        "• Python · Streamlit · Chroma · local inference"
    )
    b1 = s.shapes.add_textbox(Inches(0.55), Inches(1.55), Inches(5.9), Inches(5.0))
    b1.text_frame.word_wrap = True
    p = b1.text_frame.paragraphs[0]
    p.text = left
    p.font.size = Pt(15)
    p.font.color.rgb = _rgb(INK)
    b2 = s.shapes.add_textbox(Inches(6.75), Inches(1.55), Inches(5.9), Inches(5.0))
    p2 = b2.text_frame.paragraphs[0]
    p2.text = right
    p2.font.size = Pt(15)
    p2.font.color.rgb = _rgb(INK)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.45), Inches(1.45), Inches(0.02), Inches(4.8))
    ln.fill.solid()
    ln.fill.fore_color.rgb = _rgb(LINE)
    ln.line.fill.background()
    notes(s, "Avoid deep hyperparameters. Offer appendix or README if pressed.")

    # ----- Slide 7: UI (placeholders) -----
    s = slide()
    bar_left(s, ACCENT2)
    kicker(s, "User interface", 0.48)
    title(s, "Replace gray frames with your screenshots", top_in=0.82, size_pt=28)
    screenshot_placeholder(
        s,
        0.55,
        1.45,
        6.0,
        2.35,
        "[Screenshot]\nPhoto — upload + optional context",
    )
    screenshot_placeholder(
        s,
        6.85,
        1.45,
        5.85,
        2.35,
        "[Screenshot]\nFoods & grams — editor",
    )
    screenshot_placeholder(
        s,
        0.55,
        4.0,
        6.0,
        2.35,
        "[Screenshot]\nMacros — totals + table",
    )
    screenshot_placeholder(
        s,
        6.85,
        4.0,
        5.85,
        2.35,
        "[Screenshot]\nCoach — suggestions",
    )
    notes(
        s,
        "In PowerPoint: Insert → Pictures on top of these frames, or delete frame and paste. "
        "Keep 16:9 crop consistent.",
    )

    # ----- Slide 8: Use cases -----
    s = slide()
    bar_left(s, BLUE)
    kicker(s, "Use cases", 0.48)
    title(s, "Who benefits", top_in=0.82, size_pt=30)
    cards = [
        ("Fitness tracking", "Post-workout meal check-in"),
        ("Students", "Dining hall / takeout awareness"),
        ("Meal prep", "Batch items + gram edits"),
        ("Coaching", "Goal text + macro-aware tips"),
        ("Education", "Link nutrients to real foods"),
        ("Exploration", "Try what-if portion edits"),
    ]
    cx, cy = 0.55, 1.5
    cw, ch, gx, gy = 3.85, 1.35, 0.45, 0.38
    for i, (t1, t2) in enumerate(cards):
        r, cdiv = divmod(i, 3)
        x = cx + cdiv * (cw + gx)
        y = cy + r * (ch + gy)
        flow_box(s, x, y, cw, ch, f"{t1}\n{t2}", (71, 85, 105), font_pt=11, bold_title_line=True)
    notes(s, "Speak to 2–3 cards max; rest are backup if examiner asks.")

    # ----- Slide 9: Challenges -----
    s = slide()
    bar_left(s)
    kicker(s, "Challenges & next steps", 0.48)
    title(s, "Honest limits → credible roadmap", top_in=0.82, size_pt=28)
    bullets(
        s,
        [
            "Vision: ambiguous dishes, hidden ingredients, lighting",
            "Portions: grams are estimates without a reference object",
            "Matching: rare foods may map to closest generic FDC entry",
            "Next: confidence UI, user feedback loop, richer portion cues",
        ],
        top_in=1.55,
        size_pt=16,
    )
    notes(s, "Shows maturity. Pair each challenge with one mitigation you already have (e.g. edit table).")

    # ----- Slide 10: Live demo -----
    s = slide()
    bar_left(s, ACCENT)
    kicker(s, "Live demo", 0.48)
    title(s, "What we will show (2–3 minutes)", top_in=0.82, size_pt=30)
    bullets(
        s,
        [
            "1. Upload a clear plate photo → Analyze",
            "2. Adjust a food name or grams → Next: Macros",
            "3. Compute macros → skim totals",
            "4. Optional: Coach — short goal + Get suggestions",
        ],
        top_in=1.55,
        size_pt=17,
    )
    subtitle(s, "Backup: screenshots on slides 7 & 11 if the GPU path is unavailable.", 3.55, size_pt=13)
    notes(s, "Reorder steps to match your rehearsed path. Keep a frozen sample image ready.")

    # ----- Slide 11: Results -----
    s = slide()
    bar_left(s, ACCENT2)
    kicker(s, "Outcome", 0.48)
    title(s, "End-to-end product", top_in=0.82, size_pt=30)
    screenshot_placeholder(s, 0.55, 1.45, 12.15, 4.35, "[Screenshot]\nFull window — hero + steps + one step panel\n(show polish)")
    bullets(
        s,
        [
            "Simple flow · editable data · transparent citations where shown",
        ],
        top_in=6.05,
        size_pt=14,
    )
    notes(s, "One strong hero screenshot beats many small ones.")

    # ----- Slide 12: Conclusion -----
    s = slide()
    bar_left(s, BLUE)
    kicker(s, "Conclusion", 0.48)
    title(s, "What we delivered", top_in=0.88, size_pt=32)
    bullets(
        s,
        [
            "A working assistant from photo to coaching in one session",
            "Grounding in retrievable nutrition records—not only free text",
            "Room to grow: UX, evaluation metrics, personalization",
        ],
        top_in=1.75,
        size_pt=18,
    )
    notes(s, "Close the arc: problem → system → demo → limits → value.")

    # ----- Slide 13: Thank you -----
    s = slide()
    bar_left(s)
    title(s, "Thank you", top_in=2.85, left_in=0.55, size_pt=44)
    subtitle(s, "Questions?", 3.65, size_pt=22)
    subtitle(s, "[your.email@university.edu]", 4.35, size_pt=14)
    notes(s, "Pause. Invite questions on fairness, privacy (local), and evaluation.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
