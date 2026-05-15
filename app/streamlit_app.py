"""Streamlit UI: three-agent food calorie estimator."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _prefer_conda_site_over_user_local() -> None:
    """
    On some machines ``~/.local/lib/python3.10/site-packages`` is placed *before* the active
    conda env on ``sys.path``. Then a user ``transformers`` can import while ``huggingface_hub``
    resolves from the env (newer 1.x), tripping ``transformers``' strict version check.

    Drop user-site entries so the conda (or venv) environment wins. Opt out with
    ``FCE_KEEP_USER_SITE=1`` if you intentionally rely on user-site packages.
    """
    if (os.environ.get("FCE_KEEP_USER_SITE") or "").strip().lower() in ("1", "true", "yes"):
        return
    try:
        import site

        usp = site.getusersitepackages()
    except Exception:
        return
    if not usp:
        return
    to_remove = [p for p in sys.path if p == usp or p.startswith(usp + os.sep)]
    for p in to_remove:
        try:
            sys.path.remove(p)
        except ValueError:
            pass


_prefer_conda_site_over_user_local()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from agents.coach_rag import run_coach_agent
from agents.nutrition_rag import run_nutrition_rag
from agents.schemas import FoodItem, NutritionTotals, UserGoal
from agents.vision import run_vision_agent


def _is_vision_model_cached(model_id: str) -> bool:
    """True if ``agents.hf_local`` already holds this vision checkpoint (lazy import for robustness)."""
    try:
        import importlib

        mod = importlib.import_module("agents.hf_local")
        fn = getattr(mod, "is_vision_model_cached", None)
        if callable(fn):
            return bool(fn(model_id or None))
    except Exception:
        pass
    return False


def os_get(key: str, default: str) -> str:
    return os.environ.get(key, default) or default


def _hf_allow_cpu() -> bool:
    return (os.environ.get("HF_ALLOW_CPU") or "").strip().lower() in ("1", "true", "yes")


def _configure_fixed_local_hf_models() -> None:
    """
    Force a fixed, local Hugging Face (transformers) setup.

    UX goal: no visible model/provider choices; the app prefers **GPU** inference
    (`cuda:0` when PyTorch sees CUDA).
    """
    os.environ["USE_HF_LOCAL"] = "1"
    os.environ["LLM_BACKEND"] = "hf"
    os.environ.pop("OPENAI_BASE_URL", None)

    vision_id = os_get("HF_VISION_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct").strip()
    text_id = os_get("HF_TEXT_MODEL_ID", vision_id).strip()
    os.environ["HF_VISION_MODEL_ID"] = vision_id
    os.environ["HF_TEXT_MODEL_ID"] = text_id

    # Qwen3-VL processor stack expects trust_remote_code for this app path.
    os.environ["HF_TRUST_REMOTE_CODE"] = "1"

    try:
        import torch
    except ImportError:
        torch = None

    cuda_ok = bool(torch and torch.cuda.is_available())
    dm = (os.environ.get("HF_DEVICE_MAP") or "").strip()
    dt = (os.environ.get("HF_TORCH_DTYPE") or "").strip().lower()

    if cuda_ok:
        # Pin to a single GPU so weights are not left on CPU by ``device_map='auto'``.
        if not dm or dm.lower() == "auto":
            os.environ["HF_DEVICE_MAP"] = "cuda:0"
        if not dt or dt == "auto":
            bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            os.environ["HF_TORCH_DTYPE"] = "bfloat16" if bf16_ok else "float16"
    else:
        os.environ["HF_DEVICE_MAP"] = "cpu"
        if not dt or dt == "auto":
            os.environ["HF_TORCH_DTYPE"] = "float32"


@st.cache_resource(show_spinner="Loading …")
def _preload_hf_models() -> None:
    """Warm-load checkpoints once per Streamlit worker so Analyze is inference-only."""
    import importlib

    mod = importlib.import_module("agents.hf_local")
    warm = getattr(mod, "warm_models", None)
    if callable(warm):
        warm()


def _init_state() -> None:
    defaults = {
        "meal_context": "",
        "user_total_meal_grams": None,
        "vision_json": None,
        "foods_rows": [],
        "nutrition_out": None,
        "nutrition_llm_only": None,
        "coach_out": None,
        "upload_name": "",
        "fce_step": "Photo",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "meal_ctx_input" not in st.session_state:
        st.session_state.meal_ctx_input = st.session_state.get("meal_context", "") or ""


def _chroma_dir_nonempty() -> bool:
    rel = os.environ.get("CHROMA_PERSIST_DIR", "data/chroma")
    base = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
    if not base.is_dir():
        return False
    return any(base.iterdir())


def _fdc_citation_suffix(fdc_id: object) -> str:
    """Markdown snippet: official FDC link or note for bundled demo IDs."""
    if fdc_id is None:
        return ""
    try:
        n = int(fdc_id)
    except (TypeError, ValueError):
        return ""
    if 991000 <= n <= 991999:
        return " *(demo seed ID — not an official USDA record; see `docs/DATA_SOURCES.md`)*"
    url = f"https://fdc.nal.usda.gov/fdc-app.html#/food-details/{n}/nutrients"
    return f" — [FoodData Central]({url})"


def _design_system_css() -> str:
    """Minimal product shell: mint hero, four gradient step buttons, shared spacing tokens. Not affiliated with MyPlate."""
    return """
<style>
    /* Inspired by public marketing patterns on https://myplate.food/ — independent implementation. */
    :root {
        --mp-ink: #111827;
        --mp-muted: #64748b;
        --mp-mint: #ecfdf5;
        --mp-mint2: #d1fae5;
        --mp-teal: #0f766e;
        --mp-blue: #1d4ed8;
        --mp-green: #166534;
        --mp-border: rgba(15, 23, 42, 0.08);
        --mp-shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
        --mp-radius-hero: 28px;
        --mp-radius-card: 22px;
    }

    /* Top chrome (Deploy / menu): default Streamlit header is opaque and can sit over the hero. */
    header[data-testid="stHeader"] {
        background: transparent !important;
        background-image: none !important;
        box-shadow: none !important;
        pointer-events: none;
    }
    header[data-testid="stHeader"] a,
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] [role="button"],
    header[data-testid="stHeader"] [data-testid="stToolbar"] {
        pointer-events: auto;
    }
    div[data-testid="stDecoration"] {
        background: transparent !important;
        background-image: none !important;
    }
    [data-testid="stToolbar"] {
        background: transparent !important;
    }
    [data-testid="stToolbar"] > div {
        background: transparent !important;
    }

    /* Single-column main: no sidebar chrome */
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
    section.main > div {
        max-width: 1040px;
        margin-left: auto !important;
        margin-right: auto !important;
    }

    div.block-container {
        padding-top: 1rem;
        padding-bottom: 2.5rem;
        max-width: 1040px;
    }

    h2 { color: var(--mp-ink) !important; font-weight: 800 !important; letter-spacing: -0.03em !important; }
    h3 { color: var(--mp-ink) !important; font-weight: 700 !important; }

    .mp-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 10px 4px 18px 4px;
        flex-wrap: wrap;
    }
    .mp-logo {
        display: flex;
        align-items: center;
        gap: 0;
    }
    .mp-logo-title { font-weight: 800; font-size: 1.05rem; color: var(--mp-ink); letter-spacing: -0.02em; }
    .mp-logo-sub { font-size: 0.78rem; color: var(--mp-muted); margin-top: 2px; }

    .mp-hero-shell {
        border-radius: var(--mp-radius-hero);
        background: radial-gradient(120% 90% at 20% 10%, var(--mp-mint2) 0%, #ffffff 55%, #fafafa 100%);
        border: 1px solid var(--mp-border);
        box-shadow: var(--mp-shadow);
        padding: clamp(18px, 3vw, 34px);
        margin-bottom: 22px;
    }

    .mp-headline {
        font-size: clamp(1.75rem, 3.8vw, 2.55rem);
        line-height: 1.12;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin: 10px 0 0 0;
        color: var(--mp-ink);
    }
    .mp-headline .mp-a { color: var(--mp-ink); }
    .mp-headline .mp-b { color: var(--mp-teal); }
    .mp-headline .mp-c { color: var(--mp-blue); }
    .mp-lede {
        margin: 16px 0 0 0;
        font-size: 1.05rem;
        line-height: 1.6;
        color: var(--mp-muted);
        max-width: 34rem;
    }
    .mp-steps-heading {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--mp-ink);
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
    }
    .mp-steps-hint {
        color: var(--mp-muted);
        font-size: 0.92rem;
        line-height: 1.45;
        margin: 0 0 16px 0;
    }

    /* Step cards = one ``st.button`` each (no overlay, no fake pills). */
    div[data-testid="column"]:has([class*="st-key-mp_card_"]) {
        display: flex;
        flex-direction: column;
    }
    [class*="st-key-mp_card_"] {
        flex: 1;
        display: flex;
        flex-direction: column;
        margin-bottom: 0;
    }
    [class*="st-key-mp_card_"] .stButton {
        flex: 1;
        width: 100% !important;
    }
    [class*="st-key-mp_card_"] .stButton > button,
    [class*="st-key-mp_card_"] .stButton button {
        flex: 1;
        width: 100% !important;
        min-height: 176px !important;
        height: 100% !important;
        border-radius: var(--mp-radius-card) !important;
        border: none !important;
        padding: 20px 18px !important;
        text-align: left !important;
        white-space: pre-line !important;
        line-height: 1.45 !important;
        font-size: 0.92rem !important;
        font-weight: 500 !important;
        color: rgba(255,255,255,0.92) !important;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.1) !important;
        transition: filter 0.15s ease, box-shadow 0.15s ease;
    }
    [class*="st-key-mp_card_"] .stButton > button::first-line,
    [class*="st-key-mp_card_"] .stButton button::first-line {
        font-size: 1.32rem !important;
        font-weight: 900 !important;
        letter-spacing: -0.02em !important;
        color: #fff !important;
    }
    [class*="st-key-mp_card_"] .stButton > button:hover,
    [class*="st-key-mp_card_"] .stButton button:hover {
        filter: brightness(1.04);
        box-shadow: 0 12px 32px rgba(15, 23, 42, 0.14) !important;
    }
    .st-key-mp_card_photo .stButton > button,
    .st-key-mp_card_photo .stButton button {
        background: linear-gradient(160deg, #166534 0%, #14532d 100%) !important;
    }
    .st-key-mp_card_foods .stButton > button,
    .st-key-mp_card_foods .stButton button {
        background: linear-gradient(160deg, #be123c 0%, #7f1d1d 100%) !important;
    }
    .st-key-mp_card_macro .stButton > button,
    .st-key-mp_card_macro .stButton button {
        background: linear-gradient(160deg, #1e40af 0%, #0f172a 100%) !important;
    }
    .st-key-mp_card_coach .stButton > button,
    .st-key-mp_card_coach .stButton button {
        background: linear-gradient(160deg, #0d9488 0%, #0f766e 100%) !important;
    }
    /* Current step: subtle ring (primary variant inside step column). */
    [class*="st-key-mp_card_"] .stButton [data-testid="stBaseButton-primary"] {
        box-shadow: inset 0 0 0 2px rgba(255,255,255,0.55), 0 10px 28px rgba(15, 23, 42, 0.12) !important;
    }

    .fce-empty {
        border: 1px dashed rgba(15, 23, 42, 0.15);
        border-radius: 16px;
        background: #fff;
        padding: 18px;
        margin: 8px 0 16px 0;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
    }
    .fce-empty-title { font-weight: 800; color: var(--mp-ink); margin: 0 0 6px 0; font-size: 1.05rem; }
    .fce-empty-body { color: var(--mp-muted); font-size: 0.95rem; margin: 0; line-height: 1.45; }

    div[data-testid="stMetricValue"] { font-size: 1.35rem !important; font-weight: 800 !important; color: var(--mp-ink) !important; }
    div[data-testid="stMetricLabel"] { font-size: 0.85rem !important; color: var(--mp-muted) !important; }

    .stButton > button {
        border-radius: 12px !important;
        font-weight: 650 !important;
    }

    div[data-testid="stExpander"] details {
        border-radius: 14px !important;
        border: 1px solid var(--mp-border) !important;
        background: #fff !important;
    }
</style>
"""


def _go_step(target: str) -> None:
    """
    Navigate to another workflow step.

    Streamlit forbids assigning ``st.session_state.fce_step`` after another widget has claimed
    that key in the same run. Navigation buttons therefore set ``fce_step_pending``; ``main()``
    applies it at the start of the next run before building step-dependent widgets.
    """
    st.session_state.fce_step_pending = target
    st.rerun()


def _render_myplate_hero_and_cards(*, step: str) -> None:
    """Hero + four gradient step buttons (single widget per card — no overlay rows)."""
    st.markdown(
        """
<div class="mp-topbar">
  <div class="mp-logo">
    <div>
      <div class="mp-logo-title">AI Food Calorie Estimator</div>
      <div class="mp-logo-sub">Local vision · USDA-grounded macros · coach</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="mp-hero-shell">
  <p class="mp-headline">
    <span class="mp-a">From a meal photo</span><span class="mp-b"> to </span><span class="mp-c">macros and coach notes.</span>
  </p>
  <p class="mp-lede">Upload, edit portions, compute nutrients, then ask for suggestions—all in one session.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="mp-steps-heading">Steps</p>'
        '<p class="mp-steps-hint">Open any step below; your edits are kept when you switch.</p>',
        unsafe_allow_html=True,
    )

    card_specs = [
        ("photo", "Photo", "Turn the image into foods and grams.", "Photo"),
        ("foods", "Foods & grams", "Fix names and portions for better matches.", "Foods & grams"),
        ("macro", "Macros", "Resolve to USDA-style totals for this meal.", "Macros"),
        ("coach", "Coach", "Suggestions from your foods, macros, and goal.", "Coach"),
    ]
    cg = st.columns(4, gap="medium")
    for i, (css, title, desc, step_name) in enumerate(card_specs):
        with cg[i]:
            with st.container(key=f"mp_card_{css}"):
                btn_type = "primary" if step == step_name else "secondary"
                if st.button(
                    f"{title}\n{desc}",
                    key=f"mpcard_step_{css}",
                    use_container_width=True,
                    type=btn_type,
                    help=f"Go to {step_name}",
                ):
                    if step != step_name:
                        _go_step(step_name)

    st.divider()


def main() -> None:
    st.set_page_config(
        page_title="AI Food Calorie Estimator",
        page_icon="🥗",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_state()
    _configure_fixed_local_hf_models()

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
    except ImportError:
        cuda_ok = False

    if not cuda_ok and not _hf_allow_cpu():
        st.error(
            "No CUDA GPU is visible to PyTorch. This app is configured for **GPU inference only**."
        )
        st.info(
            "Install a CUDA build of PyTorch that matches your driver, or set **HF_ALLOW_CPU=1** "
            "in `.env` for CPU-only debugging (slow). Check: `python -c \"import torch; print(torch.cuda.is_available())\"`."
        )
        st.stop()

    try:
        _preload_hf_models()
    except Exception as e:
        st.error("Could not load Hugging Face models at startup.")
        st.exception(e)
        st.stop()

    st.markdown(_design_system_css(), unsafe_allow_html=True)

    _steps = ("Photo", "Foods & grams", "Macros", "Coach")
    _pending = st.session_state.pop("fce_step_pending", None)
    if _pending is not None and _pending in _steps:
        st.session_state.fce_step = _pending

    step = st.session_state.get("fce_step", "Photo")
    if step not in _steps:
        step = _steps[0]
        st.session_state.fce_step = step

    _render_myplate_hero_and_cards(step=step)

    foods = [
        FoodItem(name=str(r.get("name", "")).strip(), estimated_grams=float(r.get("estimated_grams", 0)))
        for r in st.session_state.foods_rows
        if str(r.get("name", "")).strip()
    ]

    if step == "Photo":
        st.subheader("Photo")
        st.caption(
            "Upload a clear plate photo. Optional text and total weight help the vision model "
            "(especially when the camera is very close or far from the plate)."
        )
        if st.session_state.pop("show_analysis_ok", False):
            n = len(st.session_state.get("foods_rows") or [])
            st.success(
                f"Analysis complete — found **{n}** food line(s). "
                "Open **Foods & grams** to review or edit."
            )

        with st.container(border=True):
            if not st.session_state.get("photo_bytes"):
                st.markdown(
                    """
<div class="fce-empty">
  <p class="fce-empty-title">Start with a photo</p>
  <p class="fce-empty-body">Upload a JPG, PNG, or WEBP below. Optional context and total meal weight (grams) improve estimates when framing is ambiguous.</p>
</div>
""",
                    unsafe_allow_html=True,
                )

            st.text_input(
                "Optional meal context",
                placeholder="e.g., breakfast plate, home-cooked, takeout bowl",
                key="meal_ctx_input",
                help="Short phrase is enough. This is passed to the vision model as extra text.",
            )
            meal_context = (st.session_state.get("meal_ctx_input") or "").strip()
            st.session_state.meal_context = meal_context

            st.number_input(
                "Optional total meal weight (grams)",
                min_value=0.0,
                value=float(st.session_state.get("user_total_meal_grams") or 0.0),
                step=1.0,
                format="%.1f",
                key="total_meal_grams_input",
                help=(
                    "If set (> 0), the vision step asks the model for relative portions, then scales "
                    "all food lines so their grams sum to this total. Useful when zoom makes portions ambiguous."
                ),
            )
            total_meal_grams: float | None = None
            _tg = float(st.session_state.get("total_meal_grams_input") or 0.0)
            if _tg > 0:
                total_meal_grams = _tg
                st.session_state.user_total_meal_grams = _tg
            else:
                st.session_state.user_total_meal_grams = None

            up = st.file_uploader("Upload a food photo", type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                _sz = getattr(up, "size", None) or len(up.getvalue())
                sig = (up.name, _sz)
                if st.session_state.get("photo_sig") != sig:
                    st.session_state.photo_sig = sig
                    st.session_state.photo_bytes = up.getvalue()
                    st.session_state.photo_name = up.name
                    st.session_state.upload_name = up.name

            photo_bytes = st.session_state.get("photo_bytes")

            c1, c2 = st.columns([1, 1])
            with c1:
                analyze_clicked = st.button("Analyze image", type="primary", key="btn_analyze_photo")
            with c2:
                if st.button("Next: Foods & grams", disabled=not (st.session_state.get("foods_rows") or [])):
                    _go_step("Foods & grams")

            if analyze_clicked:
                if not photo_bytes:
                    st.warning("Please upload a photo first.")
                else:
                    mid = os.environ.get("HF_VISION_MODEL_ID") or ""
                    try:
                        with st.status("Analyzing photo…", expanded=True) as status:
                            if not _is_vision_model_cached(mid):
                                status.write(
                                    "First-time load for this model id can take a while "
                                    "(download + weights)."
                                )
                            out = run_vision_agent(
                                photo_bytes,
                                meal_context=meal_context,
                                total_meal_grams=total_meal_grams,
                                model=mid or None,
                                temperature=0.0,
                            )
                            st.session_state.vision_json = out.model_dump()
                            st.session_state.foods_rows = [
                                {"name": f.name, "estimated_grams": f.estimated_grams}
                                for f in out.foods
                            ]
                            if out.portion_anchor_applied and out.user_total_meal_grams:
                                status.write(
                                    f"Portions anchored to **{out.user_total_meal_grams:.1f} g** total "
                                    f"(model sum before scaling: **{out.grams_sum_before_anchor or 0:.1f} g**)."
                                )
                            if not out.foods:
                                status.update(label="Finished (no foods detected)", state="complete")
                                st.warning(
                                    "The model responded, but no foods were recognized. "
                                    "Try a clearer photo or add foods manually under **Foods & grams**."
                                )
                            else:
                                st.session_state["show_analysis_ok"] = True
                                status.update(label="Analysis complete", state="complete")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not analyze the photo: {e}")

            if st.session_state.foods_rows:
                _sum_g = sum(float(r.get("estimated_grams") or 0) for r in st.session_state.foods_rows)
                st.markdown(
                    f"**Foods from your photo** — line grams sum to **{_sum_g:.1f} g** "
                    "(edit under **Foods & grams** if needed)"
                )
                vj = st.session_state.get("vision_json") or {}
                if vj.get("portion_anchor_applied") and vj.get("user_total_meal_grams"):
                    st.caption(
                        f"Scaled to your total anchor of {vj['user_total_meal_grams']:.1f} g "
                        f"(vision estimate before anchor: {vj.get('grams_sum_before_anchor', '—')} g)."
                    )
                st.dataframe(
                    st.session_state.foods_rows,
                    use_container_width=True,
                    hide_index=True,
                )

            if st.session_state.vision_json:
                with st.expander("What the model noticed (details)"):
                    st.json(st.session_state.vision_json)

    if step == "Foods & grams":
        st.subheader("Foods & grams")
        st.caption("Better food names improve USDA matches. Grams drive the macro math.")

        with st.container(border=True):
            if not st.session_state.foods_rows:
                st.markdown(
                    """
<div class="fce-empty">
  <p class="fce-empty-title">No foods yet</p>
  <p class="fce-empty-body">Analyze a photo, or start from examples / a blank row. You can always come back
  to fix names and weights before computing macros.</p>
</div>
""",
                    unsafe_allow_html=True,
                )
                ec1, ec2, ec3 = st.columns(3)
                with ec1:
                    if st.button("Go to Photo", use_container_width=True):
                        _go_step("Photo")
                with ec2:
                    if st.button("Example foods", use_container_width=True):
                        st.session_state.foods_rows = [
                            {"name": "Apple, raw", "estimated_grams": 180},
                            {"name": "Chicken breast, roasted", "estimated_grams": 150},
                        ]
                        st.rerun()
                with ec3:
                    if st.button("Add blank row", use_container_width=True):
                        st.session_state.foods_rows.append({"name": "Food name", "estimated_grams": 100.0})
                        st.rerun()
            else:
                vj = st.session_state.vision_json
                if isinstance(vj, dict) and vj.get("foods"):
                    with st.expander("Vision details (confidence & reasoning)", expanded=False):
                        for vf in vj.get("foods") or []:
                            if not isinstance(vf, dict):
                                continue
                            nm = vf.get("name", "")
                            st.markdown(
                                f"**{nm}** — {vf.get('estimated_grams', '')} g — "
                                f"confidence `{vf.get('confidence', '')}`"
                            )
                            if vf.get("reasoning"):
                                st.caption(str(vf.get("reasoning")))
                        if vj.get("assumptions"):
                            st.markdown("**Assumptions**")
                            for a in vj.get("assumptions") or []:
                                st.markdown(f"- {a}")

                if st.button("Add another row (template)"):
                    st.session_state.foods_rows.append({"name": "Food name", "estimated_grams": 100.0})
                    st.rerun()

                edited = st.data_editor(
                    st.session_state.foods_rows,
                    num_rows="dynamic",
                    column_config={
                        "name": st.column_config.TextColumn("Food name", width="large"),
                        "estimated_grams": st.column_config.NumberColumn("Grams", min_value=0.0, format="%.1f"),
                    },
                    key="food_editor",
                )
                st.session_state.foods_rows = edited

                fc1, fc2 = st.columns(2)
                with fc1:
                    if st.button("Back: Photo", use_container_width=True):
                        _go_step("Photo")
                with fc2:
                    if st.button("Next: Macros", type="primary", use_container_width=True, disabled=len(foods) == 0):
                        _go_step("Macros")

    if step == "Macros":
        st.subheader("Macros")
        st.caption("Resolves each line to USDA-backed nutrients and scales by grams.")

        if len(foods) == 0:
            st.markdown(
                """
<div class="fce-empty">
  <p class="fce-empty-title">Add at least one food line</p>
  <p class="fce-empty-body">Macros need a food name and grams. Go back to Foods & grams, or analyze a photo first.</p>
</div>
""",
                unsafe_allow_html=True,
            )
            if st.button("Go to Foods & grams"):
                _go_step("Foods & grams")
        else:
            with st.container(border=True):
                mc1, mc2 = st.columns([2, 1])
                with mc1:
                    if st.button("Compute macros", type="primary", key="btn_compute_macros"):
                        with st.spinner("Resolving foods and scaling nutrients…"):
                            try:
                                out = run_nutrition_rag(
                                    foods,
                                    rag_enabled=True,
                                    llm_only_compare=False,
                                    text_model_name=os.environ.get("HF_TEXT_MODEL_ID"),
                                    temperature=0.0,
                                    normalize_names_for_retrieval=True,
                                )
                                st.session_state.nutrition_out = out.model_dump()
                                st.session_state.nutrition_llm_only = None
                            except Exception as e:
                                st.error(f"Nutrition agent failed: {e}")
                with mc2:
                    if st.button("Back: Foods", use_container_width=True):
                        _go_step("Foods & grams")

                nout = st.session_state.nutrition_out
                if not nout:
                    st.info("When you are ready, press **Compute macros** to generate totals and citations.")
                else:
                    totals = nout.get("totals") or {}
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Calories (kcal)", f"{totals.get('calories_kcal', 0):.0f}")
                    c2.metric("Protein (g)", f"{totals.get('protein_g', 0):.1f}")
                    c3.metric("Carbs (g)", f"{totals.get('carbs_g', 0):.1f}")
                    c4.metric("Fat (g)", f"{totals.get('fat_g', 0):.1f}")
                    c5.metric("Fiber (g)", f"{totals.get('fiber_g', 0):.1f}")

                    if nout.get("explanation"):
                        st.markdown(nout.get("explanation") or "")

                    st.markdown("##### Per item")
                    st.dataframe(
                        [
                            {
                                "Food": i.get("name"),
                                "g": i.get("grams"),
                                "kcal": i.get("calories_kcal"),
                                "P": i.get("protein_g"),
                                "C": i.get("carbs_g"),
                                "F": i.get("fat_g"),
                                "Fb": i.get("fiber_g"),
                                "FDC": i.get("fdc_id"),
                            }
                            for i in nout.get("items") or []
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                    with st.expander("Citations / evidence snippets"):
                        for i in nout.get("items") or []:
                            fid = i.get("fdc_id")
                            suffix = _fdc_citation_suffix(fid)
                            st.markdown(f"**{i.get('name')}** — {i.get('food_description')}{suffix}")
                            st.text(i.get("citation_snippet", "")[:2000])

                    if st.button("Next: Coach", type="primary", key="btn_next_coach"):
                        _go_step("Coach")

    if step == "Coach":
        st.subheader("Coach")
        st.caption("Practical suggestions grounded in your foods, macros, and stated goal.")

        if not st.session_state.nutrition_out:
            st.markdown(
                """
<div class="fce-empty">
  <p class="fce-empty-title">Compute macros first</p>
  <p class="fce-empty-body">The coach uses your macro totals and food list. Run **Macros**, then return here.</p>
</div>
""",
                unsafe_allow_html=True,
            )
            if st.button("Go to Macros"):
                _go_step("Macros")
        else:
            with st.container(border=True):
                st.text_area(
                    "Goal / preferences",
                    placeholder="e.g., more fiber, lighter dinner, ~600 kcal lunch",
                    key="coach_goal_text",
                )
                focus = st.selectbox(
                    "Focus",
                    options=["balanced", "high_protein", "more_fiber", "lower_fat"],
                    format_func=lambda x: x.replace("_", " ").title(),
                )
                calorie_target = st.number_input("Optional calorie target (kcal)", min_value=0.0, value=0.0)

                ch1, ch2 = st.columns([2, 1])
                with ch1:
                    get_coach = st.button("Get suggestions", type="primary", key="btn_coach")
                with ch2:
                    if st.button("Back: Macros", use_container_width=True):
                        _go_step("Macros")

                if get_coach:
                    with st.spinner("Retrieving diet guidance…"):
                        try:
                            nout = st.session_state.nutrition_out
                            totals = nout.get("totals") or {}
                            goal_text_val = (st.session_state.get("coach_goal_text") or "").strip()

                            ug = UserGoal(
                                text=goal_text_val,
                                calorie_target_kcal=calorie_target if calorie_target > 0 else None,
                                focus=focus,  # type: ignore[arg-type]
                            )
                            summary = json.dumps(st.session_state.foods_rows, indent=2)
                            coach = run_coach_agent(
                                summary,
                                NutritionTotals(**totals),
                                goal=ug,
                                model=os.environ.get("HF_TEXT_MODEL_ID"),
                                temperature=0.0,
                            )
                            st.session_state.coach_out = coach.model_dump()
                        except Exception as e:
                            st.error(f"Coach agent failed: {e}")

                if st.session_state.coach_out:
                    co = st.session_state.coach_out
                    if co.get("narrative"):
                        st.markdown(co.get("narrative") or "")
                    for s in co.get("suggestions") or []:
                        st.markdown(f"- **{s.get('principle', '')}** — {s.get('text', '')}")
                    with st.expander("Retrieved guideline excerpts"):
                        for ex in co.get("retrieved_excerpts") or []:
                            st.markdown(ex[:4000])

    st.divider()
    st.markdown(
        "**Disclaimer:** This application provides educational estimates only. Portion sizes from photos "
        "are uncertain. USDA FoodData Central values are approximate for generic foods. Not medical advice."
    )


if __name__ == "__main__":
    main()
