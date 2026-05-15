# AI Food Calorie Estimator

A three-agent Streamlit app: **photo → foods & grams → USDA-grounded macros → coaching suggestions**.

**Repository:** [github.com/NarekN7/AI-Nutrition-Assistant](https://github.com/NarekN7/AI-Nutrition-Assistant)

## Quick start

```bash
git clone https://github.com/NarekN7/AI-Nutrition-Assistant.git
cd AI-Nutrition-Assistant

python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

python scripts/build_knowledge.py --offline   # Chroma index (no FDC API key)
streamlit run app/streamlit_app.py            # http://localhost:8501
```

**GPU:** CUDA recommended. For slow CPU-only smoke tests, set `HF_ALLOW_CPU=1` in `.env`.

**Conda (optional):** `conda env create -f environment.yml && conda activate fce`

## Repository structure

```
app/              Streamlit UI (streamlit_app.py)
agents/           Vision, nutrition RAG, coach RAG
rag/              Chroma, FDC lookup, embeddings
scripts/          build_knowledge.py, utilities
data/
  fdc_seed/       Offline USDA-style demo foods
  diet_sources/   Diet guidance markdown for coach RAG
tests/            pytest suite
docs/             DATA_SOURCES.md (citations)
presentations/    Optional final-project .pptx deck
```

## Architecture

```
Photo (+ optional text & total meal grams)
    → Vision agent (Qwen3-VL, local HF)
    → Foods & grams (editable table)
    → Nutrition agent (Chroma usda_foods RAG + scaling)
    → Coach agent (Chroma diet_guidance RAG)
```

Embeddings for RAG: `sentence-transformers/all-MiniLM-L6-v2` (see `rag/embeddings.py`).

## Features

- **Photo:** Upload image; optional **meal context** and **total meal weight (g)** so line grams can sum to your anchor.
- **Foods & grams:** Edit detected foods and portions.
- **Macros:** Calories, protein, carbs, fat, fiber from retrieved per-100 g data.
- **Coach:** Suggestions grounded in diet-guideline chunks.

Default runtime: **local Hugging Face** (`transformers`), not a separate API server. Configure models in `.env` (`HF_VISION_MODEL_ID`, `HF_TEXT_MODEL_ID`).

## Methods (high level) + why we chose them

### Agent 1 — Vision (image → foods + grams)

- **Method:** Multimodal VLM → JSON (foods, grams, confidence, reasoning). Optional **total meal weight**: model estimates **relative shares**, then `scale_food_grams_to_target` in `agents/vision.py` scales lines to match the user’s total exactly.
- **Why:** Reduces manual logging. The gram anchor addresses **camera zoom vs true weight** (close-up vs wide shots).

### Agent 2 — Nutrition (USDA RAG + math)

- **Method:** Retrieve per-100 g nutrients from Chroma (`usda_foods`), scale by grams, optional short LLM explanation.
- **Why:** Macros stay **auditable** (database + arithmetic, not free-form guessing).

### Agent 3 — Coach (diet RAG)

- **Method:** Retrieve chunks from `diet_guidance`, generate suggestions from excerpts + meal summary.
- **Why:** Language advice should cite **retrieved** guidance, not invented rules.

## Requirements

- **Python 3.11+**
- **NVIDIA GPU + CUDA** (recommended) for Qwen3-VL; ~8 GB+ VRAM for the default 4B-class model (varies by dtype).
- **Optional:** [FDC API key](https://api.data.gov/signup/) for full USDA ingest (not needed for `--offline` demo).

## Installation

### pip (venv)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### conda

```bash
conda env create -f environment.yml
conda activate fce
cp .env.example .env
```

Edit `.env` if needed (defaults in app use `USE_HF_LOCAL=1` and Qwen3-VL ids when launched via Streamlit).

## Build knowledge base (required once)

Chroma data is **not** in git. After install:

```bash
# Demo / no FDC key (bundled data/fdc_seed/ + data/diet_sources/)
python scripts/build_knowledge.py --offline

# Or full USDA pull (set FDC_API_KEY in .env)
python scripts/build_knowledge.py
```

Output: `data/chroma/`. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Run the app

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`. First launch downloads model weights and shows **Loading …** while weights load.

If `~/.local` Python packages shadow your env, the app drops user-site from `sys.path` on startup (or use `PYTHONNOUSERSITE=1`).

## Cross-platform (Linux / macOS / Windows)

Same commands as **Quick start**; on Windows use PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app\streamlit_app.py
```

GPU/CUDA setup is easiest on **Linux** or **WSL**; macOS/Windows may use CPU fallback with `HF_ALLOW_CPU=1` (slow).

## Evaluation: camera distance & total-meal anchor

Addresses whether portion estimates depend on **camera framing**. The Photo step offers optional **total meal weight (g)**; when set, line grams are scaled to sum to that total while keeping relative splits.

**Protocol:** Same meal, **close-up** and **wide** photo; run **Analyze** with anchor **off** and **on** (known total from a scale).

**Findings (qualitative):**

| | Close-up | Wide / farther |
|---|----------|----------------|
| Food detection | Correct items listed | Same foods detected |
| Without anchor | Absolute gram total from image | Total can differ from close-up (zoom effect) |
| With anchor (e.g. 300 g) | Lines sum to 300 g; proportions match plate | Lines sum to 300 g; sensible splits |

**Takeaway:** Detection works across distances; **absolute** grams without a scale can vary with framing. With the anchor, totals are consistent and splits come from the model’s relative estimates.

```bash
pytest tests/test_vision_portion_anchor.py -q
```

## Tests

```bash
pytest tests/ -q
```

## Optional: presentation deck

```bash
pip install -r presentations/requirements-deck.txt
python scripts/build_pitch_deck.py
```

## Disclaimer

Educational estimates only — not medical advice. Verify important nutrition data with labeled products or a professional.
