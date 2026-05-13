# AI Food Calorie Estimator

A three-agent web application that estimates calories and macros from food photos or manual input, using **USDA FoodData Central**–grounded retrieval (RAG) for numbers and **diet-pattern documents** for meal suggestions.

## Features

- **Agent 1 (Vision)**: Identifies foods in an image and estimates portion sizes (grams) with reasoning.
- **Agent 2 (Nutrition)**: Computes **calories, protein, carbs, fat, fiber** using RAG + deterministic scaling from retrieved USDA nutrient data.
- **Agent 3 (Coach)**: Suggests how to improve the meal using retrieved dietary guidance chunks.

- **Streamlit UI**: Four-step tabs, sidebar **OpenAI cloud vs local `/v1` API vs Hugging Face Hub (transformers)**, model names, temperature, **lowercase-name toggle** for retrieval, RAG and **LLM-only comparison** with Δ summary, macro cards, FDC links (or demo-seed notes), citations, disclaimer.

## Methods (high level) + why we chose them

This project is intentionally split into **three “agents”** so each step is explainable, testable, and easy to demo.

### Agent 1 — Vision (image → foods + grams)

- **Method**: Multimodal vision-language model produces **structured JSON**: food names, estimated grams, confidence, and short visible-cue reasoning.
- **Why**: Typing foods manually is the main friction in calorie tracking. A VLM reduces that friction while still allowing the user to correct mistakes.

### Agent 2 — Nutrition (USDA-grounded retrieval + deterministic math)

- **Method**: Retrieve **per-100 g** nutrient values from an FDC-style knowledge base, then scale macros by the user’s grams (deterministic), and optionally generate a short explanation.
- **Why**: Calories/macros should come from **grounded data + arithmetic**, not free-text guessing. This makes numbers auditable and less hallucination-prone.

### Agent 3 — Coach (diet-guidance RAG → suggestions)

- **Method**: Retrieve relevant diet-guideline chunks (RAG) and generate suggestions constrained to those excerpts plus the meal summary.
- **Why**: Coaching is inherently language-based; RAG improves relevance and reduces invented “guidelines,” while keeping output concise for a demo.

## Requirements

- Python 3.11+
- **Either** an [OpenAI API key](https://platform.openai.com/api-keys) for **OpenAI (cloud)** in the sidebar, **or** a **local OpenAI-compatible API** on your GPU: [Ollama](https://ollama.com/), [vLLM](https://docs.vllm.ai/), LM Studio, SGLang, etc. Set `OPENAI_BASE_URL` (e.g. `http://127.0.0.1:11434/v1` or `http://127.0.0.1:8000/v1`) and matching **vision (VLM)** + **text** model ids in the sidebar or `.env`.
- [USDA FDC API key](https://api.data.gov/signup/) (free) only for **live** nutrition ingest; optional if you use `build_knowledge.py --offline`.

### Local GPU (Qwen-VL, LLaVA, etc.)

1. **Vision model (VLM)** — used only in tab 1 (image → foods + grams). Must support chat `image_url` (same schema as OpenAI).
2. **Text model** — used for macro explanations and the coach. Can be the **same** checkpoint as the VLM (one vLLM/Ollama server) or a **second** smaller/faster text-only model on another port.

**Ollama:** `ollama serve`, then pull e.g. `ollama pull qwen2-vl` and `ollama pull qwen2.5`. In the app choose **Local GPU**, base URL `http://127.0.0.1:11434/v1`, set vision/text names to your Ollama tags.

**vLLM:** example script (edit the Hugging Face model id to match yours, e.g. a Qwen2-VL / Qwen3-VL build you trust on your GPU):

```bash
chmod +x scripts/vllm_serve_example.sh
./scripts/vllm_serve_example.sh 'Qwen/Qwen2-VL-2B-Instruct' 8000
```

Then set `OPENAI_BASE_URL=http://127.0.0.1:8000/v1` and the same model string the server prints for **Vision** and **Text** (or point **Text** at another server). Weights download once to the Hugging Face cache; the server keeps the model in VRAM between requests.

### Hugging Face Hub (transformers in this app)

In the Streamlit sidebar choose **Hugging Face (Hub, local)** so the app calls **`transformers.generate()`** in the same Python process (no separate vLLM/Ollama server). Weights download once to `~/.cache/huggingface` and stay loaded in VRAM until you restart the app.

- **Vision model**: a **Qwen2/3-VL-style** Hugging Face repo id (same `Qwen2VLForConditionalGeneration` / `Qwen3VLForConditionalGeneration` stack as your `transformers` version supports).
- **Text model**: either the **same** VLM id (text-only messages, no image) or a separate **causal instruct** repo (e.g. `Qwen/Qwen2.5-3B-Instruct`) for faster macro/coach steps.

Optional `.env` keys: `USE_HF_LOCAL=1`, `HF_VISION_MODEL_ID`, `HF_TEXT_MODEL_ID`, `HF_TORCH_DTYPE` (`auto` / `bfloat16` / `float16` / `float32`), `HF_DEVICE_MAP` (default `auto`), `HF_TRUST_REMOTE_CODE=1` if the model card requires it.

## Setup

```bash
cd FCE
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set OPENAI_API_KEY and FDC_API_KEY
```

## Cross-platform notes (Linux / macOS / Windows)

This repo is cross-platform **at the Python/Streamlit layer**. The only platform-specific differences are shell commands and GPU stack setup.

### Linux / macOS (venv)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app\streamlit_app.py
```

If PowerShell blocks activation scripts, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### GPU note (all OS)

- Running the app **without a GPU** is possible only for smoke testing if you set `HF_ALLOW_CPU=1` (slow).
- The recommended path for demos is a working **CUDA** setup (commonly Linux/WSL) and a model sized for your GPU memory.

### Unattended setup (tmux, long installs)

Use this on the **machine where the project lives** (e.g. SSH server). Closing your **laptop** is fine; **shutting down that server** stops the job.

```bash
cd FCE
chmod +x scripts/run_setup_background.sh
tmux new-session -d -s fce_setup 'bash scripts/run_setup_background.sh'
# Detach (if attached): Ctrl+b then d
# Reattach later: tmux attach -t fce_setup
```

Progress is logged under `logs/setup_*.log`. To watch: `tail -f logs/setup_*.log` (pick the newest file).

### Build knowledge bases (USDA + diet snippets)

**Quick demo (no FDC API key):** uses bundled `data/fdc_seed/` JSON plus `data/diet_sources/` markdown.

```bash
python scripts/build_knowledge.py --offline
```

**Full USDA via API** (recommended for real citations): set `FDC_API_KEY` in `.env`, then:

```bash
python scripts/build_knowledge.py
```

Both write Chroma under `data/chroma/` (gitignored; rebuild after clone). See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for how demo seeds differ from live FDC IDs.

## Run the app

Use the same Python you used to install PyTorch. On this repo’s typical GPU setup, the **conda env `FCE`** (capital letters; `conda activate FCE`) has a CUDA build that matches the machine driver; the checked-in **`.venv`** may ship a newer CUDA userland and then PyTorch reports **no GPU** until you upgrade the NVIDIA driver or pin an older torch build.

```bash
conda activate FCE   # or: source your-venv/bin/activate
streamlit run app/streamlit_app.py
```

If `~/.local` shadows the env (rare `transformers` / `huggingface_hub` skew), the app **drops user-site entries from `sys.path` on startup** so conda wins. Set **`FCE_KEEP_USER_SITE=1`** only if you intentionally need user-site packages in the same process. You can also run with **`PYTHONNOUSERSITE=1`** for the same effect at the interpreter level.

For CPU-only smoke tests, set **`HF_ALLOW_CPU=1`** in `.env` (slow).

Open the URL shown in the terminal (default `http://localhost:8501`).

## Tests

```bash
pytest tests/ -q
```

Project root is on the import path via `pyproject.toml` and `tests/conftest.py`.

## Data sources

See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for citations and licenses.

## Optional: editable presentation deck

To generate the editable `.pptx` pitch deck used for the university demo:

```bash
pip install -r presentations/requirements-deck.txt
python scripts/build_pitch_deck.py
```

## Disclaimer

This tool provides **educational estimates only**, not medical or dietary advice. Portion sizes from images are uncertain; always verify critical nutrition information with labeled products or a professional.
