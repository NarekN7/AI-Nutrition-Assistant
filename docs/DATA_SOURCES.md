# Data sources and citations

## USDA FoodData Central

- **What we use:** Nutrient values **per 100 g** (energy, protein, carbohydrate, total fat, fiber) retrieved via the [FoodData Central API](https://fdc.nal.usda.gov/api-guide) and/or embedded into a local Chroma index built by `scripts/build_knowledge.py`.

### Bundled demo seeds (`--offline`)

`data/fdc_seed/` holds small JSON files shaped like FDC `/food/{fdcId}` responses. IDs **991001–991004** are **project-local placeholders**, not official USDA records. Use `python scripts/build_knowledge.py --offline` for demos or CI without an API key; for authentic FDC citations, run a full build with `FDC_API_KEY` set.

- **License / use:** USDA FoodData Central data are **public domain** (CC0-style); cite as: *U.S. Department of Agriculture, Agricultural Research Service. FoodData Central.* Current year. `fdc.nal.usda.gov`.
- **API key:** Free registration at [api.data.gov](https://api.data.gov/signup/).

## Diet guidance text (bundled markdown)

Files under `data/diet_sources/` are **original short summaries** written for this project in the style of public dietary guidance (food groups, fiber, protein, oils). They are **not** a verbatim copy of any single government PDF. For authoritative wording, instructors and users should consult:

- **Dietary Guidelines for Americans** — [DietaryGuidelines.gov](https://www.dietaryguidelines.gov/) (U.S. USDA / HHS).
- **MyPlate** — [MyPlate.gov](https://www.myplate.gov/).

Optional: you may place a **Dietary Guidelines PDF** in `data/diet_sources/dietary_guidelines.pdf` and re-run `scripts/build_knowledge.py --pdf ...` to chunk and embed it locally. Respect the document’s terms of use and cite the source in presentations.

## Local models (GPU / OpenAI-compatible API)

The app talks to any **OpenAI-compatible** `/v1` server: set `OPENAI_BASE_URL` (e.g. Ollama on port 11434, vLLM on 8000) and model names that match your server. Legacy `LLM_BACKEND=ollama` with `OLLAMA_BASE_URL` still works if `OPENAI_BASE_URL` is unset. Weights and licenses follow each stack ([Ollama](https://ollama.com/), [vLLM](https://docs.vllm.ai/), Hugging Face model cards, etc.). JSON-from-VLMs can be less strict than OpenAI’s `response_format`; prompts still request JSON only. In-app **Hugging Face** mode downloads model weights from the Hub per model card license (see each repo on Hugging Face).

## Third-party libraries

- OpenAI API for vision and text generation (see [OpenAI terms](https://openai.com/policies)).
- Chroma, sentence-transformers, Streamlit — see respective project licenses on PyPI.

## Disclaimer

Automated portion estimation from images and database matching errors can produce **wrong totals**. This project is for **education and demonstration** only, not medical nutrition therapy.
