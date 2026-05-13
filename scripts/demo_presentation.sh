#!/usr/bin/env bash
# Quick demo flow for live presentation (run from project root after .env is configured).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f .env ]]; then
  echo "Copy .env.example to .env and set OPENAI_API_KEY."
  exit 1
fi

echo "1) Build Chroma (pick one):"
echo "     python scripts/build_knowledge.py --offline    # demo USDA seeds + diet; no FDC key"
echo "     python scripts/build_knowledge.py              # live FDC API (needs FDC_API_KEY)"
echo "2) Start the app:"
echo "   streamlit run app/streamlit_app.py"
echo ""
echo "Demo script:"
echo "  - Tab 1: upload a meal photo → Analyze image"
echo "  - Tab 2: tweak food names to match USDA descriptions if needed"
echo "  - Tab 3: Compute macros → expand citations"
echo "  - Tab 4: Get suggestions with retrieved diet excerpts"
echo ""
echo "Talking points: three agents, OpenAI vs Ollama sidebar, RAG+math vs LLM-only + delta, FDC links / demo seeds, limitations."
