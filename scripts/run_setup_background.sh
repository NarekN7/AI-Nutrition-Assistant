#!/usr/bin/env bash
# Install dependencies and run tests. Intended for: tmux / nohup / unattended runs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
LOG="logs/setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== FCE setup started $(date -Is) ==="
echo "Host: $(hostname)"
echo "Python: $(python3 --version)"
echo "Log: $ROOT/$LOG"
echo

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

pip install --upgrade pip wheel
pip install -r requirements.txt

echo
echo "=== Running tests ==="
pytest tests/ -q

echo
echo "=== FCE setup finished OK $(date -Is) ==="
echo "Next: ensure .env (cp .env.example .env) and set OPENAI_API_KEY;"
echo "      optional Chroma: python scripts/build_knowledge.py --offline   # no FDC key"
echo "      or full USDA:   set FDC_API_KEY then python scripts/build_knowledge.py"
echo "Run app: streamlit run app/streamlit_app.py"
