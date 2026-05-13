#!/usr/bin/env bash
# Example: GPU OpenAI-compatible server for the Streamlit app (vLLM).
# Install: pip install 'vllm'  (see https://docs.vllm.ai for CUDA / driver notes).
#
# Usage:
#   chmod +x scripts/vllm_serve_example.sh
#   ./scripts/vllm_serve_example.sh 'HF_MODEL_ID' 8000
#
# Then in .env or the app sidebar set:
#   OPENAI_BASE_URL=http://127.0.0.1:8000/v1
#   OPENAI_VISION_MODEL=<same id vLLM reports, often the HF repo id>
#   OPENAI_TEXT_MODEL=<same, or run a second vLLM on another port with a text-only model>
#
# First download caches weights under ~/.cache/huggingface; inference reuses the loaded model in VRAM.

set -euo pipefail
MODEL="${1:-Qwen/Qwen2-VL-2B-Instruct}"
PORT="${2:-8000}"

echo "Model: $MODEL  Port: $PORT"
echo "In the app: Local GPU → base URL http://127.0.0.1:${PORT}/v1"
echo ""

if command -v vllm >/dev/null 2>&1; then
  exec vllm serve "$MODEL" --host 0.0.0.0 --port "$PORT" --dtype auto
else
  exec python -m vllm.entrypoints.openai.api_server --model "$MODEL" --host 0.0.0.0 --port "$PORT" --dtype auto
fi
