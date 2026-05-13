#!/usr/bin/env python3
"""Load Qwen3-VL from Hugging Face Hub and run one vision + one text JSON call (project hf_local).

Examples:
  HF_DEVICE_MAP=cuda HF_TORCH_DTYPE=bfloat16 HF_TRUST_REMOTE_CODE=1 \\
    PYTHONPATH=. python scripts/hf_smoke_qwen3vl.py

  HF_DEVICE_MAP=cpu HF_TORCH_DTYPE=float32 HF_TRUST_REMOTE_CODE=1 \\
    PYTHONPATH=. python scripts/hf_smoke_qwen3vl.py

Override model id:
  HF_VISION_MODEL_ID=Qwen/Qwen3-VL-4B-Instruct ...
"""

from __future__ import annotations

import json
import os
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("USE_HF_LOCAL", "1")
os.environ.setdefault("HF_TRUST_REMOTE_CODE", "1")
os.environ.setdefault("OPENAI_VISION_MODEL", os.environ.get("HF_VISION_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"))
os.environ.setdefault("OPENAI_TEXT_MODEL", os.environ.get("HF_TEXT_MODEL_ID", os.environ["OPENAI_VISION_MODEL"]))

from PIL import Image

from agents.hf_local import generate_chat_json, generate_vision_json


def main() -> None:
    mid = os.environ["OPENAI_VISION_MODEL"]
    print("Vision/text model:", mid)
    print("HF_DEVICE_MAP:", os.environ.get("HF_DEVICE_MAP", "auto"))
    print("HF_TORCH_DTYPE:", os.environ.get("HF_TORCH_DTYPE", "auto"))

    buf = BytesIO()
    Image.new("RGB", (128, 128), (200, 50, 50)).save(buf, format="JPEG")
    vout = generate_vision_json(
        'Output ONLY JSON: {"hue": string}',
        "One word hue of the flat color (e.g. red).",
        buf.getvalue(),
        model=mid,
        temperature=0.0,
    )
    print("vision_json:", json.dumps(vout, indent=2)[:500])

    tout = generate_chat_json(
        'Output ONLY JSON: {"answer": number}',
        "What is 19 + 23? Put result in answer.",
        model=os.environ["OPENAI_TEXT_MODEL"],
        temperature=0.0,
    )
    print("text_json:", json.dumps(tout, indent=2)[:500])
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
