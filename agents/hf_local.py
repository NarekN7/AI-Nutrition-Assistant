"""Load models from Hugging Face Hub and run ``generate()`` locally (GPU/CPU).

Primary path: **Qwen2-VL** (``Qwen2VLForConditionalGeneration``) for vision + optional text-only
messages without images. For a separate **text-only** HF id, uses ``AutoModelForCausalLM``.

Set ``USE_HF_LOCAL=1`` (or ``LLM_BACKEND=hf``) and model ids via ``HF_VISION_MODEL_ID`` /
``HF_TEXT_MODEL_ID`` (or the same names as ``OPENAI_*_MODEL`` used by the UI).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from io import BytesIO
from typing import Any

logger = logging.getLogger(__name__)

from PIL import Image

_lock = threading.Lock()
_vision_state: tuple[str, Any, Any] | None = None  # (model_id, model, processor)
_text_state: tuple[str, Any, Any] | None = None  # (model_id, model, tokenizer) causal only


def use_hf_local() -> bool:
    if (os.environ.get("USE_HF_LOCAL") or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return (os.environ.get("LLM_BACKEND") or "").strip().lower() == "hf"


def _trust_remote_code() -> bool:
    return (os.environ.get("HF_TRUST_REMOTE_CODE") or "").strip().lower() in ("1", "true", "yes", "on")


def _torch_dtype():
    import torch

    name = (os.environ.get("HF_TORCH_DTYPE") or "auto").strip().lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


def _device_map() -> str | dict[str, str]:
    return (os.environ.get("HF_DEVICE_MAP") or "auto").strip() or "auto"


def vision_model_id() -> str:
    return (
        (os.environ.get("HF_VISION_MODEL_ID") or "").strip()
        or (os.environ.get("OPENAI_VISION_MODEL") or "").strip()
        or "Qwen/Qwen2-VL-2B-Instruct"
    )


def text_model_id() -> str:
    tid = (os.environ.get("HF_TEXT_MODEL_ID") or "").strip() or (os.environ.get("OPENAI_TEXT_MODEL") or "").strip()
    if tid:
        return tid
    return vision_model_id()


def is_vision_model_cached(model_id: str | None = None) -> bool:
    """True if this process already loaded the vision weights for ``model_id``."""
    mid = (model_id or "").strip() or vision_model_id()
    return _vision_state is not None and _vision_state[0] == mid


def is_text_model_cached(model_id: str | None = None) -> bool:
    """True if a separate causal text model is loaded for ``model_id``."""
    mid = (model_id or "").strip() or text_model_id()
    return _text_state is not None and _text_state[0] == mid


def _is_qwen2_vl_id(model_id: str) -> bool:
    """Heuristic: Qwen2/3-VL style checkpoints we load with the Qwen-VL stack."""
    mid = model_id.lower()
    return any(
        x in mid
        for x in (
            "qwen2-vl",
            "qwen2_vl",
            "qwen3-vl",
            "qwen3_vl",
            "qwen-vl",
            "qwenvl",
        )
    )


def _is_likely_causal_only(model_id: str) -> bool:
    mid = model_id.lower()
    if _is_qwen2_vl_id(model_id):
        return False
    if any(x in mid for x in ("vl", "llava", "idefics", "internvl", "minicpm-v", "vision")):
        return False
    return True


def _first_balanced_json_object(s: str) -> str:
    """Return substring of first top-level `{ ... }` using brace depth (handles nesting)."""
    start = s.find("{")
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return ""


def parse_json_from_model_text(raw: str) -> dict[str, Any]:
    """Extract a JSON object from model output (handles ```json fences and nested braces)."""
    s = (raw or "").strip()
    if not s:
        return {}
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", s, re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    else:
        candidate = _first_balanced_json_object(s)
    if not candidate:
        raise ValueError(f"Model output contained no JSON object. First 500 chars:\n{s[:500]}")
    return json.loads(candidate)


def _vlm_model_class():
    import transformers as tfm

    for name in ("Qwen3VLForConditionalGeneration", "Qwen2VLForConditionalGeneration"):
        if hasattr(tfm, name):
            return getattr(tfm, name)
    raise RuntimeError(
        "This transformers build has no Qwen2VLForConditionalGeneration / Qwen3VLForConditionalGeneration. "
        "Upgrade: pip install -U 'transformers>=4.46'."
    )


def _load_qwen2_vl(model_id: str) -> tuple[Any, Any]:
    global _vision_state
    import torch
    from transformers import AutoProcessor

    with _lock:
        if _vision_state and _vision_state[0] == model_id:
            return _vision_state[1], _vision_state[2]
        logger.info("Loading vision model %r (Hugging Face Hub → RAM/VRAM). First time can take several minutes.", model_id)
        dtype = _torch_dtype()
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": _device_map(),
            "trust_remote_code": _trust_remote_code(),
        }
        cls = _vlm_model_class()
        model = cls.from_pretrained(model_id, **kwargs)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=_trust_remote_code())
        _vision_state = (model_id, model, processor)
        logger.info("Vision model %r ready on device %s.", model_id, next(model.parameters()).device)
        return model, processor


def _load_causal_lm(model_id: str) -> tuple[Any, Any]:
    global _text_state
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with _lock:
        if _text_state and _text_state[0] == model_id:
            return _text_state[1], _text_state[2]
        logger.info("Loading causal text model %r (Hugging Face Hub → RAM/VRAM).", model_id)
        dtype = _torch_dtype()
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": _device_map(),
            "trust_remote_code": _trust_remote_code(),
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=_trust_remote_code())
        _text_state = (model_id, model, tokenizer)
        logger.info("Text model %r ready on device %s.", model_id, next(model.parameters()).device)
        return model, tokenizer


def _generate_qwen2_vl(
    *,
    system: str,
    user: str,
    image: Image.Image | None,
    model_id: str,
    temperature: float,
    max_new_tokens: int = 1024,
) -> str:
    import torch

    model, processor = _load_qwen2_vl(model_id)
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user}]
    if image is not None:
        user_content.insert(0, {"type": "image", "image": image})
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if image is not None:
        inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    else:
        inputs = processor(text=[text], return_tensors="pt", padding=True)
    dev = next(model.parameters()).device
    inputs = inputs.to(dev)
    gen_kw: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature and temperature > 1e-6:
        gen_kw["do_sample"] = True
        gen_kw["temperature"] = float(temperature)
    else:
        gen_kw["do_sample"] = False
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token_id = tok.eos_token_id
        if getattr(tok, "pad_token_id", None) is not None:
            gen_kw["pad_token_id"] = tok.pad_token_id
        if getattr(tok, "eos_token_id", None) is not None:
            gen_kw["eos_token_id"] = tok.eos_token_id
    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kw)
    in_len = inputs["input_ids"].shape[1]
    trimmed = out_ids[0, in_len:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()


def _generate_causal_chat(
    *,
    system: str,
    user: str,
    model_id: str,
    temperature: float,
    max_new_tokens: int = 1024,
) -> str:
    import torch

    model, tokenizer = _load_causal_lm(model_id)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system}\n\n{user}\n"
    inputs = tokenizer(prompt, return_tensors="pt")
    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    gen_kw: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature and temperature > 1e-6:
        gen_kw["do_sample"] = True
        gen_kw["temperature"] = float(temperature)
    else:
        gen_kw["do_sample"] = False
    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kw)
    new_tokens = out_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_vision_json(
    system: str,
    user_text: str,
    image_bytes: bytes,
    model: str | None,
    temperature: float,
) -> dict[str, Any]:
    mid = (model or "").strip() or vision_model_id()
    if not _is_qwen2_vl_id(mid):
        raise RuntimeError(
            f"HF local vision supports Qwen2/3-VL-style checkpoints (got {mid!r}). "
            "Use a matching Hugging Face repo id, or use Local API (/v1) with vLLM/Ollama."
        )
    im = Image.open(BytesIO(image_bytes)).convert("RGB")
    raw = _generate_qwen2_vl(system=system, user=user_text, image=im, model_id=mid, temperature=temperature)
    try:
        return parse_json_from_model_text(raw)
    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(
            f"Vision model did not return valid JSON ({e}). Raw (first 800 chars):\n{raw[:800]!r}"
        ) from e


def generate_chat_json(
    system: str,
    user: str,
    model: str | None,
    temperature: float,
) -> dict[str, Any]:
    mid = (model or "").strip() or text_model_id()
    if _is_qwen2_vl_id(mid):
        raw = _generate_qwen2_vl(system=system, user=user, image=None, model_id=mid, temperature=temperature)
        return parse_json_from_model_text(raw)
    if _is_likely_causal_only(mid):
        raw = _generate_causal_chat(system=system, user=user, model_id=mid, temperature=temperature)
        return parse_json_from_model_text(raw)
    raise RuntimeError(
        f"HF text model {mid!r} is not a Qwen2/3-VL id and not treated as causal-only. "
        "Set HF_TEXT_MODEL_ID to an instruct causal LM (e.g. Qwen/Qwen2.5-3B-Instruct) or the same VLM id as vision."
    )


def generate_chat_text(
    system: str,
    user: str,
    model: str | None,
    temperature: float,
) -> str:
    mid = (model or "").strip() or text_model_id()
    if _is_qwen2_vl_id(mid):
        return _generate_qwen2_vl(system=system, user=user, image=None, model_id=mid, temperature=temperature)
    return _generate_causal_chat(system=system, user=user, model_id=mid, temperature=temperature)


def warm_models() -> None:
    """
    Load Hugging Face checkpoints into memory (GPU if ``HF_DEVICE_MAP`` is CUDA).

    Call once at app startup so the first user click only runs inference.
    """
    vid = vision_model_id()
    _load_qwen2_vl(vid)
    tid = text_model_id()
    if tid != vid and _is_likely_causal_only(tid):
        logger.info("Warm-loading separate text model %r", tid)
        _load_causal_lm(tid)
