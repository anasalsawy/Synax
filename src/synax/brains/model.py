"""The one model every hand runs on, and how to reach its layers."""
from __future__ import annotations

import os
import threading

import torch

# Scale of activation signals carried between hands that are not in one step.
INJECT_SCALE = float(os.environ.get("SYNC_INJECT_SCALE", "1.0"))


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _hf_layer_modules(model) -> list:
    """Resolve transformer block list across Llama/Qwen3.x layouts."""
    # Qwen3-VL: text blocks live at model.model.language_model.layers (same
    # resolution attention.py / hogwild_session.py already use).
    if hasattr(model, "model") and hasattr(getattr(model.model, "language_model", None), "layers"):
        return list(model.model.language_model.layers)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "layers"):
        return list(model.layers)
    return []


class HFBundle:
    """One copy of the weights; every hand keeps its own decode state in the
    shared session and runs under ``forward_lock``. No ``device_map=auto`` lazy
    wrappers: one real module on one device, so the layer hooks and shared
    attention stay valid.
    """

    def __init__(self, model_name: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = _device()
        self.forward_lock = threading.RLock()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # bf16 on modern NVIDIA; fp16 fallback; fp32 on CPU
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        # No device_map=auto: concurrent lobe forwards + hooks need a real module.
        # qwen3_vl is not in AutoModelForCausalLM's mapping, so VL checkpoints load through
        # AutoModelForImageTextToText (same text layers, at
        # model.model.language_model -- already handled by attention.py /
        # hogwild_session.py). Text-only models load exactly as before.
        loader = AutoModelForCausalLM
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        if getattr(cfg, "vision_config", None) is not None:
            from transformers import AutoModelForImageTextToText as loader
        # A pre-quantized checkpoint (e.g. Qwen's official FP8 release) has to
        # be materialized straight onto the GPU -- its quantized linears can't
        # be built on CPU and moved. device_map={"": device} still yields one
        # real module on one device (no lazy dispatch wrappers), which is all
        # the hooks / shared attention need.
        if getattr(cfg, "quantization_config", None) is not None and self.device.type == "cuda":
            self.shared = loader.from_pretrained(
                model_name, torch_dtype=dtype, trust_remote_code=True,
                low_cpu_mem_usage=True, device_map={"": str(self.device)},
            )
        else:
            self.shared = loader.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            ).to(self.device)
        self.shared.eval()
