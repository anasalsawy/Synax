"""The per-lobe adapters used by training. The code lives in the engine
(synax.shared_mind.lobe_adapters) so training and the live engine compute the
same numbers: run 1 (train.py) adapted only the receiving hand; the four-way
experiment (train4.py) runs every hand on its own lobe's adapter, as live.py
does. Nothing is loaded into the server unless PERSONA_ADAPTERS names a file.
"""
from synax.shared_mind.lobe_adapters import TARGETS, Adapters, LoRALinear

__all__ = ["TARGETS", "Adapters", "LoRALinear"]
