"""Local embedder for B's memory search, on the same GPU as the model.

PERSONA_EMBED_MODEL names a Hugging Face embedding model (default
Qwen/Qwen3-Embedding-0.6B, ~1.2 GB). If it can't be loaded, a deterministic
hash embedder is used instead so search keeps working (lexical-ish). Vectors
are tagged with the model that made them; a store row embedded by another
model is never compared (Store.search checks emb_model).
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import threading

import numpy as np

log = logging.getLogger(__name__)

HASH_DIM = 512
HASH_MODEL = "local-hash-512"
_HWORD = re.compile(r"[a-z0-9؀-ۿ']+")


def _bucket(token: str) -> tuple[int, float]:
    h = hashlib.blake2b(token.encode(), digest_size=8).digest()
    return int.from_bytes(h[:4], "little") % HASH_DIM, (1.0 if h[4] & 1 else -1.0)


def hash_embed(text: str) -> list[float]:
    """Deterministic word / prefix / trigram feature hash (no model needed)."""
    vec = np.zeros(HASH_DIM, dtype=np.float32)
    for w in _HWORD.findall((text or "").lower()):
        i, s = _bucket("w:" + w)
        vec[i] += s
        if len(w) > 4:
            i, s = _bucket("p:" + w[:5])
            vec[i] += 0.5 * s
        padded = f"#{w}#"
        for k in range(len(padded) - 2):
            i, s = _bucket("c:" + padded[k:k + 3])
            vec[i] += 0.25 * s
    n = float(np.linalg.norm(vec))
    return (vec / n).tolist() if n else vec.tolist()

_QUERY_INSTRUCT = "Instruct: Given a message in a conversation, retrieve past messages that are relevant to it\nQuery: "


class LocalEmbedder:
    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self.model_name = model_name if model_name is not None else os.environ.get(
            "PERSONA_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
        self._device = device
        self._tok = self._model = None
        self._lock = threading.Lock()
        self._tried = False

    @property
    def model(self) -> str:
        return self.model_name if self._model is not None else HASH_MODEL

    def _load(self) -> None:
        if self._tried:
            return
        self._tried = True
        if not self.model_name or self.model_name.lower() in ("none", "hash", "off"):
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tok = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
            self._model = AutoModel.from_pretrained(
                self.model_name, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
            self._device = dev
            log.info("local embedder %s on %s", self.model_name, dev)
        except Exception as exc:  # noqa: BLE001 -- search must keep working without it
            log.warning("local embedder %s unavailable (%s); using %s", self.model_name, exc, HASH_MODEL)
            self._tok = self._model = None

    def _embed_sync(self, texts: list[str], *, query: bool) -> tuple[str, list[list[float]]]:
        with self._lock:
            self._load()
            if self._model is None:
                return HASH_MODEL, [hash_embed(t) for t in texts]
            import torch
            import torch.nn.functional as F
            batch = [(_QUERY_INSTRUCT + t) if query else t for t in texts]
            enc = self._tok(batch, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(self._device)
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state
            vecs = F.normalize(hidden[:, -1].float(), dim=-1)  # last-token pooling (left padded)
            return self.model_name, vecs.cpu().tolist()

    async def embed(self, texts: list[str], *, query: bool = False) -> tuple[str, list[list[float]]]:
        return await asyncio.to_thread(self._embed_sync, list(texts), query=query)

    async def embed_one(self, text: str, *, query: bool = False) -> tuple[str, list[float]]:
        model, vecs = await self.embed([text], query=query)
        return model, vecs[0]
