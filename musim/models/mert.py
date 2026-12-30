"""MERT baseline (aspect-agnostic audio SSL encoder, late fusion / cosine).

Raw cached feature per item: time-mean-pooled per-layer states, shape (L, D). Layer
reduction happens in postprocess (not cached), so a layer sweep re-uses one extraction:

    layer=mean   uniform mean over layers (zero-shot default)
    layer=last   last layer
    layer=<int>  a single layer (python indexing, so -1 == last)
    layer_weights=<path.npy>  softmax(logits) weighted sum over layers -- plug in the
                 weights of an s3prl-style learnable layer pooler once one is trained
                 (e.g. a TPIPS-style fine-tuned head), without re-extracting anything.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from ..registry import MODELS
from .base import EmbeddingModel, EvalContext

MERT_REPOS = {
    "mert-v1-95m": "m-a-p/MERT-v1-95M",
    "mert-v1-330m": "m-a-p/MERT-v1-330M",
    "mert-v2-30s": "m-a-p/MERT-v2-30s",
    "mert-v2-fullsong": "m-a-p/MERT-v2-FullSong",
}
# v1 was pretrained on ~5s crops; v2-30s on 30s; v2-fullsong on up to 360s.
DEFAULT_CHUNK_SECONDS = {
    "mert-v1-95m": 5.0,
    "mert-v1-330m": 5.0,
    "mert-v2-30s": 30.0,
    "mert-v2-fullsong": None,
}


@MODELS.register("mert")
class MERT(EmbeddingModel):
    def __init__(
        self,
        variant: str = "mert-v1-95m",
        layer: Union[str, int] = "mean",
        layer_weights: Optional[str] = None,
        chunk_seconds: Union[str, float, None] = "default",
    ):
        super().__init__()
        if variant not in MERT_REPOS:
            raise ValueError(
                f"Unknown MERT variant {variant!r}; choose from {list(MERT_REPOS)}"
            )
        self.variant, self.layer, self.layer_weights = variant, layer, layer_weights
        self.chunk_seconds = (
            DEFAULT_CHUNK_SECONDS[variant]
            if chunk_seconds == "default"
            else chunk_seconds
        )

    def cache_id(self) -> str:
        return f"mert/{self.variant}/chunk{self.chunk_seconds}"

    def load(self, ctx: EvalContext) -> None:
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        repo = MERT_REPOS[self.variant]
        self._torch, self._device = torch, ctx.device
        self.processor = AutoFeatureExtractor.from_pretrained(
            repo, trust_remote_code=True
        )
        self.model = (
            AutoModel.from_pretrained(repo, trust_remote_code=True)
            .to(ctx.device)
            .eval()
        )
        self.sample_rate = self.processor.sampling_rate
        # MERT-v1's remote code (written for transformers 4.24) returns hidden_states=None on
        # current transformers, so capture per-layer outputs with hooks when .encoder.layers
        # exists (same fix as hw1/src/features.py). v2 exposes hidden_states itself.
        self._outs: list = []
        self._layers = getattr(getattr(self.model, "encoder", None), "layers", None)
        if self._layers is not None:
            self._layers[0].register_forward_pre_hook(
                lambda m, a: self._outs.append(a[0])
            )
            for l in self._layers:
                l.register_forward_hook(
                    lambda m, a, o: self._outs.append(
                        o[0] if isinstance(o, tuple) else o
                    )
                )

    def _chunk_states(self, wav: np.ndarray) -> np.ndarray:
        torch = self._torch
        inputs = self.processor(
            wav, sampling_rate=self.sample_rate, return_tensors="pt"
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            if self._layers is not None:
                self._outs = []
                self.model(**inputs)
                hs = torch.stack(self._outs, 0)
            else:
                out = self.model(**inputs, output_hidden_states=True)
                hs = torch.stack(out.hidden_states, 0)
        return hs.squeeze(1).mean(1).float().cpu().numpy()  # (L, T, D) -> (L, D)

    def extract(self, waveform, aspect, task):
        if self.chunk_seconds is None:
            return self._chunk_states(waveform)
        n = int(self.chunk_seconds * self.sample_rate)
        chunks = [waveform[i : i + n] for i in range(0, len(waveform), n)]
        if len(chunks) > 1 and len(chunks[-1]) < n // 2:
            chunks = chunks[:-1]  # drop a too-short tail
        w = np.array([len(c) for c in chunks], dtype=np.float32)
        states = np.stack([self._chunk_states(c) for c in chunks])  # (C, L, D)
        return (states * (w / w.sum())[:, None, None]).sum(0)

    def postprocess(self, raw, aspect, task, ctx):  # raw: (N, L, D)
        if self.layer_weights is not None:
            logits = np.load(self.layer_weights).astype(np.float64)
            w = np.exp(logits - logits.max())
            return np.einsum("l,nld->nd", w / w.sum(), raw)
        if self.layer == "mean":
            return raw.mean(1)
        if self.layer == "last":
            return raw[:, -1]
        return raw[:, int(self.layer)]

    def describe(self):
        return {
            **super().describe(),
            "variant": self.variant,
            "layer": self.layer,
            "layer_weights": self.layer_weights,
            "chunk_seconds": self.chunk_seconds,
        }
