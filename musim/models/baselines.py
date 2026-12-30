"""Audio-free reference points: chance level and a tag oracle (upper bound / sanity check)."""

from __future__ import annotations

import zlib

import numpy as np

from ..registry import MODELS
from ..tasks.labels import OVERALL, aspect_set, jaccard
from .base import SimilarityModel


@MODELS.register("random")
class RandomModel(SimilarityModel):
    """Random (but per-item deterministic) embeddings -> chance-level reference."""

    def __init__(self, seed: int = 0, dim: int = 64):
        self.seed, self.dim = seed, dim

    def prepare(self, task, ctx):
        self._emb = {}
        for i in task.items:
            rng = np.random.default_rng(zlib.crc32(f"{self.seed}:{i}".encode()))
            v = rng.standard_normal(self.dim)
            self._emb[i] = v / np.linalg.norm(v)

    def similarity(self, a_ids, b_ids, aspect):
        a = np.stack([self._emb[i] for i in a_ids])
        b = np.stack([self._emb[i] for i in b_ids])
        return a @ b.T

    def describe(self):
        return {**super().describe(), "seed": self.seed}


@MODELS.register("tag-oracle")
class TagOracle(SimilarityModel):
    """Similarity = Jaccard of tag sets.

    mode="aspect":  uses the queried aspect's tags -> reproduces the pseudo labels (should
                    score ~1.0; anything less means a builder/evaluator bug).
    mode="overall": always uses all tags, ignoring the aspect -> the best an
                    aspect-AGNOSTIC model can do; its gap to 1.0 on conflict=True instances
                    measures how much aspect conditioning matters.
    """

    def __init__(self, mode: str = "aspect"):
        if mode not in ("aspect", "overall"):
            raise ValueError("mode must be 'aspect' or 'overall'")
        self.mode = mode
        self.conditioned = mode == "aspect"

    def prepare(self, task, ctx):
        self._items = task.items

    def similarity(self, a_ids, b_ids, aspect):
        asp = aspect if self.mode == "aspect" else OVERALL
        # an aspect-agnostic model sees whatever tags exist, so no strictness here
        a = [aspect_set(self._items[i], asp, strict_overall=False) for i in a_ids]
        b = [aspect_set(self._items[i], asp, strict_overall=False) for i in b_ids]
        return np.array([[jaccard(x, y) for y in b] for x in a], dtype=np.float32)

    def describe(self):
        return {**super().describe(), "mode": self.mode}
