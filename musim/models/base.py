"""Similarity-model interface.

The evaluator only ever calls

    model.prepare(task, ctx)                      # once per task (load weights, embed, ...)
    model.similarity(a_ids, b_ids, aspect)        # -> np.ndarray (len(a_ids), len(b_ids))

so any model -- audio encoder + cosine, text-conditioned encoder, pairwise scorer, tag
oracle -- plugs in by implementing those two methods. Two templates are provided:

  * EmbeddingModel ("late fusion"): embed each item once, similarity = cosine.
      - extract(waveform, aspect) -> raw feature (any shape), CACHED on disk
      - postprocess(raw[N, ...], aspect, task) -> (N, D), NOT cached (cheap; e.g. layer
        selection, text projection), so sweeping these options never re-runs the encoder.
  * PairwiseModel ("early fusion"): score_pair(wav_a, wav_b, aspect_text) -> float.
"""

from __future__ import annotations

import hashlib
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from ..audio import ClipSpec, load_clip
from ..data.base import Item
from ..tasks.io import TaskSet

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional

    def tqdm(x, **_):
        return x


@dataclass
class EvalContext:
    device: str = "cpu"
    cache_dir: Optional[Path] = None
    audio_root: Optional[Path] = None  # overrides task meta's audio_root
    clip: ClipSpec = field(default_factory=ClipSpec)

    def resolve(self, task: TaskSet, item: Item) -> str:
        p = Path(item.path)
        if p.is_absolute():
            return str(p)
        root = self.audio_root or task.meta.get("audio_root")
        if not root:
            raise ValueError(
                "Item paths are relative but no audio root is known: pass "
                "--audio-root (or dataset arg audio_root=... at build time)"
            )
        return str(Path(root) / p)


class SimilarityModel(ABC):
    conditioned: bool = False  # does similarity depend on the aspect?

    def prepare(self, task: TaskSet, ctx: EvalContext) -> None:
        pass

    @abstractmethod
    def similarity(
        self, a_ids: list[str], b_ids: list[str], aspect: str
    ) -> np.ndarray: ...

    def describe(self) -> dict:
        return {"class": type(self).__name__, "conditioned": self.conditioned}


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _safe_name(item_id: str) -> str:
    return item_id.replace("/", "_").replace(":", "__")


class EmbeddingModel(SimilarityModel):
    sample_rate: int = 24000
    audio_depends_on_aspect: bool = (
        False  # True => extract() is run separately per aspect
    )

    def __init__(self):
        self._loaded = False
        self._emb: dict[str, np.ndarray] = {}
        self._row: dict[str, int] = {}

    # ---- to implement ----------------------------------------------------------
    @abstractmethod
    def cache_id(self) -> str:
        """Identifies the raw-feature extraction config (NOT postprocess options)."""

    def load(self, ctx: EvalContext) -> None:
        """Load weights. Called lazily on the first cache miss only."""

    @abstractmethod
    def extract(
        self, waveform: np.ndarray, aspect: Optional[str], task: TaskSet
    ) -> np.ndarray: ...

    def postprocess(
        self, raw: np.ndarray, aspect: str, task: TaskSet, ctx: EvalContext
    ) -> np.ndarray:
        return raw.reshape(len(raw), -1)

    # ---- machinery -------------------------------------------------------------
    def _ensure_loaded(self, ctx: EvalContext) -> None:
        if not self._loaded:
            self.load(ctx)
            self._loaded = True

    def _cache_path(
        self, ctx: EvalContext, item_id: str, aspect: Optional[str]
    ) -> Optional[Path]:
        if ctx.cache_dir is None:
            return None
        cid = self.cache_id()
        cid = cid if len(cid) < 120 else hashlib.sha1(cid.encode()).hexdigest()
        return (
            ctx.cache_dir
            / cid
            / ctx.clip.key
            / (aspect or "_")
            / f"{_safe_name(item_id)}.npy"
        )

    def _raw_features(
        self, task: TaskSet, ids: list[str], aspect: Optional[str], ctx: EvalContext
    ) -> np.ndarray:
        feats = []
        for item_id in tqdm(
            ids, desc=f"{self.cache_id()} [{aspect or 'all'}]", leave=False
        ):
            cp = self._cache_path(ctx, item_id, aspect)
            if cp is not None and cp.exists():
                feats.append(np.load(cp))
                continue
            self._ensure_loaded(ctx)
            item = task.items[item_id]
            wav = load_clip(
                ctx.resolve(task, item), self.sample_rate, ctx.clip, item.duration
            )
            f = np.asarray(self.extract(wav, aspect, task), dtype=np.float32)
            if not np.isfinite(f).all():
                raise RuntimeError(
                    f"Non-finite features for {item_id} from {self.cache_id()}"
                )
            if cp is not None:
                cp.parent.mkdir(parents=True, exist_ok=True)
                np.save(cp, f)
            feats.append(f)
        return np.stack(feats)

    def prepare(self, task: TaskSet, ctx: EvalContext) -> None:
        ids = sorted(task.items)
        self._row, self._emb = {}, {}
        aspects = task.aspects_used()
        if self.audio_depends_on_aspect:
            # Only the (item, aspect) combinations the instances actually use: datasets with many
            # instruction phrasings (e.g. MGPHot: hundreds of attribute combinations) would
            # otherwise embed every item under every phrasing. Retrieval ranks the whole
            # gallery, so it keeps all items.
            need = None
            if task.task != "retrieval":
                need = {a: set() for a in aspects}
                for inst in task.instances:
                    need[inst["aspect"]].update(
                        inst.get("items") or [inst["ref"], *inst["cands"]]
                    )
            for a in aspects:
                a_ids = ids if need is None else sorted(need[a])
                raw = self._raw_features(task, a_ids, a, ctx)
                self._row[a] = {i: r for r, i in enumerate(a_ids)}
                self._emb[a] = _l2norm(self.postprocess(raw, a, task, ctx))
        else:
            raw = self._raw_features(task, ids, None, ctx)
            row = {i: r for r, i in enumerate(ids)}
            for a in aspects:
                self._row[a] = row
                self._emb[a] = _l2norm(self.postprocess(raw, a, task, ctx))

    def similarity(self, a_ids, b_ids, aspect):
        e, row = self._emb[aspect], self._row[aspect]
        return e[[row[i] for i in a_ids]] @ e[[row[i] for i in b_ids]].T


class OddOneOutJudge(SimilarityModel):
    """Models that answer the odd-one-out question directly (e.g. an audio LLM hearing all
    three clips, like TPIPS's triplet VLM baseline) instead of providing pairwise
    similarities. `prepare` must fill `self.odd_probs[instance_id] = [p0, p1, p2]`
    (probability that each item is the odd one); the evaluator uses it instead of
    similarity(). Only odd_one_out tasks are supported."""

    conditioned = True
    supported_tasks = ("odd_one_out",)

    def __init__(self):
        self.odd_probs: dict[str, list[float]] = {}

    def similarity(self, a_ids, b_ids, aspect):
        raise NotImplementedError(
            f"{type(self).__name__} only answers odd-one-out directly"
        )


class PairwiseModel(SimilarityModel):
    """Template for early-fusion scorers (e.g. an audio-LLM judging two clips under an
    aspect prompt). Retrieval costs O(queries x gallery) calls -- use a small gallery.
    """

    conditioned = True
    sample_rate: int = 24000
    symmetric: bool = True

    @abstractmethod
    def score_pair(
        self, wav_a: np.ndarray, wav_b: np.ndarray, aspect_text: str
    ) -> float: ...

    def load(self, ctx: EvalContext) -> None:
        pass

    def prepare(self, task, ctx):
        self.load(ctx)
        self._task, self._ctx, self._scores = task, ctx, {}
        self._wav = lru_cache(maxsize=512)(
            lambda i: load_clip(
                ctx.resolve(task, task.items[i]),
                self.sample_rate,
                ctx.clip,
                task.items[i].duration,
            )
        )
        if len(task.instances) > 5000:
            print("[PairwiseModel] large task -- this may be slow", file=sys.stderr)

    def similarity(self, a_ids, b_ids, aspect):
        text = self._task.meta.get("aspect_text", {}).get(aspect, aspect)
        out = np.zeros((len(a_ids), len(b_ids)), dtype=np.float32)
        for r, a in enumerate(a_ids):
            for c, b in enumerate(b_ids):
                key = (
                    (min(a, b), max(a, b), aspect) if self.symmetric else (a, b, aspect)
                )
                if key not in self._scores:
                    self._scores[key] = float(
                        self.score_pair(self._wav(a), self._wav(b), text)
                    )
                out[r, c] = self._scores[key]
        return out
