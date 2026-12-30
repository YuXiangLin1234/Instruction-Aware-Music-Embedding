"""Omni (text+audio) embedding models, each with a plain and an aspect-instructed mode
(same design as ALM2Vec: plain = the model's own recipe, aspect = an instruction naming the
aspect; "overall" uses the plain recipe, as TPIPS drops the condition for "overall").

lco-omni-3b      LCO-Embedding/LCO-Embedding-Omni-3B-2605 (Qwen2.5-Omni thinker, ~5B, 2048-d)
                 Official recipe (its sentence-transformers chat template): audio, then
                 "\\nSummarize the above audio in one word:", last-token hidden state, L2-norm.
                 We build that exact prompt with plain transformers (no sentence-transformers
                 needed) and, in aspect mode, ask "Summarize the <aspect> of the above audio in
                 one word:". Qwen-Omni's Whisper front-end takes <= 30 s per audio, so longer
                 inputs (full tracks) need chunk_seconds=30 (chunks embedded and averaged).

embeddinggemma-2 google/embeddinggemma-2 (740M; Gemma-4 audio encoder; 768-d, mean pooling)
                 Officially audio gets NO prefix; the processor caps one audio at 280 tokens
                 (40 ms each = 11.2 s), so audio is split into 10 s windows (like CLAP), each
                 embedded and averaged. Aspect mode puts a text instruction in the SAME input as
                 the audio ("task: clustering | query: genre of this music: <|audio|>") -- the card
                 allows mixing text and audio in one input, but the model was not trained to
                 condition audio embeddings on instructions: compare with plain mode.
"""

from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from ..registry import MODELS
from ..tasks.labels import OVERALL
from .base import EmbeddingModel, EvalContext


def _chunks(wav: np.ndarray, sr: int, seconds: Optional[float]) -> list[np.ndarray]:
    """Non-overlapping chunks; a tail shorter than half a chunk is dropped (unless it's all)."""
    if seconds is None:
        return [wav]
    n = int(seconds * sr)
    out = [wav[i : i + n] for i in range(0, len(wav), n)]
    if len(out) > 1 and len(out[-1]) < n // 2:
        out = out[:-1]
    return out


def _from_pretrained(cls, ckpt, dtype, **kw):
    try:
        return cls.from_pretrained(ckpt, dtype=dtype, **kw)
    except TypeError:  # transformers 4.x spelling
        return cls.from_pretrained(ckpt, torch_dtype=dtype, **kw)


class _AspectMixin:
    def _aspect_text(self, aspect, task) -> Optional[str]:
        """None -> plain recipe (plain mode, aspect-agnostic extraction, or 'overall')."""
        if self.mode == "plain" or aspect is None or aspect == OVERALL:
            return None
        return task.meta.get("aspect_text", {}).get(aspect, aspect)

    def _hash(self, *parts) -> str:
        return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


@MODELS.register("lco-omni-3b")
class LCOOmniEmbedding(_AspectMixin, EmbeddingModel):
    PLAIN = "Summarize the above audio in one word:"
    ASPECT = "Summarize the {c} of the above audio in one word:"

    def __init__(
        self,
        checkpoint: str = "LCO-Embedding/LCO-Embedding-Omni-3B-2605",
        mode: str = "aspect",
        template: str = ASPECT,
        chunk_seconds: Optional[float] = None,
        dtype: str = "bfloat16",
        chunk_batch: int = 4,
    ):
        super().__init__()
        if mode not in ("aspect", "plain"):
            raise ValueError("mode must be 'aspect' or 'plain'")
        self.checkpoint, self.mode, self.template, self.dtype_name = (
            checkpoint,
            mode,
            template,
            dtype,
        )
        self.chunk_seconds = (
            None if chunk_seconds in (None, 0) else float(chunk_seconds)
        )
        self.chunk_batch = int(chunk_batch)
        self.conditioned = self.audio_depends_on_aspect = mode == "aspect"
        self.sample_rate = 16000

    def prompt(self, aspect, task) -> str:
        c = self._aspect_text(aspect, task)
        summary = self.PLAIN if c is None else self.template.format(c=c)
        # identical to the model's sentence-transformers chat template for one audio input
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            "<|audio_bos|><|AUDIO|><|audio_eos|>\n"
            + summary
            + "<|im_end|>\n<|im_start|>assistant\n"
        )

    def cache_id(self):
        key = self.PLAIN if self.mode == "plain" else self.template
        chunk = "" if self.chunk_seconds is None else f"-chunk{self.chunk_seconds:g}"
        return f"lco/{self.checkpoint.replace('/', '_')}/{self.mode}-{self._hash(key, self.dtype_name)}{chunk}"

    def load(self, ctx: EvalContext):
        import torch
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        self._torch, self._device = torch, ctx.device
        self.model = _from_pretrained(
            Qwen2_5OmniThinkerForConditionalGeneration,
            self.checkpoint,
            getattr(torch, self.dtype_name),
            device_map=ctx.device,
        ).eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.checkpoint)
        self.processor.tokenizer.padding_side = (
            "left"  # last position = last real token
        )
        self.sample_rate = self.processor.feature_extractor.sampling_rate

    def extract(self, waveform, aspect, task):
        torch = self._torch
        text = self.prompt(aspect, task)
        embs = []
        chunks = _chunks(waveform, self.sample_rate, self.chunk_seconds)
        for i in range(0, len(chunks), self.chunk_batch):
            batch = chunks[i : i + self.chunk_batch]
            inputs = self.processor(
                text=[text] * len(batch), audio=batch, return_tensors="pt", padding=True
            )
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)
            with torch.inference_mode():
                out = self.model(**inputs, output_hidden_states=True)
            last = out.hidden_states[-1][:, -1].float()  # last-token pooling
            embs.append(torch.nn.functional.normalize(last, dim=-1).cpu().numpy())
        return np.concatenate(embs).mean(0)

    def describe(self):
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "mode": self.mode,
            "template": self.template,
            "chunk_seconds": self.chunk_seconds,
        }


@MODELS.register("embeddinggemma-2")
class EmbeddingGemma2(_AspectMixin, EmbeddingModel):
    ASPECT = "task: clustering | query: {c} of this music: <|audio|>"

    def __init__(
        self,
        checkpoint: str = "google/embeddinggemma-2",
        mode: str = "aspect",
        template: str = ASPECT,
        window_seconds: float = 10.0,
        dtype: str = "bfloat16",
        window_batch: int = 16,
    ):
        super().__init__()
        if mode not in ("aspect", "plain"):
            raise ValueError("mode must be 'aspect' or 'plain'")
        if "<|audio|>" not in template or "{c}" not in template:
            raise ValueError(
                "template must contain '{c}' and the '<|audio|>' placeholder"
            )
        if float(window_seconds) > 11.2:
            raise ValueError(
                "the processor caps one audio at 280 tokens x 40 ms = 11.2 s"
            )
        if dtype == "float16":
            raise ValueError(
                "the model card warns fp16 gives NaN/degraded embeddings; use bfloat16/float32"
            )
        self.checkpoint, self.mode, self.template, self.dtype_name = (
            checkpoint,
            mode,
            template,
            dtype,
        )
        self.window_seconds, self.window_batch = float(window_seconds), int(
            window_batch
        )
        self.conditioned = self.audio_depends_on_aspect = mode == "aspect"
        self.sample_rate = 16000

    def prompt(self, aspect, task) -> str:
        c = self._aspect_text(aspect, task)
        return "<|audio|>" if c is None else self.template.format(c=c)

    def cache_id(self):
        key = "<|audio|>" if self.mode == "plain" else self.template
        return (
            f"embeddinggemma2/{self.checkpoint.replace('/', '_')}/{self.mode}-"
            f"{self._hash(key, self.dtype_name)}-win{self.window_seconds:g}"
        )

    def load(self, ctx: EvalContext):
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.model = _from_pretrained(
            AutoModel,
            self.checkpoint,
            getattr(torch, self.dtype_name),
            device_map=ctx.device,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.checkpoint)
        self.sample_rate = self.processor.feature_extractor.sampling_rate

    def extract(self, waveform, aspect, task):
        torch = self._torch
        text = self.prompt(aspect, task)
        wins = _chunks(waveform, self.sample_rate, self.window_seconds)
        embs = []
        for i in range(0, len(wins), self.window_batch):
            batch = wins[i : i + self.window_batch]
            inputs = self.processor(
                text=[text] * len(batch),
                audio=batch,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
                padding=True,
            )
            inputs = inputs.to(self.model.device)
            with torch.inference_mode():
                h = self.model(**inputs).last_hidden_state.float()
            m = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(
                min=1
            )  # mean pooling incl. prompt (as its ST config)
            embs.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(embs).mean(0)

    def describe(self):
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "mode": self.mode,
            "template": self.template,
            "window_seconds": self.window_seconds,
        }
