"""ALM2Vec (cara-ai/ALM2Vec-FT / -PT): instruction-conditioned audio embedding model built on
MiDashengLM (Dasheng audio encoder + Qwen2.5 LM, LoRA-tuned, last-token pooling).

The instruction goes into the system prompt and the audio follows in the user turn, so the
same clip gets a different embedding for every instruction -- the audio analogue of TPIPS's
late-fusion model ("Represent the similarity of the image based on <c>.").

mode="aspect"  one embedding per (clip, aspect) with `template` (TPIPS wording, adapted);
               "overall" uses `overall_instruction` (TPIPS drops the "based on <c>" part).
mode="plain"   the model's own default document instruction for every aspect
               ("Represent the user's input.") -> aspect-agnostic control for the same model.

chunk_seconds  None (default): the whole input in one pass (= the 30 s clip). For full tracks
               use e.g. 30: non-overlapping 30 s chunks (a tail shorter than half a chunk is
               dropped), each embedded, L2-normalized, averaged.

Similarity = cosine of the (L2-normalized) embeddings.

Usage:
    python -m musim eval --task-dir data/baselines/tasks/mtt/odd_one_out --model alm2vec \
        -M mode=aspect -M chunk_seconds=30 --clip-seconds 0 --device cuda
"""

from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from ..registry import MODELS
from ..tasks.labels import OVERALL
from .base import EmbeddingModel, EvalContext

DEFAULT_TEMPLATE = "Represent the similarity of the music based on {c}."
DEFAULT_OVERALL = "Represent the similarity of the music."
PLAIN_INSTRUCTION = "Represent the user's input."  # ALM2Vec's own DOC_INSTRUCTION


@MODELS.register("alm2vec")
class ALM2Vec(EmbeddingModel):
    def __init__(
        self,
        checkpoint: str = "cara-ai/ALM2Vec-FT",
        mode: str = "aspect",
        template: str = DEFAULT_TEMPLATE,
        overall_instruction: str = DEFAULT_OVERALL,
        dtype: str = "bfloat16",
        chunk_seconds: Optional[float] = None,
        chunk_batch: int = 4,
    ):
        super().__init__()
        self.chunk_seconds = (
            None if chunk_seconds in (None, 0) else float(chunk_seconds)
        )
        self.chunk_batch = int(chunk_batch)
        if mode not in ("aspect", "plain"):
            raise ValueError("mode must be 'aspect' or 'plain'")
        if "{c}" not in template:
            raise ValueError("template must contain '{c}' (the aspect text)")
        self.checkpoint, self.mode, self.dtype_name = checkpoint, mode, dtype
        self.template, self.overall_instruction = template, overall_instruction
        self.conditioned = mode == "aspect"
        self.audio_depends_on_aspect = mode == "aspect"
        self.sample_rate = 16000  # the remote code's TARGET_SR

    def instruction(self, aspect: Optional[str], task) -> str:
        if self.mode == "plain" or aspect is None:
            return PLAIN_INSTRUCTION
        if aspect == OVERALL:
            return self.overall_instruction
        return self.template.format(
            c=task.meta.get("aspect_text", {}).get(aspect, aspect)
        )

    def cache_id(self) -> str:
        prompt_key = (
            PLAIN_INSTRUCTION
            if self.mode == "plain"
            else self.template + "|" + self.overall_instruction
        )
        h = hashlib.sha1(f"{prompt_key}|{self.dtype_name}".encode()).hexdigest()[:10]
        chunk = (
            "" if self.chunk_seconds is None else f"-chunk{self.chunk_seconds:g}"
        )  # unchanged id for the default
        return f"alm2vec/{self.checkpoint.replace('/', '_')}/{self.mode}-{h}{chunk}"

    def load(self, ctx: EvalContext) -> None:
        import torch
        from transformers import AutoModel

        self._torch, self._device = torch, ctx.device
        self._dtype = getattr(torch, self.dtype_name)
        try:
            self.model = AutoModel.from_pretrained(
                self.checkpoint, trust_remote_code=True, dtype=self._dtype
            )
        except TypeError:  # transformers 4.x spelling
            self.model = AutoModel.from_pretrained(
                self.checkpoint, trust_remote_code=True, torch_dtype=self._dtype
            )
        self.model = self.model.to(ctx.device).eval()

    def _chunks(self, waveform: np.ndarray) -> list[np.ndarray]:
        if self.chunk_seconds is None:
            return [waveform]
        n = int(self.chunk_seconds * self.sample_rate)
        chunks = [waveform[i : i + n] for i in range(0, len(waveform), n)]
        if len(chunks) > 1 and len(chunks[-1]) < n // 2:
            chunks = chunks[:-1]  # drop a too-short tail
        return chunks

    def extract(self, waveform: np.ndarray, aspect, task) -> np.ndarray:
        torch = self._torch
        chunks = [
            torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32))
            for c in self._chunks(waveform)
        ]
        # the remote code feeds float32 mel features into the encoder; autocast lets a
        # bf16/fp16-loaded model (~15 GB instead of ~31 GB in fp32) accept them
        use_amp = self._dtype != torch.float32 and str(self._device).startswith("cuda")
        embs = []
        for i in range(0, len(chunks), self.chunk_batch):
            with torch.autocast(device_type="cuda", dtype=self._dtype, enabled=use_amp):
                e = self.model.encode(
                    audio=chunks[i : i + self.chunk_batch],
                    task="document",
                    instruction=self.instruction(aspect, task),
                    normalize=True,
                    device=self._device,
                )
            embs.append(e.float().cpu().numpy())
        emb = np.concatenate(embs).mean(
            0
        )  # mean of unit vectors; cosine later renormalizes
        return emb

    def describe(self):
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "mode": self.mode,
            "chunk_seconds": self.chunk_seconds,
            "template": self.template,
            "overall_instruction": self.overall_instruction,
            "dtype": self.dtype_name,
        }
