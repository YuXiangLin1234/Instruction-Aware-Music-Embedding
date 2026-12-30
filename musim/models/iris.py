"""IRIS-Embed-Qwen2.5-Omni-3B (lca0503/IRIS-Embed-Qwen2.5-Omni-3B): instruction-aware SPEECH
embedding model (Qwen2.5-Omni-3B thinker + LoRA). Its distinctive part: a MiniLM text encoder
reads the instruction and predicts softmax weights over the 33 audio-encoder states
(instruction-routed layer weighting) before the audio projection.

Usage follows the model card exactly:
  query (instruction) side : user content "Instruction: {instruction}\\nQuery: " + <audio>,
                             MiniLM router input = the instruction (processor kwarg audio_weight_text)
  document side            : user content "Document: " + <audio>, router input = None
  embedding                : last non-padding token of the final LLM layer, L2-normalized

Modes (same design as the other instruction embedders):
  aspect  every clip is encoded on the query side with
          "Find music with the same {aspect} as the query." ("overall" -> plain)
  plain   every clip is encoded on the document side ("Document: ")
Both sides of a comparison use the same encoding, so cosine similarities are symmetric.

The model was trained on speech, so music is out of domain for it. The card pins
transformers==5.8.1; the remote code may or may not load under other versions.
"""

from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from ..registry import MODELS
from ..tasks.labels import OVERALL
from .base import EmbeddingModel, EvalContext


@MODELS.register("iris-omni-3b")
class IRISEmbed(EmbeddingModel):
    ASPECT = "Find music with the same {c} as the query."

    def __init__(
        self,
        checkpoint: str = "lca0503/IRIS-Embed-Qwen2.5-Omni-3B",
        mode: str = "aspect",
        template: str = ASPECT,
        chunk_seconds: Optional[float] = None,
        dtype: str = "bfloat16",
    ):
        super().__init__()
        if mode not in ("aspect", "plain"):
            raise ValueError("mode must be 'aspect' or 'plain'")
        if "{c}" not in template:
            raise ValueError("template must contain '{c}'")
        self.checkpoint, self.mode, self.template, self.dtype_name = (
            checkpoint,
            mode,
            template,
            dtype,
        )
        self.chunk_seconds = (
            None if chunk_seconds in (None, 0) else float(chunk_seconds)
        )
        self.conditioned = self.audio_depends_on_aspect = mode == "aspect"
        self.sample_rate = 16000

    def instruction(self, aspect, task) -> Optional[str]:
        """None -> document side (plain mode, aspect-agnostic extraction, or 'overall')."""
        if self.mode == "plain" or aspect is None or aspect == OVERALL:
            return None
        return self.template.format(
            c=task.meta.get("aspect_text", {}).get(aspect, aspect)
        )

    def cache_id(self):
        key = "Document" if self.mode == "plain" else self.template
        h = hashlib.sha1(f"{key}|{self.dtype_name}".encode()).hexdigest()[:10]
        chunk = "" if self.chunk_seconds is None else f"-chunk{self.chunk_seconds:g}"
        return f"iris/{self.checkpoint.replace('/', '_')}/{self.mode}-{h}{chunk}"

    def load(self, ctx: EvalContext):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self._torch = torch
        kw = dict(
            trust_remote_code=True, device_map=ctx.device, attn_implementation="sdpa"
        )
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.checkpoint, dtype=getattr(torch, self.dtype_name), **kw
            )
        except TypeError:  # transformers 4.x spelling
            self.model = AutoModelForCausalLM.from_pretrained(
                self.checkpoint, torch_dtype=getattr(torch, self.dtype_name), **kw
            )
        self.model = self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint,
            revision=getattr(self.model.config, "_commit_hash", None) or "main",
            trust_remote_code=True,
        )
        if type(self.processor).__name__ != "IrisQwen2_5OmniProcessor":
            raise RuntimeError(
                f"AutoProcessor did not load IRIS's remote processor (got {type(self.processor).__name__})"
            )
        self.sample_rate = self.processor.feature_extractor.sampling_rate

    def _embed(self, audio: np.ndarray, instruction: Optional[str]) -> np.ndarray:
        torch = self._torch
        prefix = (
            "Document: "
            if instruction is None
            else f"Instruction: {instruction}\nQuery: "
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prefix},
                    {"type": "audio", "audio": audio},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"audio_weight_text": instruction},
        ).to(self.model.device)
        with torch.inference_mode():
            out = self.model(
                **inputs, output_hidden_states=True, return_dict=True, use_cache=False
            )
        mask = inputs["attention_mask"]
        last = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)  # last non-padding token
        rows = torch.arange(mask.shape[0], device=mask.device)
        emb = out.hidden_states[-1][rows, last].float()
        return torch.nn.functional.normalize(emb, dim=-1, eps=1e-8)[0].cpu().numpy()

    def extract(self, waveform, aspect, task):
        instr = self.instruction(aspect, task)
        if self.chunk_seconds is None:
            return self._embed(waveform, instr)
        n = int(self.chunk_seconds * self.sample_rate)
        chunks = [waveform[i : i + n] for i in range(0, len(waveform), n)]
        if len(chunks) > 1 and len(chunks[-1]) < n // 2:
            chunks = chunks[:-1]
        return np.mean([self._embed(c, instr) for c in chunks], axis=0)

    def describe(self):
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "mode": self.mode,
            "template": self.template,
            "chunk_seconds": self.chunk_seconds,
        }
