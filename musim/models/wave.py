"""WAVE-7B (tsinghua-ee/WAVE-7B; Tang et al., ICLR 2026): instruction-conditioned audio-visual
embeddings from Qwen2.5-Omni-7B + a second audio encoder (BEATs).

Inference replicates the authors' pipeline (TCL606/WAVE: qwenvl/data/data_qwen.py + the
`pred_embeds=True` path of hf_remote_code/modeling_qwen2_5_omni.py):

  * text = the USER TURN ONLY (their retrieval mode strips system/assistant):
        "<|audio_bos|><|AUDIO|><|audio_eos|>{prompt}<|im_end|>"
    with <|AUDIO|> expanded to 2 x n_whisper_tokens (Whisper and BEATs features are
    interleaved one-to-one, so every audio token is doubled).
  * Whisper log-mel features per <=300 s segment (padding="max_length", 300 s window),
    plus the raw 16 kHz waveform (`input_raw_wav`) for BEATs.
  * embedding = MLP(concat of the last token's hidden state from ALL layers) ("all_layer").
  * BEATs backbone weights are NOT in the checkpoint: BEATs_iter3_plus_AS2M.pt from the same
    HF repo is loaded into `model.beats` after from_pretrained (as their train script does).

Prompts: plain = their retrieval prompt "Please describe the audio."; aspect =
"Please describe the {genre|instrumentation|mood and theme} of the audio." (WAVE pairs every
non-text input with a text prompt and was trained with question-style prompts for QA).

!! The remote code was written for transformers==4.51.3 (their requirements.txt). It is
   unlikely to load under transformers 5.x -- run this model from a separate env.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
from typing import Optional

import numpy as np

from ..registry import MODELS
from ..tasks.labels import OVERALL
from .base import EmbeddingModel, EvalContext

SR = 16000
SEG_SECONDS = 300  # their audio pipeline / remote code work in <= 300 s segments


@MODELS.register("wave-7b")
class WAVE7B(EmbeddingModel):
    PLAIN = "Please describe the audio."
    ASPECT = "Please describe the {c} of the audio."

    def __init__(
        self,
        checkpoint: str = "tsinghua-ee/WAVE-7B",
        mode: str = "aspect",
        template: str = ASPECT,
        chunk_seconds: Optional[float] = None,
        dtype: str = "bfloat16",
        beats_file: str = "BEATs_iter3_plus_AS2M.pt",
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
        if self.chunk_seconds is not None and self.chunk_seconds > SEG_SECONDS:
            raise ValueError(
                f"chunk_seconds must be <= {SEG_SECONDS} (their BEATs/feature pipeline limit)"
            )
        self.beats_file = beats_file
        self.conditioned = self.audio_depends_on_aspect = mode == "aspect"
        self.sample_rate = SR

    # ---- prompts / cache
    def prompt(self, aspect, task) -> str:
        if self.mode == "plain" or aspect is None or aspect == OVERALL:
            return self.PLAIN
        return self.template.format(
            c=task.meta.get("aspect_text", {}).get(aspect, aspect)
        )

    def cache_id(self):
        key = self.PLAIN if self.mode == "plain" else self.template
        h = hashlib.sha1(f"{key}|{self.dtype_name}".encode()).hexdigest()[:10]
        chunk = "" if self.chunk_seconds is None else f"-chunk{self.chunk_seconds:g}"
        return f"wave/{self.checkpoint.replace('/', '_')}/{self.mode}-{h}{chunk}"

    # ---- model
    def load(self, ctx: EvalContext):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor

        self._torch, self._device = torch, ctx.device
        dtype = getattr(torch, self.dtype_name)
        # Only two parts of their processor are needed. (Under transformers 4.51 AutoProcessor
        # silently falls back to the bare tokenizer, so load the parts directly.)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.checkpoint, trust_remote_code=True
        )
        self.fe = WhisperFeatureExtractor.from_pretrained(
            self.checkpoint
        )  # 300 s window (chunk_length=300)
        self.audio_token = "<|AUDIO|>"
        for t in (self.audio_token, "<|audio_bos|>", "<|audio_eos|>", "<|im_end|>"):
            ids = self.tokenizer.convert_tokens_to_ids(t)
            if ids is None or ids == self.tokenizer.unk_token_id:
                raise RuntimeError(
                    f"tokenizer of {self.checkpoint} has no special token {t}"
                )
        if self.fe.n_samples != SEG_SECONDS * SR:
            raise RuntimeError(
                f"unexpected Whisper window {self.fe.n_samples / SR:.0f} s (expected {SEG_SECONDS} s)"
            )
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = AutoModel.from_pretrained(
                self.checkpoint, trust_remote_code=True, torch_dtype=dtype
            )
        if not getattr(self.model, "use_beats", False):
            raise RuntimeError(
                "WAVE model was built without BEATs (config.audio_config.beats_cfg missing)"
            )
        path = hf_hub_download(self.checkpoint, self.beats_file)
        try:  # tensors + a plain cfg dict: loadable without unpickling arbitrary objects
            sd = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"could not load {path} with weights_only=True ({e}); inspect the file "
                "before loading it with weights_only=False"
            ) from e
        missing, unexpected = self.model.beats.load_state_dict(
            sd["model"], strict=False
        )
        if missing:
            raise RuntimeError(
                f"BEATs weights incomplete: {len(missing)} missing keys, e.g. {missing[:3]}"
            )
        self.model = self.model.to(ctx.device).eval()
        if type(
            self.model
        ).__name__ != "Qwen2_5OmniThinkerForConditionalGeneration" or not hasattr(
            self.model, "classify_linear"
        ):
            raise RuntimeError(
                f"AutoModel did not load WAVE's remote thinker class (got {type(self.model).__name__})"
            )

    def _features(self, wav: np.ndarray):
        """Their process_audio(): Whisper features per <=300 s segment + #Whisper tokens."""
        torch = self._torch
        feats, masks, n_tok = [], [], 0
        for k in range(0, len(wav), SEG_SECONDS * SR):
            seg = wav[k : k + SEG_SECONDS * SR]
            if len(seg) < SR:
                seg = np.pad(seg, (0, SR - len(seg)))
            fi = self.fe(
                seg,
                sampling_rate=SR,
                padding="max_length",
                return_attention_mask=True,
                return_tensors="pt",
            )
            attn = fi.pop("attention_mask")
            masks.append(attn)
            feats.append(fi.pop("input_features"))
            lengths = (attn.sum(-1) - 1) // 2 + 1
            n_tok += int(((lengths - 2) // 2 + 1).sum())
        return torch.cat(feats, 0), torch.cat(masks, 0), n_tok

    def _embed_one(self, wav: np.ndarray, prompt: str) -> np.ndarray:
        torch = self._torch
        if len(wav) < SR:  # their pipeline pads audio to >= 1 s
            wav = np.pad(wav, (0, SR - len(wav)))
        input_features, feature_mask, n_tok = self._features(wav)
        text = f"<|audio_bos|>{self.audio_token * (2 * n_tok)}<|audio_eos|>{prompt}<|im_end|>"
        tok = self.tokenizer(
            [text], return_tensors="pt", padding=True, padding_side="left"
        )
        dev = self.model.device
        with (
            torch.inference_mode(),
            contextlib.redirect_stdout(io.StringIO()),
        ):  # remote code prints shapes
            out = self.model(
                input_ids=tok["input_ids"].to(dev),
                attention_mask=tok["attention_mask"].to(dev),
                input_features=input_features.to(dev, self.model.dtype),
                feature_attention_mask=feature_mask.to(dev),
                input_raw_wav=[
                    torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(
                        dev
                    )
                ],
                use_audio_in_video=False,
                pred_embeds=True,
            )
        emb = out["mllm_embeds"][0].float()
        return torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()

    def extract(self, waveform, aspect, task):
        prompt = self.prompt(aspect, task)
        if self.chunk_seconds is None:
            if len(waveform) > SEG_SECONDS * SR:
                raise ValueError(
                    "input > 300 s: use chunk_seconds (e.g. 30) for full tracks"
                )
            return self._embed_one(waveform, prompt)
        n = int(self.chunk_seconds * SR)
        chunks = [waveform[i : i + n] for i in range(0, len(waveform), n)]
        if len(chunks) > 1 and len(chunks[-1]) < n // 2:
            chunks = chunks[:-1]
        return np.mean([self._embed_one(c, prompt) for c in chunks], axis=0)

    def describe(self):
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "mode": self.mode,
            "template": self.template,
            "chunk_seconds": self.chunk_seconds,
        }
