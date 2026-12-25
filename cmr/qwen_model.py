"""Qwen2.5-Omni audio encoder, language adapters and duration-weighted pooling."""

import math
import os

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoTokenizer,
    Qwen2_5OmniThinkerForConditionalGeneration,
    WhisperFeatureExtractor,
)

from .audio import WindowCache

MODEL = "Qwen/Qwen2.5-Omni-3B"
SOURCE = os.environ.get("QWEN_MODEL", MODEL)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device)
        )
        self.up = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))
        return self.base(x) + self.scale * delta


class Encoder:
    window_samples = 4800000

    def __init__(self):
        model, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            SOURCE,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            output_loading_info=True,
        )
        assert not [
            k
            for k in info["missing_keys"]
            if "language_model" in k or "audio_tower" in k
        ]
        self.lm = lm = model.model.language_model.requires_grad_(False).cuda().train()
        self.tower = model.model.audio_tower.requires_grad_(False).cuda().eval()
        self.proj = self.tower.proj.float().requires_grad_(True)
        self.tower.proj = nn.Identity()
        for layer in lm.layers:
            for module in (layer.self_attn, layer.mlp):
                for key, m in list(module.named_children()):
                    if isinstance(m, nn.Linear):
                        setattr(module, key, LoRALinear(m, 64, 128).cuda())
        lm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        assert lm.is_gradient_checkpointing
        self.params = {k: v for k, v in lm.named_parameters() if v.requires_grad}
        self.params.update({"proj." + k: v for k, v in self.proj.named_parameters()})
        assert sum(x.numel() for x in self.params.values()) == 122357760
        self.tok = AutoTokenizer.from_pretrained(SOURCE)
        self.feat = WhisperFeatureExtractor(feature_size=128, chunk_length=300)
        self.prefix = self.text("<|im_start|>user\n<|audio_bos|>")

    def text(self, s):
        ids = self.tok.encode(s, add_special_tokens=False)
        return self.lm.embed_tokens(torch.tensor(ids, device="cuda"))

    def audio_features(self, windows):
        assert len(windows) == 1
        mel = self.feat(
            windows[0],
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        ).input_features
        lens = torch.tensor([mel.shape[-1]], device="cuda")
        z = self.tower(
            mel[0].cuda(), feature_lens=lens, aftercnn_lens=(lens + 1) // 2
        ).last_hidden_state
        assert 0 < len(z) <= 7500
        return [z]


class Cache(WindowCache):
    def features(self, b):
        self.populate(b.tracks)
        enc = self.encoder
        windows = []
        for i, (triplet, prompt) in enumerate(zip(b.triplets, b.prompts)):
            post = enc.text("<|audio_eos|>\n" + prompt + "<|im_end|>")
            for j, t in enumerate(
                triplet[:1] if getattr(self, "ranking_only", False) else triplet
            ):
                idx = int(b.tracks[t])
                self.cache.move_to_end(idx)
                clips, lens, _ = self.cache[idx]
                for clip, dur in zip(clips, lens):
                    windows.append((clip, post, 3 * i + j, dur))
        while self.bytes > self.cache_bytes:
            self.bytes -= self.cache.popitem(last=False)[1][2]
        windows.sort(key=lambda x: len(x[0]))

        def chunk_forward(x, ends):
            z = enc.lm(inputs_embeds=x, use_cache=False).last_hidden_state
            return F.normalize(
                z[torch.arange(len(x), device=x.device), ends].float(), dim=-1
            )

        parts = []
        length = 0
        width = getattr(self, "forward_width", 6)
        for start in range(0, len(windows), width):
            rows = []
            for clip, post, _, _ in windows[start : start + width]:
                audio = enc.proj(clip.cuda().float()).bfloat16()
                rows.append(torch.cat((enc.prefix, audio, post)))
            # Causal attention prevents later right padding affecting the gathered token.
            ends = torch.tensor([len(x) - 1 for x in rows], device="cuda")
            x = nn.utils.rnn.pad_sequence(rows, batch_first=True)
            length = max(length, x.shape[1])
            if len(windows) > 36 and torch.is_grad_enabled():
                z = torch.utils.checkpoint.checkpoint(
                    chunk_forward, x, ends, use_reentrant=False
                )
            else:
                z = chunk_forward(x, ends)
            parts.append(z)
        z = torch.cat(parts)
        owner = torch.tensor([w[2] for w in windows], device="cuda")
        weights = torch.tensor([w[3] / 4800000 for w in windows], device="cuda")
        summed = z.new_zeros((len(b.prompts) * 3, z.shape[-1])).index_add(
            0, owner, z * weights[:, None]
        )
        return (
            F.normalize(summed, dim=-1).view(len(b.prompts), 3, -1),
            len(windows),
            length,
        )
