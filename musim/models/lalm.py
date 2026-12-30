"""Large audio-language models (LALMs) as zero-shot similarity judges -- the audio analogues
of TPIPS's VLM baselines. Two protocols x two backends:

  protocol   | what the model is asked                                       | TPIPS counterpart
  -----------+---------------------------------------------------------------+---------------------------
  triplet    | 3 clips: "Which clip is the most different ... ? A, B or C"   | triplet VLM (appendix)
  pairwise   | 2 clips: "Rate how similar ... on a scale of 0 to 10."        | VLM-as-judge 0-10 (main)

  backend         | checkpoint (default)             | how several clips are presented
  ----------------+----------------------------------+------------------------------------------------
  music-flamingo  | nvidia/music-flamingo-2601-hf    | ONE waveform (clips joined by 1 s silence) +
                  |                                  | timestamps in the prompt: its chat template /
                  |                                  | processor accept a single audio per sample
  qwen-omni       | Qwen/Qwen2.5-Omni-3B / -7B       | separate audio inputs ("Clip A: <audio> Clip B:
                  |                                  | <audio> ..."), natively supported by Qwen-Omni

Registered models (name = model family + version + size, so results stay unambiguous):
    triplet  (odd_one_out only):  music-flamingo,          qwen2.5-omni-3b,          qwen2.5-omni-7b
    pairwise (any task):          music-flamingo-pairwise, qwen2.5-omni-3b-pairwise, qwen2.5-omni-7b-pairwise
(Qwen3-Omni uses different transformers classes -- add a backend before registering it.)

Answers are never parsed from free text: one forward pass, then the next-token distribution
over the answer tokens ("A"/"B"/"C", or the digits). Pairwise score = expected rating; "10"
is two tokens for these tokenizers, so P(10) = P("1") * P("0" | "1") from a second pass.
Both protocols average over clip orderings (triplet: 6 permutations; pairwise: both orders,
as TPIPS does). Every (instance|pair, ordering) result is cached as JSONL, so jobs resume.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..audio import load_clip
from ..registry import MODELS
from ..tasks.labels import OVERALL
from .base import EvalContext, OddOneOutJudge, SimilarityModel

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **_):
        return x


LETTERS = "ABC"
NUMBER_WORDS = {2: "two", 3: "three"}


# ============================================================================ backends


class LALMBackend:
    """Turns (clips, question) into model inputs and returns next-token logits."""

    name = "base"
    default_checkpoint = ""
    sample_rate = 16000

    def __init__(
        self,
        checkpoint: str,
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        gap_seconds: float = 1.0,
    ):
        self.checkpoint = checkpoint or self.default_checkpoint
        self.dtype_name, self.load_in_4bit, self.gap_seconds = (
            dtype,
            load_in_4bit,
            gap_seconds,
        )
        self.loaded = False

    # -- to implement
    def _load_model(self, ctx: EvalContext): ...
    def conversation(self, clips: list[np.ndarray], question: str) -> list[dict]: ...
    def _encode(self, convs: list[list[dict]]): ...
    def _forward(self, inputs): ...

    # -- shared
    def describe(self) -> dict:
        return {
            "backend": self.name,
            "checkpoint": self.checkpoint,
            "dtype": self.dtype_name,
        }

    def load(self, ctx: EvalContext):
        if self.loaded:
            return
        import torch

        self.torch = torch
        self.dtype = getattr(torch, self.dtype_name)
        self._load_model(ctx)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"  # position -1 = real last token
        self.loaded = True

    def _model_kwargs(self, ctx):
        import transformers

        kw = {"device_map": ctx.device}
        if self.load_in_4bit:
            kw["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=self.dtype
            )
        return kw

    def _from_pretrained(self, cls, **kw):
        try:
            return cls.from_pretrained(self.checkpoint, dtype=self.dtype, **kw)
        except TypeError:  # transformers 4.x spelling
            return cls.from_pretrained(self.checkpoint, torch_dtype=self.dtype, **kw)

    def token_id(self, s: str) -> int:
        ids = self.tokenizer.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(
                f"{s!r} is not a single token for {self.checkpoint}: {ids}"
            )
        return ids[0]

    def encode(self, convs):
        return self._encode(convs)

    def last_logits(self, inputs, append_token: int | None = None):
        """(B, V) logits of the next token; optionally after appending one token to every row."""
        torch = self.torch
        if append_token is not None:
            inputs = dict(inputs)
            ids = inputs["input_ids"]
            inputs["input_ids"] = torch.cat(
                [ids, torch.full_like(ids[:, :1], append_token)], dim=1
            )
            am = inputs["attention_mask"]
            inputs["attention_mask"] = torch.cat(
                [am, torch.ones_like(am[:, :1])], dim=1
            )
        with torch.inference_mode():
            out = self._forward(inputs)
        return out.logits[:, -1, :].float()

    def generate_text(self, conv, max_new_tokens=40) -> str:
        return self.generate_texts([conv], max_new_tokens)[0]

    def generate_texts(self, convs, max_new_tokens=40) -> list[str]:
        """Greedy decoding for a batch of conversations (left-padded)."""
        inputs = self._encode(convs)
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        return [
            t.strip()
            for t in self.processor.batch_decode(
                out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
        ]

    @staticmethod
    def text_conversation(text: str) -> list[dict]:
        """Text-only user turn (used by the caption protocols' second stage)."""
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]

    @staticmethod
    def question_text(conv) -> str:
        return conv[-1]["content"][-1]["text"]


class MusicFlamingoBackend(LALMBackend):
    name = "music-flamingo"
    default_checkpoint = "nvidia/music-flamingo-2601-hf"
    MODEL_CLASSES = {
        "musicflamingo": "MusicFlamingoForConditionalGeneration",
        "audioflamingo3": "AudioFlamingo3ForConditionalGeneration",
    }

    def _load_model(self, ctx):
        import transformers
        from transformers import AutoConfig, AutoProcessor

        try:
            cfg = AutoConfig.from_pretrained(self.checkpoint)
        except (KeyError, ValueError) as e:
            raise RuntimeError(
                f"transformers {transformers.__version__} doesn't know {self.checkpoint}'s architecture; "
                "upgrade transformers (git main) or use checkpoint=nvidia/music-flamingo-hf"
            ) from e
        cls = getattr(transformers, self.MODEL_CLASSES.get(cfg.model_type, ""), None)
        if cls is None:
            raise RuntimeError(
                f"no transformers class for model_type={cfg.model_type!r}; upgrade transformers"
            )
        self.model = self._from_pretrained(cls, **self._model_kwargs(ctx)).eval()
        self.processor = AutoProcessor.from_pretrained(self.checkpoint)
        self.sample_rate = self.processor.feature_extractor.sampling_rate

    def conversation(self, clips, question):
        if (
            len(clips) == 1
        ):  # a single clip (captioning): just the audio and the instruction
            # Its audio encoder needs >= one full 30 s window (1500 positions): a shorter batch
            # (e.g. MagnaTagATune's 29.1 s clips) fails with "size of tensor a (1456) must match
            # ... (1500)". Pad with trailing silence; multi-clip inputs are always longer.
            clip = clips[0]
            n = int(
                getattr(self.processor.feature_extractor, "chunk_length", 30)
                * self.sample_rate
            )
            if len(clip) < n:
                clip = np.pad(clip, (0, n - len(clip)))
            return [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": clip},
                        {"type": "text", "text": question},
                    ],
                }
            ]
        # Its processor takes ONE audio per sample -> join clips with silence, give timestamps.
        # (Text kept identical to the original triplet implementation so its caches stay valid.)
        gap = np.zeros(int(self.gap_seconds * self.sample_rate), dtype=np.float32)
        parts, spans, t = [], [], 0.0
        for k, s in enumerate(clips):
            if k:
                parts.append(gap)
                t += len(gap) / self.sample_rate
            spans.append((t, t + len(s) / self.sample_rate))
            parts.append(s)
            t = spans[-1][1]
        layout = ", ".join(
            f"Clip {LETTERS[k]} ({a:.0f}-{b:.0f} s)" for k, (a, b) in enumerate(spans)
        )
        text = (
            f"The audio contains {NUMBER_WORDS[len(clips)]} music clips separated by "
            f"{self.gap_seconds:g} second(s) of silence: {layout}. " + question
        )
        return [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": np.concatenate(parts)},
                    {"type": "text", "text": text},
                ],
            }
        ]

    def _encode(self, convs):
        inputs = self.processor.apply_chat_template(
            convs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device, dtype=self.model.dtype)

    def _forward(self, inputs):
        try:
            return self.model(**inputs, logits_to_keep=1)
        except TypeError:
            return self.model(**inputs)


class QwenOmniBackend(LALMBackend):
    name = "qwen-omni"
    default_checkpoint = "Qwen/Qwen2.5-Omni-3B"

    def _load_model(self, ctx):
        from transformers import (
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniProcessor,
        )

        full = self._from_pretrained(
            Qwen2_5OmniForConditionalGeneration, **self._model_kwargs(ctx)
        )
        if hasattr(full, "disable_talker"):
            full.disable_talker()  # text answers only; frees the speech-generation weights
        self.model = (
            full.thinker.eval()
        )  # the text-generating part: logits + generate()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.checkpoint)
        self.sample_rate = self.processor.feature_extractor.sampling_rate

    def conversation(self, clips, question):
        if (
            len(clips) == 1
        ):  # a single clip (captioning): just the audio and the instruction
            return [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": clips[0]},
                        {"type": "text", "text": question},
                    ],
                }
            ]
        # Qwen-Omni takes several audios per turn: present each clip separately.
        content = []
        for k, s in enumerate(clips):
            content.append({"type": "text", "text": f"Clip {LETTERS[k]}:"})
            content.append({"type": "audio", "audio": s})
        content.append({"type": "text", "text": question})
        return [{"role": "user", "content": content}]

    def _encode(self, convs):
        texts = [
            self.processor.apply_chat_template(
                c, add_generation_prompt=True, tokenize=False
            )
            for c in convs
        ]
        audios = [
            part["audio"]
            for c in convs
            for m in c
            for part in m["content"]
            if part.get("type") == "audio"
        ]
        inputs = self.processor(
            text=texts, audio=audios or None, return_tensors="pt", padding=True
        )
        return inputs.to(self.model.device, dtype=self.model.dtype)

    def _forward(self, inputs):
        try:
            return self.model(**inputs, logits_to_keep=1)
        except TypeError:
            return self.model(**inputs)


BACKENDS = {b.name: b for b in (MusicFlamingoBackend, QwenOmniBackend)}


# ============================================================================ shared judge logic


class _ClipMixin:
    """Common config, clip loading and cache-file handling for both protocols."""

    def _init_common(
        self,
        backend: str,
        checkpoint,
        segment_seconds,
        gap_seconds,
        batch_size,
        dtype,
        load_in_4bit,
        debug,
    ):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {sorted(BACKENDS)}")
        self.backend = BACKENDS[backend](
            checkpoint or self.CHECKPOINT,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
            gap_seconds=float(gap_seconds),
        )
        self.segment_seconds, self.gap_seconds = float(segment_seconds), float(
            gap_seconds
        )
        self.batch_size, self.debug = int(batch_size), int(debug)

    def _criterion(self, aspect, task, overall_text: str) -> str:
        if aspect == OVERALL:
            return overall_text
        return " in terms of " + task.meta.get("aspect_text", {}).get(aspect, aspect)

    def _segment_fn(self, task, ctx):
        @lru_cache(maxsize=512)
        def segment(item_id: str) -> np.ndarray:
            item = task.items[item_id]
            wav = load_clip(
                ctx.resolve(task, item),
                self.backend.sample_rate,
                ctx.clip,
                item.duration,
            )
            n = int(self.segment_seconds * self.backend.sample_rate)
            if len(wav) > n:
                s = (len(wav) - n) // 2
                wav = wav[s : s + n]
            return wav

        return segment

    def _read_cache(self, path):
        done = {}
        if path is not None and path.exists():
            for line in open(path):
                r = _json_line(line)
                if r is not None:
                    done[r["key"]] = r["p"]
        return done

    def _run_jobs(
        self, jobs, make_conv, score_batch, cache_path, done, label, debug_label
    ):
        """jobs: list of (key, payload); make_conv(payload) -> conversation."""
        if not jobs:
            return
        fh = None
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(cache_path, "a")
        try:
            for i in tqdm(range(0, len(jobs), self.batch_size), desc=label):
                batch = jobs[i : i + self.batch_size]
                convs = [make_conv(p) for _, p in batch]
                if i < self.debug * self.batch_size:
                    text = self.backend.generate_text(convs[0])
                    print(
                        f"[{label} debug] {debug_label(batch[0][1])}\n  question: "
                        f"{self.backend.question_text(convs[0])}\n  free-form answer: {text!r}",
                        file=sys.stderr,
                    )
                for (key, _), p in zip(batch, score_batch(convs)):
                    done[key] = [float(x) for x in p]
                    if fh:
                        fh.write(json.dumps({"key": key, "p": done[key]}) + "\n")
                if fh:
                    fh.flush()
        finally:
            if fh:
                fh.close()

    def describe(self):
        return {
            **super().describe(),
            **self.backend.describe(),
            "segment_seconds": self.segment_seconds,
            "gap_seconds": self.gap_seconds,
        }


def _json_line(line: str):
    """Parse one cache line; None for a truncated/garbled line (a job killed mid-write, or two
    jobs appending to the same file). The skipped entry is simply recomputed."""
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


# ============================================================================ triplet protocol


def _orders(n: int):
    return {
        1: [(0, 1, 2)],
        3: [(0, 1, 2), (1, 2, 0), (2, 0, 1)],
        6: list(itertools.permutations(range(3))),
    }[n]


class LALMTripletJudge(_ClipMixin, OddOneOutJudge):
    """3 clips -> P(odd = A/B/C) from next-token logits, averaged over clip orderings."""

    BACKEND = "music-flamingo"
    CHECKPOINT = None  # None -> the backend's default

    def __init__(
        self,
        checkpoint: str | None = None,
        segment_seconds: float = 30.0,
        gap_seconds: float = 1.0,
        n_orders: int = 6,
        batch_size: int = 2,
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        debug: int = 2,
        packing: str = "concat",
    ):
        OddOneOutJudge.__init__(self)
        if packing != "concat":
            raise ValueError(
                "only packing='concat' (the historical default) is accepted; Qwen-Omni "
                "always uses separate audio inputs, Music Flamingo always concatenates"
            )
        self._init_common(
            self.BACKEND,
            checkpoint,
            segment_seconds,
            gap_seconds,
            batch_size,
            dtype,
            load_in_4bit,
            debug,
        )
        self.orders = _orders(int(n_orders))

    def question(self, aspect, task) -> str:
        return (
            f"Which clip is the most different from the other two{self._criterion(aspect, task, '')}? "
            "Answer with a single letter: A, B, or C."
        )

    def _cache_file(self, task, ctx):
        if ctx.cache_dir is None:
            return None
        b = self.backend
        if (
            b.name == "music-flamingo"
        ):  # same key/location as the original implementation
            key = json.dumps(
                [
                    b.checkpoint,
                    "concat",
                    self.segment_seconds,
                    self.gap_seconds,
                    ctx.clip.key,
                ],
                sort_keys=True,
            )
            return (
                ctx.cache_dir
                / "music_flamingo"
                / hashlib.sha1(key.encode()).hexdigest()[:12]
                / f"{task.name}.jsonl"
            )
        key = json.dumps(
            [
                "triplet",
                b.name,
                b.checkpoint,
                self.segment_seconds,
                self.gap_seconds,
                ctx.clip.key,
            ]
        )
        return (
            ctx.cache_dir
            / "lalm"
            / hashlib.sha1(key.encode()).hexdigest()[:12]
            / f"{task.name}.jsonl"
        )

    def prepare(self, task, ctx: EvalContext):
        cache = self._cache_file(task, ctx)
        done = self._read_cache(cache)
        okey = lambda iid, o: f"{iid}|{''.join(map(str, o))}"
        jobs = [
            (okey(inst["id"], o), (inst, o))
            for inst in task.instances
            for o in self.orders
            if okey(inst["id"], o) not in done
        ]
        jobs.sort(key=lambda j: (tuple(j[1][0]["items"]), j[1][0]["aspect"], j[1][1]))
        label = f"{self.backend.name}-{self.PROTOCOL}"
        print(
            f"[{label}] {len(task.instances)} instances x {len(self.orders)} orders: "
            f"{len(task.instances) * len(self.orders) - len(jobs)} cached, {len(jobs)} to run",
            file=sys.stderr,
        )
        if jobs:
            self.backend.load(ctx)
            make_conv = self._conv_factory(task, ctx, [p for _, p in jobs])
            letter_ids = [self.backend.token_id(L) for L in LETTERS]

            def score_batch(convs):
                logits = self.backend.last_logits(self.backend.encode(convs))[
                    :, letter_ids
                ]
                return self.backend.torch.softmax(logits, dim=-1).cpu().numpy()

            self._run_jobs(
                jobs,
                make_conv,
                score_batch,
                cache,
                done,
                label,
                lambda p: f"{p[0]['id']} aspect={p[0]['aspect']} order={p[1]} target={p[0]['target']}",
            )
        self.odd_probs = {}
        for inst in task.instances:
            acc = np.zeros(3)
            for o in self.orders:
                p = done[okey(inst["id"], o)]
                for pos, k in enumerate(o):
                    acc[k] += p[pos]
            self.odd_probs[inst["id"]] = (acc / len(self.orders)).tolist()

    PROTOCOL = "triplet"

    def _conv_factory(self, task, ctx, payloads):
        """payload (instance, order) -> conversation. Audio version: the clips themselves."""
        seg = self._segment_fn(task, ctx)

        def make_conv(payload):
            inst, order = payload
            return self.backend.conversation(
                [seg(inst["items"][k]) for k in order],
                self.question(inst["aspect"], task),
            )

        return make_conv

    def describe(self):
        return {
            **super().describe(),
            "protocol": self.PROTOCOL,
            "n_orders": len(self.orders),
        }


@MODELS.register("music-flamingo")
class MusicFlamingoTriplet(LALMTripletJudge):
    BACKEND = "music-flamingo"


# Qwen-Omni models: one registered name per checkpoint (family-version-size).
QWEN_OMNI_CHECKPOINTS = {
    "qwen2.5-omni-3b": "Qwen/Qwen2.5-Omni-3B",
    "qwen2.5-omni-7b": "Qwen/Qwen2.5-Omni-7B",
}


# ============================================================================ pairwise protocol


class LALMPairwiseJudge(_ClipMixin, SimilarityModel):
    """2 clips -> expected 0..scale_max similarity rating (TPIPS's VLM-as-judge baseline).
    similarity(a, b) = mean rating over both clip orders. Works for every task type; for
    retrieval the number of pairs is queries x gallery, so a cap (max_pairs) guards against
    accidentally launching millions of LALM calls."""

    BACKEND = "music-flamingo"
    CHECKPOINT = None
    conditioned = True

    def __init__(
        self,
        checkpoint: str | None = None,
        segment_seconds: float = 30.0,
        gap_seconds: float = 1.0,
        both_orders: bool = True,
        scale_max: int = 10,
        batch_size: int = 2,
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        debug: int = 2,
        max_pairs: int = 50000,
    ):
        self._init_common(
            self.BACKEND,
            checkpoint,
            segment_seconds,
            gap_seconds,
            batch_size,
            dtype,
            load_in_4bit,
            debug,
        )
        if not 1 <= int(scale_max) <= 10:
            raise ValueError("scale_max must be in 1..10")
        self.both_orders, self.scale_max, self.max_pairs = (
            bool(both_orders),
            int(scale_max),
            int(max_pairs),
        )
        self._sim: dict[tuple, float] = {}

    def question(self, aspect, task) -> str:
        return (
            f"Rate how similar these two music clips are{self._criterion(aspect, task, ' overall')} "
            f"on a scale of 0 to {self.scale_max}. Answer with a single number."
        )

    def _cache_file(self, task, ctx):
        if ctx.cache_dir is None:
            return None
        b = self.backend
        key = json.dumps(
            [
                "pairwise",
                b.name,
                b.checkpoint,
                self.segment_seconds,
                self.gap_seconds,
                self.scale_max,
                ctx.clip.key,
            ]
        )
        # keyed by item ids + aspect, not by task -> shared across odd_one_out / 2afc / retrieval
        return (
            ctx.cache_dir
            / "lalm"
            / hashlib.sha1(key.encode()).hexdigest()[:12]
            / "pairs.jsonl"
        )

    @staticmethod
    def _needed_pairs(task) -> set[tuple[str, str, str]]:
        pairs = set()
        if task.task == "odd_one_out":
            for inst in task.instances:
                for a, b in itertools.combinations(inst["items"], 2):
                    pairs.add((inst["aspect"], *sorted((a, b))))
        elif task.task == "2afc":
            for inst in task.instances:
                for c in inst["cands"]:
                    pairs.add((inst["aspect"], *sorted((inst["ref"], c))))
        elif task.task == "retrieval":
            for inst in task.instances:
                for g in task.meta["gallery"]:
                    if g != inst["query"]:
                        pairs.add((inst["aspect"], *sorted((inst["query"], g))))
        else:
            raise ValueError(f"unsupported task {task.task!r}")
        return pairs

    def _expected_scores(self, convs) -> np.ndarray:
        b, torch = self.backend, self.backend.torch
        digits = [b.token_id(str(d)) for d in range(min(self.scale_max, 9) + 1)]
        inputs = b.encode(convs)
        p = (
            torch.softmax(b.last_logits(inputs)[:, digits], dim=-1).cpu().numpy()
        )  # P(first digit)
        values = np.arange(len(digits), dtype=np.float64)
        if self.scale_max == 10:
            # "1" may start "10": split its mass with P("0" | "1") vs P(end of answer | "1")
            stop = b.tokenizer.convert_tokens_to_ids("<|im_end|>")
            l2 = b.last_logits(inputs, append_token=digits[1])[:, [digits[0], stop]]
            q = torch.softmax(l2, dim=-1)[:, 0].cpu().numpy()
            exp = (p * values).sum(1) + p[:, 1] * q * 9.0  # 1 -> 10 with prob q
        else:
            exp = (p * values).sum(1)
        return np.stack([exp, p.max(1)], axis=1)  # [expected score, confidence]

    def prepare(self, task, ctx: EvalContext):
        pairs = self._needed_pairs(task)
        n_calls = len(pairs) * (2 if self.both_orders else 1)
        # The cap only guards retrieval (queries x gallery can explode); OOO / 2AFC need at most
        # ~3 / 2 pairs per instance, so their call count is known from the task size.
        if task.task == "retrieval" and n_calls > self.max_pairs:
            raise ValueError(
                f"{task.name}: {n_calls} LALM calls needed (> max_pairs={self.max_pairs}); "
                "use a smaller gallery or raise -M max_pairs"
            )
        cache = self._cache_file(task, ctx)
        done = self._read_cache(cache)
        okey = lambda asp, x, y: f"{asp}|{x}|{y}"
        jobs = []
        for asp, a, b in sorted(pairs):
            for x, y in ([(a, b), (b, a)] if self.both_orders else [(a, b)]):
                if okey(asp, x, y) not in done:
                    jobs.append((okey(asp, x, y), (asp, x, y)))
        label = f"{self.backend.name}-{self.PROTOCOL}"
        print(
            f"[{label}] {len(pairs)} pairs x {2 if self.both_orders else 1} orders: "
            f"{n_calls - len(jobs)} cached, {len(jobs)} to run",
            file=sys.stderr,
        )
        if jobs:
            self.backend.load(ctx)
            make_conv = self._conv_factory(task, ctx, [p for _, p in jobs])
            self._run_jobs(
                jobs,
                make_conv,
                self._expected_scores,
                cache,
                done,
                label,
                lambda p: f"aspect={p[0]} {p[1]} vs {p[2]}",
            )
        self._sim = {}
        for asp, a, b in pairs:
            keys = (
                [okey(asp, a, b), okey(asp, b, a)]
                if self.both_orders
                else [okey(asp, a, b)]
            )
            self._sim[(asp, a, b)] = float(np.mean([done[k][0] for k in keys]))

    def similarity(self, a_ids, b_ids, aspect):
        out = np.zeros((len(a_ids), len(b_ids)), dtype=np.float32)
        for r, a in enumerate(a_ids):
            for c, b in enumerate(b_ids):
                out[r, c] = (
                    self.scale_max if a == b else self._sim[(aspect, *sorted((a, b)))]
                )
        return out

    PROTOCOL = "pairwise"

    def _conv_factory(self, task, ctx, payloads):
        """payload (aspect, x, y) -> conversation. Audio version: the two clips."""
        seg = self._segment_fn(task, ctx)
        return lambda p: self.backend.conversation(
            [seg(p[1]), seg(p[2])], self.question(p[0], task)
        )

    def describe(self):
        return {
            **super().describe(),
            "protocol": self.PROTOCOL,
            "both_orders": self.both_orders,
            "scale_max": self.scale_max,
        }


@MODELS.register("music-flamingo-pairwise")
class MusicFlamingoPairwise(LALMPairwiseJudge):
    BACKEND = "music-flamingo"


for _name, _ckpt in QWEN_OMNI_CHECKPOINTS.items():
    _cls = _name.replace(".", "_").replace("-", "_")
    MODELS.register(_name)(
        type(
            f"{_cls}_triplet",
            (LALMTripletJudge,),
            {"BACKEND": "qwen-omni", "CHECKPOINT": _ckpt},
        )
    )
    MODELS.register(f"{_name}-pairwise")(
        type(
            f"{_cls}_pairwise",
            (LALMPairwiseJudge,),
            {"BACKEND": "qwen-omni", "CHECKPOINT": _ckpt},
        )
    )


# ============================================================================ caption protocols
# Two stages with the SAME LALM, no external text encoder:
#   1) audio -> aspect-focused caption   ("Describe only the <aspect> of this music in one short
#      sentence. ..."), once per (track, aspect), greedy, cached;
#   2) text only: the captions are shown to the LALM, which answers the odd-one-out question
#      (A/B/C, 6 orderings) or rates a pair (0-10, both orders) -- same scoring as the audio
#      protocols, so audio-vs-caption differences isolate "describe first, then compare".

CAPTION_PROMPT = "Describe only the {c} of this music in one short sentence. Do not describe any other aspect."
CAPTION_PROMPT_OVERALL = "Describe this music in one short sentence."


class _CaptionStage:
    caption_max_tokens = 48

    def _caption_prompt(self, aspect, task) -> str:
        if aspect == OVERALL:
            return CAPTION_PROMPT_OVERALL
        return CAPTION_PROMPT.format(
            c=task.meta.get("aspect_text", {}).get(aspect, aspect)
        )

    def _caption_cache(self, ctx):
        if ctx.cache_dir is None:
            return None
        b = self.backend
        key = json.dumps(
            [
                "caption",
                b.name,
                b.checkpoint,
                self.segment_seconds,
                ctx.clip.key,
                CAPTION_PROMPT,
                CAPTION_PROMPT_OVERALL,
                self.caption_max_tokens,
            ]
        )
        return (
            ctx.cache_dir
            / "lalm_captions"
            / hashlib.sha1(key.encode()).hexdigest()[:12]
            / "captions.jsonl"
        )

    def captions(
        self, task, ctx, needed: set[tuple[str, str]]
    ) -> dict[tuple[str, str], str]:
        """(aspect, item_id) -> caption, generating (and caching) the missing ones."""
        path = self._caption_cache(ctx)
        have = {}
        if path is not None and path.exists():
            for line in open(path):
                r = _json_line(line)
                if r is not None:
                    have[(r["aspect"], r["item"])] = r["caption"]
        todo = sorted(k for k in needed if k not in have)
        print(
            f"[{self.backend.name}-caption] {len(needed)} (aspect, track) captions: "
            f"{len(needed) - len(todo)} cached, {len(todo)} to generate",
            file=sys.stderr,
        )
        if todo:
            self.backend.load(ctx)
            seg = self._segment_fn(task, ctx)
            fh = None
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                fh = open(path, "a")
            try:
                for i in tqdm(
                    range(0, len(todo), self.batch_size),
                    desc=f"{self.backend.name}-caption",
                ):
                    batch = todo[i : i + self.batch_size]
                    convs = [
                        self.backend.conversation(
                            [seg(item)], self._caption_prompt(asp, task)
                        )
                        for asp, item in batch
                    ]
                    for (asp, item), text in zip(
                        batch,
                        self.backend.generate_texts(convs, self.caption_max_tokens),
                    ):
                        text = " ".join(text.split())  # one line
                        have[(asp, item)] = text
                        if i < self.debug * self.batch_size:
                            print(
                                f"[caption debug] {asp} {item}: {text!r}",
                                file=sys.stderr,
                            )
                        if fh:
                            fh.write(
                                json.dumps(
                                    {"aspect": asp, "item": item, "caption": text}
                                )
                                + "\n"
                            )
                    if fh:
                        fh.flush()
            finally:
                if fh:
                    fh.close()
        return have

    def _describe_block(self, aspect, task, n: int) -> str:
        what = (
            ""
            if aspect == OVERALL
            else f" the {task.meta.get('aspect_text', {}).get(aspect, aspect)} of"
        )
        return f"Here are short descriptions of{what} {NUMBER_WORDS[n]} music clips."

    def _cache_tag(self):
        return hashlib.sha1(
            json.dumps(
                [
                    CAPTION_PROMPT,
                    CAPTION_PROMPT_OVERALL,
                    self.caption_max_tokens,
                    self.STAGE2_VERSION,
                ]
            ).encode()
        ).hexdigest()[:8]


class LALMCaptionTripletJudge(_CaptionStage, LALMTripletJudge):
    PROTOCOL = "caption-triplet"
    STAGE2_VERSION = "v1"

    def _cache_file(self, task, ctx):
        if ctx.cache_dir is None:
            return None
        b = self.backend
        key = json.dumps(
            [
                "caption-triplet",
                b.name,
                b.checkpoint,
                self.segment_seconds,
                ctx.clip.key,
                self._cache_tag(),
            ]
        )
        return (
            ctx.cache_dir
            / "lalm"
            / hashlib.sha1(key.encode()).hexdigest()[:12]
            / f"{task.name}.jsonl"
        )

    def _conv_factory(self, task, ctx, payloads):
        needed = {(inst["aspect"], it) for inst, _ in payloads for it in inst["items"]}
        caps = self.captions(task, ctx, needed)

        def make_conv(payload):
            inst, order = payload
            asp = inst["aspect"]
            lines = "\n".join(
                f"Clip {LETTERS[p]}: {caps[(asp, inst['items'][k])]}"
                for p, k in enumerate(order)
            )
            text = (
                f"{self._describe_block(asp, task, 3)}\n{lines}\nBased only on these descriptions, "
                f"which clip is the most different from the other two{self._criterion(asp, task, '')}? "
                "Answer with a single letter: A, B, or C."
            )
            return self.backend.text_conversation(text)

        return make_conv


class LALMCaptionPairwiseJudge(_CaptionStage, LALMPairwiseJudge):
    PROTOCOL = "caption-pairwise"
    STAGE2_VERSION = "v1"

    def _cache_file(self, task, ctx):
        if ctx.cache_dir is None:
            return None
        b = self.backend
        key = json.dumps(
            [
                "caption-pairwise",
                b.name,
                b.checkpoint,
                self.segment_seconds,
                self.scale_max,
                ctx.clip.key,
                self._cache_tag(),
            ]
        )
        return (
            ctx.cache_dir
            / "lalm"
            / hashlib.sha1(key.encode()).hexdigest()[:12]
            / "pairs.jsonl"
        )

    def _conv_factory(self, task, ctx, payloads):
        needed = {(asp, it) for asp, x, y in payloads for it in (x, y)}
        caps = self.captions(task, ctx, needed)

        def make_conv(p):
            asp, x, y = p
            text = (
                f"{self._describe_block(asp, task, 2)}\nClip A: {caps[(asp, x)]}\nClip B: {caps[(asp, y)]}\n"
                f"Based only on these descriptions, rate how similar the two clips are"
                f"{self._criterion(asp, task, ' overall')} on a scale of 0 to {self.scale_max}. "
                "Answer with a single number."
            )
            return self.backend.text_conversation(text)

        return make_conv


MODELS.register("music-flamingo-caption")(
    type(
        "MusicFlamingoCaptionTriplet",
        (LALMCaptionTripletJudge,),
        {"BACKEND": "music-flamingo"},
    )
)
MODELS.register("music-flamingo-caption-pairwise")(
    type(
        "MusicFlamingoCaptionPairwise",
        (LALMCaptionPairwiseJudge,),
        {"BACKEND": "music-flamingo"},
    )
)
for _name, _ckpt in QWEN_OMNI_CHECKPOINTS.items():
    _cls = _name.replace(".", "_").replace("-", "_")
    MODELS.register(f"{_name}-caption")(
        type(
            f"{_cls}_caption_triplet",
            (LALMCaptionTripletJudge,),
            {"BACKEND": "qwen-omni", "CHECKPOINT": _ckpt},
        )
    )
    MODELS.register(f"{_name}-caption-pairwise")(
        type(
            f"{_cls}_caption_pairwise",
            (LALMCaptionPairwiseJudge,),
            {"BACKEND": "qwen-omni", "CHECKPOINT": _ckpt},
        )
    )
