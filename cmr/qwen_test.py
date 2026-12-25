"""Score MGPHot audio under each supplied instruction."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .common import write_json
from .metrics import choice, ranking
from .qwen_mixed import OUTPUT
from .qwen_model import MODEL, Cache, Encoder

DATA = Path(os.environ.get("MGPHOT_TEST", "data/mgphot_testing"))
OUT = OUTPUT


def load_questions(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class TestCache(Cache):
    forward_width = 3
    ranking_only = False
    count = 0

    @torch.no_grad()
    def features(self, batch):
        if self.ranking_only:
            assert (batch.triplets == batch.triplets[:, :1]).all()
        z, windows, length = super().features(batch)
        checked = z[:, :1] if self.ranking_only else z
        assert torch.isfinite(checked).all() and (checked.norm(dim=-1) > 0.999).all()
        self.count += 1
        if self.count == 1 or self.count % 25 == 0:
            print(
                "batch",
                self.count,
                "max tokens",
                length,
                "peak GiB",
                torch.cuda.max_memory_allocated() / 2**30,
            )
        return z, windows, length


@torch.no_grad()
def load_encoder(name):
    enc = Encoder()
    if name != "base":
        state = torch.load(OUT / (name + ".pt"), map_location="cpu", weights_only=True)
        cfg = json.loads((OUT / "training.json").read_text())
        if (
            state["settings"]["data_sha256"] != cfg["data_sha256"]
            or name != f"step-{state['step']}"
        ):
            raise ValueError("Checkpoint does not match the training run")
        assert state["settings"]["model"] == str(MODEL)
        assert state["adapter"].keys() == enc.params.keys()
        for key, param in enc.params.items():
            param.copy_(state["adapter"][key])
        del state
    enc.lm.eval()
    enc.proj.eval()
    return enc


@torch.no_grad()
def main(name, with_retrieval=False):
    enc = load_encoder(name)
    dest = OUT / "eval" / (name + ".json")
    report = json.loads(dest.read_text()) if dest.exists() else {name: {}}
    paths = sorted((DATA / "audio").glob("*.mp3"))
    if not paths:
        raise FileNotFoundError(f"No MP3 files under {DATA / 'audio'}")
    ids = [path.stem for path in paths]
    with ThreadPoolExecutor(3) as workers:
        cache = TestCache(enc, paths, workers, cache_gib=10)
        for task, n in [("odd-one-out", 2000), ("2afc", 2000), ("retrieval", 1000)]:
            if task == "retrieval" and not with_retrieval:
                continue
            if task in report[name]:
                continue
            qs = load_questions(DATA / "test" / f"attribute-{task}.jsonl")
            assert len(qs) == n
            print(name, task, n)
            cache.count = 0
            cache.ranking_only = task == "retrieval"
            result = (
                ranking(cache, qs, ids, 2)
                if cache.ranking_only
                else choice(cache, qs, ids, 2)
            )
            assert result["questions"] == n
            report[name][task] = result
            write_json(dest, report)
            print(task, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="base or a checkpoint stem such as step-2500")
    parser.add_argument("--with-retrieval", action="store_true")
    args = parser.parse_args()
    main(args.name, args.with_retrieval)
