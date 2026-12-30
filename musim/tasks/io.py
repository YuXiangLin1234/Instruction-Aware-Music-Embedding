"""On-disk task format -- the contract between task building and evaluation.

    <task_dir>/
        meta.json        task type, dataset provenance, aspects + their text, vocab, builder params
        items.jsonl      every audio item referenced by the task (id, path, labels, group, ...)
        instances.jsonl  one evaluation instance per line (schema depends on the task type)

Instance schemas:
    odd_one_out: {"id", "aspect", "items": [a, b, c], "target": [p_a, p_b, p_c], ...}
                 target = probability each item is the odd one (one-hot from tags, or
                 normalized human votes -- the evaluator doesn't care which)
    2afc:        {"id", "aspect", "ref": r, "cands": [x, y], "target": P(x more similar to r)}
    retrieval:   {"id", "aspect", "query": q}; the gallery is meta["gallery"], relevance is
                 computed from items' tags at eval time

Anything (e.g. human-annotated triplets, generated-audio 2AFC sets from another
dataset) can be evaluated as long as it is written in this format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..data.base import Item


@dataclass
class TaskSet:
    meta: dict
    items: dict[str, Item]
    instances: list[dict]

    @property
    def task(self) -> str:
        return self.meta["task"]

    @property
    def name(self) -> str:
        return self.meta["name"]

    def aspects_used(self) -> list[str]:
        return sorted({inst["aspect"] for inst in self.instances})

    def save(self, task_dir: str | Path) -> None:
        d = Path(task_dir)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "meta.json", "w") as f:
            json.dump(self.meta, f, indent=2, ensure_ascii=False)
        with open(d / "items.jsonl", "w") as f:
            for it in self.items.values():
                f.write(json.dumps(it.to_json(), ensure_ascii=False) + "\n")
        with open(d / "instances.jsonl", "w") as f:
            for inst in self.instances:
                f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, task_dir: str | Path) -> "TaskSet":
        d = Path(task_dir)
        meta = json.loads((d / "meta.json").read_text())
        with open(d / "items.jsonl") as f:
            items = {
                it.id: it
                for it in (Item.from_json(json.loads(l)) for l in f if l.strip())
            }
        with open(d / "instances.jsonl") as f:
            instances = [json.loads(l) for l in f if l.strip()]
        return cls(meta=meta, items=items, instances=instances)
