"""MagnaTagATune test questions and group-level scoring."""

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import Batch, write_json

ROOT = Path(os.environ.get("MTT_ROOT", "data/MagnaTagATune"))
BENCH = ROOT / "instruct_bench"
WORDS = {"train": "aspect", "heldout": "aspect_heldout"}


def load():
    template = json.loads((BENCH / "config.json").read_text())["templates"][
        "metric_late"
    ]
    paths, prompts, tasks = {}, defaultdict(set), {}
    for task, roles, count, groups in [
        ("ooo", ("c1", "c2", "c3"), 9236, 3945),
        ("2afc", ("ref", "a", "b"), 9428, 4025),
    ]:
        with (BENCH / "test" / (task + ".csv")).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len({r["item_id"] for r in rows}) == count
        by_group = defaultdict(list)
        for r in rows:
            assert r["task"] == task and r["split"] == "test"
            assert r["answer"] in (list("123") if task == "ooo" else list("AB"))
            r["ids"] = tuple(r[x + "_clip_id"] for x in roles)
            by_group[r["group_id"]].append(r)
            for word, field in WORDS.items():
                assert r[field]
                r[word] = template.format(aspect=r[field])
            for role, key in zip(roles, r["ids"]):
                p = ROOT / "MagnaTagATune" / r[role + "_audio_path"]
                assert paths.setdefault(key, p) == p
                prompts[key].update(r[w] for w in WORDS)
        assert len(by_group) == groups
        for group in by_group.values():
            assert all(
                int(r["k"]) == len(group) and r["ids"] == group[0]["ids"] for r in group
            )
            assert len({r["answer"] for r in group}) > 1
        tasks[task] = rows
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    print(
        "test-full",
        len(paths),
        "clips",
        sum(map(len, prompts.values())),
        "clip-prompt pairs",
        template,
    )
    return paths, prompts, tasks


@torch.no_grad()
def encode(encoder, paths, prompts, workers, cache_factory):
    keys = list(paths)
    cache = cache_factory(encoder, list(paths.values()), workers)
    batches = []
    for start in range(0, len(keys), 16):
        tracks = np.arange(start, min(start + 16, len(keys)))
        rows = [(i, p) for i, t in enumerate(tracks) for p in sorted(prompts[keys[t]])]
        batches.append(
            Batch(
                tracks,
                tuple(p for i, p in rows),
                np.array([[i] * 3 for i, p in rows]),
                np.zeros(len(rows), int),
                tuple(range(len(rows))),
            )
        )
    vectors = {}
    for n, b in enumerate(cache.prefetched(batches), 1):
        z = cache.features(b)[0][:, 0].float().cpu().numpy()
        assert np.isfinite(z).all() and np.allclose(
            np.linalg.norm(z, axis=1), 1, atol=1e-4
        )
        for i, p, v in zip(b.triplets[:, 0], b.prompts, z, strict=True):
            vectors[keys[b.tracks[i]], p] = v
        if n % 20 == 0 or n == len(batches):
            print("encoded", n, "/", len(batches))
    return vectors


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r["hit"])
    a = np.array([(sum(g), len(g), all(g)) for g in groups.values()])
    rng = np.random.default_rng(42)
    samples = np.concatenate(
        [a[rng.integers(len(a), size=(50, len(a)))].sum(1) for _ in range(20)]
    )

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    return {
        "questions": len(rows),
        "groups": len(a),
        "accuracy": float(a[:, 0].sum() / len(rows)),
        "accuracy_ci95": ci(samples[:, 0] / samples[:, 1]),
        "group_accuracy": float(a[:, 2].mean()),
        "group_accuracy_ci95": ci(samples[:, 2] / len(a)),
    }


def score(tasks, vectors, name, output):
    report = {}
    with (output / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "item_id", "wording", "prediction"])
        for task, rows in tasks.items():
            report[task] = {}
            for word in WORDS:
                for r in rows:
                    x, y, z = (vectors[k, r[word]] for k in r["ids"])
                    pred = (
                        "123"[np.argmax([y @ z, x @ z, x @ y])]
                        if task == "ooo"
                        else "AB"[np.argmax([x @ y, x @ z])]
                    )
                    writer.writerow([task, r["item_id"], word, pred])
                    r["hit"] = pred == r["answer"]
                result = summary(rows)
                print(name, task, word, result)
                result["by_k"] = {
                    str(k): summary([r for r in rows if min(4, int(r["k"])) == k])
                    for k in (2, 3, 4)
                }
                result["by_k"]["4+"] = result["by_k"].pop("4")
                result["by_attribute"] = {}
                for attr in sorted({r["instruction_attribute"] for r in rows}):
                    sub = [r for r in rows if r["instruction_attribute"] == attr]
                    s = summary(sub)
                    result["by_attribute"][attr] = {
                        k: s[k] for k in ("questions", "accuracy", "accuracy_ci95")
                    }
                report[task][word] = result
    write_json(output / (name + ".json"), report)
