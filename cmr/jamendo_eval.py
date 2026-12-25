"""Evaluate MTG-Jamendo v2 split 0 using full tracks."""

import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .common import write_json
from .mtt_test import encode

ROOT = Path(os.environ.get("JAMENDO_ROOT", "data/mtg-jamendo"))
TEST = ROOT / "tasks/v2_split0_test"

TASKS = ("odd_one_out", "2afc")
TEMPLATE = "Represent the similarity of the music based on {}."


def load():
    rows, items, meta = {}, {}, {}
    digest = hashlib.sha256(TEMPLATE.encode())
    for task in TASKS:

        def data(name, task=task):
            raw = (TEST / task / name).read_bytes()
            digest.update(raw)
            return raw

        m = meta[task] = json.loads(data("meta.json"))
        rows[task] = list(map(json.loads, data("instances.jsonl").splitlines()))
        tracks = list(map(json.loads, data("items.jsonl").splitlines()))
        assert len(rows[task]) == m["n_instances"] and len(tracks) == m["n_items"]
        assert m["dataset"]["variant"] == "v2" and m["task"] == task
        assert set(m["aspects"]) == {
            "genre",
            "instrument",
            "mood",
            "production",
            "danceability",
            "gender",
        }
        assert {r["aspect"] for r in rows[task]} == set(m["aspects"])
        assert len({r["id"] for r in rows[task]}) == len(rows[task])
        sets = defaultdict(list)
        for r in rows[task]:
            assert r["conflict"] is True and len(set(keys(task, r))) == 3
            assert (
                sorted(r["target"]) == [0, 0, 1]
                if task == "odd_one_out"
                else r["target"] in (0, 1)
            )
            sets[r["set"]].append(r)
        assert len(sets) == m["n_sets"]
        for group in sets.values():
            assert len({r["aspect"] for r in group}) == len(group)
            assert all(
                keys(task, r) == keys(task, group[0])
                and r["n_emitted_aspects"] == len(group)
                for r in group
            )
            assert len({str(r["target"]) for r in group}) > 1
        for t in tracks:
            assert items.setdefault(t["id"], t) == t
    assert all(
        meta[t]["aspect_text"][a] == meta[TASKS[0]]["aspect_text"][a]
        for t in TASKS
        for a in meta[t]["aspects"]
    )
    return rows, items, meta, digest.hexdigest()


def keys(task, r):
    return r["items"] if task == "odd_one_out" else [r["ref"], *r["cands"]]


def choices(task, rows, v):
    results = []
    groups = defaultdict(list)
    for r in rows:
        a = r["aspect"]
        x, y, z = [v[k, a] for k in keys(task, r)]
        if task == "odd_one_out":
            scores = [y @ z, x @ z, x @ y]
            target = int(np.argmax(r["target"]))
        else:
            scores = [x @ y, x @ z]
            target = 1 - int(r["target"])
        pred = int(np.argmax(scores))
        groups[r["set"]].append((pred, target))
        results.append(
            {
                "id": r["id"],
                "set": r["set"],
                "aspect": a,
                "conflict": r["conflict"],
                "scores": list(map(float, scores)),
                "prediction": pred,
                "target": target,
                "hit": pred == target,
            }
        )

    def metric(sub):
        return {"n": len(sub), "acc": float(np.mean([r["hit"] for r in sub]))}

    stats = metric(results)
    stats["conflict"] = metric(results)
    stats["by_aspect"] = {
        a: metric([r for r in results if r["aspect"] == a])
        for a in sorted({r["aspect"] for r in rows})
    }
    conflicts = [g for g in groups.values() if len({t for p, t in g}) > 1]
    assert sum(map(len, conflicts)) == stats["conflict"]["n"]
    stats["conflict_groups"] = len(conflicts)
    stats["all_correct"] = float(
        np.mean([all(p == t for p, t in g) for g in conflicts])
    )
    stats["switch"] = float(np.mean([len({p for p, t in g}) > 1 for g in conflicts]))
    return stats, results


def main(name, net, output, cache_factory, tasks=TASKS):

    rows, items, meta, digest = load()

    work = output / name / digest
    work.mkdir(exist_ok=True, parents=True)
    report = {
        "dataset": TEST.name,
        "model": name,
        "template": TEMPLATE,
        "digest": digest,
        "window_seconds": 300,
    }
    v = {}
    with ThreadPoolExecutor(4) as workers:
        for task in tasks:
            m = meta[task]
            req = defaultdict(set)
            for r in rows[task]:
                for k in keys(task, r):
                    req[k].add(r["aspect"])
            todo = sorted(k for k in req if any((k, a) not in v for a in req[k]))
            print(name, task, len(todo), "tracks to encode")
            for start in range(0, len(todo), 96):
                batch = todo[start : start + 96]
                pairs = [
                    (k, a) for k in batch for a in sorted(req[k]) if (k, a) not in v
                ]
                cache = work / f"{task}-{start}.npz"
                if not cache.exists():
                    paths = {
                        k: ROOT / "audio-low-subset" / items[k]["path"] for k in batch
                    }
                    prompts = defaultdict(set)
                    text = {a: TEMPLATE.format(t) for a, t in m["aspect_text"].items()}
                    for k, a in pairs:
                        prompts[k].add(text[a])
                    vectors = encode(
                        net, paths, prompts, workers, cache_factory=cache_factory
                    )
                    tmp = cache.with_suffix(".tmp.npz")
                    np.savez(
                        tmp,
                        pairs=pairs,
                        vectors=np.stack([vectors[k, text[a]] for k, a in pairs]),
                    )
                    tmp.replace(cache)
                with np.load(cache) as z:
                    assert np.array_equal(z["pairs"], pairs)
                    v.update(zip(pairs, z["vectors"], strict=True))
                print(name, task, start + len(batch), "/", len(todo))
            stats, results = choices(task, rows[task], v)
            report[task] = stats
            print(name, task, stats)
            write_json(work / (task + ".json"), results)
            write_json(output / (name + ".json"), report)
