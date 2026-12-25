"""Read the fixed MGPHot and MagnaTagATune question tables in recorded order."""

import csv
import hashlib
import os
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from .common import Batch

ROOT = Path(os.environ.get("MUSIC_DATA", "data/mixed_training"))
OUTPUT = Path(os.environ.get("QWEN_OUTPUT", "results/qwen_fixed"))
DATASETS = ("mgphot", "mtt")


@dataclass
class Questions:
    paths: list[Path]
    train: list[Batch]
    validation: dict[str, list[Batch]]
    digest: str


def make_batch(rows, index, split):
    candidates = []
    targets = []
    for position, row in enumerate(rows, 1):
        keys = [row[f"c{i}"] for i in (1, 2, 3)]
        target = int(row["odd_index"]) - 1
        if (
            int(row["position"]) != position
            or len(set(keys)) != 3
            or target not in range(3)
            or keys[target] != row["answer_id"]
            or not row["instruction"].strip()
        ):
            raise ValueError(f"Invalid question {row['query_id']}")
        candidates.append([index[split, row["dataset"], key] for key in keys])
        targets.append(target)

    tracks, inverse = np.unique(candidates, return_inverse=True)
    batch = Batch(
        tracks,
        tuple(r["instruction"] for r in rows),
        inverse.reshape(-1, 3),
        np.array(targets),
        tuple(r["pair_id"] for r in rows),
    )
    if split == "train" and (
        len(rows) != 16
        or len(set(batch.pair_ids)) != 8
        or batch.pair_ids[::2] != batch.pair_ids[1::2]
        or candidates[::2] != candidates[1::2]
        or np.any(batch.targets[::2] == batch.targets[1::2])
    ):
        raise ValueError(f"Invalid training pairs in batch {rows[0]['batch']}")
    return batch


def load(root=ROOT):
    digest = hashlib.sha256()

    def read(name):
        content = (root / name).read_bytes()
        digest.update(content)
        return list(
            csv.DictReader(content.decode("utf-8-sig").splitlines(keepends=True))
        )

    paths, index = [], {}
    seen = set()
    for row in read("audio_index.csv"):
        key = row["id"]
        if key in seen:
            raise ValueError(f"Duplicate track {key}")
        seen.add(key)
        dataset = "mtt" if key.startswith("mtt:") else "mgphot"
        index[row["split"], dataset, key] = len(paths)
        paths.append(root / row["audio_path"])

    def table(split, dataset, count):
        name = f"{split}/{dataset}.csv"
        rows = read(name)
        if len(rows) != count or any(r["dataset"] != dataset for r in rows):
            raise ValueError(f"Expected {count} {dataset} questions in {name}")
        return rows

    def batches(rows, split):
        rows.sort(key=lambda r: (int(r["batch"]), int(r["position"])))
        result = []
        for number, group in groupby(rows, key=lambda r: int(r["batch"])):
            if number != len(result) + 1:
                raise ValueError(f"Unexpected {split} batch {number}")
            result.append(make_batch(list(group), index, split))
        return result

    train = batches([r for d in DATASETS for r in table("train", d, 20000)], "train")
    validation = {
        d: batches(table("val", d, n), "val")
        for d, n in (("mgphot", 1000), ("mtt", 2186))
    }
    return Questions(paths, train, validation, digest.hexdigest())


def verify(root=ROOT):
    data = load(root)
    for path in data.paths:
        if path.stat().st_size == 0:
            raise ValueError(f"Empty audio file: {path}")
    print("Training batches:", len(data.train), "Audio files:", len(data.paths))
    for name, batches in data.validation.items():
        print(name, "validation questions:", sum(len(b.prompts) for b in batches))
    print("SHA-256:", data.digest)


if __name__ == "__main__":
    verify()
