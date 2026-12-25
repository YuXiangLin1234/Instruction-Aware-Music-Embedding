"""Shared batch representation, training objective and validation metrics."""

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def write_json(path: Path, value):
    """Publish a complete JSON file, including when a Slurm job is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def odd_logits(embeddings):
    x, y, z = embeddings.unbind(dim=1)
    return torch.stack(
        ((y * z).sum(dim=-1), (x * z).sum(dim=-1), (x * y).sum(dim=-1)), dim=1
    )


@dataclass
class Batch:
    tracks: np.ndarray  # distinct track indices
    prompts: tuple  # one instruction per question
    triplets: np.ndarray  # (questions, 3) positions in tracks
    targets: np.ndarray
    pair_ids: tuple


def split(batch, pairs):
    """Micro-batches of whole question pairs (a pair's two questions are adjacent), for gradient accumulation."""
    parts = []
    for start in range(0, len(batch.prompts), 2 * pairs):
        q = slice(start, start + 2 * pairs)
        tracks, inverse = np.unique(
            batch.tracks[batch.triplets[q]], return_inverse=True
        )
        parts.append(
            Batch(
                tracks,
                batch.prompts[q],
                inverse.reshape(-1, 3),
                batch.targets[q],
                batch.pair_ids[q],
            )
        )
    return parts


def odd_one_out_loss(embeddings, batch, temperature):
    targets = torch.as_tensor(batch.targets, device=embeddings.device)
    return F.cross_entropy(odd_logits(embeddings) / temperature, targets)


@torch.no_grad()
def validate(cache, batches):
    hits = defaultdict(list)
    for batch in cache.prefetched(batches):
        embeddings, _, _ = cache.features(batch)
        predicted = odd_logits(embeddings).argmax(dim=1).cpu().numpy()
        for pair, hit in zip(batch.pair_ids, predicted == batch.targets):
            hits[pair].append(bool(hit))
    return {
        "val_accuracy": float(np.mean([h for pair in hits.values() for h in pair])),
        "val_paired_accuracy": float(np.mean([all(pair) for pair in hits.values()])),
    }
