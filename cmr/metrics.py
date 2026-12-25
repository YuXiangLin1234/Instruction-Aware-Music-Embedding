"""MGPHot choice and retrieval scoring."""

from collections import defaultdict

import numpy as np
import torch

from .common import Batch, odd_logits


def question_batches(questions, ids, pairs):
    index = {key: i for i, key in enumerate(ids)}
    batches = []
    for start in range(0, len(questions), 2 * pairs):
        rows = questions[start : start + 2 * pairs]
        tracks, inverse = np.unique(
            [[index[key] for key in row["candidate_ids"]] for row in rows],
            return_inverse=True,
        )
        batches.append(
            Batch(
                tracks,
                tuple(r["instruction"] for r in rows),
                inverse.reshape(-1, 3),
                np.array([r["candidate_ids"].index(r["answer_id"]) for r in rows]),
                tuple(r["pair_id"] for r in rows),
            )
        )
    return batches


def breakdown(questions, hits):
    """Accuracy per question, per pair, and by the number and names of the requested items."""
    pairs, by_count, by_aspect = defaultdict(list), defaultdict(list), defaultdict(list)
    has_aspects = "aspects" in questions[0]
    for q, hit in zip(questions, hits):
        pairs[q["pair_id"]].append(hit)
        aspects = q["aspects"] if has_aspects else q.get("facets", ())
        by_count[len(aspects or q["genes"])].append(hit)
        for aspect in aspects:
            by_aspect[aspect].append(hit)
    return {
        "accuracy": float(np.mean(hits)),
        "paired_accuracy": float(np.mean([all(p) for p in pairs.values()])),
        "by_conditions": {k: float(np.mean(v)) for k, v in sorted(by_count.items())},
        "by_aspect" if has_aspects else "by_facet": {
            k: float(np.mean(v)) for k, v in sorted(by_aspect.items())
        },
    }


@torch.no_grad()
def choice(cache, questions, ids, pairs):
    """Odd-one-out, or 2AFC as a triple (reference, candidate, candidate) won by the closer candidate."""
    two_afc = "reference_id" in questions[0]
    if two_afc:
        questions = [
            {**q, "candidate_ids": [q["reference_id"], *q["candidate_ids"]]}
            for q in questions
        ]
    hits = {}
    for batch in cache.prefetched(question_batches(questions, ids, pairs)):
        embeddings, _, _ = cache.features(batch)
        if two_afc:
            predicted = (embeddings[:, :1] * embeddings[:, 1:]).sum(-1).argmax(
                dim=1
            ) + 1
        else:
            predicted = odd_logits(embeddings).argmax(dim=1)
        for pair, prompt, hit in zip(
            batch.pair_ids, batch.prompts, predicted.cpu().numpy() == batch.targets
        ):
            hits[pair, prompt] = bool(hit)
    return {
        "questions": len(hits),
        **breakdown(
            questions, [hits[q["pair_id"], q["instruction"]] for q in questions]
        ),
    }


@torch.no_grad()
def ranking(cache, questions, ids, tracks_per_batch=8):
    """Each query ranks its labeled tracks by cosine to the reference, all embedded under its instruction."""
    index = {key: i for i, key in enumerate(ids)}
    prompts = defaultdict(
        set
    )  # each track is embedded once under every instruction that ranks it
    for q in questions:
        for k in (q["reference_id"], *q["positive_ids"], *q["negative_ids"]):
            prompts[index[k]].add(q["instruction"])
    needed = sorted(prompts)
    slot = {t: i for i, t in enumerate(needed)}
    batches = []
    for start in range(0, len(needed), tracks_per_batch):
        tracks = np.array(needed[start : start + tracks_per_batch])
        rows = [(i, p) for i, t in enumerate(tracks) for p in sorted(prompts[t])]
        batches.append(
            Batch(
                tracks,
                tuple(p for _, p in rows),
                np.array([[i] * 3 for i, _ in rows]),
                np.zeros(len(rows), int),
                tuple(range(len(rows))),
            )
        )
    vectors = {}
    for batch_number, batch in enumerate(cache.prefetched(batches), 1):
        embeddings, _, _ = cache.features(batch)
        for (i, prompt), z in zip(
            zip(batch.triplets[:, 0], batch.prompts), embeddings[:, 0].float().cpu()
        ):
            vectors[slot[int(batch.tracks[i])], prompt] = z
        if batch_number % 10 == 0 or batch_number == len(batches):
            print(
                f"retrieval embedding batches: {batch_number}/{len(batches)}",
                flush=True,
            )
    scores = defaultdict(list)
    for q in questions:
        reference = vectors[slot[index[q["reference_id"]]], q["instruction"]]
        labeled = [(k, True) for k in q["positive_ids"]] + [
            (k, False) for k in q["negative_ids"]
        ]
        similarity = {
            k: float(vectors[slot[index[k]], q["instruction"]] @ reference)
            for k, _ in labeled
        }
        order = sorted(labeled, key=lambda item: -similarity[item[0]])
        relevant = np.array([positive for _, positive in order])
        precision = np.cumsum(relevant) / np.arange(1, len(relevant) + 1)
        gains = relevant[:10] / np.log2(np.arange(2, min(10, len(relevant)) + 2))
        ideal = (1 / np.log2(np.arange(2, min(10, relevant.sum()) + 2))).sum()
        higher, lower = q["swap_ids"]
        scores["ap"].append(float(precision[relevant].mean()))
        scores["ndcg10"].append(float(gains.sum() / ideal))
        scores["chance_ap"].append(float(relevant.mean()))
        scores["swap"].append(similarity[higher] > similarity[lower])
    return {
        "questions": len(questions),
        "map": float(np.mean(scores["ap"])),
        "ndcg@10": float(np.mean(scores["ndcg10"])),
        "chance_map": float(np.mean(scores["chance_ap"])),
        "swap": breakdown(questions, scores["swap"]),
    }
