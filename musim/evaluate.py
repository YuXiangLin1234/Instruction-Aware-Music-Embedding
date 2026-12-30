"""Task evaluators. Each returns (metrics dict, per-instance records).

odd_one_out  the model's odd one = the item NOT in its most-similar pair.
             agreement = target[pick] (= accuracy for one-hot targets; = P(a random
             human agrees) for vote targets, as in the paper). Also reports the
             human-consensus ceiling sum(target^2) (1.0 for one-hot targets).
2afc         pick the candidate more similar to ref; agreement = target or 1-target.
retrieval    rank the gallery per (query, aspect); mAP / P@k / nDCG@k / MRR, with the
             query itself and (by default) same-group items removed from the ranking.

Ties in model scores are never broken in the model's favour: odd/2AFC ties average the
target over tied picks, retrieval ties are broken by a fixed random permutation.

Group-level metrics (odd_one_out / 2afc, when instances carry a "set" id = the group of
questions asked about the same clips under different instructions):
  group_accuracy  share of groups whose questions are ALL answered correctly
  switch_rate     share of groups where the prediction changes across instructions
                  (a tie counts as its own prediction)
Their 95% CIs, and the CI of the accuracy in "agreement_grouped", bootstrap over groups.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .models.base import OddOneOutJudge, SimilarityModel
from .tasks.io import TaskSet
from .tasks.labels import aspect_set, jaccard

N_BOOT = 1000


def summarize(values, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=np.float64)
    out = {"mean": float(v.mean()) if len(v) else float("nan"), "n": int(len(v))}
    if len(v) > 1:
        rng = np.random.default_rng(seed)
        boots = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
        out["ci95"] = [
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)),
        ]
    return out


def _grouped(records: list[dict], key: str, keys=("aspect", "conflict")) -> dict:
    res = {"all": summarize([r[key] for r in records])}
    for k in keys:
        groups = defaultdict(list)
        for r in records:
            if k in r:
                groups[r[k]].append(r[key])
        if len(groups) > 0:
            res[f"by_{k}"] = {
                str(g): summarize(v)
                for g, v in sorted(groups.items(), key=lambda x: str(x[0]))
            }
    return res


def _group_metrics(task: TaskSet, recs: list[dict], seed: int = 0) -> dict:
    """Accuracy, group accuracy and switch rate with group-level bootstrap CIs."""
    if not task.instances or any("set" not in inst for inst in task.instances):
        return {}
    groups = defaultdict(list)
    for inst, r in zip(task.instances, recs):
        groups[inst["set"]].append(r)
    gs = list(groups.values())
    sums = np.array([sum(r["agreement"] for r in g) for g in gs])
    sizes = np.array([len(g) for g in gs], dtype=np.float64)
    full = np.array(
        [all(r["agreement"] == 1.0 for r in g) for g in gs], dtype=np.float64
    )
    switch = np.array([len({r["pick"] for r in g}) > 1 for g in gs], dtype=np.float64)
    boot = np.random.default_rng(seed).integers(0, len(gs), (N_BOOT, len(gs)))

    def ratio(num, den):
        b = num[boot].sum(1) / den[boot].sum(1)
        return {
            "mean": float(num.sum() / den.sum()),
            "n": int(den.sum()),
            "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
        }

    ones = np.ones(len(gs))
    return {
        "agreement_grouped": ratio(sums, sizes),
        "group_accuracy": ratio(full, ones),
        "switch_rate": ratio(switch, ones),
        "n_groups": len(gs),
    }


def eval_odd_one_out(task: TaskSet, model: SimilarityModel) -> tuple[dict, list[dict]]:
    recs = []
    direct = isinstance(model, OddOneOutJudge)
    for inst in task.instances:
        ids, t = inst["items"], np.asarray(inst["target"], dtype=np.float64)
        if direct:  # model gives P(odd = k) itself
            score = np.asarray(model.odd_probs[inst["id"]], dtype=np.float64)
            extra = {"odd_probs": score.round(5).tolist()}
        else:  # odd one = the item NOT in the most similar pair
            s = model.similarity(ids, ids, inst["aspect"])
            score = np.array(
                [s[1, 2], s[0, 2], s[0, 1]]
            )  # similarity of the pair excluding k
            extra = {"pair_sim": score.round(5).tolist()}
        winners = np.flatnonzero(np.isclose(score, score.max()))
        recs.append(
            {
                "id": inst["id"],
                "aspect": inst["aspect"],
                "conflict": inst.get("conflict"),
                "pick": int(winners[0]) if len(winners) == 1 else None,
                "agreement": float(t[winners].mean()),
                "consensus": float((t**2).sum()),
                **extra,
            }
        )
    metrics = {
        "agreement": _grouped(recs, "agreement"),
        "human_consensus": summarize([r["consensus"] for r in recs]),
        **_group_metrics(task, recs),
    }
    return metrics, recs


def eval_2afc(task: TaskSet, model: SimilarityModel) -> tuple[dict, list[dict]]:
    recs = []
    for inst in task.instances:
        s = model.similarity([inst["ref"]], inst["cands"], inst["aspect"])[0]
        t = float(inst["target"])
        agree = t if s[0] > s[1] else (1 - t if s[1] > s[0] else 0.5)
        pick = 0 if s[0] > s[1] else (1 if s[1] > s[0] else None)
        recs.append(
            {
                "id": inst["id"],
                "aspect": inst["aspect"],
                "conflict": inst.get("conflict"),
                "pick": pick,
                "agreement": agree,
                "consensus": t**2 + (1 - t) ** 2,
                "sims": s.round(5).tolist(),
            }
        )
    metrics = {
        "agreement": _grouped(recs, "agreement"),
        "human_consensus": summarize([r["consensus"] for r in recs]),
        **_group_metrics(task, recs),
    }
    return metrics, recs


def _average_precision(rel_sorted: np.ndarray) -> float:
    hits = np.cumsum(rel_sorted)
    return float((hits / np.arange(1, len(rel_sorted) + 1))[rel_sorted > 0].mean())


def _ndcg(gain_sorted: np.ndarray, gain_all: np.ndarray, k: int) -> float:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (gain_sorted[:k] * disc[: len(gain_sorted[:k])]).sum()
    ideal = np.sort(gain_all)[::-1][:k]
    idcg = (ideal * disc[: len(ideal)]).sum()
    return float(dcg / idcg) if idcg > 0 else 0.0


def eval_retrieval(
    task: TaskSet, model: SimilarityModel, ks=(1, 5, 10)
) -> tuple[dict, list[dict]]:
    meta = task.meta
    gallery_all = meta["gallery"]
    excl_group, thr, nk = (
        meta.get("exclude_same_group", True),
        meta.get("rel_threshold", 0.0),
        meta.get("ndcg_k", 10),
    )
    by_aspect = defaultdict(list)
    for inst in task.instances:
        by_aspect[inst["aspect"]].append(inst)

    recs, skipped = [], 0
    tie_rng = np.random.default_rng(0)
    for aspect, insts in sorted(by_aspect.items()):
        gallery = [
            g for g in gallery_all if aspect_set(task.items[g], aspect)
        ]  # drop unknowns
        gsets = [aspect_set(task.items[g], aspect) for g in gallery]
        ggroups = np.array([task.items[g].group for g in gallery], dtype=object)
        tiebreak = tie_rng.permutation(len(gallery))
        S = model.similarity([i["query"] for i in insts], gallery, aspect)
        for inst, scores in zip(insts, S):
            q = task.items[inst["query"]]
            qs = aspect_set(q, aspect)
            gain = np.array([jaccard(qs, g) for g in gsets])
            keep = np.array([g != q.id for g in gallery])
            if excl_group and q.group is not None:
                keep &= ggroups != q.group
            rel = (gain > thr) & keep
            if not rel.any():
                skipped += 1
                continue
            order = np.lexsort(
                (tiebreak, -scores)
            )  # sort by score desc, ties -> fixed random
            order = order[keep[order]]
            r_sorted, g_sorted = rel[order].astype(np.float64), gain[order]
            first = int(np.argmax(r_sorted > 0)) + 1
            rec = {
                "id": inst["id"],
                "aspect": aspect,
                "query": q.id,
                "AP": _average_precision(r_sorted),
                "MRR": 1.0 / first,
                f"nDCG@{nk}": _ndcg(g_sorted, gain[keep], nk),
                "prevalence": float(r_sorted.mean()),
            }
            for k in ks:
                rec[f"P@{k}"] = float(r_sorted[:k].mean())
            recs.append(rec)
    metric_keys = ["AP", "MRR", f"nDCG@{nk}", *[f"P@{k}" for k in ks], "prevalence"]
    metrics = {
        ("mAP" if k == "AP" else k): _grouped(recs, k, keys=("aspect",))
        for k in metric_keys
    }
    metrics["skipped_queries_no_relevant"] = skipped
    return metrics, recs


EVALUATORS = {
    "odd_one_out": eval_odd_one_out,
    "2afc": eval_2afc,
    "retrieval": eval_retrieval,
}
MAIN_METRIC = {"odd_one_out": "agreement", "2afc": "agreement", "retrieval": "mAP"}


def evaluate(task: TaskSet, model: SimilarityModel) -> tuple[dict, list[dict]]:
    if task.task not in EVALUATORS:
        raise KeyError(f"No evaluator for task type {task.task!r}")
    supported = getattr(model, "supported_tasks", None)
    if supported is not None and task.task not in supported:
        raise ValueError(
            f"{type(model).__name__} only supports {supported}, not {task.task!r}"
        )
    return EVALUATORS[task.task](task, model)
