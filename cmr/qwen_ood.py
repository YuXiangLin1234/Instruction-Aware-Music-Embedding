"""Evaluate MagnaTagATune and MTG-Jamendo test sets."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from . import jamendo_eval, mtt_test
from .qwen_test import OUT, TestCache, load_encoder


def make_cache(encoder, paths, workers):
    cache = TestCache(encoder, paths, workers, cache_gib=2)
    # Shared OOD batches store each clip three times and read slot zero only.
    cache.ranking_only = True
    return cache


def main(dataset, name):
    output = OUT / ("jamendo_v2" if dataset == "jamendo" else dataset)
    output.mkdir(exist_ok=True, parents=True)
    enc = load_encoder(name)
    if dataset == "mtt":
        paths, prompts, tasks = mtt_test.load()
        with ThreadPoolExecutor(3) as workers:
            vectors = mtt_test.encode(
                enc, paths, prompts, workers, cache_factory=make_cache
            )
        mtt_test.score(tasks, vectors, name, output=output)
    elif dataset == "jamendo":
        jamendo_eval.main(name, net=enc, output=output, cache_factory=make_cache)
    else:
        raise ValueError(dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mtt", "jamendo"])
    parser.add_argument("name", help="base or a checkpoint stem such as step-2500")
    args = parser.parse_args()
    main(args.dataset, args.name)
