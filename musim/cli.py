"""Command line entry point:  python -m musim {list,eval,leaderboard} ...

list         registered models
eval         task directory(ies) + model  -> <results-dir>/<task name>/<model tag>/
leaderboard  summarize everything under a results dir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .audio import (
    ClipSpec,
)  # (importing any musim submodule runs musim/__init__ -> registration)
from .evaluate import MAIN_METRIC, evaluate
from .models.base import EvalContext
from .registry import MODELS
from .tasks.io import TaskSet

# Results and caches go under BASELINE_OUTPUT (like QWEN_OUTPUT for our model).
RESULTS_DIR = os.environ.get("BASELINE_OUTPUT", "results/baselines")
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")


def parse_kv(pairs: list[str] | None) -> dict:
    """["a=1", "b=mean", "c=null", "d=true"] -> {"a": 1, "b": "mean", "c": None, "d": True}"""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"expected key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = {"None": None, "True": True, "False": False}.get(v, v)
    return out


def model_tag(name: str, kwargs: dict) -> str:
    if not kwargs:
        return name
    return (
        name
        + "__"
        + "_".join(f"{k}-{v}" for k, v in sorted(kwargs.items())).replace("/", "-")
    )


def cmd_list(args):
    print(f"models: {', '.join(sorted(MODELS))}")


def cmd_eval(args):
    kwargs = parse_kv(args.model_arg)
    clip = ClipSpec(
        seconds=None if args.clip_seconds <= 0 else args.clip_seconds,
        position=args.clip_position,
    )
    tag = args.tag or model_tag(args.model, kwargs)
    if (
        not args.tag and clip.key != ClipSpec().key
    ):  # e.g. "__clip-full"; the 30 s default adds nothing
        tag += f"__clip-{clip.key}"
    model = MODELS.build(args.model, **kwargs)
    ctx = EvalContext(
        device=args.device,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        audio_root=Path(args.audio_root) if args.audio_root else None,
        clip=clip,
    )
    for task_dir in args.task_dir:
        if not (Path(task_dir) / "meta.json").is_file():
            print(f"[eval] skipping {task_dir} (not a task directory)", file=sys.stderr)
            continue
        task = TaskSet.load(task_dir)
        t0 = time.time()
        model.prepare(task, ctx)
        metrics, recs = evaluate(task, model)
        out = Path(args.results_dir) / task.name / tag
        out.mkdir(parents=True, exist_ok=True)
        report = {
            "task": task.name,
            "task_type": task.task,
            "model": args.model,
            "model_args": kwargs,
            "tag": tag,
            "model_info": model.describe(),
            "clip": clip.key,
            "seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }
        (out / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False)
        )
        with open(out / "instances.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        m = metrics[MAIN_METRIC[task.task]]
        extra = ""
        if "group_accuracy" in metrics:
            extra = (
                f" | group={metrics['group_accuracy']['mean']:.4f}"
                f" switch={metrics['switch_rate']['mean']:.4f}"
            )
        print(
            f"[eval] {task.name} | {tag} | {MAIN_METRIC[task.task]}={m['all']['mean']:.4f}{extra} -> {out}"
        )


def cmd_leaderboard(args):
    rows = []
    for mf in sorted(Path(args.results_dir).glob("*/*/metrics.json")):
        r = json.loads(mf.read_text())
        key = MAIN_METRIC[r["task_type"]]
        m = r["metrics"]
        row = {"task": r["task"], "model": mf.parent.name, "acc": m[key]["all"]["mean"]}
        if "group_accuracy" in m:
            row["group"] = m["group_accuracy"]["mean"]
            row["switch"] = m["switch_rate"]["mean"]
        rows.append(row)
    if not rows:
        print("no results found")
        return
    cols = ["task", "model", "acc", "group", "switch"]
    fmt = lambda v: (
        f"{100 * v:.2f}" if isinstance(v, float) else str(v if v is not None else "")
    )
    width = {c: max(len(c), *(len(fmt(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r in sorted(rows, key=lambda r: (r["task"], -r["acc"])):
        print("  ".join(fmt(r.get(c)).ljust(width[c]) for c in cols))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="musim",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show registered models").set_defaults(fn=cmd_list)

    e = sub.add_parser("eval", help="evaluate a model on one or more task directories")
    e.add_argument("--task-dir", nargs="+", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--model-arg", "-M", action="append", help="key=value for the model")
    e.add_argument(
        "--tag", help="results sub-dir name (default: derived from model + args)"
    )
    e.add_argument("--device", default="cpu")
    e.add_argument(
        "--cache-dir",
        default=CACHE_DIR,
        help="raw feature / LALM cache ('' to disable)",
    )
    e.add_argument(
        "--audio-root", help="overrides the audio_root stored in the task's meta.json"
    )
    e.add_argument(
        "--clip-seconds", type=float, default=30.0, help="<=0 for the full track"
    )
    e.add_argument("--clip-position", default="center", choices=["center", "start"])
    e.add_argument("--results-dir", default=RESULTS_DIR)
    e.set_defaults(fn=cmd_eval)

    l = sub.add_parser("leaderboard", help="summarize results (percentages)")
    l.add_argument("--results-dir", default=RESULTS_DIR)
    l.set_defaults(fn=cmd_leaderboard)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
