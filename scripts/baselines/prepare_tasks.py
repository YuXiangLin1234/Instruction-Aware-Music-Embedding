#!/usr/bin/env python3
"""Convert the MGPHot and MagnaTagATune test questions into musim task directories
(meta.json / items.jsonl / instances.jsonl) for the baseline evaluation.

Reads the same data layout and environment variables as evaluate.py:
    MGPHOT_TEST   (default data/mgphot_testing)    audio/<id>.mp3, test/attribute-*.jsonl
    MTT_ROOT      (default data/MagnaTagATune)     instruct_bench/test/{ooo,2afc}.csv, MagnaTagATune/<clip>
MTG-Jamendo needs no conversion: its questions (JAMENDO_ROOT/tasks/v2_split0_test) are already
in this format and are shared with evaluate.py.

    python scripts/baselines/prepare_tasks.py            # writes data/baselines/tasks/...
    python scripts/baselines/prepare_tasks.py --out DIR

Output (task names in brackets):
    <out>/mgphot/{odd_one_out,2afc}       [mgphot_odd_one_out, mgphot_2afc]
    <out>/mtt/{odd_one_out,2afc}          [mtt_odd_one_out, mtt_2afc]                  original wording
    <out>/mtt_heldout/{odd_one_out,2afc}  [mtt_heldout_odd_one_out, mtt_heldout_2afc]  held-out paraphrases

Conventions: instance["aspect"] is the phrase the baselines insert into their own prompt
templates (meta["aspect_text"] maps it to itself); instance["set"] groups the questions about
the same clips (MGPHot pair_id / MTT group_id); OOO target = one-hot over `items`; 2AFC
target = P(cands[0] is the closer one).
  * MTT: the phrase is the row's `aspect` (original wording) or `aspect_heldout`.
  * MGPHot: the phrase is the attribute names joined with " and " (e.g. "prominence of the
    synthesizer and prominence of the bass guitar"); the dataset's full instruction sentence is
    kept as instance["instruction"] but not given to the baselines. MGPHot has no per-track
    labels, so the tag oracle cannot be evaluated on it.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musim.data.base import Item  # noqa: E402
from musim.tasks.io import TaskSet  # noqa: E402

MGPHOT = Path(os.environ.get("MGPHOT_TEST", "data/mgphot_testing"))
MTT_ROOT = Path(os.environ.get("MTT_ROOT", "data/MagnaTagATune"))
MTT_ATTRS = ["genre", "instrument", "tempo", "voice", "mood"]


def mark_conflicts(instances: list[dict]) -> None:
    by_set = collections.defaultdict(list)
    for inst in instances:
        by_set[inst["set"]].append(inst)
    for insts in by_set.values():
        conflict = len({json.dumps(i["target"]) for i in insts}) > 1
        for i in insts:
            i["conflict"] = conflict
            i["n_emitted_aspects"] = len(insts)


def save(
    out: Path,
    name: str,
    task: str,
    items: dict,
    instances: list,
    source: str,
    audio_root: str,
    extra: dict,
):
    aspect_text = {i["aspect"]: i["aspect"] for i in instances}
    meta = {
        "name": name,
        "task": task,
        "builder": "prepare_tasks",
        "source": source,
        "audio_root": audio_root,
        "aspects": sorted(aspect_text),
        "aspect_text": aspect_text,
        "n_instances": len(instances),
        "n_items": len(items),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    TaskSet(meta=meta, items=items, instances=instances).save(out)
    n_sets = len({i["set"] for i in instances})
    print(
        f"{name}: {len(instances)} questions / {n_sets} groups / {len(items)} clips "
        f"| {len(aspect_text)} aspect phrases -> {out}"
    )
    if not all(i["conflict"] for i in instances):
        print(
            f"  warning: {sum(not i['conflict'] for i in instances)} questions are in non-conflict groups"
        )


def convert_mtt(out_root: Path, wording: str, check_audio: bool = True):
    field = {"original": "aspect", "heldout": "aspect_heldout"}[wording]
    prefix = "mtt" if wording == "original" else "mtt_heldout"
    for src, task, parts in [
        ("ooo.csv", "odd_one_out", ("c1", "c2", "c3")),
        ("2afc.csv", "2afc", ("ref", "a", "b")),
    ]:
        path = MTT_ROOT / "instruct_bench" / "test" / src
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        items, instances = {}, []
        for r in rows:
            its = []
            for p in parts:
                attrs = {
                    a: [r[f"{p}_{a}"]] if r.get(f"{p}_{a}") else [] for a in MTT_ATTRS
                }
                clip = r[f"{p}_audio_path"]
                it = Item(
                    id=f"mtt:{r[f'{p}_clip_id']}",
                    path=clip,
                    labels={},
                    duration=None,
                    group=clip.split("/")[-1].split("-")[
                        0
                    ],  # <artist>-<album>-<nn>-<track>-<start>-<end>.mp3
                    meta={"clip_id": r[f"{p}_clip_id"], "attributes": attrs},
                )
                if (
                    check_audio
                    and it.id not in items
                    and not (MTT_ROOT / "MagnaTagATune" / clip).is_file()
                ):
                    raise FileNotFoundError(MTT_ROOT / "MagnaTagATune" / clip)
                items.setdefault(it.id, it)
                its.append(items[it.id])
            base = {
                "id": r["item_id"],
                "aspect": r[field],
                "set": r["group_id"],
                "attribute": r["instruction_attribute"],
                "aspect_original": r["aspect"],
                "aspect_heldout": r["aspect_heldout"],
                "attr_set": r["attr_set"],
            }
            if task == "odd_one_out":
                k = int(r["answer"]) - 1  # 1-based in the CSV
                instances.append(
                    {
                        **base,
                        "items": [it.id for it in its],
                        "target": [float(j == k) for j in range(3)],
                    }
                )
            else:
                instances.append(
                    {
                        **base,
                        "ref": its[0].id,
                        "cands": [its[1].id, its[2].id],
                        "target": 1.0 if r["answer"] == "A" else 0.0,
                    }
                )
        # labels keyed by the phrase each question uses, so the tag oracle can look them up
        phrase_attr = {i["aspect"]: i["attribute"] for i in instances}
        for it in items.values():
            it.labels = {
                ph: it.meta["attributes"][a] for ph, a in sorted(phrase_attr.items())
            }
        mark_conflicts(instances)
        save(
            out_root / prefix / task,
            f"{prefix}_{task}",
            task,
            items,
            instances,
            str(path),
            str(MTT_ROOT / "MagnaTagATune"),
            {"wording": wording, "attributes": MTT_ATTRS},
        )


def convert_mgphot(out_root: Path, check_audio: bool = True):
    for src, task in [
        ("attribute-odd-one-out.jsonl", "odd_one_out"),
        ("attribute-2afc.jsonl", "2afc"),
    ]:
        path = MGPHOT / "test" / src
        rows = [
            json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
        ]
        items, instances = {}, []
        for r in rows:
            for t in r["candidate_ids"] + (
                [r["reference_id"]] if task == "2afc" else []
            ):
                if check_audio and not (MGPHOT / "audio" / f"{t}.mp3").is_file():
                    raise FileNotFoundError(MGPHOT / "audio" / f"{t}.mp3")
                items.setdefault(
                    f"mgphot:{t}",
                    Item(id=f"mgphot:{t}", path=f"{t}.mp3", labels={}, group=None),
                )
            cands = [f"mgphot:{t}" for t in r["candidate_ids"]]
            answer = f"mgphot:{r['answer_id']}"
            assert answer in cands, r["query_id"]
            base = {
                "id": r["query_id"],
                "aspect": " and ".join(r["aspects"]),
                "set": r["pair_id"],
                "attribute_ids": r["attribute_ids"],
                "attributes": r["aspects"],
                "n_attributes": len(r["aspects"]),
                "instruction": r["instruction"],
                "template_id": r["template_id"],
            }
            if task == "odd_one_out":
                instances.append(
                    {
                        **base,
                        "items": cands,
                        "target": [float(c == answer) for c in cands],
                    }
                )
            else:
                instances.append(
                    {
                        **base,
                        "ref": f"mgphot:{r['reference_id']}",
                        "cands": cands,
                        "target": 1.0 if answer == cands[0] else 0.0,
                    }
                )
        mark_conflicts(instances)
        save(
            out_root / "mgphot" / task,
            f"mgphot_{task}",
            task,
            items,
            instances,
            str(path),
            str(MGPHOT / "audio"),
            {},
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out",
        default="data/baselines/tasks",
        help="output root for the task directories",
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["mgphot", "mtt", "mtt_heldout"],
        choices=["mgphot", "mtt", "mtt_heldout"],
    )
    ap.add_argument(
        "--no-audio-check",
        action="store_true",
        help="skip checking that every referenced audio file exists",
    )
    args = ap.parse_args()
    check = not args.no_audio_check
    out = Path(args.out)
    if "mgphot" in args.datasets:
        convert_mgphot(out, check)
    if "mtt" in args.datasets:
        convert_mtt(out, "original", check)
    if "mtt_heldout" in args.datasets:
        convert_mtt(out, "heldout", check)


if __name__ == "__main__":
    main()
