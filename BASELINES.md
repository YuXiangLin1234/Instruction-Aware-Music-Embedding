# Zero-shot baselines

This document covers the code that evaluates the zero-shot baselines of the paper on the same
questions as our model: MGPHot, MagnaTagATune (MTT) and MTG-Jamendo, each with odd-one-out
(OOO) and two-alternative forced choice (2AFC). It is independent of the training and
evaluation code of our model (`train.py`, `evaluate.py`, `cmr/`).

| Path | Purpose |
| --- | --- |
| [musim/](musim) | Baseline models, evaluator and command line (`python -m musim`) |
| [scripts/baselines/prepare_tasks.py](scripts/baselines/prepare_tasks.py) | Convert the MGPHot and MTT test questions into task directories |
| [scripts/baselines/run_baselines.sh](scripts/baselines/run_baselines.sh) | Run every baseline on every dataset |
| [requirements-baselines.txt](requirements-baselines.txt) | Extra packages on top of `requirements.txt` |

## Setup

```bash
python -m pip install -r requirements.txt -r requirements-baselines.txt
```

Two baselines pin incompatible `transformers` versions and need separate environments:

| Model | Environment |
| --- | --- |
| WAVE-7B | `transformers==4.51.3` (the authors' requirement) |
| IRIS-Embed-Qwen2.5-Omni-3B | `transformers==5.8.1` (the model card's requirement) |

Pass the interpreter of such an environment with `PY=...` (see below).

## Data

The baselines read the same data directories and environment variables as `evaluate.py`
(see the Data section of the README).

| Dataset | Questions | Audio |
| --- | --- | --- |
| MGPHot (`MGPHOT_TEST`) | `test/attribute-{odd-one-out,2afc}.jsonl` | `audio/<track_id>.mp3` |
| MTT (`MTT_ROOT`) | `instruct_bench/test/{ooo,2afc}.csv` | `MagnaTagATune/<clip>` |
| MTG-Jamendo (`JAMENDO_ROOT`) | `tasks/v2_split0_test/{odd_one_out,2afc}` | `audio-low-subset/` |

Convert the MGPHot and MTT questions once. MTG-Jamendo is already in the task format and is
shared with `evaluate.py`.

```bash
python scripts/baselines/prepare_tasks.py      # writes data/baselines/tasks/{mgphot,mtt,mtt_heldout}
```

`mtt_heldout` replaces every attribute description with its held-out paraphrase.

## Running

From the repository root, on a GPU machine:

```bash
bash scripts/baselines/run_baselines.sh                                    # default groups, all datasets
PY=/path/to/wave-env/bin/python MODELS=wave bash scripts/baselines/run_baselines.sh
PY=/path/to/iris-env/bin/python MODELS=iris bash scripts/baselines/run_baselines.sh
MODELS="mert lco" DATASETS="jamendo" bash scripts/baselines/run_baselines.sh   # a subset
python -m musim leaderboard                                                # summary (%)
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODELS` | all groups except `wave` and `iris` | Model groups (listed at the top of `run_baselines.sh`) |
| `DATASETS` | `mgphot mtt jamendo` | Add `mtt_heldout` for the held-out wording |
| `MODES` | `aspect plain` | Instruction-aware embeddings with the attribute instruction (`aspect`) and with the model's generic instruction (`plain`, used for the instruction ablation) |
| `PY` | `python` | Interpreter |
| `BASELINE_OUTPUT` | `results/baselines` | Directory for results and caches |

Results are written to `$BASELINE_OUTPUT/<task>/<model tag>/` as `metrics.json` (accuracy,
group accuracy, switch rate with 95% confidence intervals from bootstrap resampling over
groups) and `instances.jsonl` (per-question scores and predictions). Audio features and LALM
ratings are cached under `$BASELINE_OUTPUT/cache/`, so an interrupted run resumes where it
stopped. A single model can also be run directly:

```bash
python -m musim eval --task-dir data/baselines/tasks/mtt/odd_one_out data/baselines/tasks/mtt/2afc \
    --model lco-omni-3b -M mode=aspect -M chunk_seconds=30 --clip-seconds 0 --device cuda
```

Each task stores clip paths relative to an audio root, read from the task's `meta.json`
(`audio_root`). `prepare_tasks.py` records the MGPHot and MTT audio directories, so run
from the repository root, or pass `--audio-root` after moving the data. For MTG-Jamendo,
always pass `--audio-root $JAMENDO_ROOT/audio-low-subset` when calling `musim eval`
directly; `run_baselines.sh` does this automatically.

## Baselines

| Family | Model | Checkpoint | Decision |
| --- | --- | --- | --- |
| Instruction-agnostic embedding | MERT-v1-95M, MERT-v1-330M, MERT-v2-FullSong | `m-a-p/MERT-v1-95M`, `m-a-p/MERT-v1-330M`, `m-a-p/MERT-v2-FullSong` | Cosine similarity of layer-averaged (or last-layer) states |
| Instruction-aware embedding | LCO-Omni-3B | `LCO-Embedding/LCO-Embedding-Omni-3B-2605` | Cosine similarity |
| | IRIS-Omni-3B | `lca0503/IRIS-Embed-Qwen2.5-Omni-3B` | Cosine similarity |
| | ALM2Vec | `cara-ai/ALM2Vec-FT` | Cosine similarity |
| | WAVE-7B | `tsinghua-ee/WAVE-7B` | Cosine similarity |
| | EmbeddingGemma 2 | `google/embeddinggemma-2` | Cosine similarity |
| LALM direct inference | Music Flamingo, Qwen2.5-Omni-3B | `nvidia/music-flamingo-2601-hf`, `Qwen/Qwen2.5-Omni-3B` | Pairwise 0–10 rating, or triplet A/B/C (OOO only) |
| LALM cascade | Music Flamingo, Qwen2.5-Omni-3B | as above | One-sentence caption of the attribute per clip, then a text-only pairwise rating or triplet choice |

The instruction of every model inserts the attribute description into the model's own prompt
template; the templates are documented at the top of each file in `musim/models/`.

- Audio embedding models encode full tracks, split into each model's native unit
  (5 s for MERT-v1, 10 s for EmbeddingGemma 2, 30 s otherwise) and averaged. LALMs receive the
  centre 30 s of each clip.
- Pairwise LALM scores are the expected rating from the digit probabilities, averaged over
  both clip orders; triplet scores are averaged over all six clip orders.

## Comparison with our model

- **Same questions and grouping.** OOO answers the clip outside the most similar pair; 2AFC
  answers the more similar candidate.
- **Attribute descriptions.** On MTT, the baselines use the question's own phrase, as our
  model does. On MGPHot, the baselines receive the attribute names (for example, "prominence
  of the piano") inside their own templates, whereas `evaluate.py` gives our model the full
  instruction sentence of the dataset.
- **Ties.** When a baseline assigns exactly equal scores, the question receives the average
  correctness of the tied options; `evaluate.py` takes the first maximum.
- **Random baseline.** The `random` model uses random but fixed embeddings per clip, so it is
  instruction-agnostic. The table's "random guessing" row (independent guessing per question)
  is computed analytically.
