<div align="center">

# Instruction-Guided Music Similarity

**Which two tracks sound most alike? It depends on what you listen for.**

[Quick start](#quick-start) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [Code](#code)

</div>

Three tracks can share a rhythm but differ in instrumentation. Given a comparison
instruction, the model embeds each track, finds the pair with the highest cosine
similarity, and selects the remaining track as the odd one out.

For example, if the closest pair is **A and C**, the answer is **B**.
Changing the instruction can change the answer for the same three recordings.

## Quick start

Use Python 3.12, a CUDA-capable GPU for the model, and FFmpeg for fallback
audio decoding. From the project root, install the dependencies in your active
environment.

```bash
python -m pip install -r requirements.txt
python train.py --help
python evaluate.py --help
```

The model and tokenizer load directly from `Qwen/Qwen2.5-Omni-3B` on
Hugging Face. Set `HF_HOME` to reuse an existing cache or `QWEN_MODEL`
to load a local copy.

## Data

Supply the audio and question tables separately. Model weights are downloaded on demand.
Place each dataset at its default location or set the corresponding environment
variable before running the commands below. Training only needs the first row.

| Dataset | Default directory | Override |
| --- | --- | --- |
| Fixed training and validation | `data/mixed_training` | `MUSIC_DATA` |
| MGPHot evaluation | `data/mgphot_testing` | `MGPHOT_TEST` |
| MagnaTagATune evaluation | `data/MagnaTagATune` | `MTT_ROOT` |
| MTG-Jamendo evaluation | `data/mtg-jamendo` | `JAMENDO_ROOT` |

### Question tables

| Dataset | Training | Validation |
| --- | ---: | ---: |
| MGPHot | [`train/mgphot.csv`](#batch-order) · 20,000 | `val/mgphot.csv` · 1,000 |
| MagnaTagATune | [`train/mtt.csv`](#batch-order) · 20,000 | `val/mtt.csv` · 2,186 |

Each row contains the instruction, candidate IDs `c1` through `c3`, the
one-based `odd_index`, and the matching `answer_id`. Resolve IDs as strings
through `audio_index.csv`. Audio paths are relative to the dataset directory.

## Training

From the project root, run the following command with the fixed question
tables and audio in place. The training script creates its output directory.

```bash
python train.py
```

To use custom paths, run `python train.py --data /path/to/dataset --output runs/my_model`.
To check the question tables and audio index separately, run `python -m cmr.qwen_mixed`.

The audio tower stays frozen. Training updates the audio projection and rank-64
LoRA adapters in the language model. Tracks longer than 300 seconds are split
into non-overlapping windows. Their normalized embeddings are weighted by
duration before pooling.

| Setting | Value |
| --- | --- |
| Objective | Cross-entropy over the three candidate pairs |
| Temperature | 0.05 |
| Optimizer | AdamW, learning rate 5e-5 |
| Batch size | 16 questions |
| Output | `results/qwen_fixed/` |

Use `--max-steps` to set the total optimizer step budget. To resume, pass the
checkpoint named by `latest` in `training.json`. The loader checks the audio
index and table digest against the checkpoint before continuing.

```bash
python train.py --resume results/qwen_fixed/step-2500.pt
```

## Evaluation

Training reports question accuracy and the fraction of groups with every
answer correct. Use `base` for the original model or a checkpoint stem such
as `step-2500` for a trained adapter. Set `QWEN_OUTPUT` to change the default
run directory for both training and evaluation. If you trained with a custom
`--output`, set `QWEN_OUTPUT` to that directory before evaluating.

```bash
python evaluate.py mgphot base
python evaluate.py mgphot step-2500
python evaluate.py mtt step-2500
python evaluate.py jamendo step-2500
```

- MGPHot expects `audio/<track_id>.mp3` and `test/attribute-*.jsonl`.
- MagnaTagATune expects `instruct_bench/config.json`, test CSVs under
  `instruct_bench/test/`, and clips under `MagnaTagATune/`.
- MTG-Jamendo expects `tasks/v2_split0_test/` and `audio-low-subset/`.

## Code

| File | Purpose |
| --- | --- |
| [train.py](train.py) | Start or resume training |
| [evaluate.py](evaluate.py) | Select a benchmark and checkpoint |
| [qwen_mixed.py](cmr/qwen_mixed.py) | Read and validate the fixed question tables |
| [qwen_model.py](cmr/qwen_model.py) | Encode audio and instructions, pool windows and install LoRA |
| [qwen_train.py](cmr/qwen_train.py) | Update parameters, validate, save and resume |
| [qwen_test.py](cmr/qwen_test.py) | Score odd-one-out, and two-alternative choice tasks |
| [qwen_ood.py](cmr/qwen_ood.py) | Run MagnaTagATune and MTG-Jamendo evaluation |
