#!/usr/bin/env bash
# Zero-shot baselines on MGPHot, MagnaTagATune (MTT) and MTG-Jamendo (OOO + 2AFC).
# Run from the repository root after `python scripts/baselines/prepare_tasks.py`.
#
#   bash scripts/baselines/run_baselines.sh                                   # all groups, all datasets
#   MODELS="mert lco iris" DATASETS="jamendo" bash scripts/baselines/run_baselines.sh
#   PY=.wave/bin/python MODELS=wave bash scripts/baselines/run_baselines.sh   # WAVE-7B needs transformers 4.51.3
#   PY=.iris/bin/python MODELS=iris bash scripts/baselines/run_baselines.sh   # IRIS needs transformers 5.8.1
#
# Setting (as in the paper): audio embedding models encode FULL tracks (chunked by each model's
# native unit and averaged); LALMs receive the centre 30 s of each clip.
#
# Model groups (MODELS):
#   ref                 random embeddings + tag oracle (aspect / aspect-agnostic; no audio needed)
#   mert                MERT-v1-95M, MERT-v1-330M, MERT-v2-FullSong (layer average and last layer)
#   lco iris alm2vec wave embeddinggemma
#                       instruction-aware embeddings; MODES="aspect plain" (default) or "aspect"
#   music-flamingo-pair qwen2.5-omni-3b-pair                  LALM direct, pairwise 0-10 rating
#   music-flamingo qwen2.5-omni-3b                            LALM direct, triplet (OOO only)
#   music-flamingo-caption-pair qwen2.5-omni-3b-caption-pair  LALM cascade, pairwise
#   music-flamingo-caption qwen2.5-omni-3b-caption            LALM cascade, triplet (OOO only)
# Datasets (DATASETS): mgphot mtt jamendo (default), plus mtt_heldout for the held-out wording.
#
# Results: $BASELINE_OUTPUT/<task name>/<model tag>/{metrics.json,instances.jsonl}
# (BASELINE_OUTPUT defaults to results/baselines); summary: python -m musim leaderboard.
# Features and LALM ratings are cached under $BASELINE_OUTPUT/cache, so an interrupted run
# resumes where it stopped.
# The body is a function so bash parses the whole file before running anything.
__main__() {
set -uo pipefail
PY=${PY:-python}
DEVICE=${DEVICE:-cuda}
MODELS=${MODELS:-"ref mert lco alm2vec embeddinggemma music-flamingo-pair qwen2.5-omni-3b-pair music-flamingo qwen2.5-omni-3b music-flamingo-caption-pair qwen2.5-omni-3b-caption-pair music-flamingo-caption qwen2.5-omni-3b-caption"}
DATASETS=${DATASETS:-"mgphot mtt jamendo"}
MODES=${MODES:-"aspect plain"}
TASK_ROOT=${TASK_ROOT:-data/baselines/tasks}
JAMENDO_ROOT=${JAMENDO_ROOT:-data/mtg-jamendo}
MF_CKPT=${MF_CKPT:-nvidia/music-flamingo-2601-hf}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}

"$PY" -c "import torch, transformers; print('[env]', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" \
  || { echo "[env] $PY cannot import torch/transformers"; exit 1; }

FAILED=()

# task directories (+ audio root override) of one dataset
task_dirs() {
  case $1 in
    mgphot)      echo "$TASK_ROOT/mgphot/odd_one_out $TASK_ROOT/mgphot/2afc" ;;
    mtt)         echo "$TASK_ROOT/mtt/odd_one_out $TASK_ROOT/mtt/2afc" ;;
    mtt_heldout) echo "$TASK_ROOT/mtt_heldout/odd_one_out $TASK_ROOT/mtt_heldout/2afc" ;;
    jamendo)     echo "$JAMENDO_ROOT/tasks/v2_split0_test/odd_one_out $JAMENDO_ROOT/tasks/v2_split0_test/2afc" ;;
    *) echo "unknown dataset $1" >&2; return 1 ;;
  esac
}
audio_args() {  # MTG-Jamendo's task files store the builder's audio path; point them at the data dir
  if [[ $1 == jamendo ]]; then echo "--audio-root $JAMENDO_ROOT/audio-low-subset"; fi
}

run() {  # run <dataset> <task dirs...> -- <musim eval args...>
  local ds=$1; shift
  local dirs=() ; while [[ $1 != -- ]]; do dirs+=("$1"); shift; done; shift
  for d in "${dirs[@]}"; do [[ -f $d/meta.json ]] || { echo "[skip] $d missing (run prepare_tasks.py?)"; return 0; }; done
  echo; echo "=== [$ds] $*"
  # shellcheck disable=SC2046
  "$PY" -m musim eval --task-dir "${dirs[@]}" $(audio_args "$ds") "$@" || FAILED+=("[$ds] $*")
}

for ds in $DATASETS; do
  dirs=$(task_dirs "$ds") || { FAILED+=("unknown dataset $ds"); continue; }
  read -r -a ALL <<< "$dirs"
  ODD=("${ALL[0]}")                 # triplet protocols only apply to odd-one-out
  FULL=(--clip-seconds 0)           # embedding models: full tracks
  for group in $MODELS; do
    case $group in
      ref)
        run "$ds" "${ALL[@]}" -- --model random
        if [[ $ds != mgphot ]]; then  # MGPHot ships no per-track labels
          run "$ds" "${ALL[@]}" -- --model tag-oracle
          run "$ds" "${ALL[@]}" -- --model tag-oracle -M mode=overall
        fi ;;
      mert)  # v1 = 5 s context (chunks of 5 s); v2-FullSong = 30 s chunks
        for v in ${MERT_VARIANTS:-mert-v1-95m mert-v1-330m mert-v2-fullsong}; do
          CH=(); [[ $v == mert-v2-* ]] && CH=(-M chunk_seconds=30)
          for layer in mean last; do
            run "$ds" "${ALL[@]}" -- --model mert -M variant="$v" -M layer=$layer "${CH[@]}" "${FULL[@]}" --device "$DEVICE"
          done
        done ;;
      lco|iris|alm2vec|wave)
        name=$group; [[ $group == lco ]] && name=lco-omni-3b; [[ $group == iris ]] && name=iris-omni-3b; [[ $group == wave ]] && name=wave-7b
        for mode in $MODES; do
          run "$ds" "${ALL[@]}" -- --model $name -M mode=$mode -M chunk_seconds=30 "${FULL[@]}" --device "$DEVICE"
        done ;;
      embeddinggemma)  # 10 s windows (processor cap 11.2 s), averaged over the track
        for mode in $MODES; do
          run "$ds" "${ALL[@]}" -- --model embeddinggemma-2 -M mode=$mode "${FULL[@]}" --device "$DEVICE"
        done ;;
      music-flamingo|qwen2.5-omni-3b|music-flamingo-caption|qwen2.5-omni-3b-caption)  # triplet, OOO only
        CK=(); [[ $group == music-flamingo* ]] && CK=(-M checkpoint="$MF_CKPT")
        run "$ds" "${ODD[@]}" -- --model $group "${CK[@]}" -M segment_seconds=30 -M n_orders=6 --device "$DEVICE" ;;
      music-flamingo-pair|qwen2.5-omni-3b-pair|music-flamingo-caption-pair|qwen2.5-omni-3b-caption-pair)
        CK=(); [[ $group == music-flamingo* ]] && CK=(-M checkpoint="$MF_CKPT")
        run "$ds" "${ALL[@]}" -- --model "${group%-pair}-pairwise" "${CK[@]}" -M segment_seconds=30 --device "$DEVICE" ;;
      *) echo "unknown model group: $group"; FAILED+=("$group") ;;
    esac
  done
done

"$PY" -m musim leaderboard
if (( ${#FAILED[@]} )); then
  echo; echo "FAILED runs:"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
}; __main__ "$@"; exit $?  # same line: bash never reads past here, even if the file is edited meanwhile
