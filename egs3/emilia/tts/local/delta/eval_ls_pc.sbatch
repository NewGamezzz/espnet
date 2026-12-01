#!/bin/bash
# Delta: LibriSpeech-PC evaluation of one frozen checkpoint on one GPU
# (conf/inference_f5_ls_pc_delta.yaml): the F5-TTS paper's cross-sentence
# test, 1,127 pinned prompt and target pairs of LibriSpeech test-clean,
# scored with the official F5-TTS scripts (WER with faster-whisper large-v3,
# speaker similarity with the WavLM-large ECAPA model, UTMOS).
#
# Stages (STAGES, default "prepare infer score"):
#   prepare  builds data/eval/librispeech_pc/manifest.tsv and gt_wavs/ once
#   infer    checks the checkpoint, synthesizes, and links the audio into
#            exp/eval_ls_pc_<name>/inference_f5_ls_pc_delta/wavs
#   score    WER, similarity, UTMOS and the pooled WER of that directory;
#            with SCORE_GT=1 the ground-truth audio is scored first. Trust a
#            scorer only once it reproduces the ground-truth row.
#
# The checkpoint must be a file that training will not replace: copy or
# hard-link the step file somewhere else first. last.ckpt is refused.
#
# Site settings, in local/delta/site_env.sh (see local/delta/env.sh) or the
# environment:
#   EMILIA_F5TTS_REPO     checkout of the official F5-TTS repository (its
#                         data/ holds the test list, src/ the scorer)
#   EMILIA_LS_TEST_CLEAN  LibriSpeech test-clean directory
#   EMILIA_SCORE_PY       python of an env that can import f5_tts
#   EMILIA_SCORE_PYLIBS   optional: extra packages for that python
#                         (faster-whisper, jiwer, zhon)
#   EMILIA_SCORE_HOME     directory holding
#                         checkpoints/UniSpeech/wavlm_large_finetune.pth
#   EMILIA_EXP_STORE      optional: where exp/eval_ls_pc_<name> really lives
#   HF_HOME, TORCH_HOME   optional: model caches of both pythons
#
# Usage, from the recipe dir (the account is given at submit time):
#   sbatch --account=<gpu account> local/delta/eval_ls_pc.sbatch <checkpoint> [name]
# The name defaults to the checkpoint's file name without .ckpt.
#SBATCH --job-name=emilia_eval_ls_pc
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/eval_ls_pc_%j.out
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
source "$SLURM_SUBMIT_DIR/local/delta/env.sh"
CKPT=${1:?usage: eval_ls_pc.sbatch <frozen checkpoint> [name]}
: "${EMILIA_F5TTS_REPO:?set EMILIA_F5TTS_REPO (official F5-TTS checkout)}"
: "${EMILIA_LS_TEST_CLEAN:?set EMILIA_LS_TEST_CLEAN (LibriSpeech test-clean)}"
: "${EMILIA_SCORE_PY:?set EMILIA_SCORE_PY (python that imports f5_tts)}"
: "${EMILIA_SCORE_HOME:?set EMILIA_SCORE_HOME (holds checkpoints/UniSpeech)}"
if [ -L "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "$CKPT is a link or does not exist; give a frozen checkpoint file" >&2
  exit 1
fi
EMILIA_EVAL_CKPT=$(realpath "$CKPT")
EMILIA_EVAL_NAME=${2:-$(basename "$CKPT" .ckpt)}
export EMILIA_EVAL_CKPT EMILIA_EVAL_NAME
CONF=conf/inference_f5_ls_pc_delta.yaml
STAGES=${STAGES:-"prepare infer score"}
TAG=eval_ls_pc_$EMILIA_EVAL_NAME
EVAL_DATA=data/eval/librispeech_pc
F5_EVAL=$EMILIA_F5TTS_REPO/src/f5_tts/eval
mkdir -p logs exp
if [ -n "${EMILIA_EXP_STORE:-}" ] && [ ! -e "exp/$TAG" ]; then
  mkdir -p "$EMILIA_EXP_STORE/$TAG"
  ln -s "$EMILIA_EXP_STORE/$TAG" "exp/$TAG"
fi
mkdir -p "exp/$TAG"
OUT=$(realpath "exp/$TAG")/$(basename "$CONF" .yaml)
GEN_WAVS=$OUT/wavs
git -C "$ROOT" log -1 --format='tree: %h %s' || true
echo "checkpoint: $EMILIA_EVAL_CKPT  name: $EMILIA_EVAL_NAME  stages: $STAGES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
date

# The scorer runs in its own environment, next to checkpoints/, which is
# where the official scripts look for the similarity weights.
score_py() {
  (
    mkdir -p "$EMILIA_SCORE_HOME/run"
    cd "$EMILIA_SCORE_HOME/run"
    PYTHONPATH=$EMILIA_F5TTS_REPO/src${EMILIA_SCORE_PYLIBS:+:$EMILIA_SCORE_PYLIBS} \
      PYTHONNOUSERSITE=1 "$EMILIA_SCORE_PY" "$@"
  )
}

for stage in $STAGES; do
  case "$stage" in
    prepare)
      if [ ! -s "$EVAL_DATA/manifest.tsv" ]; then
        $PY "$ROOT/egs3/libritts/tts/local/prepare_librispeech_pc.py" \
          --lst "$EMILIA_F5TTS_REPO/data/librispeech_pc_test_clean_cross_sentence.lst" \
          --test_clean_root "$EMILIA_LS_TEST_CLEAN" \
          --out_tsv "$EVAL_DATA/manifest.tsv" --gt_wav_dir "$EVAL_DATA/gt_wavs"
      fi
      ;;
    infer)
      $PY local/delta/check_imports.py "$ROOT"
      $PY local/delta/check_ckpt.py "$EMILIA_EVAL_CKPT"
      $PY run.py --stages infer --inference_config "$CONF"
      # the scorer wants one flat directory of <utt>.wav
      rm -rf "$GEN_WAVS"
      mkdir -p "$GEN_WAVS"
      n=0
      for f in "$OUT"/librispeech_pc/wav/*.wav; do
        [ -e "$f" ] || continue
        ln -s "$f" "$GEN_WAVS/$(basename "$f")"
        n=$((n + 1))
      done
      if [ "$n" -eq 0 ]; then
        echo "no audio under $OUT/librispeech_pc/wav" >&2
        exit 1
      fi
      echo "INFER_DONE $n files in $GEN_WAVS"
      date
      ;;
    score)
      DIRS=("$GEN_WAVS")
      if [ -n "${SCORE_GT:-}" ]; then
        DIRS=("$SLURM_SUBMIT_DIR/$EVAL_DATA/gt_wavs" "$GEN_WAVS")
      fi
      for d in "${DIRS[@]}"; do
        echo "=== scoring $d"
        score_py "$F5_EVAL/eval_librispeech_test_clean.py" -e wer -g "$d" \
          -p "$EMILIA_LS_TEST_CLEAN" -n 1
        score_py "$F5_EVAL/eval_librispeech_test_clean.py" -e sim -g "$d" \
          -p "$EMILIA_LS_TEST_CLEAN" -n 1
        score_py "$F5_EVAL/eval_utmos.py" --audio_dir "$d"
        score_py "$ROOT/egs3/libritts/tts/local/pooled_wer_from_jsonl.py" \
          "$d/_wer_results.jsonl"
        date
      done
      ;;
    *)
      echo "unknown stage: $stage" >&2
      exit 1
      ;;
  esac
done
echo "EVAL_DONE $STAGES"
