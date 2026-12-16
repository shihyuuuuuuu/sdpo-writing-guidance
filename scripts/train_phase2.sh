#!/usr/bin/env bash
set -euo pipefail

# Run Phase 2 User Simulator training.
#
# Usage:
#   PHASE1_ADAPTER=/shareData/shihyu/outputs/<phase1_run>/best_phase1/adapter \
#     RUN_ID=phase2-grpo bash ./scripts/train_phase2.sh [--update_mode grpo ...]
#   PHASE1_ADAPTER=... bash ./scripts/train_phase2.sh --dry-run

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=true
  shift
  echo "Dry run mode enabled. Commands will be printed but not executed."
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
cd "$REPO_ROOT"

RUN_ID="${RUN_ID:-phase2-simulator-$(date +%Y%m%d-%H%M%S)}"
PHASE1_ADAPTER="${PHASE1_ADAPTER:-}"
TRAIN_SOURCE="${TRAIN_SOURCE:-./data/金庸/context_4/train.jsonl}"
UPDATE_MODE="${UPDATE_MODE:-grpo}"
TRAIN_N="${TRAIN_N:-400}"
EVAL_N="${EVAL_N:-50}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EVAL_EVERY="${EVAL_EVERY:-5}"
LR="${LR:-5e-6}"
NUM_CANDIDATES="${NUM_CANDIDATES:-4}"
SEED="${SEED:-1510}"

if [[ -z "$PHASE1_ADAPTER" ]] && [[ "$*" != *"--phase1_adapter"* ]]; then
  echo "Error: PHASE1_ADAPTER (or --phase1_adapter <path>) must be set." >&2
  exit 1
fi

python_cmd=(
  "$REPO_ROOT/.venv/bin/python" -m online_sdpo.train_phase2_simulator
  --run_id "$RUN_ID"
  --train_source "$TRAIN_SOURCE"
  --update_mode "$UPDATE_MODE"
  --train_n "$TRAIN_N"
  --eval_n "$EVAL_N"
  --batch_size "$BATCH_SIZE"
  --eval_every "$EVAL_EVERY"
  --lr "$LR"
  --num_candidates "$NUM_CANDIDATES"
  --seed "$SEED"
)
if [[ -n "$PHASE1_ADAPTER" ]]; then
  python_cmd+=(--phase1_adapter "$PHASE1_ADAPTER")
fi
python_cmd+=("$@")

if [[ "$DRY_RUN" == "true" ]]; then
  printf '%q ' "${python_cmd[@]}"
  printf '\n'
else
  echo "=== PHASE 2 USER SIMULATOR TRAINING ==="
  echo "RUN_ID:         $RUN_ID"
  echo "PHASE1_ADAPTER: ${PHASE1_ADAPTER:-(from CLI)}"
  echo "TRAIN_SOURCE:   $TRAIN_SOURCE"
  echo "UPDATE_MODE:    $UPDATE_MODE"
  "${python_cmd[@]}"
fi
