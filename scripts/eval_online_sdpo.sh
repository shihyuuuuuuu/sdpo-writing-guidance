#!/usr/bin/env bash
set -euo pipefail

# Run online SDPO evaluation: interleaved training + evaluation loop.
#
# Parameters are read from .env automatically by Python and can be overridden
# directly via CLI flags:
#   bash ./scripts/eval_online_sdpo.sh --lr 5e-6 --loss_mode jsd --run_id my-exp
#   bash ./scripts/eval_online_sdpo.sh --dry-run --lr 5e-6

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=true
  shift # 把參數往左推一格，第一個參數捨棄(也就是 --dry-run)
  echo "Dry run mode enabled. Commands will be printed but not executed."
fi

# 取得腳本所在目錄的上一層，也就是 scripts/ 上一層的 sdpo_feedback/
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 其他變數可見 ~/.bashrc
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd "$REPO_ROOT"

python_cmd=(
  "$REPO_ROOT/.venv/bin/python" -m online_sdpo.eval_online_sdpo
  "$@"
)

if [[ "$DRY_RUN" == "true" ]]; then
  printf '%q ' "${python_cmd[@]}"
  printf '\n'
else
  "${python_cmd[@]}"
fi
