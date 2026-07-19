#!/usr/bin/env zsh
# Continuously run depth-wise beam search from START_DEPTH until manually stopped.
#
# Usage:
#   zsh scripts/runners/run_continuous_beam.sh START_DEPTH [EXPERIMENT_ROOT]
#
# Example:
#   zsh scripts/runners/run_continuous_beam.sh 9
#
# The script delegates one depth at a time to scripts/core/run_depth.py.
# Candidate generation, LLM screening, staged evaluation, promotion, early stop,
# and failure-memory writing are all handled by run_depth.py.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: zsh scripts/runners/run_continuous_beam.sh START_DEPTH [EXPERIMENT_ROOT]" >&2
  exit 2
fi

START_DEPTH="$1"
EXPERIMENT_ROOT="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_DIR="$EXPERIMENT_ROOT/logs"
LOG_FILE="$LOG_DIR/continuous_beam_from_depth${START_DEPTH}.log"
PID_FILE="$LOG_DIR/continuous_beam.pid"

mkdir -p "$LOG_DIR"
cd "$EXPERIMENT_ROOT"
echo "$$" > "$PID_FILE"

if [[ -f "long_text_consistency/.env" ]]; then
  set -a
  source "long_text_consistency/.env"
  set +a
fi

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export DISABLE_THINKING="${DISABLE_THINKING:-1}"

echo "===== CONTINUOUS BEAM START $(date '+%Y-%m-%d %H:%M:%S') =====" | tee -a "$LOG_FILE"
echo "start_depth=$START_DEPTH" | tee -a "$LOG_FILE"
echo "experiment_root=$EXPERIMENT_ROOT" | tee -a "$LOG_FILE"
echo "LLM_PROVIDER=$LLM_PROVIDER CODEX_MODEL=${CODEX_MODEL:-} DISABLE_THINKING=$DISABLE_THINKING" | tee -a "$LOG_FILE"
echo "Stop with Ctrl-C, or kill the pid stored in $PID_FILE." | tee -a "$LOG_FILE"

depth="$START_DEPTH"
while true; do
  depth_padded="$(printf "%02d" "$depth")"
  echo "===== DEPTH $depth START $(date '+%Y-%m-%d %H:%M:%S') =====" | tee -a "$LOG_FILE"

  if "$PYTHON_BIN" -u "scripts/core/run_depth.py" --depth "$depth" 2>&1 | tee -a "$LOG_FILE"; then
    echo "===== DEPTH $depth DONE $(date '+%Y-%m-%d %H:%M:%S') =====" | tee -a "$LOG_FILE"
  else
    echo "===== DEPTH $depth FAILED $(date '+%Y-%m-%d %H:%M:%S') =====" | tee -a "$LOG_FILE"
    exit 1
  fi

  if [[ ! -f "rounds/depth_${depth_padded}/promoted_node.json" ]]; then
    echo "===== DEPTH $depth incomplete: missing promoted_node.json =====" | tee -a "$LOG_FILE"
    exit 1
  fi

  depth=$((depth + 1))
done
