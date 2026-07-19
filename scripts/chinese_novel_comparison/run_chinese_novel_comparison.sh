#!/bin/zsh
# Re-run chinese-novelist native skill on chapters 002-016 with the same model
# family used by the current beam-search pipeline: Qwen/Qwen3-8B, no thinking.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
BASELINES="$REPO_ROOT/baselines"
SRC="$REPO_ROOT/scripts/chinese_novel_comparison"
RUN_DIR="$BASELINES/chinese_novelist_qwen8b_002_016_rerun"
LOG="$RUN_DIR/run.log"
NOHUP_LOG="$RUN_DIR/run_nohup.log"
PY="/opt/homebrew/opt/python@3.14/bin/python3.14"

mkdir -p "$RUN_DIR"
cp "$SRC/run_native_full.py" "$RUN_DIR/run_native_full.py"

"$PY" - "$RUN_DIR/run_native_full.py" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
text = text.replace(
    'profiles = parse_files(raw_a)["00-人物档案.md"]',
    '''try:
        profiles = parse_files(raw_a)["00-人物档案.md"]
    except Exception:
        print("phase2a output missing FILE marker; using raw output as 00-人物档案.md")
        profiles = raw_a.strip()''',
)
text = text.replace(
    'outline = parse_files(raw_b)["01-大纲.md"]',
    '''try:
        outline = parse_files(raw_b)["01-大纲.md"]
    except Exception:
        print("phase2b output missing FILE marker; using raw output as 01-大纲.md")
        outline = raw_b.strip()''',
)
path.write_text(text, encoding="utf-8")
PY

cat > "$RUN_DIR/config.json" <<'JSON'
{
  "experiment": "chinese_novelist_qwen8b_002_016_rerun",
  "group": "cn_qwen8b_native_rerun",
  "run_name": "cn_qwen8b_native_rerun_002_016",
  "framework": "chinese-novelist 原生 Phase2规划 + Phase3串行写作 + 完整 skill bundle（全部 references）",
  "not_used": ["encoder_outputs", "state_snapshots", "build_user_prompt", "decoder_skill.md"],
  "generator_model": "Qwen/Qwen3-8B",
  "generator_note": "与当前 beam search 主流程保持一致：SiliconFlow OpenAI-compatible endpoint，Qwen/Qwen3-8B，关闭 thinking。",
  "judge_model": "Qwen/Qwen3-8B",
  "chapters": "002-016",
  "native_targets": {
    "words_per_chapter": "3000-5000",
    "writing_mode": "serial"
  }
}
JSON

cd "$REPO_ROOT"
set -a
if [[ -f "long_text_consistency/.env" ]]; then
  source long_text_consistency/.env
fi
set +a

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export CODEX_MODEL="Qwen/Qwen3-8B"
export DISABLE_THINKING="1"

{
  echo "===== chinese-novelist qwen8b 002-016 START $(date '+%Y-%m-%d %H:%M:%S') ====="
  echo "RUN_DIR=$RUN_DIR"
  echo "LLM_PROVIDER=$LLM_PROVIDER CODEX_MODEL=$CODEX_MODEL DISABLE_THINKING=$DISABLE_THINKING"
  echo "OPENAI_BASE_URL=${OPENAI_BASE_URL:-}"
} | tee "$LOG"

cd "$RUN_DIR"
nohup "$PY" -u run_native_full.py --start 2 --end 16 >> "$NOHUP_LOG" 2>&1 &
PID=$!
echo "$PID" > "$RUN_DIR/run.pid"

{
  echo "started pid=$PID"
  echo "watch log:"
  echo "tail -f '$NOHUP_LOG'"
  echo "scores will be written to:"
  echo "$RUN_DIR/scores.csv"
} | tee -a "$LOG"
