#!/usr/bin/env bash
set -euo pipefail

# AMDE AIM ULTRA — Persistent Overnight Completion Launcher
# Uses tmux if available, otherwise detached nohup; delegates checkpointing & PID locking to run_overnight_completion.py.

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x ".venv-aim-ultra/Scripts/python.exe" ]]; then
  PYTHON_BIN=".venv-aim-ultra/Scripts/python.exe"
elif [[ -x ".venv-aim-ultra/bin/python" ]]; then
  PYTHON_BIN=".venv-aim-ultra/bin/python"
fi

RUNTIME_DIR=".pytest_cache/aim_ultra_overnight"
mkdir -p "$RUNTIME_DIR/logs"

if command -v tmux >/dev/null 2>&1; then
  SESSION="aim_ultra_overnight"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session $SESSION already active."
    exit 0
  fi
  tmux new-session -d -s "$SESSION" "$PYTHON_BIN scripts/aim_ultra/run_overnight_completion.py --resume"
  echo "Launched detached tmux session: $SESSION"
else
  nohup "$PYTHON_BIN" scripts/aim_ultra/run_overnight_completion.py --resume \
    > "$RUNTIME_DIR/logs/launcher.stdout.log" 2>&1 &
  PID=$!
  sleep 1
  if kill -0 "$PID" 2>/dev/null; then
    echo "Launched detached overnight runner (PID=$PID)."
  else
    echo "ERROR: Detached runner exited immediately; inspect $RUNTIME_DIR/logs/launcher.stdout.log" >&2
    exit 1
  fi
fi
