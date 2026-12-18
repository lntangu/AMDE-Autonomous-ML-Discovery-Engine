#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME_DIR="${GC2_RUNTIME_DIR:-$REPO_ROOT/.gc2_local_runtime}"
CONTROL_DIR="$REPO_ROOT/infra/cloudflare-gc2"
OBS_DIR="$REPO_ROOT/infra/cloudflare-gc2-observatory"
PERSIST_DIR="$RUNTIME_DIR/wrangler_state"
PID_DIR="$RUNTIME_DIR/pids"
LOG_DIR="$RUNTIME_DIR/logs"
STAGING_DIR="${GC2_STAGING_DIR:-/mnt/c/Users/Admin/Downloads/AMDE_GC2_STAGED_DATA}"
CONTROL_PORT="${GC2_CONTROL_PORT:-8787}"
OBS_PORT="${GC2_OBSERVATORY_PORT:-8052}"
CAMPAIGN_ID="${GC2_CAMPAIGN_ID:-AMDE-GC2-ULTIMATE-001}"
CP_URL="http://127.0.0.1:${CONTROL_PORT}"

mkdir -p "$PERSIST_DIR" "$PID_DIR" "$LOG_DIR"

load_dev_vars() {
  local vars_file="$CONTROL_DIR/.dev.vars"
  if [[ -f "$vars_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$vars_file"
    set +a
  fi
}

run_wrangler() {
  if [[ -x "$HOME/.local/wrangler/node_modules/.bin/wrangler" ]]; then
    "$HOME/.local/wrangler/node_modules/.bin/wrangler" "$@"
  elif command -v wrangler >/dev/null 2>&1; then
    wrangler "$@"
  elif command -v npx >/dev/null 2>&1; then
    npx -y wrangler "$@"
  else
    cmd.exe /c npx.cmd wrangler "$@"
  fi
}

wait_http() {
  local url="$1"
  for _ in $(seq 1 40); do
    if curl -fsS -m 2 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

start_services() {
  load_dev_vars
  (cd "$CONTROL_DIR" && run_wrangler d1 migrations apply amde-gc2-db --local --persist-to "$PERSIST_DIR" >/dev/null)
  if ! curl -fsS -m 2 "${CP_URL}/api/v2/health" >/dev/null 2>&1; then
    (
      cd "$CONTROL_DIR"
      setsid -f bash -c "$(declare -f run_wrangler); exec >\"$LOG_DIR/wrangler_control.out.log\" 2>\"$LOG_DIR/wrangler_control.err.log\"; run_wrangler dev --local --ip 127.0.0.1 --port $CONTROL_PORT --persist-to \"$PERSIST_DIR\"" </dev/null >/dev/null 2>&1
    )
    wait_http "${CP_URL}/api/v2/health"
    pgrep -fn "wrangler.*--port $CONTROL_PORT" >"$PID_DIR/control_plane.pid" || true
  fi
  if ! curl -fsS -m 2 "http://127.0.0.1:${OBS_PORT}/" >/dev/null 2>&1; then
    (
      cd "$OBS_DIR"
      setsid -f bash -c "$(declare -f run_wrangler); exec >\"$LOG_DIR/wrangler_observatory.out.log\" 2>\"$LOG_DIR/wrangler_observatory.err.log\"; run_wrangler dev --local --ip 127.0.0.1 --port $OBS_PORT" </dev/null >/dev/null 2>&1
    )
    wait_http "http://127.0.0.1:${OBS_PORT}/"
    pgrep -fn "wrangler.*--port $OBS_PORT" >"$PID_DIR/observatory.pid" || true
  fi
}

stop_services() {
  for pfile in "$PID_DIR/supervisor.pid" "$PID_DIR/control_plane.pid" "$PID_DIR/observatory.pid"; do
    if [[ -f "$pfile" ]]; then
      local pid
      pid="$(cat "$pfile" 2>/dev/null || true)"
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        pkill -TERM -P "$pid" 2>/dev/null || true
        kill "$pid" 2>/dev/null || true
        sleep 0.5
        pkill -KILL -P "$pid" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
      fi
      rm -f "$pfile"
    fi
  done
}

cmd="${1:-status}"
shift || true
load_dev_vars

case "$cmd" in
  start-services)
    start_services
    ;;
  preflight|canary|qualify|status|pause|resume|finalize)
    python3 "$REPO_ROOT/scripts/gc2_local_supervisor.py" "$cmd" \
      --repo-root "$REPO_ROOT" \
      --staging-dir "$STAGING_DIR" \
      --runtime-dir "$RUNTIME_DIR" \
      --control-plane-url "$CP_URL" \
      --campaign-id "$CAMPAIGN_ID" "$@"
    ;;
  start)
    start_services
    setsid -f python3 "$REPO_ROOT/scripts/gc2_local_supervisor.py" start \
      --repo-root "$REPO_ROOT" \
      --staging-dir "$STAGING_DIR" \
      --runtime-dir "$RUNTIME_DIR" \
      --control-plane-url "$CP_URL" \
      --campaign-id "$CAMPAIGN_ID" "$@" \
      >"$LOG_DIR/supervisor_stdout.log" 2>"$LOG_DIR/supervisor_stderr.log" </dev/null
    sleep 0.5
    pgrep -fn "gc2_local_supervisor.py start" >"$PID_DIR/supervisor.pid" || true
    echo "GC2 self-hosted supervisor started (PID $(cat "$PID_DIR/supervisor.pid" 2>/dev/null || echo unknown))."
    ;;
  stop)
    stop_services
    echo "GC2 self-hosted services stopped."
    ;;
  *)
    echo "Usage: $0 {start-services|preflight|canary|qualify|start|status|pause|resume|stop|finalize}" >&2
    exit 1
    ;;
esac
