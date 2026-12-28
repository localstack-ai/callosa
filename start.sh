#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${XDG_STATE_HOME:-${HOME}/.local/state}/callosa"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
LOCAL_BIN_DIR="${HOME}/.local/bin"

CALLOSA_SERVICE="callosa.service"
TRAINER_SERVICE="callosa-trainer.service"
CALLOSA_UNIT="${SYSTEMD_USER_DIR}/${CALLOSA_SERVICE}"
TRAINER_UNIT="${SYSTEMD_USER_DIR}/${TRAINER_SERVICE}"

CALLOSA_PID_FILE="${STATE_DIR}/callosa.pid"
TRAINER_PID_FILE="${STATE_DIR}/brain_trainer.pid"
CALLOSA_LOG_FILE="${STATE_DIR}/callosa.log"
TRAINER_LOG_FILE="${STATE_DIR}/brain_trainer.log"

ACTION="start"
BACKGROUND=0
WITH_TRAINER=1
OPEN_BROWSER=0
HOST=""
PORT=""
TRAINER_HOST="127.0.0.1"
TRAINER_PORT="8795"

usage() {
  cat <<'EOF'
Callosa + Brain Trainer Startup Script

Usage:
  ./start.sh [OPTIONS]

Actions:
  (default)             Start Callosa in foreground (+ Brain Trainer in background)
  -d, --background      Start both detached in background (logs/PIDs in ~/.local/state/callosa/)
  --status              Show status, health, and systemd autostart state
  --stop                Stop Callosa and Brain Trainer
  --restart             Restart Callosa and Brain Trainer
  --install-service     Install binary to ~/.local/bin/callosa and enable systemd user autostart
  --uninstall-service   Disable and remove systemd user autostart units

Options:
  --host HOST           Override Callosa bind host (default: saved state.json or 0.0.0.0)
  --port PORT           Override Callosa port (default: saved state.json or 8790)
  --trainer-port PORT   Brain Trainer port (default: 8795)
  --no-trainer          Skip starting/installing Brain Trainer backend
  --open                Allow Callosa to auto-open a browser tab on foreground start
  -h, --help            Show this help text and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--background) BACKGROUND=1; shift ;;
    --status) ACTION="status"; shift ;;
    --stop) ACTION="stop"; shift ;;
    --restart) ACTION="restart"; shift ;;
    --install-service) ACTION="install-service"; shift ;;
    --uninstall-service) ACTION="uninstall-service"; shift ;;
    --no-trainer) WITH_TRAINER=0; shift ;;
    --open) OPEN_BROWSER=1; shift ;;
    --host)
      [[ $# -ge 2 && -n "${2:-}" ]] || { echo "Error: --host requires a value" >&2; exit 2; }
      HOST="$2"; shift 2 ;;
    --port)
      [[ $# -ge 2 && -n "${2:-}" ]] || { echo "Error: --port requires a value" >&2; exit 2; }
      PORT="$2"; shift 2 ;;
    --trainer-port)
      [[ $# -ge 2 && -n "${2:-}" ]] || { echo "Error: --trainer-port requires a value" >&2; exit 2; }
      TRAINER_PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Error: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

CHECK_PORT="${PORT:-8790}"

has_systemctl() {
  command -v systemctl >/dev/null 2>&1 && systemctl --user list-units >/dev/null 2>&1
}

unit_active() {
  local unit="$1"
  has_systemctl && systemctl --user is-active --quiet "$unit" 2>/dev/null
}

unit_enabled() {
  local unit="$1"
  has_systemctl && systemctl --user is-enabled --quiet "$unit" 2>/dev/null
}

http_code() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -s -o /dev/null -w "%{http_code}" --max-time 2 "$url" 2>/dev/null || echo "000"
  else
    python3 - "$url" <<'PY' 2>/dev/null || echo "000"
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
        print(r.status)
except Exception:
    print("000")
PY
  fi
}

wait_http_200() {
  local url="$1"
  local label="$2"
  local tries="${3:-50}"
  for _ in $(seq 1 "$tries"); do
    if [[ "$(http_code "$url")" == "200" ]]; then
      return 0
    fi
    sleep 0.2
  done
  echo "Warning: ${label} did not respond HTTP 200 at ${url} within $((tries / 5))s" >&2
  return 1
}

resolve_bin() {
  if [[ -n "${CALLOSA_BIN:-}" && -x "${CALLOSA_BIN}" ]]; then
    echo "$CALLOSA_BIN"
  elif [[ -x "${REPO_DIR}/target/release/callosa" ]]; then
    echo "${REPO_DIR}/target/release/callosa"
  elif [[ -x "${LOCAL_BIN_DIR}/callosa" ]]; then
    echo "${LOCAL_BIN_DIR}/callosa"
  elif command -v callosa >/dev/null 2>&1; then
    command -v callosa
  else
    echo "Building Callosa release binary..." >&2
    (cd "$REPO_DIR" && cargo build --release --bin callosa)
    echo "${REPO_DIR}/target/release/callosa"
  fi
}

resolve_python() {
  if [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
    echo "${REPO_DIR}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    echo "Error: python3 not found in PATH" >&2
    exit 1
  fi
}

callosa_args() {
  local args=()
  if [[ "$OPEN_BROWSER" -eq 0 ]]; then
    args+=("--no-open")
  fi
  if [[ -n "$HOST" ]]; then
    args+=("--host" "$HOST")
  fi
  if [[ -n "$PORT" ]]; then
    args+=("--port" "$PORT")
  fi
  printf '%s\n' "${args[@]}"
}

read_pid_alive() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  return 1
}

stop_pid_file() {
  local pid_file="$1"
  local label="$2"
  local pid
  if pid="$(read_pid_alive "$pid_file")"; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
    echo "Stopped ${label} (PID ${pid})"
  fi
  rm -f "$pid_file"
}

show_status() {
  local c_code t_code c_mode t_mode c_auto t_auto
  c_code="$(http_code "http://127.0.0.1:${CHECK_PORT}/api/status")"
  t_code="$(http_code "http://127.0.0.1:${TRAINER_PORT}/")"

  if unit_active "$CALLOSA_SERVICE"; then
    c_mode="RUNNING (systemd)"
  elif read_pid_alive "$CALLOSA_PID_FILE" >/dev/null; then
    c_mode="RUNNING (PID $(cat "$CALLOSA_PID_FILE"))"
  elif [[ "$c_code" == "200" ]]; then
    c_mode="RUNNING (external)"
  else
    c_mode="STOPPED"
  fi

  if unit_enabled "$CALLOSA_SERVICE"; then
    c_auto="enabled"
  else
    c_auto="disabled"
  fi

  if unit_active "$TRAINER_SERVICE"; then
    t_mode="RUNNING (systemd)"
  elif read_pid_alive "$TRAINER_PID_FILE" >/dev/null; then
    t_mode="RUNNING (PID $(cat "$TRAINER_PID_FILE"))"
  elif [[ "$t_code" == "200" ]]; then
    t_mode="RUNNING (external)"
  else
    t_mode="STOPPED"
  fi

  if unit_enabled "$TRAINER_SERVICE"; then
    t_auto="enabled"
  else
    t_auto="disabled"
  fi

  echo "Callosa       : ${c_mode} | HTTP ${c_code} | autostart: ${c_auto} | http://127.0.0.1:${CHECK_PORT}/studio"
  echo "Brain Trainer : ${t_mode} | HTTP ${t_code} | autostart: ${t_auto} | http://127.0.0.1:${TRAINER_PORT}/"
}

stop_all() {
  if unit_active "$CALLOSA_SERVICE"; then
    systemctl --user stop "$CALLOSA_SERVICE"
    echo "Stopped ${CALLOSA_SERVICE}"
  fi
  stop_pid_file "$CALLOSA_PID_FILE" "Callosa"

  if [[ "$WITH_TRAINER" -eq 1 ]]; then
    if unit_active "$TRAINER_SERVICE"; then
      systemctl --user stop "$TRAINER_SERVICE"
      echo "Stopped ${TRAINER_SERVICE}"
    fi
    stop_pid_file "$TRAINER_PID_FILE" "Brain Trainer"
  fi
}

start_trainer_bg() {
  mkdir -p "$STATE_DIR"
  if unit_active "$TRAINER_SERVICE" || [[ "$(http_code "http://${TRAINER_HOST}:${TRAINER_PORT}/")" == "200" ]]; then
    echo "Brain Trainer already running at http://${TRAINER_HOST}:${TRAINER_PORT}/"
    return 0
  fi
  local py_bin
  py_bin="$(resolve_python)"
  setsid "$py_bin" "${REPO_DIR}/brain_trainer/server.py" --host "$TRAINER_HOST" --port "$TRAINER_PORT" \
    </dev/null >>"$TRAINER_LOG_FILE" 2>&1 &
  local t_pid=$!
  echo "$t_pid" >"$TRAINER_PID_FILE"
  if wait_http_200 "http://${TRAINER_HOST}:${TRAINER_PORT}/" "Brain Trainer" 30; then
    echo "Brain Trainer running -> http://${TRAINER_HOST}:${TRAINER_PORT}/ (PID ${t_pid}, log: ${TRAINER_LOG_FILE})"
  fi
}

start_callosa_bg() {
  mkdir -p "$STATE_DIR"
  if unit_active "$CALLOSA_SERVICE" || [[ "$(http_code "http://127.0.0.1:${CHECK_PORT}/api/status")" == "200" ]]; then
    echo "Callosa already running at http://127.0.0.1:${CHECK_PORT}/studio"
    return 0
  fi
  local bin_path
  bin_path="$(resolve_bin)"
  local -a c_args=()
  c_args+=("--no-open")
  [[ -n "$HOST" ]] && c_args+=("--host" "$HOST")
  [[ -n "$PORT" ]] && c_args+=("--port" "$PORT")

  setsid "$bin_path" "${c_args[@]}" </dev/null >>"$CALLOSA_LOG_FILE" 2>&1 &
  local c_pid=$!
  echo "$c_pid" >"$CALLOSA_PID_FILE"
  if wait_http_200 "http://127.0.0.1:${CHECK_PORT}/api/status" "Callosa" 50; then
    echo "Callosa running       -> http://127.0.0.1:${CHECK_PORT}/studio (PID ${c_pid}, log: ${CALLOSA_LOG_FILE})"
  fi
}

install_service() {
  local src_bin dst_bin py_bin
  src_bin="$(resolve_bin)"
  dst_bin="${LOCAL_BIN_DIR}/callosa"
  py_bin="$(resolve_python)"

  mkdir -p "$LOCAL_BIN_DIR" "$SYSTEMD_USER_DIR"
  if [[ "$src_bin" != "$dst_bin" ]]; then
    cp "$src_bin" "${dst_bin}.new"
    chmod +x "${dst_bin}.new"
    mv -f "${dst_bin}.new" "$dst_bin"
  fi
  echo "Installed binary -> ${dst_bin}"

  local exec_args="--no-open"
  [[ -n "$HOST" ]] && exec_args+=" --host ${HOST}"
  [[ -n "$PORT" ]] && exec_args+=" --port ${PORT}"

  cat >"$CALLOSA_UNIT" <<EOF
[Unit]
Description=Callosa Cognitive Proxy & Studio
After=network-online.target locira-ui.service
Wants=network-online.target locira-ui.service

[Service]
Type=simple
WorkingDirectory=${REPO_DIR}
Environment="PATH=${HOME}/.local/bin:${HOME}/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ExecStart=${dst_bin} ${exec_args}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
  echo "Wrote ${CALLOSA_UNIT}"

  local -a units=("$CALLOSA_SERVICE")
  if [[ "$WITH_TRAINER" -eq 1 ]]; then
    cat >"$TRAINER_UNIT" <<EOF
[Unit]
Description=Callosa Offline Brain Trainer Backend
After=network-online.target locira-ui.service
Wants=network-online.target locira-ui.service

[Service]
Type=simple
WorkingDirectory=${REPO_DIR}
Environment="PATH=${HOME}/.local/bin:${HOME}/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ExecStart=${py_bin} ${REPO_DIR}/brain_trainer/server.py --host ${TRAINER_HOST} --port ${TRAINER_PORT}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
    echo "Wrote ${TRAINER_UNIT}"
    units+=("$TRAINER_SERVICE")
  fi

  systemctl --user daemon-reload
  systemctl --user enable --now "${units[@]}"
  # If a unit was already running, restart it so the newly installed binary/config takes effect.
  systemctl --user restart "${units[@]}"

  wait_http_200 "http://127.0.0.1:${CHECK_PORT}/api/status" "Callosa" 50
  if [[ "$WITH_TRAINER" -eq 1 ]]; then
    wait_http_200 "http://${TRAINER_HOST}:${TRAINER_PORT}/" "Brain Trainer" 30
  fi
  echo
  show_status
}

uninstall_service() {
  if has_systemctl; then
    systemctl --user disable --now "$CALLOSA_SERVICE" "$TRAINER_SERVICE" 2>/dev/null || true
    rm -f "$CALLOSA_UNIT" "$TRAINER_UNIT"
    systemctl --user daemon-reload 2>/dev/null || true
  else
    rm -f "$CALLOSA_UNIT" "$TRAINER_UNIT"
  fi
  echo "Removed systemd user services (${CALLOSA_SERVICE}, ${TRAINER_SERVICE})."
}

case "$ACTION" in
  status)
    show_status
    ;;
  stop)
    stop_all
    ;;
  restart)
    if unit_enabled "$CALLOSA_SERVICE" || unit_active "$CALLOSA_SERVICE"; then
      local_units=("$CALLOSA_SERVICE")
      if [[ "$WITH_TRAINER" -eq 1 ]] && { unit_enabled "$TRAINER_SERVICE" || unit_active "$TRAINER_SERVICE"; }; then
        local_units+=("$TRAINER_SERVICE")
      fi
      systemctl --user restart "${local_units[@]}"
      wait_http_200 "http://127.0.0.1:${CHECK_PORT}/api/status" "Callosa" 50
      if [[ "$WITH_TRAINER" -eq 1 ]]; then
        wait_http_200 "http://${TRAINER_HOST}:${TRAINER_PORT}/" "Brain Trainer" 30
      fi
      show_status
    else
      stop_all
      [[ "$WITH_TRAINER" -eq 1 ]] && start_trainer_bg
      start_callosa_bg
    fi
    ;;
  install-service)
    install_service
    ;;
  uninstall-service)
    uninstall_service
    ;;
  start)
    if [[ "$BACKGROUND" -eq 1 ]]; then
      [[ "$WITH_TRAINER" -eq 1 ]] && start_trainer_bg
      start_callosa_bg
    else
      STARTED_TRAINER_PID=""
      if [[ "$WITH_TRAINER" -eq 1 ]]; then
        if unit_active "$TRAINER_SERVICE" || [[ "$(http_code "http://${TRAINER_HOST}:${TRAINER_PORT}/")" == "200" ]]; then
          echo "Brain Trainer already running at http://${TRAINER_HOST}:${TRAINER_PORT}/"
        else
          mkdir -p "$STATE_DIR"
          PY_BIN="$(resolve_python)"
          "$PY_BIN" "${REPO_DIR}/brain_trainer/server.py" --host "$TRAINER_HOST" --port "$TRAINER_PORT" \
            >>"$TRAINER_LOG_FILE" 2>&1 &
          STARTED_TRAINER_PID=$!
          echo "$STARTED_TRAINER_PID" >"$TRAINER_PID_FILE"
          wait_http_200 "http://${TRAINER_HOST}:${TRAINER_PORT}/" "Brain Trainer" 30 || true
          echo "Brain Trainer running -> http://${TRAINER_HOST}:${TRAINER_PORT}/ (PID ${STARTED_TRAINER_PID})"
        fi
      fi
      cleanup() {
        if [[ -n "$STARTED_TRAINER_PID" ]] && kill -0 "$STARTED_TRAINER_PID" 2>/dev/null; then
          kill "$STARTED_TRAINER_PID" 2>/dev/null || true
          rm -f "$TRAINER_PID_FILE"
        fi
      }
      trap cleanup EXIT INT TERM
      BIN_PATH="$(resolve_bin)"
      C_ARGS=()
      [[ "$OPEN_BROWSER" -eq 0 ]] && C_ARGS+=("--no-open")
      [[ -n "$HOST" ]] && C_ARGS+=("--host" "$HOST")
      [[ -n "$PORT" ]] && C_ARGS+=("--port" "$PORT")
      "$BIN_PATH" "${C_ARGS[@]}"
    fi
    ;;
esac
