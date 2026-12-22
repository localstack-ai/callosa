#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST="${TRAINER_HOST:-127.0.0.1}"
PORT="${TRAINER_PORT:-8795}"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

echo "Starting Callosa Brain Trainer on http://${HOST}:${PORT}"
exec "$PY" "$SCRIPT_DIR/server.py" --host "$HOST" --port "$PORT" "$@"
