#!/bin/zsh
set -e
cd "$(dirname "$0")"

if [[ -x "$PWD/.venv/bin/python" ]]; then
  PYTHON_BIN="$PWD/.venv/bin/python"
elif [[ -x "/opt/anaconda3/bin/python3" ]]; then
  PYTHON_BIN="/opt/anaconda3/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

exec "$PYTHON_BIN" run_person2.py "$@"
