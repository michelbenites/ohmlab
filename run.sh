#!/usr/bin/env bash
# Setup the venv, install packages and run the tests.
# Use "bash run.sh cli <args>" to run ohmlab itself.
set -e
cd "$(dirname "$(readlink -f "$0")")"
VENV=.venv
# a venv made by other user may not work here, then use one in /tmp
if [ -e "$VENV" ] && { ! "$VENV/bin/python" -c "" 2>/dev/null || [ ! -w "$VENV" ]; }; then
  VENV="/tmp/ohmlab-venv-$(id -u)"
fi
if [ ! -x "$VENV/bin/python" ]; then
  rm -rf "$VENV"
  python3 -m venv "$VENV" 2>/dev/null || rm -rf "$VENV"
fi
if [ ! -x "$VENV/bin/python" ] && command -v uv >/dev/null 2>&1; then
  uv venv -q --seed "$VENV"
fi
PY=python3; EXTRA="--user --break-system-packages"
[ -x "$VENV/bin/python" ] && PY="$VENV/bin/python" && EXTRA=""
$PY -m pip install -q $EXTRA -r requirements.txt >&2
if [ "${1:-}" = "cli" ]; then
  shift
  exec $PY -m ohmlab "$@"
fi
$PY -m pytest -q "$@"