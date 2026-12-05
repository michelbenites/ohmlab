#!/usr/bin/env bash
# Setup the venv, install packages and run the tests.
set -e
cd "$(dirname "$(readlink -f "$0")")"
if [ ! -x .venv/bin/python ]; then
  rm -rf .venv
  python3 -m venv .venv 2>/dev/null || rm -rf .venv
fi
if [ ! -x .venv/bin/python ] && command -v uv >/dev/null 2>&1; then
  uv venv --seed .venv
fi
PY=python3; EXTRA="--user --break-system-packages"
[ -x .venv/bin/python ] && PY=.venv/bin/python && EXTRA=""
$PY -m pip install -q $EXTRA -r requirements.txt
$PY -m pytest -q "$@"