#!/bin/sh
# Linux counterpart of prepare-model.bat: packs a GGUF, writes strata-<name>.json, then offers the expert profile and calibration.
# Usage: ./prepare-model.sh /path/to/model-00001-of-00002.gguf [iq_pack options, e.g. --compat-bf16]
# It asks for a short name (suggesting one). With no arguments it also asks for the path.
cd "$(dirname "$0")" || exit 1
if [ -x terminal/.venv/bin/python ]; then
  PY="$(pwd)/terminal/.venv/bin/python"
else
  PY=python3
fi
if [ $# -eq 0 ]; then
  printf 'GGUF path (shard 1): '
  read -r GGUF
  GGUF=$(printf '%s' "$GGUF" | sed -e 's/^"//' -e 's/"$//')
  "$PY" prepare-model.py "$GGUF"
else
  "$PY" prepare-model.py "$@"
fi
rc=$?
printf 'Press Enter to close...'
read -r _
exit $rc
