#!/bin/sh
# Run Inkling from this folder.
here=$(dirname "$(readlink -f "$0")")
PYTHONPATH="$here" exec "$here/.venv/bin/python" -m inkling "$@"
