#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make >&2
exec build/asm-llm -m "${MODEL:-models/dory2.0-4b}" -p "${PROMPT:-Hello!}" -n "${N:-256}" ${T:+-t "$T"} "$@"
