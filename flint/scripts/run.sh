#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make >&2
exec build/asm-llm -m "${MODEL:-models/flint-v1.1}" -p "${PROMPT:-Hello!}" -n "${N:-256}" ${T:+-t "$T"} "$@"
