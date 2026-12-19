#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make >&2
exec build/asm-llm -m "${MODEL:-models/muse-glimmer-1.5-30b}" -p "${PROMPT:-Hello!}" -n "${N:-256}" ${T:+-t "$T"} "$@"
