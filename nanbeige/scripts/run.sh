#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make >&2
exec build/asm-llm -m "${MODEL:-models/nanbeige-4.3-33b}" -p "${PROMPT:-Hello!}" -n "${N:-256}" ${T:+-t "$T"} "$@"
