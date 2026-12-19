#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make >&2
exec build/asm-llm -m "${MODEL:-models/hy-mt3-1.8b}" -p "${PROMPT:-Translate the following text into English. Note that you should only output the translated result without any additional explanation:

Hola, ¿a qué hora sale el tren a Sevilla?}" -n "${N:-256}" ${T:+-t "$T"} "$@"
