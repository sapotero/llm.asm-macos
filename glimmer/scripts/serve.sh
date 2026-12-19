#!/bin/sh
set -e
cd "$(dirname "$0")/.."
make
exec node ../lib/server/server.mjs
