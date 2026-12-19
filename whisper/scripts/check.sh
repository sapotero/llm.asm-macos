#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
log=$(mktemp -d)
failed=""
trap 'rm -rf "$log"' EXIT

step() {
  name=$1
  shift
  if "$@" >"$log/$name" 2>&1; then
    echo "ok $name: $(tail -1 "$log/$name" | cut -c1-200)"
  else
    echo "FAIL $name: $(grep . "$log/$name" | tail -3 | cut -c1-300)"
    failed="$failed $name"
  fi
}

make -s build/asm-whisper build/enc_driver || exit 1
step test make -C ../lib test
step enctest make -s enctest
step logits node tests/check.mjs logits
step decode node tests/check.mjs decode
step http node tests/check.mjs http

if [ -n "$failed" ]; then
  echo "check failed:$failed"
  exit 1
fi
echo "check ok"
