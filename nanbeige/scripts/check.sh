#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
M=models/nanbeige-4.3-33b
log=$(mktemp -d)
failed=""
trap 'rm -rf "$log"' EXIT

step() {
  name=$1
  shift
  if "$@" >"$log/$name" 2>&1; then
    echo "ok $name: $(tail -1 "$log/$name" | cut -c1-120)"
  else
    echo "FAIL $name: $(grep . "$log/$name" | tail -1 | cut -c1-200)"
    failed="$failed $name"
  fi
}

forward() {
  out=$(build/forward_driver "$@" $M tests/fixtures "$N") || { echo "$out"; return 1; }
  echo "$out" | grep logits
}

greedy() {
  build/asm-llm --tokens "$(cat tests/fixtures/gen/$1.ids)" -c 4096 -n 32 --temp 0 --print-tokens 2>"$log/g$1" >/dev/null || return 1
  sed -n 's/^GEN_TOKENS://p' "$log/g$1" | node -e '
    const a = require("fs").readFileSync(0, "utf8").trim().split(","), b = require("fs").readFileSync(process.argv[1], "utf8").trim().split(",")
    let i = 0
    while (i < b.length && a[i] === b[i]) i++
    console.log(`greedy ${i} of ${b.length} tokens equal to MLX`)
    process.exit(i >= 24 ? 0 : 1)' "tests/fixtures/gen/$1.greedy"
}

make -s build/forward_driver build/tok_driver || exit 1
step test make test
step toktest make toktest
N=01 step forward-01-cpu forward --no-gpu
N=02 step forward-02 forward
N=03 step forward-03 forward
step greedy-01 greedy 01
step greedy-02 greedy 02
step greedy-03 greedy 03
step drafts node tests/draft_test.mjs
grep -h differ "$log/drafts"

if [ -n "$failed" ]; then
  echo "check failed:$failed"
  exit 1
fi
echo "check ok"
