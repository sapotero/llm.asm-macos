#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
M=models/hy-mt3-1.8b
log=$(mktemp -d)
failed=""
trap 'rm -rf "$log"' EXIT

step() {
  name=$1
  shift
  if "$@" >"$log/$name" 2>&1; then
    echo "ok $name: $(tail -1 "$log/$name" | cut -c1-200)"
  else
    echo "FAIL $name: $(grep . "$log/$name" | tail -1 | cut -c1-200)"
    failed="$failed $name"
  fi
}

forward() {
  out=$(build/forward_driver "$@" $M tests/fixtures "$N") || { echo "$out"; return 1; }
  echo "$out" | sed -n -e 's/^logits \(cos [0-9.]*\).*\(maxdiff [0-9.]*\).*/\1 \2,/p' -e 's/ after the MLX.*differ/, gap/p' | tr '\n' ' '
}

eos() {
  build/asm-llm --tokens "$(cat tests/fixtures/gen/01.ids)" -c 4096 -n 32 --temp 0 --print-tokens 2>"$log/e" >/dev/null || return 1
  g=$(sed -n 's/^GEN_TOKENS://p' "$log/e")
  case "$(cat tests/fixtures/gen/01.greedy)" in
    "$g",*) [ "${g##*,}" = 120020 ] && echo "stops at eos after $(echo "$g" | tr , '\n' | grep -c .) tokens equal to MLX" ;;
    *) echo "ids $g: not the MLX ids up to eos"; return 1 ;;
  esac
}

make -s build/forward_driver build/tok_driver || exit 1
step test make test
step toktest make toktest
step rendertest make -s rendertest
N=01 step forward-01-cpu forward --no-gpu
N=01 step forward-01 forward
N=02 step forward-02 forward
N=03 step forward-03 forward
step eos eos

if [ -n "$failed" ]; then
  echo "check failed:$failed"
  exit 1
fi
echo "check ok"
