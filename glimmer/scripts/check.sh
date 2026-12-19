#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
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

stop() {
  build/asm-llm -c 4096 -p "Reply with one word: ok" -n 300 --temp 0 --print-tokens >"$log/text" 2>"$log/ids" || return 1
  grep -q '<|eom|><|start|>assistant to=user<|message|>' "$log/text" || { echo "<|eom|>, <|start|> and <|message|> are not printed as text"; return 1; }
  sed -n 's/^GEN_TOKENS://p' "$log/ids" | awk -F, '{ print "generation of at most 300 tokens ended after " NF " on id " $NF; exit !($NF == 200008 && NF < 300) }'
}

make -s build/forward_driver build/tok_driver build/weights_driver || exit 1
step test make test
step toktest make toktest
step weightstest make weightstest
step forward make forwardtest
grep -h -e kernel -e '^logits' -e '^greedy' -e '^slide' -e '^window' "$log/forward"
step stop stop
step drafts node tests/draft_test.mjs
grep -h differ "$log/drafts"
step server node tests/server_test.mjs

if [ -n "$failed" ]; then
  echo "check failed:$failed"
  exit 1
fi
echo "check ok"
