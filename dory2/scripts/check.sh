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
  build/asm-llm -c 4096 -p "Reply with one word: ok" -n 600 --temp 0 --print-tokens >"$log/text" 2>"$log/ids" || return 1
  grep -q '</think>' "$log/text" || { echo "the answer has no </think>"; return 1; }
  sed -n 's/^GEN_TOKENS://p' "$log/ids" | awk -F, '{ print "generation of at most 600 tokens ended after " NF " on id " $NF; exit !($NF == 11 && NF < 600) }'
}

make -s build/forward_driver build/tok_driver build/ref || exit 1
step toktest make toktest
step forward make forwardtest
grep -h -e '^logits' -e '^greedy' -e '^state' "$log/forward"
step loop1 make looptest
grep -h -e '^logits' -e '^greedy' "$log/loop1"
if [ -f models/dory2.0-4b-nvfp4/model-00001-of-00002.safetensors ]; then
  step nvfp4 make nvfp4test
  grep -h -e '^logits' -e '^greedy' -e '^state' "$log/nvfp4"
fi
step stop stop
step server node tests/server_test.mjs
step snap node tests/snap_test.mjs
step draft node tests/draft_test.mjs
grep -h -e "tok/s" -e "drafts:" "$log/draft"
if [ -f models/dory2.0-4b-nvfp4/model-00001-of-00002.safetensors ]; then
  step draft-nvfp4 env MODEL=models/dory2.0-4b-nvfp4 node tests/draft_test.mjs
  grep -h -e "tok/s" -e "drafts:" "$log/draft-nvfp4"
fi

if [ -n "$failed" ]; then
  echo "check failed:$failed"
  exit 1
fi
echo "check ok"
