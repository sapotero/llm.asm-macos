#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
log=$(mktemp -d)
failed=""
pid=""
trap '[ -n "$pid" ] && kill "$pid" 2>/dev/null; rm -rf "$log"' EXIT

step() {
  name=$1
  shift
  if "$@" >"$log/$name" 2>&1; then
    echo "ok $name"
  else
    fails=$(grep '^FAIL' "$log/$name" | cut -c1-60 | tr '\n' ';')
    echo "FAIL $name: ${fails:-$(grep . "$log/$name" | tail -1 | cut -c1-200)}"
    failed="$failed $name"
  fi
}

forward() {
  make -s build/forward_driver || return 1
  out=$(build/forward_driver models/flint-v1.1 tests/fixtures "$1")
  echo "$out"
  case $out in *"forward ok"*) ;; *) return 1 ;; esac
}

long() {
  make -s build/forward_driver build/logitcmp || return 1
  mid=$(tr ',' '\n' < tests/fixtures/gen/03.ids | sed '1d;$d')
  { echo 150003; printf '%s\n%s\n%s\n' "$mid" "$mid" "$mid" | head -n $(($1 - 2)); echo 150004; } | paste -sd, - >"$log/long.ids"
  g=$(build/forward_driver --ids "$log/long.ids" --dump "$log/gpu.f32" models/flint-v1.1 tests/fixtures long 10 8192) || return 1
  c=$(build/forward_driver --no-gpu --ids "$log/long.ids" --dump "$log/cpu.f32" models/flint-v1.1 tests/fixtures long 10 8192) || return 1
  cmp=$(build/logitcmp "$log/gpu.f32" "$log/cpu.f32") || return 1
  echo "$g"; echo "$c"; echo "$cmp"
  [ "$(echo "$g" | grep argmax)" = "$(echo "$c" | grep argmax)" ] && echo "$cmp" | awk -F'cosine=' '{ exit !($2 >= 0.999) }'
}

e2e() {
  port=$(node -e "const s=require('net').createServer().listen(0,'127.0.0.1',()=>{console.log(s.address().port);s.close()})")
  PORT=$port node ../lib/server/server.mjs &
  pid=$!
  i=0
  until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do
    i=$((i + 1))
    if [ $i -gt 180 ] || ! kill -0 $pid 2>/dev/null; then echo "server did not start"; return 1; fi
    sleep 1
  done
  node tests/e2e_test.mjs "http://127.0.0.1:$port"
  r=$?
  kill $pid
  wait $pid 2>/dev/null
  pid=""
  return $r
}

step test make test
step loadtest make loadtest
step toktest make toktest
step pretoktest make pretoktest
step grammar-test node server/grammar-test.mjs
step server-test node server/server-test.mjs
step servetest make servetest
step gputest make gputest
step forward-01 forward 01
step forward-02 forward 02
step long-1024 long 1024
step long-2050 long 2050
step long-4096 long 4096
step long-5000 long 5000
step e2e e2e

if [ -n "$failed" ]; then
  echo "check failed:$failed"
  exit 1
fi
echo "check ok"
