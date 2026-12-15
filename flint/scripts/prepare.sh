#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/flint-v1.1"
PORT=${PORT:-11600}

serve=0
for a in "$@"; do
  case $a in
    --serve) serve=1 ;;
    -h|--help)
      echo "usage: scripts/prepare.sh [--serve]"
      echo "Checks the machine, downloads the model if needed (scripts/download.sh), runs make and make tok."
      echo "--serve starts node ../lib/server/server.mjs on PORT (default 11600)."
      exit 0 ;;
    *) echo "prepare: unknown argument $a" >&2; exit 2 ;;
  esac
done

fail=0
ok()   { printf 'ok       %s\n' "$*"; }
bad()  { printf 'MISSING  %s\n' "$*"; fail=1; }
warn() { printf 'warning  %s\n' "$*"; }
size() { stat -f %z "$1" 2>/dev/null || echo 0; }

[ "$(uname -s)" = Darwin ] && ok "macOS $(sw_vers -productVersion)" || bad "macOS (got $(uname -s))"
[ "$(uname -m)" = arm64 ] && ok "arm64, $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.perflevel0.physicalcpu) P-cores" || bad "native arm64 shell (got $(uname -m))"
for f in FEAT_DotProd FEAT_FP16 FEAT_I8MM; do
  [ "$(sysctl -n hw.optional.arm.$f 2>/dev/null)" = 1 ] && ok "$f" || bad "$f"
done
for t in clang make curl shasum; do
  command -v "$t" >/dev/null && ok "$t" || bad "$t"
done
nv=$(node --version 2>/dev/null)
nm=${nv#v}; nm=${nm%%.*}
[ -n "$nv" ] && [ "$nm" -ge 20 ] 2>/dev/null && ok "node $nv" || bad "node >= 20 (got ${nv:-none})"

mem=$(( $(sysctl -n hw.memsize) / 1073741824 ))
pg=$(sysctl -n hw.pagesize)
avail=$(vm_stat | awk -v pg="$pg" '/Pages (free|inactive|speculative)/ { gsub(/\./, "", $NF); s += $NF } END { printf "%d", s * pg / 1073741824 }')
[ "$mem" -ge 32 ] && ok "memory ${mem} GB, about ${avail} GB free or inactive" || bad "memory: ${mem} GB, the weights alone are 25.1 GB (32 GB or more needed)"
[ "$avail" -lt 25 ] && warn "less than 25 GB free or inactive; other processes may be paged out at load"
pgrep -f '(^|/)rec(-mlx| serve)( |$)' >/dev/null && warn "rec serve is running; it holds its own copy of the weights"

pm=$(pmset -g 2>/dev/null | awk '$1 == "powermode" { print $2 }')
case $pm in
  2) ok "power mode: High Power" ;;
  1) ok "power mode: Low Power"; warn "Low Power mode decodes about 2.5x slower" ;;
  0) ok "power mode: Automatic"; warn "not High Power; measured numbers assume High Power" ;;
  *) ok "power mode: not reported by pmset" ;;
esac

model_ok() {
  for f in config.json generation_config.json flint-int4.json chat_template.jinja tokenizer.json tokenizer_config.json special_tokens_map.json; do
    [ -f "$DIR/$f" ] || return 1
  done
  [ "$(size "$DIR/model-00000.safetensors")" = 5422876384 ] && [ "$(size "$DIR/model-00001.safetensors")" = 5368840168 ] &&
    [ "$(size "$DIR/model-00002.safetensors")" = 5368840144 ] && [ "$(size "$DIR/model-00003.safetensors")" = 5385629296 ] &&
    [ "$(size "$DIR/model-00004.safetensors")" = 3507754408 ]
}
model_ok || "$ROOT/scripts/download.sh"
model_ok && ok "model $DIR (sizes; scripts/download.sh verifies sha256)" || bad "model $DIR (run: scripts/download.sh)"

if [ "$fail" = 0 ]; then
  make -s -C "$ROOT" >/dev/null && ok "make: build/asm-llm" || bad "make (run make in $ROOT for the error)"
  make -s -C "$ROOT" tok >/dev/null && ok "make tok: models/flint-v1.1/tokenizer.bin" || bad "make tok"
fi

if [ "$fail" != 0 ]; then
  echo "prepare: fix the MISSING lines above"
  exit 1
fi
if [ "$serve" = 0 ]; then
  echo "next: scripts/prepare.sh --serve   (or: cd $ROOT && PORT=$PORT node ../lib/server/server.mjs)"
  exit 0
fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "prepare: port $PORT is in use; set PORT"
  exit 1
fi
echo "base URL http://127.0.0.1:$PORT/v1 (ready when GET /v1/models answers)"
cd "$ROOT" && PORT=$PORT exec node ../lib/server/server.mjs
