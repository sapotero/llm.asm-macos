#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-3}
PAUSE=${PAUSE:-20}
REC=${REC:-$HOME/.local/bin/rec}
B=build/bench
rm -rf "$B"
mkdir -p "$B"
SRV= RECPID=

busy() { pgrep -fl 'asm-llm|rec-mlx|rec serve|server.mjs'; }
guard() { if busy >"$B/busy"; then echo "bench: refusing to start $1, already running:"; cat "$B/busy"; exit 1; fi; }
rest() { sleep "$PAUSE"; }
gone() { for _ in $(seq 60); do busy >/dev/null || return 0; sleep 1; done; echo "bench: still running after stop:"; busy; return 1; }
desc() { local p; for p in "$@"; do echo "$p"; desc $(pgrep -P "$p"); done; }
mem() {
  local pids
  pids=$(desc "$@" | sort -u | paste -sd, -)
  echo "$(ps -o rss= -p "$pids" | awk '{s+=$1} END{printf "rss %.2f GiB", s/1048576}'), $(footprint -f bytes --noCategories ${pids//,/ } 2>/dev/null | awk '/phys_footprint:/{a+=$2} /phys_footprint_peak:/{b+=$2} END{printf "footprint %.2f GiB (peak %.2f GiB)", a/2^30, b/2^30}'), pids $pids"
}
stop_srv() { [ -n "$SRV" ] || return 0; kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=; gone; }
stop_rec() { [ -n "$RECPID" ] || return 0; "$REC" stop </dev/null >>"$B/rec.log" 2>&1; for _ in $(seq 30); do kill -0 "$RECPID" 2>/dev/null || break; sleep 1; done; kill "$RECPID" 2>/dev/null; wait "$RECPID" 2>/dev/null; RECPID=; gone; }
trap 'stop_srv; stop_rec' EXIT
trap 'exit 130' INT TERM

eng() {
  local label=$1 ids=$2 n=$3 t=$4 runs=$5 i files=()
  for i in $(seq "$runs"); do
    guard engine
    /usr/bin/time -l build/asm-llm --tokens "$(cat "$ids")" -n "$n" --temp 0 -t "$t" >/dev/null 2>"$B/eng-$label-$t-$i.log" || tail -5 "$B/eng-$label-$t-$i.log"
    files+=("$B/eng-$label-$t-$i.log")
    rest
  done
  node -e '
const fs = require("fs"), [label, ...files] = process.argv.slice(1)
const r = files.map(f => {
  const s = fs.readFileSync(f, "utf8"), p = s.match(/prefill: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok\/s/), d = s.match(/decode : (\d+) tok in ([\d.]+) ms \(([\d.]+) tok\/s/)
  const m = s.match(/(\d+)\s+maximum resident set size/), f2 = s.match(/(\d+)\s+peak memory footprint/)
  return p && d && { pt: +p[1], pm: +p[2], ps: +p[3], dt: +d[1], ds: +d[3], rss: m ? +m[1] : 0, fp: f2 ? +f2[1] : 0 }
}).filter(Boolean)
if (!r.length) { console.log(label + ": FAILED"); process.exit() }
const bp = r.reduce((a, b) => b.ps > a.ps ? b : a), bd = r.reduce((a, b) => b.ds > a.ds ? b : a), g = x => (Math.max(...r.map(y => y[x])) / 2 ** 30).toFixed(2)
console.log(`${label}: prefill ${bp.pt} tok ${bp.pm.toFixed(0)} ms ${bp.ps.toFixed(1)} tok/s | decode ${bd.dt} tok ${bd.ds.toFixed(1)} tok/s | peak rss ${g("rss")} GiB, footprint ${g("fp")} GiB` + (r.length > 1 ? ` | best of ${r.length}` : ""))
' "$label -t $t -n $n" "${files[@]}" | tee -a "$B/engine.txt"
}

req() {
  U=$1 F=$2 K=${3:-} node --input-type=module <<'EOF'
import { readFileSync } from 'node:fs'
const t0 = performance.now()
const out = o => console.log(JSON.stringify(o))
try {
  const r = await fetch(process.env.U, { method: 'POST', headers: { 'content-type': 'application/json', ...(process.env.K ? { authorization: 'Bearer ' + process.env.K } : {}) }, body: readFileSync(process.env.F) })
  if (!r.ok) { out({ error: `${r.status} ${(await r.text()).slice(0, 300)}` }); process.exit(0) }
  let buf = '', first = 0, usage = null, chunks = 0, content = '', reasoning = '', tools = [], finish = null
  const dec = new TextDecoder()
  for await (const b of r.body) {
    buf += dec.decode(b, { stream: true }).replace(/\r/g, '')
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const ev = buf.slice(0, i)
      buf = buf.slice(i + 2)
      for (const line of ev.split('\n')) {
        const d = line.startsWith('data:') ? line.slice(5).trim() : ''
        if (!d || d === '[DONE]') continue
        const o = JSON.parse(d)
        if (o.usage) usage = o.usage
        if (o.error) out({ error: JSON.stringify(o.error).slice(0, 300) })
        for (const c of o.choices ?? []) {
          const x = c.delta ?? {}, rs = x.reasoning_content ?? x.reasoning ?? ''
          if (x.content || rs || x.tool_calls?.length) { chunks++; first ||= performance.now() }
          content += x.content ?? ''
          reasoning += rs
          for (const tc of x.tool_calls ?? []) if (tc.function?.name) tools.push(tc.function.name)
          finish = c.finish_reason ?? finish
        }
      }
    }
  }
  const end = performance.now(), n = usage?.completion_tokens ?? chunks
  out({ ttft: first - t0, total: end - t0, tps: first && n > 1 ? (n - 1) / ((end - first) / 1e3) : 0, prompt: usage?.prompt_tokens, gen: n, usage: !!usage, cached: usage?.prompt_tokens_details?.cached_tokens ?? 0, chunks, content: content.length, reasoning: reasoning.length, tools, finish, head: (reasoning + '|' + content).slice(0, 80) })
} catch (e) { out({ error: String(e.cause ?? e) }) }
EOF
}

serve_reqs() {
  local side=$1 url=$2 key=${3:-} x
  curl -s -o /dev/null -H 'content-type: application/json' ${key:+-H "authorization: Bearer $key"} -d '{"model":"flint","messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"temperature":0}' "$url"
  for x in a b c; do
    rest
    req "$url" "$B/req-$x.json" "$key" | tee "$B/$side-$x.json"
    [ "$x" = b ] && mem "${@:4}" | tee "$B/$side-mem.txt"
  done
}

make_reqs() {
  node -e '
const fs = require("fs"), v = JSON.parse(fs.readFileSync("models/flint-v1.1/tokenizer.json", "utf8")).model.vocab, u2b = {}, inv = []
for (let b = 0, n = 0; b < 256; b++) u2b[(b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae ? b : 0x100 + n++] = b
for (const s in v) inv[v[s]] = s
const text = f => Buffer.from(fs.readFileSync(f, "utf8").trim().split(",").slice(1, -1).flatMap(i => [...(inv[+i] ?? "")].map(c => u2b[c.charCodeAt(0)]).filter(b => b >= 0))).toString("utf8")
const nonce = `Request ${Math.random().toString(36).slice(2, 10)}.\n`, common = { model: "flint", temperature: 0, max_tokens: 128, stream: true, stream_options: { include_usage: true } }
const chat = f => ({ ...common, messages: [{ role: "user", content: nonce + text(f) }] })
const tool = JSON.parse(fs.readFileSync("tests/fixtures/tools/01.json", "utf8")), u = tool.messages.find(m => m.role === "user")
u.content = nonce + u.content
fs.writeFileSync(process.argv[1] + "/req-a.json", JSON.stringify(chat("tests/fixtures/gen/02.ids")))
fs.writeFileSync(process.argv[1] + "/req-b.json", JSON.stringify(chat("tests/fixtures/gen/03.ids")))
fs.writeFileSync(process.argv[1] + "/req-c.json", JSON.stringify({ ...tool, ...common }))
' "$B"
}

guard bench
echo "== engine (build/asm-llm, greedy) =="
eng "300-tok" tests/fixtures/gen/02.ids 32 1 1
eng "300-tok" tests/fixtures/gen/02.ids 128 4 1
eng "300-tok" tests/fixtures/gen/02.ids 128 10 "$RUNS"
eng "2000-tok" tests/fixtures/gen/03.ids 128 4 1
eng "2000-tok" tests/fixtures/gen/03.ids 128 10 "$RUNS"

make_reqs

echo "== ours (server/server.mjs) =="
guard server
PORT=$(node -e 's=require("net").createServer().listen(0,"127.0.0.1",()=>{console.log(s.address().port);s.close()})')
PORT=$PORT node server/server.mjs >"$B/ours.log" 2>&1 &
SRV=$!
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break; kill -0 "$SRV" 2>/dev/null || break; sleep 1; done
if kill -0 "$SRV" 2>/dev/null; then serve_reqs ours "http://127.0.0.1:$PORT/v1/chat/completions" "" "$SRV"; else echo "server failed:"; tail -20 "$B/ours.log"; fi
stop_srv

if [ "${SKIP_REC:-}" != 1 ]; then
  echo "== rec =="
  rest
  guard rec
  "$REC" serve </dev/null >"$B/rec.log" 2>&1 &
  RECPID=$!
  for _ in $(seq "${REC_WAIT:-900}"); do grep -q 'is ready' "$B/rec.log" && break; kill -0 "$RECPID" 2>/dev/null || break; sleep 1; done
  if grep -q 'is ready' "$B/rec.log"; then
    serve_reqs rec http://127.0.0.1:11500/v1/chat/completions "$("$REC" auth token </dev/null)" "$RECPID" $(pgrep -f 'rec-mlx|rec serve')
  else
    echo "rec did not become ready:"; tail -30 "$B/rec.log"
  fi
  stop_rec
fi

echo "== comparison (ours vs rec) =="
node -e '
const fs = require("fs"), B = process.argv[1], rd = f => { try { return JSON.parse(fs.readFileSync(f, "utf8").trim().split("\n").pop()) } catch { return null } }
const ms = x => x == null ? "-" : x >= 1e4 ? (x / 1e3).toFixed(1) + " s" : x.toFixed(0) + " ms"
for (const [x, name] of [["a", "300-tok chat"], ["b", "2000-tok chat"], ["c", "tool call"]]) {
  const o = rd(`${B}/ours-${x}.json`), r = rd(`${B}/rec-${x}.json`), f = (v, k) => !v ? "n/a" : v.error ? "ERR " + v.error : k(v)
  console.log(`${name}: ttft ${f(o, v => ms(v.ttft))} vs ${f(r, v => ms(v.ttft))} | decode ${f(o, v => v.tps.toFixed(1))} vs ${f(r, v => v.tps.toFixed(1))} tok/s | total ${f(o, v => ms(v.total))} vs ${f(r, v => ms(v.total))} | prompt ${f(o, v => v.prompt)} vs ${f(r, v => v.prompt)} tok, gen ${f(o, v => v.gen)} vs ${f(r, v => v.gen)} tok, cached ${f(o, v => v.cached)} vs ${f(r, v => v.cached)}` + (x === "c" ? ` | tools ${f(o, v => v.tools.join(",") || "none")} vs ${f(r, v => v.tools.join(",") || "none")}` : ""))
}
' "$B"
cat "$B/engine.txt"
echo "memory ours server tree after 2000-tok: $(cat "$B/ours-mem.txt" 2>/dev/null || echo n/a)"
echo "memory rec tree after 2000-tok: $(cat "$B/rec-mem.txt" 2>/dev/null || echo n/a)"
