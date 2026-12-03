import { spawn } from 'node:child_process'
import fs from 'node:fs'

const STEP_MS = 900_000
const eng = spawn('build/serve_driver', ['models/flint-v1.1'], { stdio: ['pipe', 'pipe', 'inherit'] })
const fail = m => { console.error(`FAIL ${m}`); eng.kill('SIGKILL'); process.exit(1) }
const onExit = c => fail(`engine exited with ${c}`)
eng.on('exit', onExit)

let buf = Buffer.alloc(0), want = null, wake = null
const q = []
const push = e => { q.push(e); if (wake) { const w = wake; wake = null; w() } }
eng.stdout.on('data', d => {
  buf = Buffer.concat([buf, d])
  for (;;) {
    if (want) {
      if (buf.length < want.n) break
      want.bytes = buf.subarray(0, want.n)
      buf = buf.subarray(want.n)
      push(want)
      want = null
      continue
    }
    const i = buf.indexOf(10)
    if (i < 0) break
    const line = buf.subarray(0, i).toString()
    buf = buf.subarray(i + 1)
    const f = line.split(' ')
    if (f[0] === 'T' || f[0] === 'A') want = { t: f[0], id: +f[1], n: +f[2], lp: +f[3] }
    else push({ t: f[0], f: f.slice(1).map(Number), line })
  }
})

let timer
const arm = name => { clearTimeout(timer); timer = setTimeout(() => fail(`timeout in ${name}`), STEP_MS) }
const next = async () => { while (!q.length) await new Promise(r => { wake = r }); return q.shift() }

async function run(prompt, o = {}) {
  const p = Buffer.from(prompt)
  const a = { max: 16, temp: 0, top_p: 1, top_k: 20, seed: 1, presence: 0, frequency: 0, logprobs: -1, ...o }
  eng.stdin.write(`G ${p.length} ${a.max} ${a.temp} ${a.top_p} ${a.top_k} ${a.seed} ${a.presence} ${a.frequency} ${a.logprobs} ${a.mask ? 1 : 0}\n`)
  eng.stdin.write(p)
  a.onG?.()
  const r = { T: [], steps: 0 }
  for (;;) {
    const e = await next()
    if (e.t === 'P') r.P = e.f
    else if (e.t === 'N') {
      const m = a.mask(r.steps++)
      if (m === 'C') eng.stdin.write('C\n')
      else if (!m) eng.stdin.write('M 0\n')
      else { eng.stdin.write(`M ${m.length}\n`); eng.stdin.write(m) }
    } else if (e.t === 'T') { r.T.push({ ...e, alts: [] }); a.onT?.(r.T.length) }
    else if (e.t === 'A') r.T.at(-1).alts.push(e)
    else if (e.t === 'E' || e.t === 'X') { r[e.t] = e.f; r.line = e.line; return r }
    else fail(`unexpected line ${e.line}`)
  }
}

const eq = (a, b, m) => { if (JSON.stringify(a) !== JSON.stringify(b)) fail(`${m}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`) }
const ok = (c, m) => { if (!c) fail(m) }
const ids = r => r.T.map(t => t.id)
const text = r => Buffer.concat(r.T.map(t => t.bytes)).toString('latin1')
const only = id => { const m = Buffer.alloc(18768); m[id >> 3] |= 1 << (id & 7); return m }

const P1 = '<|user|>What is the capital of France? Answer in one word.<|assistant|>'
const greedy = fs.readFileSync('tests/fixtures/gen/01.greedy', 'utf8').trim().split(',').map(Number).slice(0, 16)

arm('ready')
eq(await next(), { t: 'R', f: [], line: 'R' }, 'ready line')

arm('greedy')
const r1 = await run(P1)
eq(r1.P, [14, 0], 'greedy P')
eq(ids(r1), greedy, 'greedy ids')
eq(r1.E.slice(0, 4), [0, 14, 0, 16], 'greedy E')
console.log('ok greedy')

arm('restore short')
const r3 = await run(P1)
eq(r3.P, [14, 14], 'restore P')
eq(ids(r3), greedy, 'restore ids')
console.log('ok restore short')

arm('extend')
const r2 = await run(Buffer.concat([Buffer.from(P1), ...r3.T.map(t => t.bytes), Buffer.from('<|user|>Thanks<|assistant|>')]), { max: 4 })
eq(r2.P[1], 30, 'extend cached')
eq(r2.E[2], 30, 'extend E cached')
console.log('ok extend')

arm('restore long')
const PL = '<|user|>' + 'The quick brown fox jumps over the lazy dog near the old river bank. '.repeat(45) + 'How many times did the fox jump?<|assistant|>'
const l1 = await run(PL, { max: 12 })
ok(l1.P[0] > 600 && l1.P[1] === 0, `long fresh P ${l1.P}`)
const l2 = await run(PL, { max: 12 })
eq(l2.P[1], l1.P[0], 'long restore cached')
eq(ids(l2), ids(l1), 'long restore ids')
console.log(`ok restore long (${l1.P[0]} tokens)`)
const prefillRate = (l1.P[0] / l1.E[4] * 1000).toFixed(1)
const decodeRate = ((l1.E[3] - 1) / l1.E[5] * 1000).toFixed(1)

arm('mask stop')
const m1 = await run(P1, { mask: () => only(150001) })
eq(m1.E[0], 150001, 'mask stop id')
eq(m1.T.length, 0, 'mask stop T count')
console.log('ok mask stop')

arm('mask repeat')
const m2 = await run(P1, { max: 6, mask: s => s === 0 ? only(2387) : null })
eq(ids(m2), Array(6).fill(2387), 'mask repeat ids')
eq(m2.steps, 6, 'mask N count')
console.log('ok mask repeat')

arm('logprobs')
const lp = await run(P1, { max: 6, logprobs: 3 })
eq(ids(lp), greedy.slice(0, 6), 'logprobs ids')
for (const t of lp.T) {
  ok(t.lp <= 0, `T logprob ${t.lp}`)
  eq(t.alts.length, 3, 'A count')
  ok(t.alts[0].lp >= t.alts[1].lp && t.alts[1].lp >= t.alts[2].lp, 'A order')
  eq(t.alts[0].id, t.id, 'A first id')
  ok(Math.abs(t.alts[0].lp - t.lp) < 1e-5, 'T logprob equals first A')
}
eq(r1.T.every(t => t.lp === 0), true, 'T logprob 0 without logprobs')
console.log('ok logprobs')

arm('presence')
const PR = '<|user|>Write the word "banana" fifty times in a row, separated by spaces, and nothing else.<|assistant|>'
const n0 = await run(PR, { max: 40 })
const n2 = await run(PR, { max: 40, presence: 2.0 })
ok(JSON.stringify(ids(n0)) !== JSON.stringify(ids(n2)), 'presence penalty changed nothing')
console.log('ok presence')

arm('cancel')
const c = await run(P1, { max: 2000, onT: n => n === 5 && eng.kill('SIGUSR1') })
eq(c.E[0], -1, 'cancel stop id')
ok(c.T.length >= 5 && c.T.length < 2000, `cancel T count ${c.T.length}`)
const c1 = await run(Buffer.concat([Buffer.from(P1), ...c.T.map(t => t.bytes), Buffer.from('<|user|>More<|assistant|>')]), { max: 2 })
ok(c1.P[1] > 0, `after cancel extend cached ${c1.P[1]}`)
const c2 = await run(P1, { max: 4 })
eq(c2.E[0], 0, 'after cancel stop')
ok(c2.P[1] === 0 || c2.P[1] === 14, `after cancel cached ${c2.P[1]}`)
eq(ids(c2), greedy.slice(0, 4), 'after cancel ids')
console.log('ok cancel')

arm('cancel prefill')
const PC = '<|user|>' + 'A slow green turtle walks across the wide sandy beach at dawn. '.repeat(140) + 'Where does the turtle walk?<|assistant|>'
let sig = 0
const cp = await run(PC, { onG: () => setTimeout(() => { sig = Date.now(); eng.kill('SIGUSR1') }, 300) })
const lat = Date.now() - sig
ok(cp.P[0] > 1800 && cp.P[0] <= 2048, `prefill cancel P ${cp.P}`)
eq(cp.E[0], -1, 'prefill cancel stop id')
eq(cp.T.length, 0, 'prefill cancel T count')
ok(sig && lat < 400, `prefill cancel latency ${lat} ms`)
const cp2 = await run(P1)
eq(ids(cp2), greedy, 'after prefill cancel ids')
console.log(`ok cancel prefill (${cp.P[0]} tokens, ${lat} ms)`)

arm('malformed')
eng.stdin.write('C\nG 12 x\n')
const x = await next()
eq(x.t, 'X', `malformed reply ${x.line}`)
const g = await run(P1, { max: 2 })
eq(g.E.slice(0, 4), [0, 14, g.P[1], 2], 'after malformed E')
console.log('ok malformed')

console.log(`info long prefill ${prefillRate} tok/s, decode ${decodeRate} tok/s, text: ${JSON.stringify(text(r1))}`)
clearTimeout(timer)
eng.off('exit', onExit)
eng.stdin.end()
eng.on('exit', code => { if (code !== 0) fail(`exit code ${code}`); console.log('servetest ok') })
