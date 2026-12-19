import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { execFileSync, spawn } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { root, start } from '../server/engine.mjs'

const fixture = f => readFileSync(path.join(root, 'tests/fixtures', f))
const ref = nn => JSON.parse(fixture(`${nn}.json`))
const pcm = nn => fixture(`${nn}.wav`).subarray(44)
const fail = m => { console.error(`FAIL ${m}`); process.exitCode = 1 }
const pass = m => process.exitCode || console.log(m)
const SPEECH = ['01', '02', '03', '04', '07']
const PAIRS = [['es', 'en'], ['en', 'ru'], ['es', 'ru']]

async function decode() {
  const engine = start(() => {})
  for (const nn of ['01', '02', '03', '04', '05', '06', '07']) {
    const want = ref(nn), got = await engine.transcribe(pcm(nn), '')
    if (got.language !== want.language) fail(`${nn} language ${got.language}, MLX ${want.language}`)
    if (SPEECH.includes(nn)) {
      const at = want.tokens.findIndex((t, i) => t !== got.tokens[i])
      if (at >= 0 || got.tokens.length !== want.tokens.length)
        fail(`${nn} tokens differ at ${at < 0 ? want.tokens.length : at}: ${got.tokens[at]}, MLX ${want.tokens[at]} (${got.tokens.length} and ${want.tokens.length} tokens)`)
      if (got.text !== want.text) fail(`${nn} text ${JSON.stringify(got.text)}, MLX ${JSON.stringify(want.text)}`)
    }
    for (const pair of PAIRS) {
      const { language } = await engine.transcribe(pcm(nn), pair.join(','))
      const best = pair.reduce((a, b) => want.probs[b] > want.probs[a] ? b : a)
      if (SPEECH.includes(nn) ? language !== best : !pair.includes(language)) fail(`${nn} language ${language} of ${pair}, MLX ${best}`)
    }
  }
  engine.kill()
  pass('7 languages unrestricted and in 3 pairs, tokens and text of 5 cases equal to MLX')
}

function logits() {
  const { suppress, blank } = JSON.parse(fixture('index.json'))
  const dir = mkdtempSync(path.join(os.tmpdir(), 'whisper-'))
  const top = a => {
    const b = Float32Array.from(a)
    for (const i of [...suppress, ...blank]) b[i] = -Infinity
    return b.reduce((m, v, i) => v > b[m] ? i : m, 0)
  }
  const f32 = b => new Float32Array(b.buffer, b.byteOffset, b.length / 4)
  const out = []
  try {
    for (const nn of ['01', '02', '03']) {
      execFileSync(path.join(root, 'build/asm-whisper'), ['--dump-logits', path.join(dir, nn), `tests/fixtures/${nn}.wav`], { cwd: root, timeout: 60000 })
      const a = f32(new Uint8Array(readFileSync(path.join(dir, nn)))), b = f32(new Uint8Array(fixture(`${nn}.logits`)))
      let ab = 0, aa = 0, bb = 0
      for (let i = 0; i < b.length; i++) ab += a[i] * b[i], aa += a[i] * a[i], bb += b[i] * b[i]
      const cos = ab / Math.sqrt(aa * bb)
      if (a.length !== b.length || !(cos >= 0.999) || top(a) !== top(b)) fail(`${nn} logits cos ${cos}, top ${top(a)}, MLX ${top(b)}`)
      out.push(cos.toFixed(6))
    }
  } finally {
    rmSync(dir, { recursive: true })
  }
  pass(`logits cos ${out.join(' ')}, same top token after suppression`)
}

const alive = pid => { try { process.kill(pid, 0); return true } catch { return false } }
const sleep = ms => new Promise(r => setTimeout(r, ms))

async function http() {
  const port = await new Promise(r => { const s = net.createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)) }) })
  const server = spawn(process.execPath, ['server/server.mjs'], { cwd: root, env: { ...process.env, PORT: port }, stdio: 'ignore' })
  const base = `http://127.0.0.1:${port}/v1`
  let child = 0
  try {
    for (let i = 0; i < 300 && !(await fetch(`${base}/models`).then(r => r.ok, () => false)); i++) await sleep(100)
    child = Number(execFileSync('pgrep', ['-P', server.pid]).toString())
    const want = ref('01')
    const r = await fetch(`${base}/audio/transcriptions?languages=es,en`, { method: 'POST', headers: { 'content-type': 'application/octet-stream' }, body: pcm('01') })
    const got = await r.json()
    if (r.status !== 200 || got.text !== want.text || got.language !== 'es' || Math.abs(got.seconds - want.seconds) > 0.01) fail(`http answer ${r.status} ${JSON.stringify(got)}`)
    const bad = await fetch(`${base}/audio/transcriptions?languages=xx`, { method: 'POST', headers: { 'content-type': 'application/octet-stream' }, body: pcm('04') })
    if (bad.status !== 400) fail(`http status ${bad.status} for an unknown language`)
  } finally {
    server.kill('SIGTERM')
    await new Promise(r => server.once('exit', r))
  }
  for (let i = 0; i < 50 && alive(child); i++) await sleep(100)
  if (!child || alive(child)) fail(`engine process ${child} is left after the server stopped`)
  pass(`http answer equal to MLX, engine process ${child} gone after shutdown`)
}

await { decode, logits, http }[process.argv[2]]()
