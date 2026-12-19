import http from 'node:http'
import fs from 'node:fs'
import path from 'node:path'
import { spawn } from 'node:child_process'

const env = process.env
const dir = import.meta.dirname
const pub = path.join(dir, 'public')
const port = +(env.PORT ?? 11700)
const urls = { translation: env.HYMT_URL ?? 'http://127.0.0.1:11604', speech: env.WHISPER_URL ?? 'http://127.0.0.1:11603' }
const cmds = {
  translation: env.HYMT_CMD ?? `make -C "${path.join(dir, '../hymt')}" serve`,
  speech: env.WHISPER_CMD ?? `make -C "${path.join(dir, '../whisper')}" serve`,
}
const languages = [
  ['es', 'Español', 'Spanish'], ['en', 'English', 'English'], ['ru', 'Русский', 'Russian'], ['de', 'Deutsch', 'German'],
  ['fr', 'Français', 'French'], ['pt', 'Português', 'Portuguese'], ['it', 'Italiano', 'Italian'], ['zh', '中文', 'Chinese'],
  ['ja', '日本語', 'Japanese'], ['ko', '한국어', 'Korean'], ['tr', 'Türkçe', 'Turkish'], ['uk', 'Українська', 'Ukrainian'],
].map(([code, name, english]) => ({ code, name, english }))
const english = new Map(languages.map(l => [l.code, l.english]))

const FRAME = 960, START = 3, END = 20, MIN_VOICED = 10, PREROLL = 10, MAX_FRAMES = 933, PARTIAL_FRAMES = 33
const minRms = +(env.VAD_RMS ?? 150)

const sleep = ms => new Promise(r => setTimeout(r, ms))
const alive = url => fetch(url + '/v1/models', { signal: AbortSignal.timeout(2000) }).then(r => r.ok, () => false)
const die = m => { console.error(m); process.exit(1) }
const children = []
let up = false
process.on('exit', () => { for (const c of children) try { process.kill(-c.pid, 'SIGTERM') } catch {} })
for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(s, () => process.exit(0))

await Promise.all(Object.keys(urls).map(async name => {
  if (await alive(urls[name])) return
  const c = spawn(cmds[name], { shell: true, detached: true, stdio: ['ignore', 2, 2], env: { ...env, PORT: new URL(urls[name]).port } })
  children.push(c)
  c.on('error', e => die(`${name} server: ${e.message}`))
  c.on('exit', code => up ? console.error(`${name} server exited with ${code}`) : die(`${name} server exited with ${code} before it was ready`))
  while (!await alive(urls[name])) await sleep(250)
}))
up = true

const clients = new Set()
const sse = (ev, data) => `event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`
const emit = (ev, data) => { for (const c of clients) c.write(sse(ev, data)) }
const cfg = { a: 'es', b: 'en' }
const status = { speech: true, translation: true }
const mark = (name, ok) => { if (status[name] !== ok) { status[name] = ok; emit('status', status) } }
let seq = 0

async function call(name, p, init) {
  let r
  try { r = await fetch(urls[name] + p, { method: 'POST', signal: AbortSignal.timeout(60000), ...init }) } catch (e) {
    mark(name, false)
    throw new Error(`${name} server at ${urls[name]} is not answering (${e.cause?.code ?? e.name})`)
  }
  mark(name, true)
  if (r.ok) return r
  const body = await r.text()
  let detail
  try { detail = JSON.parse(body).error.message } catch {}
  throw new Error(`${name} server answered ${r.status}: ${detail ?? body.slice(0, 200)}`)
}

async function translate(id, text, from, to) {
  try {
    if (from === to) return emit('translation_done', { id, text })
    const content = `Translate the following text into ${english.get(to)}. Note that you should only output the translated result without any additional explanation:\n\n${text}`
    const r = await call('translation', '/v1/chat/completions', {
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content }], stream: true, temperature: 0, max_tokens: 256 }),
    })
    let out = '', buf = ''
    for await (const d of r.body.pipeThrough(new TextDecoderStream())) {
      buf += d
      for (let i; (i = buf.indexOf('\n')) >= 0; buf = buf.slice(i + 1)) {
        const line = buf.slice(0, i).trim()
        const data = line.startsWith('data:') ? line.slice(5).trim() : ''
        if (!data || data === '[DONE]') continue
        const o = JSON.parse(data)
        if (o.error) throw new Error(`translation server: ${o.error.message}`)
        const delta = o.choices?.[0]?.delta?.content
        if (delta) { out += delta; emit('translation', { id, delta }) }
      }
    }
    emit('translation_done', { id, text: out })
  } catch (e) { emit('error', { id, message: e.message }) }
}

let chain = Promise.resolve(), flying = 0
function speech(u, final) {
  const pcm = Buffer.concat(u.frames), { a, b } = cfg, id = u.id
  flying++
  chain = chain.then(async () => {
    try {
      const r = await call('speech', `/v1/audio/transcriptions?languages=${a === b ? a : `${a},${b}`}`, { headers: { 'content-type': 'application/octet-stream' }, body: pcm })
      const j = await r.json(), text = String(j.text ?? '').trim(), language = j.language, pane = language === a ? 'a' : 'b'
      if (!text) { if (final) emit('discard', { id }) } else if (!final) emit('partial', { id, pane, text, language })
      else {
        emit('final', { id, pane, text, language, typed: false })
        translate(id, text, pane === 'a' ? a : b, pane === 'a' ? b : a)
      }
    } catch (e) { if (final) emit('error', { id, message: e.message }) }
    flying--
  })
}

let rest = Buffer.alloc(0), floor = null, run = 0, pre = [], utt = null
function finish() {
  const u = utt
  utt = null
  if (u.voiced >= MIN_VOICED) speech(u, true)
}
function frame(f) {
  let e = 0
  for (let i = 0; i < FRAME; i += 2) e += f.readInt16LE(i) ** 2
  const rms = Math.sqrt(e / (FRAME / 2))
  floor = floor === null ? rms : rms < floor ? (floor + rms) / 2 : Math.min(rms, floor * 1.005 + 1)
  const loud = rms > Math.max(minRms, floor * 3)
  if (!utt) {
    pre.push(f)
    if (pre.length > PREROLL) pre.shift()
    run = loud ? run + 1 : 0
    if (run === START) { utt = { id: ++seq, frames: pre, voiced: run, quiet: 0, sent: 0 }; pre = []; run = 0 }
    return
  }
  utt.frames.push(f)
  if (loud) { utt.voiced++; utt.quiet = 0 } else utt.quiet++
  if (utt.quiet >= END || utt.frames.length >= MAX_FRAMES) return finish()
  if (!flying && utt.voiced >= MIN_VOICED && utt.frames.length - utt.sent >= PARTIAL_FRAMES) { utt.sent = utt.frames.length; speech(utt, false) }
}
function audio(body, end) {
  const b = rest.length ? Buffer.concat([rest, body]) : body
  let i = 0
  for (; i + FRAME <= b.length; i += FRAME) frame(b.subarray(i, i + FRAME))
  rest = Buffer.from(b.subarray(i))
  if (!end) return
  if (utt) finish()
  rest = Buffer.alloc(0); floor = null; run = 0; pre = []
}

const types = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8' }
const files = new Set(fs.readdirSync(pub))
const json = (res, code, o) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(o)) }
const bad = (message, code = 400) => { throw Object.assign(new Error(message), { status: code }) }

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost'), p = url.pathname
    if (req.method === 'GET' && p === '/api/events') {
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
      res.write(sse('config', { ...cfg, languages }) + sse('status', status))
      clients.add(res)
      return res.on('close', () => clients.delete(res))
    }
    if (req.method === 'GET') {
      const f = p === '/' ? 'index.html' : p.slice(1)
      if (!files.has(f)) bad(`unknown route GET ${p}`, 404)
      res.writeHead(200, { 'content-type': types[path.extname(f)], 'cache-control': 'no-cache' })
      return res.end(fs.readFileSync(path.join(pub, f)))
    }
    if (req.method !== 'POST') bad(`unknown route ${req.method} ${p}`, 404)
    if (req.headers.origin && req.headers.origin !== `http://${req.headers.host}`) bad('cross-origin request refused', 403)
    const parts = []
    let n = 0
    for await (const d of req) { if ((n += d.length) > 2 ** 21) bad('request body too large', 413); parts.push(d) }
    const body = Buffer.concat(parts)
    if (p === '/api/audio') { audio(body, url.searchParams.has('end')); return json(res, 200, {}) }
    let b
    try { b = JSON.parse(body.toString()) } catch { bad('request body is not valid JSON') }
    if (!b || typeof b !== 'object') bad('request body must be a JSON object')
    if (p === '/api/config') {
      if (!english.has(b.a) || !english.has(b.b)) bad('a and b must be supported language codes')
      Object.assign(cfg, { a: b.a, b: b.b })
      emit('config', { ...cfg, languages })
      return json(res, 200, cfg)
    }
    if (p === '/api/text') {
      const text = typeof b.text === 'string' ? b.text.trim() : ''
      if (b.pane !== 'a' && b.pane !== 'b') bad('pane must be "a" or "b"')
      if (!text || text.length > 2000) bad('text must be 1 to 2000 characters')
      const id = ++seq, from = cfg[b.pane], to = cfg[b.pane === 'a' ? 'b' : 'a']
      emit('final', { id, pane: b.pane, text, language: from, typed: true })
      translate(id, text, from, to)
      return json(res, 200, { id })
    }
    bad(`unknown route POST ${p}`, 404)
  } catch (e) {
    if (!res.headersSent) json(res, e.status ?? 500, { error: e.message })
  }
})

server.listen(port, '127.0.0.1', () => console.log(`translation chat on http://127.0.0.1:${port}`))
