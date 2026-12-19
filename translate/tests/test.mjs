import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import net from 'node:net'
import path from 'node:path'

const dir = path.resolve(import.meta.dirname, '..')
const pub = path.join(dir, 'public')
const fakePath = path.join(dir, 'tests/fake-models.mjs')
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'translate-test-'))
const procs = []
const sleep = ms => new Promise(r => setTimeout(r, ms))
const fail = m => { console.error(`FAIL ${m}`); for (const p of procs) p.kill(); process.exit(1) }
const eq = (a, b, m) => { if (JSON.stringify(a) !== JSON.stringify(b)) fail(`${m}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`) }
const ok = name => console.log(`ok ${name}`)
const up = url => fetch(url + '/v1/models').then(r => r.ok, () => false)
const waitFor = async (what, fn) => {
  for (let i = 0; i < 500; i++) { const v = await fn(); if (v) return v; await sleep(10) }
  fail(`timed out waiting for ${what}`)
}

const setup = async () => {
  const ss = await Promise.all([0, 1, 2].map(() => new Promise(r => { const s = net.createServer().listen(0, '127.0.0.1', () => r(s)) })))
  const [port, hp, wp] = ss.map(s => s.address().port)
  await Promise.all(ss.map(s => new Promise(r => s.close(r))))
  const log = path.join(tmp, `log-${port}`), hymt = `http://127.0.0.1:${hp}`, whisper = `http://127.0.0.1:${wp}`
  fs.writeFileSync(log, '')
  return { base: `http://127.0.0.1:${port}`, hymt, whisper, hp, wp, log, env: { ...process.env, PORT: String(port), HYMT_URL: hymt, WHISPER_URL: whisper, FAKE_LOG: log, VAD_RMS: '250' } }
}
const launch = async (s, cmds) => {
  const app = spawn(process.execPath, [path.join(dir, 'server.mjs')], { stdio: ['ignore', 'pipe', 'inherit'], env: { ...s.env, ...cmds } })
  procs.push(app)
  app.on('exit', c => fail(`app exited with ${c}`))
  let out = ''
  await new Promise(r => app.stdout.on('data', d => { if ((out += d).includes(s.base)) r() }))
  const events = []
  const r = await fetch(s.base + '/api/events')
  eq(r.headers.get('content-type'), 'text/event-stream', 'events content type')
  ;(async () => {
    let buf = ''
    for await (const d of r.body.pipeThrough(new TextDecoderStream())) {
      buf += d
      for (let i; (i = buf.indexOf('\n\n')) >= 0; buf = buf.slice(i + 2)) {
        const [e, data] = buf.slice(0, i).split('\n')
        events.push({ ev: e.slice(7), ...JSON.parse(data.slice(6)) })
      }
    }
  })().catch(() => {})
  return { ...s, app, events }
}
const stop = async c => {
  c.app.removeAllListeners('exit')
  const gone = new Promise(r => c.app.on('exit', r))
  c.app.kill('SIGTERM')
  await gone
}
const post = (c, p, body, headers = {}) => fetch(c.base + p, { method: 'POST', headers, body: Buffer.isBuffer(body) ? body : JSON.stringify(body) })
const feed = async (c, ...bufs) => {
  const b = Buffer.concat(bufs)
  for (let i = 0; i < b.length; i += 8000) eq((await post(c, '/api/audio', b.subarray(i, i + 8000))).status, 200, 'audio status')
}
const endAudio = c => post(c, '/api/audio?end=1', Buffer.alloc(0))
const logged = (c, p) => fs.readFileSync(c.log, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(l => l.path === p)
const of = (c, ev) => c.events.filter(e => e.ev === ev)
const typed = async (c, pane, text) => {
  const r = await post(c, '/api/text', { pane, text })
  eq(r.status, 200, `typed status for ${text}`)
  const { id } = await r.json()
  const end = await waitFor(`the end of message ${id}`, () => c.events.find(e => e.id === id && (e.ev === 'translation_done' || e.ev === 'error')))
  return { id, end, final: c.events.find(e => e.ev === 'final' && e.id === id) }
}
const prompt = (lang, text) => `Translate the following text into ${lang}. Note that you should only output the translated result without any additional explanation:\n\n${text}`
const request = (lang, text) => ({ messages: [{ role: 'user', content: prompt(lang, text) }], stream: true, temperature: 0, max_tokens: 256 })
const streamed = (c, f, lang, name) => {
  const want = [lang, ':', ...f.text.split(' ').map(w => ' ' + w)]
  eq(c.events.filter(e => e.ev === 'translation' && e.id === f.id).map(e => e.delta), want, `${name} deltas`)
  eq(c.events.find(e => e.ev === 'translation_done' && e.id === f.id)?.text, want.join(''), `${name} translation_done`)
  eq(c.events.filter(e => e.id === f.id && e.ev !== 'partial').map(e => e.ev), ['final', ...want.map(() => 'translation'), 'translation_done'], `${name} event order`)
}

let seed = 1
const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 31 - 1
const pcm = (ms, f) => { const b = Buffer.alloc(ms * 32); for (let i = 0; i < ms * 16; i++) b.writeInt16LE(Math.round(f(i)), i * 2); return b }
const silence = ms => Buffer.alloc(ms * 32)
const tone = (ms, amp, hiss = 0) => pcm(ms, i => amp * Math.sin(2 * Math.PI * 440 * i / 16000) + hiss * rnd())
const noise = (ms, amp) => tone(ms, 0, amp)

const fake = `"${process.execPath}" "${fakePath}"`
const c = await launch(await setup(), { HYMT_CMD: fake, WHISPER_CMD: fake })

const types = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8' }
const names = fs.readdirSync(pub)
const read = f => fs.readFileSync(path.join(pub, f), 'utf8')
for (const [, ref] of read('index.html').matchAll(/(?:href|src)="([^"]+)"/g)) eq(ref.startsWith('data:') || names.includes(ref), true, `index.html reference ${ref}`)
eq(read('app.js').includes("addModule('worklet.js')") && names.includes('worklet.js'), true, 'worklet module reference')
for (const f of ['', ...names]) {
  const r = await fetch(`${c.base}/${f}`), text = await r.text()
  eq(r.status, 200, `status of /${f}`)
  eq(r.headers.get('content-type'), types[path.extname(f || 'index.html')], `content type of /${f}`)
  eq(text, read(f || 'index.html'), `body of /${f}`)
  eq(/https?:\/\/(?!127\.0\.0\.1|localhost)/.test(text), false, `external URL in /${f}`)
}
eq((await fetch(c.base + '/server.mjs')).status, 404, 'unknown static file')
ok('static files')

for (const rate of [48000, 44100]) {
  let Processor
  const chunks = []
  new Function('registerProcessor', 'AudioWorkletProcessor', 'sampleRate', read('worklet.js'))((_, cls) => { Processor = cls }, class { port = { postMessage: b => chunks.push(Buffer.from(b)) } }, rate)
  const p = new Processor(), input = Float32Array.from({ length: rate * 2.1 }, (_, i) => 0.5 * Math.sin(2 * Math.PI * 440 * i / rate))
  for (let i = 0; i < input.length; i += 128) p.process([[input.subarray(i, i + 128)]])
  const out = Buffer.concat(chunks)
  let peak = 0, crossings = 0
  for (let i = 0; i < out.length; i += 2) {
    const v = out.readInt16LE(i)
    peak = Math.max(peak, Math.abs(v))
    if (i && v >= 0 !== out.readInt16LE(i - 2) >= 0) crossings++
  }
  eq(out.length, 64000, `${rate} Hz resampled bytes`)
  eq(Math.abs(crossings - 1760) <= 4 && peak > 15000 && peak < 16500, true, `${rate} Hz resampled tone: ${crossings} crossings, peak ${peak}`)
}
ok('worklet resampling')

await waitFor('config and status', () => of(c, 'status').length)
eq([c.events[0].ev, c.events[0].a, c.events[0].b], ['config', 'es', 'en'], 'default config')
eq(c.events[0].languages.map(l => l.code).join(), 'es,en,ru,de,fr,pt,it,zh,ja,ko,tr,uk', 'languages')
eq(c.events[0].languages.every(l => l.name && l.english), true, 'language names')
eq(c.events[1], { ev: 'status', speech: true, translation: true }, 'status')
ok('config')

await feed(c, silence(1000), tone(2500, 8000), silence(1500), tone(1500, 20000), silence(1000), tone(150, 8000), silence(1000))
await waitFor('two translations', () => of(c, 'translation_done').length === 2)
await sleep(100)
const finals = of(c, 'final'), partials = of(c, 'partial')
eq(finals.map(f => [f.pane, f.language, f.typed]), [['a', 'es', false], ['b', 'en', false]], 'finals')
eq(partials.some(p => p.id === finals[0].id && p.pane === 'a' && p.language === 'es' && p.text), true, 'partial for the first utterance')
for (const p of partials) eq(c.events.indexOf(p) < c.events.indexOf(finals.find(f => f.id === p.id) ?? null), true, `partial ${p.id} before its final`)
const heard = logged(c, '/v1/audio/transcriptions')
eq(heard.length, partials.length + 2, 'speech requests')
eq(heard.filter(h => h.languages !== 'es,en' || h.type !== 'application/octet-stream' || h.flying !== 1 || h.peak < 7000), [], 'speech request shape')
ok('segmentation')

eq(logged(c, '/v1/chat/completions').map(l => l.body), [request('English', finals[0].text), request('Spanish', finals[1].text)], 'translation requests')
streamed(c, finals[0], 'English', 'pane a')
streamed(c, finals[1], 'Spanish', 'pane b')
ok('routing and prompt')

await feed(c, silence(3000), noise(3000, 150))
await endAudio(c)
await feed(c, noise(4000, 600))
await endAudio(c)
const t = await typed(c, 'b', 'hello there friend')
await sleep(100)
eq(logged(c, '/v1/audio/transcriptions').length, heard.length, 'speech requests for silence and noise')
ok('silence and noise')

eq(t.final, { ev: 'final', id: t.id, pane: 'b', text: 'hello there friend', language: 'en', typed: true }, 'typed final')
streamed(c, t.final, 'Spanish', 'typed')
eq(logged(c, '/v1/chat/completions').at(-1).body, request('Spanish', 'hello there friend'), 'typed translation request')
eq((await post(c, '/api/text', { pane: 'c', text: 'x' })).status, 400, 'bad pane')
eq((await post(c, '/api/text', { pane: 'a', text: '  ' })).status, 400, 'empty text')
eq((await post(c, '/api/text', Buffer.from('{not json'))).status, 400, 'bad json')
eq((await post(c, '/api/text', { pane: 'a', text: 'x' }, { origin: 'http://example.invalid' })).status, 403, 'cross-origin post')
ok('typed text')

await feed(c, noise(2000, 600), tone(1500, 8000, 600), noise(1500, 600))
await waitFor('speech over noise', () => of(c, 'final').length === 4)
eq(of(c, 'final').at(-1).pane, 'a', 'speech over noise pane')
await endAudio(c)
const before = of(c, 'final').length
await feed(c, silence(500), ...Array.from({ length: 62 }, () => [tone(400, 8000), silence(90)]).flat(), silence(1000))
await waitFor('two finals after a forced cut', () => of(c, 'final').length === before + 2)
const longest = Math.max(...logged(c, '/v1/audio/transcriptions').map(h => h.seconds))
eq(longest > 27.5 && longest <= 28, true, `longest speech request ${longest}`)
eq(logged(c, '/v1/audio/transcriptions').every(h => h.flying === 1), true, 'one speech request at a time')
await waitFor('translations after a forced cut', () => of(c, 'translation_done').length === of(c, 'final').length)
ok('noise floor and forced cut')

eq((await post(c, '/api/config', { a: 'xx', b: 'en' })).status, 400, 'bad config')
eq((await post(c, '/api/config', { a: 'ru', b: 'ja' })).status, 200, 'config status')
await waitFor('config event', () => of(c, 'config').some(e => e.a === 'ru' && e.b === 'ja'))
const ru = await typed(c, 'a', 'privet')
eq(ru.final.language, 'ru', 'typed language after config')
eq(logged(c, '/v1/chat/completions').at(-1).body, request('Japanese', 'privet'), 'prompt after config')
await post(c, '/api/config', { a: 'de', b: 'de' })
const asked = logged(c, '/v1/chat/completions').length
const de = await typed(c, 'b', 'guten tag')
eq([de.end.ev, de.end.text], ['translation_done', 'guten tag'], 'same language')
eq(logged(c, '/v1/chat/completions').length, asked, 'no translation request for the same language')
await post(c, '/api/config', { a: 'es', b: 'en' })
ok('languages')

const er = await typed(c, 'a', 'FAIL now')
eq([er.final.text, er.end.ev], ['FAIL now', 'error'], 'error event')
eq(/translation server answered 500: .*fake failure/.test(er.end.message), true, `error message ${er.end.message}`)
eq((await typed(c, 'a', 'still alive')).end.ev, 'translation_done', 'app keeps running after an error')
ok('model error')

eq([await up(c.hymt), await up(c.whisper)], [true, true], 'spawned servers running')
await stop(c)
await waitFor('spawned servers to die', async () => !(await up(c.hymt)) && !(await up(c.whisper)))
ok('shutdown kills spawned servers')

const s2 = await setup()
const fakes = [s2.hp, s2.wp].map(p => spawn(process.execPath, [fakePath], { stdio: 'inherit', env: { ...s2.env, PORT: String(p) } }))
procs.push(...fakes)
await waitFor('external fakes', async () => await up(s2.hymt) && await up(s2.whisper))
const marker = path.join(tmp, 'spawned')
const c2 = await launch(s2, { HYMT_CMD: `touch "${marker}"`, WHISPER_CMD: `touch "${marker}"` })
eq(fs.existsSync(marker), false, 'spawn with servers already running')
ok('running servers are reused')

fakes[1].kill()
await waitFor('the speech fake to die', async () => !(await up(c2.whisper)))
await feed(c2, silence(500), tone(1500, 8000), silence(1000))
const down = await waitFor('a speech error', () => of(c2, 'error')[0])
eq(/^speech server at .* is not answering/.test(down.message), true, `speech error message ${down.message}`)
eq(of(c2, 'final').length, 0, 'final without a speech server')
await waitFor('speech status down', () => of(c2, 'status').some(e => e.speech === false && e.translation === true))
eq((await typed(c2, 'a', 'hola')).end.ev, 'translation_done', 'typed text without a speech server')
ok('speech server down')

await stop(c2)
eq(await up(c2.hymt), true, 'external server after app shutdown')
fakes[0].kill()
fs.rmSync(tmp, { recursive: true, force: true })
console.log('translate-check ok')
process.exit(0)
