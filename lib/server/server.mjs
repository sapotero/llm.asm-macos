import http from 'node:http'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { randomBytes, randomInt } from 'node:crypto'

const root = path.resolve(process.argv[2] ?? '.')
const spec = await import(path.join(root, 'server/chat.mjs'))
const { render, parser } = spec
const modelDir = path.resolve(root, process.env.MODEL ?? spec.model)
const enginePath = path.resolve(root, process.env.ENGINE ?? 'build/asm-llm')
const port = +(process.env.PORT ?? spec.port)
const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }

const engineArgs = ['--serve-stdio', '-m', modelDir, ...(process.env.CTX ? ['-c', process.env.CTX] : [])]
const engine = enginePath.endsWith('.mjs')
  ? spawn(process.execPath, [enginePath, ...engineArgs], { cwd: root, stdio: ['pipe', 'pipe', 'inherit'] })
  : spawn(enginePath, engineArgs, { cwd: root, stdio: ['pipe', 'pipe', 'inherit'] })
const die = m => { console.error(m); process.exit(1) }
engine.on('error', e => die(`engine: ${e.message}`))
engine.on('exit', c => die(`engine exited with ${c}`))
engine.stdin.on('error', () => {})

let ready, cur = null, want = null, buf = Buffer.alloc(0)
const started = new Promise(r => { ready = r })
const flushTok = s => { const t = s.tok; s.tok = null; if (t) s.h.onTok(t) }

function event(e) {
  if (e.t === 'R') return ready()
  const s = cur
  if (!s) return
  switch (e.t) {
    case 'P': return s.h.onP()
    case 'N': {
      let m
      try { m = s.cancelled ? undefined : s.matcher?.mask() } catch (err) { s.err = err; s.cancelled = true }
      if (s.cancelled) return engine.stdin.write('C\n')
      if (!m) return engine.stdin.write('M 0\n')
      engine.stdin.write(`M ${m.length}\n`)
      return engine.stdin.write(m)
    }
    case 'T':
      flushTok(s)
      try { s.matcher?.accept(e.id) } catch (err) { s.err ??= err; cancel(s) }
      s.tok = { ...e, alts: [] }
      break
    case 'A':
      s.tok?.alts.push(e)
      break
    case 'E':
      flushTok(s)
      cur = null
      return s.err ? s.reject(s.err) : s.resolve({ stop: +e.f[1], prompt: +e.f[2], cached: +e.f[3], gen: +e.f[4] })
    case 'X':
      cur = null
      return s.reject(Object.assign(new Error(e.line.slice(2)), { status: 400 }))
  }
  if (s.tok && s.tok.alts.length >= s.k) flushTok(s)
}

engine.stdout.on('data', d => {
  buf = buf.length ? Buffer.concat([buf, d]) : d
  for (;;) {
    if (want) {
      if (buf.length < want.n) break
      const w = want
      want = null
      w.bytes = Buffer.from(buf.subarray(0, w.n))
      buf = buf.subarray(w.n)
      event(w)
      continue
    }
    const i = buf.indexOf(10)
    if (i < 0) break
    const line = buf.subarray(0, i).toString()
    buf = buf.subarray(i + 1)
    const f = line.split(' ')
    if (f[0] === 'T' || f[0] === 'A') want = { t: f[0], id: +f[1], n: +f[2], logprob: +f[3] }
    else event({ t: f[0], f, line })
  }
})

let chain = Promise.resolve()
const serial = fn => { const p = chain.then(fn); chain = p.catch(() => {}); return p }
const cancel = s => { if (s && cur === s && !s.cancelled) { s.cancelled = true; engine.kill('SIGUSR1') } }
const run = (prompt, a, matcher, h) => new Promise((resolve, reject) => {
  cur = h.state = { matcher, h, k: Math.max(a.logprobs, 0), resolve, reject, cancelled: false, tok: null }
  engine.stdin.write(`G ${prompt.length} ${a.max} ${a.temperature} ${a.top_p} ${a.top_k} ${a.seed} ${a.presence} ${a.frequency} ${a.logprobs} ${matcher ? 1 : 0}\n`)
  engine.stdin.write(prompt)
})

const num = (b, k, def, lo, hi, int) => {
  const v = b[k]
  if (v == null) return def
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi || (int && !Number.isInteger(v))) bad(`invalid ${k}`, k)
  return v
}
const lpEntry = t => ({ token: t.bytes.toString(), logprob: t.logprob, bytes: [...t.bytes], top_logprobs: t.alts.map(x => ({ token: x.bytes.toString(), logprob: x.logprob, bytes: [...x.bytes] })) })

let grammar = null, vocab = null

async function complete(b, res, chat) {
  const tc = b.tool_choice ?? 'auto', rf = b.response_format ?? { type: 'text' }
  let tools = []
  if (chat) {
    if (b.tools != null && !(Array.isArray(b.tools) && b.tools.every(t => t?.type === 'function' && typeof t.function?.name === 'string'))) bad('invalid tools', 'tools')
    tools = b.tools ?? []
    if (!['auto', 'none', 'required'].includes(tc) && !(tc?.type === 'function' && typeof tc.function?.name === 'string')) bad('invalid tool_choice', 'tool_choice')
    if (!['text', 'json_object', 'json_schema'].includes(rf?.type)) bad('invalid response_format', 'response_format')
    if ((tc === 'required' || typeof tc === 'object') && !tools.length) bad('tool_choice requires tools', 'tool_choice')
    if (!grammar && (tc === 'required' || typeof tc === 'object')) bad('tool_choice required or a named function needs constrained decoding (GRAMMAR=off)', 'tool_choice')
    if (!grammar && rf.type !== 'text' && !spec.formats?.includes(rf.type)) bad('response_format other than text needs constrained decoding (GRAMMAR=off)', 'response_format')
    if (b.logprobs != null && typeof b.logprobs !== 'boolean') bad('invalid logprobs', 'logprobs')
  }
  const prompt = Buffer.from(chat ? render(b, tc === 'none' ? [] : tools) : typeof b.prompt === 'string' ? b.prompt : bad('prompt must be a string', 'prompt'))
  const maxKey = chat && b.max_completion_tokens != null ? 'max_completion_tokens' : 'max_tokens'
  const a = {
    max: num(b, maxKey, 4096, 1, 1e9, true),
    temperature: num(b, 'temperature', spec.sampling?.temperature ?? 1, 0, 2),
    top_p: num(b, 'top_p', spec.sampling?.top_p ?? 0.95, 0, 1),
    top_k: num(b, 'top_k', spec.sampling?.top_k ?? 20, 0, 1e9, true),
    presence: num(b, 'presence_penalty', 0, -2, 2),
    frequency: num(b, 'frequency_penalty', 0, -2, 2),
    logprobs: chat && b.logprobs ? num(b, 'top_logprobs', 0, 0, 20, true) : -1,
  }
  const seed = num(b, 'seed', randomInt(2 ** 31), 0, 2 ** 32 - 1, true)
  const n = num(b, 'n', 1, 1, 128, true)
  const stops = b.stop == null ? [] : typeof b.stop === 'string' ? [b.stop]
    : Array.isArray(b.stop) && b.stop.length <= 4 && b.stop.every(x => typeof x === 'string') ? b.stop : bad('stop must be a string or up to 4 strings', 'stop')
  const stream = b.stream === true

  const id = (chat ? 'chatcmpl-' : 'cmpl-') + randomBytes(12).toString('hex'), created = Math.floor(Date.now() / 1000)
  const usage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, prompt_tokens_details: { cached_tokens: 0 } }
  const choices = []
  let gone = false, h = {}
  res.on('close', () => { if (!res.writableFinished) { gone = true; cancel(h.state) } })
  const send = o => {
    if (gone) return
    if (!res.headersSent) res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
    res.write(`data: ${JSON.stringify(o)}\n\n`)
  }
  const chunk = (i, x, finish = null, lp = null) => send({
    id, object: chat ? 'chat.completion.chunk' : 'text_completion', created, model: spec.name,
    choices: [chat ? { index: i, delta: x, logprobs: lp, finish_reason: finish } : { index: i, text: x.content ?? '', logprobs: null, finish_reason: finish }],
  })

  await serial(async () => {
    for (let i = 0; i < n && !gone; i++) {
      const p = parser(chat, tools, stops.filter(Boolean), () => cancel(h.state), b)
      const ch = { r: '', c: '', calls: [], lp: [] }
      const out = (x, e) => {
        if (stream) { if (Object.keys(x).length || e) chunk(i, x, null, e && { content: [e] }) } else {
          ch.r += x.reasoning_content ?? ''
          ch.c += x.content ?? ''
          if (x.tool_calls) ch.calls.push(...x.tool_calls)
          if (e) ch.lp.push(e)
        }
      }
      h = {
        onP: () => { if (stream && chat) chunk(i, { role: 'assistant', content: '' }) },
        onTok: t => out(p.tok(t.id, t.bytes), a.logprobs >= 0 ? lpEntry(t) : null),
      }
      const matcher = chat && grammar ? grammar.createMatcher(vocab, { tools: tc === 'none' ? [] : tools, toolChoice: tc, responseFormat: rf }) : null
      const e = await run(prompt, { ...a, seed: seed + i }, matcher, h)
      out(p.end(e), null)
      const finish = p.calls ? 'tool_calls' : p.stopped ? 'stop' : e.stop === 0 ? 'length' : 'stop'
      usage.prompt_tokens += e.prompt
      usage.completion_tokens += e.gen
      usage.prompt_tokens_details.cached_tokens += e.cached
      if (stream) chunk(i, {}, finish)
      else choices.push(chat ? {
        index: i,
        message: {
          role: 'assistant',
          content: ch.c || (ch.calls.length ? null : ''),
          ...(ch.r && { reasoning_content: ch.r }),
          ...(ch.calls.length && { tool_calls: ch.calls.map(({ index, ...c }) => c) }),
        },
        logprobs: a.logprobs >= 0 ? { content: ch.lp } : null,
        finish_reason: finish,
      } : { index: i, text: ch.c, logprobs: null, finish_reason: finish })
    }
  })
  if (gone) return
  usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
  if (stream) {
    if (b.stream_options?.include_usage) send({ id, object: chat ? 'chat.completion.chunk' : 'text_completion', created, model: spec.name, choices: [], usage })
    res.end('data: [DONE]\n\n')
  } else json(res, 200, { id, object: chat ? 'chat.completion' : 'text_completion', created, model: spec.name, choices, usage })
}

const json = (res, status, o) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(o)) }
const errBody = (message, type, param = null) => ({ error: { message, type, param, code: null } })

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost').pathname
    if (req.method === 'GET' && url === '/v1/models') return json(res, 200, { object: 'list', data: [{ id: spec.name, object: 'model', created: 0, owned_by: spec.name }] })
    const chat = url === '/v1/chat/completions'
    if (req.method !== 'POST' || (!chat && url !== '/v1/completions')) return json(res, 404, errBody(`unknown route ${req.method} ${url}`, 'not_found_error'))
    const parts = []
    for await (const d of req) parts.push(d)
    let b
    try { b = JSON.parse(Buffer.concat(parts).toString()) } catch { bad('request body is not valid JSON') }
    if (!b || typeof b !== 'object' || Array.isArray(b)) bad('request body must be a JSON object')
    await complete(b, res, chat)
  } catch (e) {
    const status = e.status ?? 500
    const body = errBody(e.message, status === 400 ? 'invalid_request_error' : 'server_error', e.param ?? null)
    if (!res.headersSent) json(res, status, body)
    else if (!res.writableEnded) res.end(`data: ${JSON.stringify(body)}\n\n`)
  }
})

if (process.env.GRAMMAR !== 'off' && spec.createMatcher) {
  grammar = spec
  vocab = await grammar.loadVocab(modelDir)
}
await started
server.listen(port, '127.0.0.1', () => console.error(`${spec.name} server on http://127.0.0.1:${port}`))
