import http from 'node:http'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'

const root = path.resolve(import.meta.dirname, '..')
const engine = path.resolve(root, process.env.ENGINE ?? 'build/asm-llm')
const model = path.resolve(root, process.env.MODEL ?? 'models/qwen3-0.6b-q8_0.asmbin')
const port = +(process.env.PORT ?? 11500)
const ctx = process.env.CTX ?? '4096'
const NAME = 'qwen3-0.6b'

const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }
const text = c => typeof c === 'string' ? c
  : Array.isArray(c) ? c.map(p => p?.type === 'text' ? p.text : bad('only text content parts are supported', 'messages')).join('')
    : bad('invalid message content', 'messages')

// the engine's -p takes one user turn and --raw does not parse special tokens,
// so earlier turns are folded into that turn as plain text. Real multi-turn needs a
// prompt-as-token-ids mode in the engine.
export function flatten(messages) {
  if (!Array.isArray(messages) || !messages.length) bad('messages must be a non-empty array', 'messages')
  const ms = messages.map(m => ['system', 'developer', 'user', 'assistant'].includes(m?.role)
    ? { role: m.role, content: text(m.content) } : bad(`unsupported role ${JSON.stringify(m?.role)}`, 'messages'))
  if (ms.at(-1).role !== 'user') bad('the last message must be from the user', 'messages')
  if (ms.length === 1) return ms[0].content
  const label = { system: 'Instructions', developer: 'Instructions', user: 'User', assistant: 'Assistant' }
  return ms.slice(0, -1).map(m => `${label[m.role]}: ${m.content}`).join('\n\n') + '\n\nUser: ' + ms.at(-1).content
}

const num = (b, k, def, lo, hi, int) => {
  const v = b[k]
  if (v == null) return def
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi || (int && !Number.isInteger(v))) bad(`invalid ${k}`, k)
  return v
}

// one engine process per request, one request at a time; the weights are
// mmap'd, so a warm start costs milliseconds. A resident --serve-stdio mode would keep the KV cache.
let chain = Promise.resolve()
const serial = fn => { const p = chain.then(fn); chain = p.catch(() => {}); return p }

function generate(prompt, a, onText, signal) {
  return new Promise((resolve, reject) => {
    const args = ['-m', model, '-p', prompt, '-n', String(a.max), '-c', ctx,
      '--temp', String(a.temperature), '--topp', String(a.top_p), '--seed', String(a.seed), '--print-tokens']
    if (a.think) args.push('--think')
    if (process.env.T) args.push('-t', process.env.T)
    const p = spawn(engine, args, { stdio: ['ignore', 'pipe', 'pipe'] })
    const dec = new TextDecoder()
    let err = '', held = ''
    // the engine ends its output with one newline; hold the trailing one back
    const emit = s => { s = held + s; held = s.endsWith('\n') ? '\n' : ''; if (held) s = s.slice(0, -1); if (s) onText(s) }
    p.stdout.on('data', d => emit(dec.decode(d, { stream: true })))
    p.stderr.on('data', d => { err += d })
    const kill = () => p.kill()
    signal.addEventListener('abort', kill)
    p.on('error', reject)
    p.on('close', code => {
      signal.removeEventListener('abort', kill)
      emit(dec.decode())
      const count = k => (err.match(new RegExp(`^${k}:(.*)$`, 'm'))?.[1].split(',').filter(Boolean).length) ?? 0
      if (code !== 0 && !signal.aborted) return reject(new Error(`engine exited with ${code}: ${err.trim().split('\n').at(-1)}`))
      resolve({ prompt: count('PROMPT_TOKENS'), gen: count('GEN_TOKENS') })
    })
  })
}

async function complete(b, res, chat) {
  const prompt = chat ? flatten(b.messages) : typeof b.prompt === 'string' ? b.prompt : bad('prompt must be a string', 'prompt')
  const maxKey = chat && b.max_completion_tokens != null ? 'max_completion_tokens' : 'max_tokens'
  const a = {
    max: num(b, maxKey, 1024, 1, 32768, true),
    temperature: num(b, 'temperature', 0.7, 0, 2),
    top_p: num(b, 'top_p', 0.95, 0, 1),
    seed: num(b, 'seed', randomBytes(4).readUInt32LE() >>> 1, 0, 2 ** 32 - 1, true),
    think: b.reasoning_effort != null && b.reasoning_effort !== 'none',
  }
  const stream = b.stream === true
  const id = (chat ? 'chatcmpl-' : 'cmpl-') + randomBytes(12).toString('hex'), created = Math.floor(Date.now() / 1000)
  const object = chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'
  const ac = new AbortController()
  res.on('close', () => { if (!res.writableFinished) ac.abort() })
  const send = o => {
    if (ac.signal.aborted) return
    if (!res.headersSent) res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
    res.write(`data: ${JSON.stringify(o)}\n\n`)
  }
  const chunk = (delta, finish = null) => send({ id, object, created, model: NAME,
    choices: [chat ? { index: 0, delta, finish_reason: finish } : { index: 0, text: delta.content ?? '', finish_reason: finish }] })

  let out = ''
  if (stream && chat) chunk({ role: 'assistant', content: '' })
  const e = await serial(() => ac.signal.aborted ? { prompt: 0, gen: 0 }
    : generate(prompt, a, s => stream ? chunk({ content: s }) : (out += s), ac.signal))
  if (ac.signal.aborted) return
  const finish = e.gen >= a.max ? 'length' : 'stop'
  const usage = { prompt_tokens: e.prompt, completion_tokens: e.gen, total_tokens: e.prompt + e.gen }
  if (stream) {
    chunk({}, finish)
    if (b.stream_options?.include_usage) send({ id, object, created, model: NAME, choices: [], usage })
    return res.end('data: [DONE]\n\n')
  }
  json(res, 200, { id, object, created, model: NAME, usage,
    choices: [chat ? { index: 0, message: { role: 'assistant', content: out }, finish_reason: finish } : { index: 0, text: out, finish_reason: finish }] })
}

const json = (res, status, o) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(o)) }
const errBody = (message, type, param = null) => ({ error: { message, type, param, code: null } })

export const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost').pathname
    if (req.method === 'GET' && url === '/v1/models') return json(res, 200, { object: 'list', data: [{ id: NAME, object: 'model', created: 0, owned_by: 'qwen' }] })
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

if (process.argv[1] === import.meta.filename) server.listen(port, '127.0.0.1', () => console.error(`${NAME} server on http://127.0.0.1:${port}/v1`))
