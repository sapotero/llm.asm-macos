import http from 'node:http'
import { start } from './engine.mjs'

const port = Number(process.env.PORT ?? 11603)
const MAX_BYTES = 30 * 16000 * 2
const engine = start(c => { console.error(`engine exited with ${c}`); process.exit(1) })
process.on('exit', engine.kill)
for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(s, () => process.exit(0))

const json = (res, status, body) => {
  res.writeHead(status, { 'content-type': 'application/json' })
  res.end(JSON.stringify(body))
}
const error = (res, status, message) => json(res, status, { error: { message } })

async function transcribe(req, res, languages) {
  if (!/^([a-z]{2,3}(,[a-z]{2,3}){0,99})?$/.test(languages)) return error(res, 400, 'languages must be language codes separated by commas')
  if (req.headers['content-type'] !== 'application/octet-stream') return error(res, 415, 'content-type must be application/octet-stream')
  const chunks = []
  let size = 0
  for await (const c of req) {
    size += c.length
    if (size > MAX_BYTES) return error(res, 413, 'at most 30 s of 16 kHz mono s16le audio')
    chunks.push(c)
  }
  if (!size || size % 2) return error(res, 400, 'the body must be raw 16 kHz mono s16le samples')
  const { text, language } = await engine.transcribe(Buffer.concat(chunks), languages)
  json(res, 200, { text, language, seconds: size / 32000 })
}

http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost')
  if (req.method === 'GET' && url.pathname === '/v1/models')
    return engine.ready ? json(res, 200, { object: 'list', data: [{ id: 'whisper-large-v3-turbo', object: 'model' }] }) : error(res, 503, 'the model is loading')
  if (req.method !== 'POST' || url.pathname !== '/v1/audio/transcriptions') return error(res, 404, 'not found')
  transcribe(req, res, url.searchParams.get('languages') ?? '').catch(e => res.headersSent ? res.destroy() : error(res, e.status ?? 500, e.message))
}).listen(port, '127.0.0.1', () => console.error(`whisper server on http://127.0.0.1:${port}`))
