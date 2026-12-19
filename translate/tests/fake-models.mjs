import http from 'node:http'
import fs from 'node:fs'

const log = o => fs.appendFileSync(process.env.FAKE_LOG, JSON.stringify(o) + '\n')
const json = (res, status, o) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(o)) }
const sleep = ms => new Promise(r => setTimeout(r, ms))
let flying = 0

http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost')
  if (req.method === 'GET' && url.pathname === '/v1/models') return json(res, 200, { object: 'list', data: [] })
  const parts = []
  for await (const d of req) parts.push(d)
  const body = Buffer.concat(parts)
  if (url.pathname === '/v1/audio/transcriptions') {
    flying++
    let peak = 0
    for (let i = 0; i + 1 < body.length; i += 2) peak = Math.max(peak, Math.abs(body.readInt16LE(i)))
    const langs = url.searchParams.get('languages').split(',')
    const language = langs[peak > 15000 ? langs.length - 1 : 0], seconds = body.length / 32000
    log({ path: url.pathname, languages: langs.join(','), type: req.headers['content-type'], seconds, peak, flying })
    await sleep(20)
    flying--
    return json(res, 200, { text: `heard ${language} ${seconds.toFixed(2)}`, language, seconds })
  }
  if (url.pathname === '/v1/chat/completions') {
    const b = JSON.parse(body)
    log({ path: url.pathname, body: b })
    const [, target, text] = /into (\w+)\.[^]*?\n\n([^]*)$/.exec(b.messages[0].content)
    if (text.includes('FAIL')) return json(res, 500, { error: { message: 'fake failure' } })
    res.writeHead(200, { 'content-type': 'text/event-stream' })
    for (const delta of ['', target, ':', ...text.split(' ').map(w => ' ' + w)]) {
      const s = `data: ${JSON.stringify({ choices: [{ index: 0, delta: delta ? { content: delta } : { role: 'assistant', content: '' }, finish_reason: null }] })}\n\n`
      res.write(s.slice(0, 20))
      await sleep(2)
      res.write(s.slice(20))
    }
    return res.end('data: [DONE]\n\n')
  }
  json(res, 404, {})
}).listen(+process.env.PORT, '127.0.0.1')
