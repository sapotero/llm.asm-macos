// Runs the server against a fake engine that echoes its -p prompt: node server/server-test.mjs
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const fake = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'asm-llm-')), 'engine')
fs.writeFileSync(fake, `#!/usr/bin/env node
const a = process.argv, p = a[a.indexOf('-p') + 1]
process.stdout.write(p + '\\n')
process.stderr.write('PROMPT_TOKENS:1,2,3\\nGEN_TOKENS:4,5\\n')
`, { mode: 0o755 })
process.env.ENGINE = fake

const { server, flatten } = await import('./server.mjs')
assert.equal(flatten([{ role: 'user', content: 'hi' }]), 'hi')
assert.equal(flatten([{ role: 'system', content: 's' }, { role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }, { role: 'user', content: 'c' }]),
  'Instructions: s\n\nUser: a\n\nAssistant: b\n\nUser: c')
assert.throws(() => flatten([{ role: 'assistant', content: 'x' }]))

await new Promise(r => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}/v1`
const post = (p, b) => fetch(base + p, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(b) })

let r = await (await post('/chat/completions', { messages: [{ role: 'user', content: 'hola ñ' }] })).json()
assert.equal(r.choices[0].message.content, 'hola ñ')
assert.equal(r.choices[0].finish_reason, 'stop')
assert.deepEqual(r.usage, { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 })

r = await (await post('/chat/completions', { messages: [{ role: 'user', content: 'abc' }], max_tokens: 2 })).json()
assert.equal(r.choices[0].finish_reason, 'length')

const sse = await (await post('/chat/completions', { stream: true, messages: [{ role: 'user', content: 'xyz' }] })).text()
const events = sse.split('\n\n').filter(Boolean).map(l => l.slice(6))
assert.equal(events.at(-1), '[DONE]')
assert.equal(events.slice(0, -1).map(e => JSON.parse(e).choices[0].delta.content ?? '').join(''), 'xyz')

r = await (await post('/completions', { prompt: 'p' })).json()
assert.equal(r.choices[0].text, 'p')
assert.equal((await post('/chat/completions', { messages: [] })).status, 400)
assert.equal((await fetch(base + '/models')).status, 200)

server.close()
console.log('ok server')
