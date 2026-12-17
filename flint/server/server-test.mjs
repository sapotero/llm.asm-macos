import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import net from 'node:net'
import path from 'node:path'

const root = path.resolve(import.meta.dirname, '..')
const fx = p => fs.readFileSync(path.join(root, 'tests/fixtures', p))
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'flint-server-test-'))
const log = path.join(tmp, 'prompts')
const port = await new Promise(r => { const s = net.createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)) }) })
const ids = fx('tools/01.ids').toString().trim()
const srv = spawn(process.execPath, [path.join(root, '../lib/server/server.mjs'), root], {
  cwd: root, stdio: ['ignore', 'inherit', 'inherit'],
  env: { ...process.env, PORT: String(port), ENGINE: 'server/fake-engine.mjs', GRAMMAR: 'off', FAKE_TOKENS: ids, FAKE_PROMPT_LOG: log },
})
const fail = m => { console.error(`FAIL ${m}`); srv.kill(); process.exit(1) }
srv.on('exit', c => fail(`server exited with ${c}`))
const eq = (a, b, m) => { if (JSON.stringify(a) !== JSON.stringify(b)) fail(`${m}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`) }
const base = `http://127.0.0.1:${port}`
const post = (p, body) => fetch(base + p, { method: 'POST', headers: { 'content-type': 'application/json' }, body: typeof body === 'string' ? body : JSON.stringify(body) })
const chat = async body => { const r = await post('/v1/chat/completions', body); const j = await r.json(); eq(r.status, 200, `status ${JSON.stringify(j)}`); return j }
const ok = name => console.log(`ok ${name}`)

for (let i = 0; ; i++) {
  try { await fetch(base + '/v1/models'); break } catch { if (i > 200) fail('server did not start'); await new Promise(r => setTimeout(r, 100)) }
}

const cases = ['01', '02', '03', '04', '05', '06'].map(n => [`render/${n}.json`, `render/${n}.txt`]).concat([['tools/01.json', 'tools/01.prompt.txt']])
for (const [j] of cases) await chat({ ...JSON.parse(fx(j)), max_tokens: 1 })
const logged = fs.readFileSync(log)
let at = 0
for (const [j, t] of cases) {
  const end = logged.indexOf(0, at)
  eq(logged.subarray(at, end).toString(), fx(t).toString(), `render ${j}`)
  at = end + 1
}
ok('render')

const tools01 = JSON.parse(fx('tools/01.json'))
const txt = fx('tools/01.txt').toString()
const reasoning = txt.slice('<think>'.length, txt.indexOf('</think>'))
const content = txt.slice(txt.indexOf('</think>') + '</think>'.length, txt.indexOf('<tool_call>'))
const checkTool = (m, finish, name) => {
  eq(m.reasoning_content, reasoning, `${name} reasoning_content`)
  eq(m.content, content, `${name} content`)
  eq(m.tool_calls.length, 1, `${name} tool_calls`)
  eq(m.tool_calls[0].type, 'function', `${name} tool type`)
  eq(/^call_[0-9a-f]{24}$/.test(m.tool_calls[0].id), true, `${name} tool id ${m.tool_calls[0].id}`)
  eq(m.tool_calls[0].function.name, 'get_weather', `${name} tool name`)
  eq(m.tool_calls[0].function.arguments, '{"city":"Paris","unit":"celsius"}', `${name} arguments`)
  eq(finish, 'tool_calls', `${name} finish_reason`)
}

const ns = await chat(tools01)
checkTool(ns.choices[0].message, ns.choices[0].finish_reason, 'non-stream')
eq(ns.usage.completion_tokens, ids.split(',').length - 1, 'usage')
ok('tools non-stream')

const sr = await post('/v1/chat/completions', { ...tools01, stream: true, stream_options: { include_usage: true } })
const events = (await sr.text()).split('\n\n').filter(Boolean)
eq(events.at(-1), 'data: [DONE]', 'stream end')
const sm = { reasoning_content: '', content: '', tool_calls: [] }
let sfin, susage
for (const ev of events.slice(0, -1)) {
  const o = JSON.parse(ev.slice('data: '.length))
  if (o.usage) susage = o.usage
  for (const c of o.choices) {
    sm.reasoning_content += c.delta.reasoning_content ?? ''
    sm.content += c.delta.content ?? ''
    sm.tool_calls.push(...c.delta.tool_calls ?? [])
    if (c.finish_reason) sfin = c.finish_reason
  }
}
checkTool(sm, sfin, 'stream')
eq(susage?.completion_tokens, ids.split(',').length - 1, 'stream usage')
ok('tools stream')

const two = await chat({ ...tools01, n: 2 })
eq(two.choices.map(c => c.index), [0, 1], 'n=2 indexes')
eq(two.usage.completion_tokens, 2 * (ids.split(',').length - 1), 'n=2 usage')
ok('n')

const st = await chat({ ...tools01, stop: ['zzz', 'weather'] })
eq(st.choices[0].message.content, "I'll get the current ", 'stop content')
eq(st.choices[0].message.tool_calls, undefined, 'stop tool_calls')
eq(st.choices[0].finish_reason, 'stop', 'stop finish_reason')
ok('stop')

const lp = await chat({ ...tools01, logprobs: true, top_logprobs: 2 })
const entries = lp.choices[0].logprobs.content
eq(entries.length, ids.split(',').length - 1, 'logprobs entries')
eq(entries.every(e => typeof e.token === 'string' && typeof e.logprob === 'number' && Array.isArray(e.bytes) && e.top_logprobs.length === 2), true, 'logprobs shape')
eq(entries[0].token, '<think>', 'logprobs first token')
ok('logprobs')

const cr = await post('/v1/completions', { prompt: 'Hi', max_tokens: 200 })
const cj = await cr.json()
eq(cr.status, 200, 'completions status')
eq(cj.choices[0].text, txt.slice(0, -'<|observation|>'.length), 'completions text')
eq(cj.choices[0].finish_reason, 'stop', 'completions finish_reason')
ok('completions')

const br = await post('/v1/chat/completions', '{not json')
const bj = await br.json()
eq(br.status, 400, 'bad json status')
eq(typeof bj.error?.message, 'string', 'bad json error')
eq(bj.error.type, 'invalid_request_error', 'bad json error type')
const gr = await post('/v1/chat/completions', { ...tools01, tool_choice: 'required' })
eq(gr.status, 400, 'tool_choice required with GRAMMAR=off')
ok('errors')

srv.removeAllListeners('exit')
srv.kill()
fs.rmSync(tmp, { recursive: true, force: true })
console.log('server-test ok')
