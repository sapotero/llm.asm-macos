import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import net from 'node:net'
import path from 'node:path'

const root = path.resolve(import.meta.dirname, '..')
const fx = p => fs.readFileSync(path.join(root, 'tests/fixtures/render', p), 'utf8')
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dory2-server-test-'))
const log = path.join(tmp, 'log'), script = path.join(tmp, 'tokens')
const port = await new Promise(r => { const s = net.createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)) }) })
const srv = spawn(process.execPath, [path.join(root, '../lib/server/server.mjs'), root], {
  cwd: root, stdio: ['ignore', 'inherit', 'inherit'],
  env: { ...process.env, PORT: String(port), ENGINE: 'server/fake-engine.mjs', FAKE_TOKENS: script, FAKE_LOG: log },
})
const fail = m => { console.error(`FAIL ${m}`); srv.kill(); process.exit(1) }
srv.on('exit', c => fail(`server exited with ${c}`))
const eq = (a, b, m) => { if (JSON.stringify(a) !== JSON.stringify(b)) fail(`${m}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`) }
const base = `http://127.0.0.1:${port}`
const post = (p, body) => fetch(base + p, { method: 'POST', headers: { 'content-type': 'application/json' }, body: typeof body === 'string' ? body : JSON.stringify(body) })
const chat = async body => { const r = await post('/v1/chat/completions', body); const j = await r.json(); eq(r.status, 200, `status ${JSON.stringify(j)}`); return j }
const sse = async body => (await (await post('/v1/chat/completions', { ...body, stream: true, stream_options: { include_usage: true } })).text()).split('\n\n').filter(Boolean).map(e => e.slice('data: '.length))
const ok = name => console.log(`ok ${name}`)
const last = () => JSON.parse(fs.readFileSync(log, 'utf8').trim().split('\n').at(-1))
const feed = tokens => fs.writeFileSync(script, JSON.stringify(tokens))

const [EOS, IM_END, THINK_END, CALL, CALL_END] = [2, 11, 13, 14, 15]
const xml = (name, a) => `\n<function=${name}>\n` + Object.entries(a).map(([k, v]) => `<parameter=${k}>\n${v !== null && typeof v === 'object' ? JSON.stringify(v) : v}\n</parameter>\n`).join('') + '</function>\n'
const turn = (r, c, ...calls) => [r, THINK_END, c, ...calls.flatMap(x => [CALL, x, CALL_END, '\n']), IM_END].filter(t => t !== '')
const count = ts => ts.slice(0, ts.indexOf(IM_END)).reduce((n, t) => n + (typeof t === 'number' ? 1 : Math.ceil(Buffer.byteLength(t) / 3)), 0)
const norm = m => ({ r: m.reasoning_content ?? '', c: m.content ?? '', t: (m.tool_calls ?? []).map(t => [t.function.name, t.function.arguments]) })

async function run(name, tokens, body, want, finish, order) {
  feed(tokens)
  const n = Math.min(count(tokens), body.max_tokens ?? Infinity)
  const j = await chat(body), c = j.choices[0]
  eq(norm(c.message), want, `${name} message`)
  eq(c.finish_reason, finish, `${name} finish_reason`)
  eq(j.usage.completion_tokens, n, `${name} usage`)
  eq((c.message.tool_calls ?? []).every(t => t.type === 'function' && /^call_[0-9a-f]{24}$/.test(t.id)), true, `${name} tool ids`)
  const ev = await sse(body)
  eq(ev.pop(), '[DONE]', `${name} stream end`)
  eq(JSON.parse(ev[0]).choices[0].delta, { role: 'assistant', content: '' }, `${name} first delta`)
  const sm = { reasoning_content: '', content: '', tool_calls: [] }, seen = []
  let sfin = null, usage
  for (const o of ev.map(JSON.parse)) {
    if (o.usage) usage = o.usage
    for (const ch of o.choices) {
      eq(sfin, null, `${name} delta after finish_reason`)
      for (const k of Object.keys(sm)) if (ch.delta[k]?.length) { if (seen.at(-1) !== k) seen.push(k); sm[k] = sm[k].concat(ch.delta[k]) }
      sfin = ch.finish_reason
    }
  }
  eq(norm(sm), want, `${name} stream message`)
  eq(sfin, finish, `${name} stream finish_reason`)
  eq(seen, order, `${name} stream order`)
  eq(sm.tool_calls.map(t => t.index), sm.tool_calls.map((_, i) => i), `${name} stream tool indexes`)
  eq(usage?.completion_tokens, n, `${name} stream usage`)
  ok(name)
  return c.message
}

for (let i = 0; ; i++) {
  try { await fetch(base + '/v1/models'); break } catch { if (i > 200) fail('server did not start'); await new Promise(r => setTimeout(r, 100)) }
}

feed([IM_END])
const cases = fs.readdirSync(path.join(root, 'tests/fixtures/render')).filter(f => f.endsWith('.json')).sort()
eq(cases.length, 16, 'render fixtures')
for (const f of cases) {
  await chat({ ...JSON.parse(fx(f)), max_tokens: 1 })
  eq(last().prompt, fx(f.replace('.json', '.txt')), `render ${f}`)
}
ok('render')

const hello = { messages: [{ role: 'user', content: 'Hello!' }] }
await chat({ messages: [{ role: 'user', content: [{ type: 'text', text: 'Hel' }, { type: 'text', text: 'lo!' }] }] })
eq(last().prompt, fx('01.txt'), 'text parts')
eq(last().g.split(' ').slice(3, 6), ['1', '0.95', '0'], 'sampling defaults')
ok('defaults')

const weather = { type: 'function', function: { name: 'get_weather', parameters: { type: 'object', properties: { city: { type: 'string' }, days: { type: 'integer' }, wind: { type: 'boolean' } } } } }
const withTools = { ...hello, tools: [weather] }
const paris = xml('get_weather', { city: 'Paris' })
await run('plain', turn('', '\n\nHello, wörld — 你好.'), hello, { r: '', c: 'Hello, wörld — 你好.', t: [] }, 'stop', ['content'])
await run('reasoning then answer', turn('Let me think.\nDone.\n', '\n\nAnswer.'), hello, { r: 'Let me think.\nDone.\n', c: 'Answer.', t: [] }, 'stop', ['reasoning_content', 'content'])
await run('thinking off', ['Answer.', IM_END], { ...hello, enable_thinking: false }, { r: '', c: 'Answer.', t: [] }, 'stop', ['content'])
await run('thinking off by template kwargs', ['Answer.', EOS], { ...hello, chat_template_kwargs: { enable_thinking: false } }, { r: '', c: 'Answer.', t: [] }, 'stop', ['content'])
const called = turn('Need the weather.\n', '\n\nChecking.\n', paris)
const calledWant = { r: 'Need the weather.\n', c: 'Checking.\n', t: [['get_weather', '{"city":"Paris"}']] }
await run('reasoning then tool call', called, withTools, calledWant, 'tool_calls', ['reasoning_content', 'content', 'tool_calls'])
await run('tool call ending at max_tokens', called, { ...withTools, max_tokens: count(called) - 1 }, calledWant, 'tool_calls', ['reasoning_content', 'content', 'tool_calls'])
await run('truncated tool call', called, { ...withTools, max_tokens: count(called) - 3 }, { ...calledWant, t: [] }, 'length', ['reasoning_content', 'content'])
await run('parallel tool calls', turn('', '', paris, xml('get_weather', { city: 'Lima', days: 3, wind: 'True' })), withTools,
  { r: '', c: '', t: [['get_weather', '{"city":"Paris"}'], ['get_weather', '{"city":"Lima","days":3,"wind":true}']] }, 'tool_calls', ['tool_calls'])

{
  const f = JSON.parse(fx('16.json')), want = fx('16.txt')
  const i = f.messages.findIndex(m => m.tool_calls), a = f.messages[i], call = a.tool_calls[0]
  const body = want.slice(want.lastIndexOf('<tool_call>') + '<tool_call>'.length, want.lastIndexOf('</tool_call>'))
  const m = await run('round trip parse', turn(a.reasoning_content, '', body), { ...f, messages: f.messages.slice(0, i) },
    { r: a.reasoning_content, c: '', t: [[call.function.name, call.function.arguments]] }, 'tool_calls', ['reasoning_content', 'tool_calls'])
  feed([IM_END])
  await chat({ ...f, messages: [...f.messages.slice(0, i), m, ...f.messages.slice(i + 1)] })
  eq(last().prompt, want, 'round trip render')
  ok('round trip render')
}

feed(turn('', 'Hello there, world.'))
const st = await chat({ ...hello, stop: ['zzz', 'there'] })
eq([st.choices[0].message.content, st.choices[0].finish_reason], ['Hello ', 'stop'], 'stop')
ok('stop')

feed(turn('Think.', 'Answer.'))
const cj = await (await post('/v1/completions', { prompt: 'Hi' })).json()
eq([cj.choices?.[0].text, last().prompt], ['Think.</think>Answer.', 'Hi'], 'completions')
ok('completions')

const user = content => ({ messages: [{ role: 'user', content }] })
const errors = [
  ['not json', '{not json', null],
  ['image part', user([{ type: 'text', text: 'What is this?' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }]), 'messages'],
  ['empty messages', { messages: [] }, 'messages'],
  ['role', { messages: [{ role: 'robot', content: 'x' }] }, 'messages'],
  ['tool call arguments', { messages: [...hello.messages, { role: 'assistant', tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: '{' } }] }] }, 'messages'],
  ['tool_choice required', { ...withTools, tool_choice: 'required' }, 'tool_choice'],
  ['json_object', { ...hello, response_format: { type: 'json_object' } }, 'response_format'],
  ['tools', { ...hello, tools: [{ type: 'namespace', name: 'fs', tools: [] }] }, 'tools'],
  ['max_tokens', { ...hello, max_tokens: 0 }, 'max_tokens'],
]
for (const [name, body, param] of errors) {
  const r = await post('/v1/chat/completions', body), j = await r.json()
  eq([r.status, j.error?.type, typeof j.error?.message, j.error?.param, j.error?.code], [400, 'invalid_request_error', 'string', param, null], `error ${name}`)
}
ok('errors')

srv.removeAllListeners('exit')
srv.kill()
fs.rmSync(tmp, { recursive: true, force: true })
console.log('server-test ok')
