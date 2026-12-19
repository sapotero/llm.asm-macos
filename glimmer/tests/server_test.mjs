import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import net from 'node:net'
import path from 'node:path'

const root = path.resolve(import.meta.dirname, '..')
const fx = p => fs.readFileSync(path.join(root, 'tests/fixtures/render', p), 'utf8')
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'glimmer-server-test-'))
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

const [EOM, EOT, START, MESSAGE] = [200007, 200008, 200022, 200023]
const turn = (...ms) => ms.flatMap(([to, body], i) => [...(i ? [EOM, START, 'assistant'] : []), ...(to ? [` to=${to}`] : []), MESSAGE, body]).concat(EOT)
const count = ts => ts.slice(0, ts.indexOf(EOT)).reduce((n, t) => n + (typeof t === 'number' ? 1 : Math.ceil(Buffer.byteLength(t) / 3)), 0)
const atem = (name, a) => `<atem:function_calls>\n<atem:invoke name="${name}">\n`
  + Object.entries(a).map(([k, v]) => `<atem:parameter name="${k}">${v !== null && typeof v === 'object' ? JSON.stringify(v) : v}</atem:parameter>\n`).join('') + '</atem:invoke>\n</atem:function_calls>'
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

feed([MESSAGE])
const cases = fs.readdirSync(path.join(root, 'tests/fixtures/render')).filter(f => f.endsWith('.json')).sort()
eq(cases.length, 16, 'render fixtures')
for (const f of cases) {
  await chat({ ...JSON.parse(fx(f)), max_tokens: 1 })
  eq(last().prompt, fx(f.replace('.json', '.txt')), `render ${f}`)
}
ok('render')

const hello = { messages: [{ role: 'user', content: 'Hello!' }] }
await chat(hello)
const now = new Date(), two = x => String(x).padStart(2, '0')
eq(last().prompt.includes(`Current date: ${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}.\n\nReasoning strength: 512.`), true, 'default date and effort')
eq(last().g.split(' ').slice(3, 6), ['1', '0.95', '64'], 'sampling defaults')
ok('defaults')

const weather = { type: 'function', function: { name: 'get_weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } } }
const withTools = { ...hello, tools: [weather] }
const paris = atem('get_weather', { city: 'Paris' })
await run('plain', turn(['', 'Hello, wörld — 你好.']), hello, { r: '', c: 'Hello, wörld — 你好.', t: [] }, 'stop', ['content'])
await run('reasoning then answer', turn(['self', 'Let me think.\nDone.'], ['user', 'Answer.']), hello, { r: 'Let me think.\nDone.', c: 'Answer.', t: [] }, 'stop', ['reasoning_content', 'content'])
const called = turn(['self', 'Need the weather.'], ['commentary', 'Checking.'], ['get_weather', paris])
const calledWant = { r: 'Need the weather.', c: 'Checking.', t: [['get_weather', '{"city":"Paris"}']] }
await run('reasoning then tool call', called, withTools, calledWant, 'tool_calls', ['reasoning_content', 'content', 'tool_calls'])
await run('tool call ending at max_tokens', called, { ...withTools, max_tokens: count(called) }, calledWant, 'tool_calls', ['reasoning_content', 'content', 'tool_calls'])
await run('truncated tool call', called, { ...withTools, max_tokens: count(called) - 2 }, { ...calledWant, t: [] }, 'length', ['reasoning_content', 'content'])
await run('parallel tool calls', turn(['get_weather', paris], ['get_weather', atem('get_weather', { city: 'Lima' })]), withTools,
  { r: '', c: '', t: [['get_weather', '{"city":"Paris"}'], ['get_weather', '{"city":"Lima"}']] }, 'tool_calls', ['tool_calls'])

const args = {
  text: ' padded ', code: 'int main(void) {\n\treturn a < b && c > d;\n}\n', flag: true, off: false, none: null, n: -1.5, count: 42,
  obj: { a: [1, { b: null }], s: 'x' }, arr: ['src', 2, false], digits: '123', tricky: 'a </atem:parameter> b <|eot|> c </atem:invoke> <b>&amp;</b>', extra: [7],
}
const props = { text: 'string', code: 'string', flag: 'boolean', off: 'boolean', none: ['integer', 'null'], n: 'number', count: 'integer', obj: 'object', arr: 'array', digits: 'string', tricky: 'string' }
const runTool = { type: 'function', function: { name: 'run', parameters: { type: 'object', properties: Object.fromEntries(Object.entries(props).map(([k, type]) => [k, { type }])) } } }
await run('tool call parameter types', turn(['run', atem('run', args)]), { ...hello, tools: [runTool] }, { r: '', c: '', t: [['run', JSON.stringify(args)]] }, 'tool_calls', ['tool_calls'])

for (const n of ['10', '14']) {
  const f = JSON.parse(fx(`${n}.json`)), want = fx(`${n}.txt`)
  const i = f.messages.findIndex(m => m.tool_calls), a = f.messages[i], call = a.tool_calls[0]
  const [, to, body] = /<\|start\|>assistant to=(\w+)<\|message\|>(<atem:[\s\S]*?<\/atem:function_calls>)/.exec(want)
  const m = await run(`round trip ${n} parse`, turn(...(a.reasoning_content ? [['self', a.reasoning_content]] : []), [to, body]), { ...f, messages: f.messages.slice(0, i) },
    { r: a.reasoning_content ?? '', c: '', t: [[call.function.name, JSON.stringify(JSON.parse(call.function.arguments))]] }, 'tool_calls', [...(a.reasoning_content ? ['reasoning_content'] : []), 'tool_calls'])
  feed([MESSAGE])
  await chat({ ...f, messages: [...f.messages.slice(0, i), m, ...f.messages.slice(i + 1).map(x => x.tool_call_id === call.id ? { ...x, tool_call_id: m.tool_calls[0].id } : x)] })
  eq(last().prompt, want, `round trip ${n} render`)
  ok(`round trip ${n} render`)
}

const person = JSON.parse(fx('09.json'))
const json = s => turn(['self', 'Think.'], ['commentary', 'Working.'], ['user', s])
await run('json schema', json('{"name": "Ada", "age": 36}'), person, { r: 'Think.\n\nWorking.', c: '{"name": "Ada", "age": 36}', t: [] }, 'stop', ['reasoning_content', 'content'])
await run('json schema truncated', json('{"name": "Ada", "age": 36}'), { ...person, max_tokens: count(json('')) + 3 }, { r: 'Think.\n\nWorking.', c: '{"name": ', t: [] }, 'length', ['reasoning_content', 'content'])
for (const s of ['{"name": "Ada", "age": "old"}', '{"name": "Ada"}', 'Ada, 36']) {
  feed(json(s))
  const r = await post('/v1/chat/completions', person), j = await r.json()
  eq([r.status, j.error?.type, j.error?.message], [500, 'server_error', 'model output does not match response_format.json_schema'], `json schema mismatch ${s}`)
  eq(JSON.parse((await sse(person)).at(-1)).error?.type, 'server_error', `json schema mismatch stream ${s}`)
}
ok('json schema mismatch')

feed(turn(['', 'Hello there, world.']))
const st = await chat({ ...hello, stop: ['zzz', 'there'] })
eq([st.choices[0].message.content, st.choices[0].finish_reason], ['Hello ', 'stop'], 'stop')
ok('stop')

feed(turn(['self', 'Think.'], ['user', 'Answer.']))
const cj = await (await post('/v1/completions', { prompt: 'Hi' })).json()
eq([cj.choices?.[0].text, last().prompt], [' to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Answer.', 'Hi'], 'completions')
ok('completions')

const user = content => ({ messages: [{ role: 'user', content }] })
const errors = [
  ['not json', '{not json', null],
  ['image part', user([{ type: 'text', text: 'What is this?' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }]), 'messages'],
  ['video part', user([{ type: 'video_url', video_url: { url: 'file:///a.mp4' } }]), 'messages'],
  ['empty messages', { messages: [] }, 'messages'],
  ['role', { messages: [{ role: 'robot', content: 'x' }] }, 'messages'],
  ['tool message without a call', { messages: [...hello.messages, { role: 'tool', content: 'x' }] }, 'messages'],
  ['tool call arguments', { messages: [...hello.messages, { role: 'assistant', tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: '{' } }] }] }, 'messages'],
  ['reasoning_effort', { ...hello, reasoning_effort: 'max' }, 'reasoning_effort'],
  ['current_date', { ...hello, current_date: 'tomorrow' }, 'current_date'],
  ['tool_choice required', { ...withTools, tool_choice: 'required' }, 'tool_choice'],
  ['json_object', { ...hello, response_format: { type: 'json_object' } }, 'response_format'],
  ['json_schema without schema', { ...hello, response_format: { type: 'json_schema', json_schema: { name: 'x' } } }, 'response_format'],
  ['tools', { ...hello, tools: [{ type: 'namespace', name: 'fs', tools: [] }] }, 'tools'],
  ['max_tokens', { ...hello, max_tokens: 0 }, 'max_tokens'],
]
for (const [name, body, param] of errors) {
  const r = await post('/v1/chat/completions', body), j = await r.json()
  eq([r.status, j.error?.type, typeof j.error?.message, j.error?.param, j.error?.code], [400, 'invalid_request_error', 'string', param, null], `error ${name}`)
}
eq(/text/.test((await (await post('/v1/chat/completions', errors[1][1])).json()).error.message), true, 'image error message')
ok('errors')

srv.removeAllListeners('exit')
srv.kill()
fs.rmSync(tmp, { recursive: true, force: true })
console.log('server-test ok')
