import { spawn } from 'node:child_process'
import net from 'node:net'
import path from 'node:path'
import { render } from '../server/chat.mjs'

const root = path.resolve(import.meta.dirname, '..')
const port = await new Promise(r => { const s = net.createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)) }) })
const srv = spawn(process.execPath, [path.join(root, '../lib/server/server.mjs'), root], {
  cwd: root, stdio: ['ignore', 'inherit', 'inherit'], env: { ...process.env, PORT: String(port), CTX: '4096', SNAPS: '3' },
})
const fail = m => { console.error(`FAIL ${m}`); srv.kill(); process.exit(1) }
srv.on('exit', c => fail(`server exited with ${c}`))
const base = `http://127.0.0.1:${port}/v1`
for (let i = 0; ; i++) {
  if (await fetch(`${base}/models`).then(r => r.ok, () => false)) break
  if (i === 600) fail('server did not start')
  await new Promise(r => setTimeout(r, 100))
}
const post = async (p, body) => {
  const r = await fetch(base + p, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }), j = await r.json()
  if (r.status !== 200) fail(JSON.stringify(j))
  return j
}
const sys = n => ({ role: 'system', content: `Rule ${n}: answer in one short sentence. `.repeat(40) })
const user = content => ({ role: 'user', content })
const ask = async messages => {
  const j = await post('/chat/completions', { messages, temperature: 0, max_tokens: 6, logprobs: true, top_logprobs: 20 }), m = j.choices[0].message
  return { reply: { role: 'assistant', content: m.content, reasoning_content: m.reasoning_content }, prompt: j.usage.prompt_tokens, cached: j.usage.prompt_tokens_details.cached_tokens,
    lp: j.choices[0].logprobs.content.flatMap(t => [[t.token, t.logprob], ...t.top_logprobs.map(x => [x.token, x.logprob])]) }
}
const count = async text => (await post('/completions', { prompt: text, max_tokens: 1 })).usage.prompt_tokens
const diff = (a, b, name) => {
  if (a.lp.length !== b.lp.length || a.lp.some((x, i) => x[0] !== b.lp[i][0])) fail(`${name}: tokens differ from the cold run`)
  return Math.max(...a.lp.map((x, i) => Math.abs(x[1] - b.lp[i][1])))
}
const want = (got, n, name) => { if (got !== n) fail(`${name}: cached_tokens ${got}, want ${n}`) }

const a = [sys(1), user('What is two plus two?')], b = [sys(1), user('Name a primary colour.')], c = [sys(2), user('Hello.')]
const ra = await ask(a), rb = await ask(b)
const b2 = [...b, rb.reply, user('And another one?')], rb2 = await ask(b2)
const b3 = [...b, rb.reply, user('Name a planet.')], rb3 = await ask(b3)
const ra2 = await ask(a), rc = await ask(c), cb = await ask(b)
await ask(c)
const cb3 = await ask(b3)
const marks = render({ messages: b3 }, []).split('<|im_end|>')
const upTo = n => count(marks.slice(0, n).join('<|im_end|>') + '<|im_end|>')
const [nSys, nUser, nTurn] = [await upTo(1), await upTo(2), await upTo(3)]
const raw = { prompt: 'one two three four five six seven eight nine ten eleven twelve', max_tokens: 2, temperature: 0 }
const r1 = await post('/completions', raw), r2 = await post('/completions', raw)

want(ra.cached, 0, 'first prompt')
want(rb.cached, nSys, 'same system, other user')
want(rb2.cached, nUser, 'follow-up turn')
want(rb3.cached, nTurn, 'same history, other user')
want(ra2.cached, nSys, 'first prompt again')
want(rc.cached, 0, 'other system')
want(cb.cached, 0, 'cold run')
want(cb3.cached, 0, 'cold run of the history')
want(r2.usage.prompt_tokens_details.cached_tokens, r2.usage.prompt_tokens - 6, 'repeated prompt without messages')
if (r1.choices[0].text !== r2.choices[0].text) fail('repeated prompt without messages: text differs')
const d = Math.max(diff(rb, cb, 'same system, other user'), diff(rb3, cb3, 'same history, other user'))
if (d !== 0) fail(`largest logprob difference ${d}`)

srv.removeAllListeners('exit')
srv.kill()
console.log(`snap-test ok: ${nSys} of ${rb.prompt} and ${nTurn} of ${rb3.prompt} tokens reused, ${rb.lp.length + rb3.lp.length} logprobs against cold runs, largest difference ${d}`)
