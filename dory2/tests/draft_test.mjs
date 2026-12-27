import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { render, model } from '../server/chat.mjs'

const TOL = 2e-3
const chat = content => render({ messages: [{ role: 'user', content }], enable_thinking: false }, [])
const code = readFileSync(new URL('../server/chat.mjs', import.meta.url), 'utf8').split('\n').slice(0, 24).join('\n')
const prompts = {
  repetitive: chat(`Repeat this file exactly, with no commentary and no code fence:\n\n${code}`),
  renamed: chat(`Repeat this file with v renamed to value, with no commentary and no code fence:\n\n${code.split('\n').slice(16).join('\n')}`),
  plain: chat('Describe a walk along a rocky coast at dawn in one paragraph.')
}
const cases = Object.keys(prompts).map(p => [p, 0, 1])

function engine(env) {
  const e = spawn('build/asm-llm', ['--serve-stdio', '-m', process.env.MODEL ?? model, '-c', '4096'], { env: { ...process.env, ...env }, stdio: ['pipe', 'pipe', 'pipe'] })
  let buf = Buffer.alloc(0), want = null, cur = null, log = '', ready
  const started = new Promise(r => { ready = r })
  e.stderr.on('data', d => { log += d })
  e.stdout.on('data', d => {
    buf = Buffer.concat([buf, d])
    for (;;) {
      if (want !== null) {
        if (buf.length < want) break
        buf = buf.subarray(want)
        want = null
        continue
      }
      const i = buf.indexOf(10)
      if (i < 0) break
      const f = buf.subarray(0, i).toString().split(' ')
      buf = buf.subarray(i + 1)
      if (f[0] === 'R') ready()
      else if (f[0] === 'T') cur.toks.push({ id: +f[1], lp: +f[3], alts: [] }), want = +f[2]
      else if (f[0] === 'A') cur.toks.at(-1).alts.push({ id: +f[1], lp: +f[3] }), want = +f[2]
      else if (f[0] === 'E') cur.done({ toks: cur.toks, ms: +f[6] })
      else if (f[0] === 'X') cur.fail(new Error(f.join(' ')))
    }
  })
  const run = (prompt, temp, seed) => new Promise((done, fail) => {
    cur = { toks: [], done, fail }
    const b = Buffer.from(prompt)
    e.stdin.write(`G ${b.length} 96 ${temp} 0.95 20 ${seed} 0 0 20 0\n`)
    e.stdin.write(b)
  })
  const stop = () => new Promise(r => { e.on('exit', () => r(log)); e.stdin.end() })
  return { started, run, stop }
}

async function all(env) {
  const e = engine(env), out = []
  await e.started
  for (const [p, temp, seed] of cases) out.push(await e.run(prompts[p], temp, seed))
  return { out, log: await e.stop() }
}

const off = await all({ DRAFT: '0' }), on = await all({})
const drafts = on.log.split('\n').filter(l => l.includes('drafts:'))
let bad = off.log.includes('drafts:') || !drafts.length
cases.forEach(([p, temp], c) => {
  const a = off.out[c].toks, b = on.out[c].toks
  let i = 0
  while (i < a.length && i < b.length && a[i].id === b[i].id) i++
  const speed = r => (r.toks.length * 1000 / r.ms).toFixed(1)
  const head = `${p} temp ${temp}: ${a.length} and ${b.length} tokens, ${speed(off.out[c])} and ${speed(on.out[c])} tok/s`
  if (i === a.length && i === b.length) return console.log(`${head}, equal`)
  const lp = (t, id) => t?.alts.find(x => x.id === id)?.lp
  const picks = [a[i]?.id, b[i]?.id].map(id => `${id} at ${lp(a[i], id)?.toFixed(5)} without drafts and ${lp(b[i], id)?.toFixed(5)} with`)
  const pr = (t, id) => Math.exp(lp(t, id) ?? -Infinity)
  const ids = [a[i], b[i]].flatMap(t => t?.alts.map(x => x.id) ?? [])
  const fp = ids.length === 40 && ids.every(id => Math.abs(pr(a[i], id) - pr(b[i], id)) < TOL)
  console.log(`${head}, differ at token ${i}: ${picks.join('; ')}${fp ? `; every candidate probability within ${TOL}` : ''}`)
  bad ||= !fp
})
console.log(drafts.join('\n'))
console.log(bad ? 'draft test FAIL' : 'draft test ok')
process.exit(bad ? 1 : 0)
