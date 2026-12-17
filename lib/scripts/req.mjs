import { readFileSync } from 'node:fs'
const t0 = performance.now()
const out = o => console.log(JSON.stringify(o))
try {
  const r = await fetch(process.env.U, { method: 'POST', headers: { 'content-type': 'application/json', ...(process.env.K ? { authorization: 'Bearer ' + process.env.K } : {}) }, body: readFileSync(process.env.F) })
  if (!r.ok) { out({ error: `${r.status} ${(await r.text()).slice(0, 300)}` }); process.exit(0) }
  let buf = '', first = 0, usage = null, chunks = 0, content = '', reasoning = '', tools = [], finish = null
  const dec = new TextDecoder()
  for await (const b of r.body) {
    buf += dec.decode(b, { stream: true }).replace(/\r/g, '')
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const ev = buf.slice(0, i)
      buf = buf.slice(i + 2)
      for (const line of ev.split('\n')) {
        const d = line.startsWith('data:') ? line.slice(5).trim() : ''
        if (!d || d === '[DONE]') continue
        const o = JSON.parse(d)
        if (o.usage) usage = o.usage
        if (o.error) out({ error: JSON.stringify(o.error).slice(0, 300) })
        for (const c of o.choices ?? []) {
          const x = c.delta ?? {}, rs = x.reasoning_content ?? x.reasoning ?? ''
          if (x.content || rs || x.tool_calls?.length) { chunks++; first ||= performance.now() }
          content += x.content ?? ''
          reasoning += rs
          for (const tc of x.tool_calls ?? []) if (tc.function?.name) tools.push(tc.function.name)
          finish = c.finish_reason ?? finish
        }
      }
    }
  }
  const end = performance.now(), n = usage?.completion_tokens ?? chunks
  out({ ttft: first - t0, total: end - t0, tps: first && n > 1 ? (n - 1) / ((end - first) / 1e3) : 0, prompt: usage?.prompt_tokens, gen: n, usage: !!usage, cached: usage?.prompt_tokens_details?.cached_tokens ?? 0, chunks, content: content.length, reasoning: reasoning.length, tools, finish, head: (reasoning + '|' + content).slice(0, 80) })
} catch (e) { out({ error: String(e.cause ?? e) }) }
