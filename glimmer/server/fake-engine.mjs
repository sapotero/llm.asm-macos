import fs from 'node:fs'

let cancelled = false
process.on('SIGUSR1', () => { cancelled = true })

const SPECIAL = { 200007: '<|eom|>', 200022: '<|start|>', 200023: '<|message|>' }
const STOP = new Set([200001, 200008])
const tokens = () => JSON.parse(fs.readFileSync(process.env.FAKE_TOKENS, 'utf8')).flatMap(t => {
  if (typeof t === 'number') return [[t, Buffer.from(SPECIAL[t] ?? '')]]
  const b = Buffer.from(t)
  return Array.from({ length: Math.ceil(b.length / 3) }, (_, i) => [1, b.subarray(3 * i, 3 * i + 3)])
})

let buf = Buffer.alloc(0), eof = false, wake = () => {}
process.stdin.on('data', d => { buf = Buffer.concat([buf, d]); wake() })
process.stdin.on('end', () => { eof = true; wake() })
const need = async ok => { while (!ok()) { if (eof) return false; await new Promise(r => { wake = r }) } return true }
const line = async () => {
  if (!await need(() => buf.includes(10))) return null
  const i = buf.indexOf(10), s = buf.subarray(0, i).toString()
  buf = buf.subarray(i + 1)
  return s
}
const bytes = async n => {
  if (!await need(() => buf.length >= n)) return null
  const b = buf.subarray(0, n)
  buf = buf.subarray(n)
  return b
}
const out = s => process.stdout.write(s)

out('R\n')
for (;;) {
  const l = await line()
  if (l === null) process.exit(0)
  const f = l.split(' ')
  if (f[0] !== 'G') continue
  const [plen, max] = f.slice(1).map(Number)
  const prompt = await bytes(plen)
  if (!prompt) process.exit(0)
  fs.appendFileSync(process.env.FAKE_LOG, JSON.stringify({ g: l, prompt: prompt.toString() }) + '\n')
  cancelled = false
  out(`P ${plen} 0\n`)
  let gen = 0, stop = 0
  for (const [id, b] of tokens()) {
    if (cancelled) { stop = -1; break }
    if (gen >= max) break
    if (STOP.has(id)) { stop = id; break }
    out(`T ${id} ${b.length} 0\n`)
    out(b)
    gen++
    await new Promise(r => setImmediate(r))
  }
  out(`E ${stop} ${plen} 0 ${gen} 1 1\n`)
}
