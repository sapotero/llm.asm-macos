import { readFileSync, writeFileSync } from 'node:fs'

const [indexPath, vocabPath, out] = process.argv.slice(2)
if (!out) {
  console.error('usage: node tools/tables.mjs <index.json> <vocab.json> <out>')
  process.exit(1)
}
const fail = m => { console.error(`error: ${m}`); process.exit(1) }
const { special: s, languages, suppress, blank } = JSON.parse(readFileSync(indexPath, 'utf8'))
const vocab = JSON.parse(readFileSync(vocabPath, 'utf8'))

const codes = Object.entries(languages).sort((a, b) => a[1] - b[1])
if (codes.length !== 100 || codes.some(([c, id], i) => id !== s.sot + 1 + i || !/^[a-z]{2,3}$/.test(c)))
  fail('the languages are not 100 codes with consecutive ids after sot')

const bytes = []
for (let b = 33; b <= 126; b++) bytes.push(b)
for (let b = 161; b <= 172; b++) bytes.push(b)
for (let b = 174; b <= 255; b++) bytes.push(b)
const byteOf = new Map(bytes.map(b => [b, b]))
for (let b = 0, extra = 256; b < 256; b++) if (!byteOf.has(b)) byteOf.set(extra++, b)

const toks = new Array(s.eot)
for (const [text, id] of Object.entries(vocab)) {
  if (id >= s.eot) continue
  toks[id] = Buffer.from([...text].map(ch => byteOf.get(ch.codePointAt(0)) ?? fail(`token ${id} has a character outside the byte alphabet`)))
  if (toks[id].length > 255) fail(`token ${id} is longer than 255 bytes`)
}
if (toks.includes(undefined)) fail(`vocab.json does not hold every id below ${s.eot}`)

const u32 = a => Buffer.from(Uint32Array.from(a).buffer)
const offs = [0]
for (const t of toks) offs.push(offs.at(-1) + t.length)
writeFileSync(out, Buffer.concat([
  u32([s.sot, s.eot, s.transcribe, s.no_timestamps, s.sot + 1, suppress.length, blank.length, 0]),
  ...codes.map(([c]) => Buffer.from(c.padEnd(4, '\0'))),
  u32(suppress), u32(blank), u32(offs), ...toks,
]))
