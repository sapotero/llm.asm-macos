import { readdirSync, readFileSync } from 'node:fs'
import { render } from '../server/chat.mjs'

const dir = new URL('fixtures/render/', import.meta.url)
const cases = readdirSync(dir).filter(f => f.endsWith('.json')).sort()
const failed = cases.filter(f => render(JSON.parse(readFileSync(new URL(f, dir), 'utf8')), []) !== readFileSync(new URL(f.replace('.json', '.txt'), dir), 'utf8'))
failed.forEach(f => console.log(`FAIL ${f}`))
console.log(failed.length || !cases.length ? 'render test FAIL' : `render test ok, ${cases.length} prompts equal to the chat template`)
process.exit(failed.length || !cases.length ? 1 : 0)
