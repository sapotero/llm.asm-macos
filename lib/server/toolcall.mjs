import { randomBytes } from 'node:crypto'

export const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }

export const pj = v => v === null || typeof v !== 'object' ? JSON.stringify(v)
  : Array.isArray(v) ? '[' + v.map(pj).join(', ') + ']'
    : '{' + Object.entries(v).map(([k, x]) => JSON.stringify(k) + ': ' + pj(x)).join(', ') + '}'
export const text = c => c == null ? '' : typeof c === 'string' ? c
  : Array.isArray(c) ? c.map(p => p?.type === 'text' && typeof p.text === 'string' ? p.text : bad('only text content parts are supported', 'messages')).join('')
    : bad('invalid message content', 'messages')

export function callArgs(c) {
  const f = c?.function ?? c
  if (typeof f?.name !== 'string') bad('invalid tool call', 'messages')
  let a = f.arguments ?? {}
  if (typeof a === 'string') try { a = JSON.parse(a || '{}') } catch { bad('tool call arguments are not valid JSON', 'messages') }
  if (!a || typeof a !== 'object' || Array.isArray(a)) bad('tool call arguments must be an object', 'messages')
  return [f.name, Object.entries(a)]
}

const types = s => [s?.type ?? [], ...(s?.anyOf ?? s?.oneOf ?? []).map(x => x?.type ?? [])].flat()
const PY = { True: true, False: false, None: null }
const parseJSON = s => { try { return JSON.parse(s) } catch { return Object.hasOwn(PY, s) ? PY[s] : s } }

function parseCall(body, tools) {
  const m = /<function=([^>\n]+)>([\s\S]*)/.exec(body)
  if (!m) return null
  const name = m[1].trim()
  const props = tools.find(t => t?.function?.name === name)?.function?.parameters?.properties ?? {}
  const args = [...m[2].matchAll(/<parameter=([^>\n]+)>\n?([\s\S]*?)\n?<\/parameter>(?=\s*(?:<parameter=|<\/function>|$))/g)]
    .map(([, k, v]) => [k, types(Object.hasOwn(props, k) ? props[k] : null).includes('string') ? v : parseJSON(v)])
  return { name, arguments: JSON.stringify(Object.fromEntries(args)) }
}

export const xmlParser = ([THINK_END, CALL, CALL_END], thinks = () => true) => (chat, tools, stops, onStop, b) => {
  const dc = new TextDecoder(), dr = new TextDecoder()
  const P = { stopped: false, calls: 0 }
  let mode = chat && thinks(b) ? 1 : 0, call = null, pend = '', lead = true
  const d = (k, s) => s ? { [k]: s } : {}
  const content = s => {
    if (P.stopped) return ''
    if (lead) { s = s.replace(/^\n+/, ''); lead = !s }
    if (!stops.length) return s
    pend += s
    const cut = Math.min(...stops.map(x => pend.indexOf(x)).filter(k => k >= 0))
    if (cut < Infinity) { P.stopped = true; onStop(); const r = pend.slice(0, cut); pend = ''; return r }
    let hold = 0
    for (const x of stops) for (let l = Math.min(x.length - 1, pend.length); l > hold; l--) if (pend.endsWith(x.slice(0, l))) { hold = l; break }
    const r = pend.slice(0, pend.length - hold)
    pend = pend.slice(pend.length - hold)
    return r
  }
  const flush = () => { const s = content(dc.decode()); const r = P.stopped ? s : s + pend; pend = ''; return r.trimEnd() }
  const finish = () => {
    const f = parseCall(Buffer.concat(call).toString(), tools)
    return f ? { tool_calls: [{ index: P.calls++, id: 'call_' + randomBytes(12).toString('hex'), type: 'function', function: f }] } : {}
  }
  P.tok = (id, bytes) => {
    if (P.stopped) return {}
    if (mode === 2) {
      if (id === CALL_END) { mode = 0; lead = true; return finish() }
      call.push(bytes)
      return {}
    }
    if (chat && mode === 1 && id === THINK_END) { mode = 0; return d('reasoning_content', dr.decode().trimEnd()) }
    if (chat && mode === 0 && id === CALL) { mode = 2; call = []; return d('content', flush()) }
    return mode === 1 ? d('reasoning_content', dr.decode(bytes, { stream: true })) : d('content', content(dc.decode(bytes, { stream: true })))
  }
  P.end = () => ({ ...d('reasoning_content', dr.decode()), ...d('content', flush()) })
  return P
}
