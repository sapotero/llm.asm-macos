export const name = 'hymt'
export const port = 11604
export const model = 'models/hy-mt3-1.8b'
export const sampling = { temperature: 0.7, top_p: 0.8, top_k: 20 }

const BOS = '<｜hy_begin▁of▁sentence｜>'
const SYSTEM_END = '<｜hy_place▁holder▁no▁3｜>'
const USER = '<｜hy_User｜>'
const ASSISTANT = '<｜hy_Assistant｜>'
const EOS = '<｜hy_place▁holder▁no▁2｜>'

const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }

const text = c => c == null ? '' : typeof c === 'string' ? c
  : Array.isArray(c) ? c.map(p => p?.type === 'text' && typeof p.text === 'string' ? p.text : bad('only text content parts are supported', 'messages')).join('')
    : bad('invalid message content', 'messages')

export function render(b) {
  const ms = b.messages
  if (!Array.isArray(ms) || !ms.length) bad('messages must be a non-empty array', 'messages')
  const sys = ms[0]?.role === 'system'
  return BOS + (sys ? text(ms[0].content) + SYSTEM_END : '') + ms.slice(sys ? 1 : 0).map(m =>
    m?.role === 'user' ? USER + text(m.content)
      : m?.role === 'assistant' ? ASSISTANT + text(m.content) + EOS
        : bad(`invalid role ${JSON.stringify(m?.role)}`, 'messages')).join('') + ASSISTANT
}

export function parser(chat, tools, stops, onStop) {
  const dc = new TextDecoder()
  const P = { stopped: false, calls: 0 }
  let pend = ''
  const d = s => s ? { content: s } : {}
  const content = s => {
    if (P.stopped) return ''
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
  P.tok = (id, b) => d(content(dc.decode(b, { stream: true })))
  P.end = () => { const s = content(dc.decode()); const r = P.stopped ? s : s + pend; pend = ''; return d(r) }
  return P
}
