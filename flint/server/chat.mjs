import { randomBytes } from 'node:crypto'
export { loadVocab, createMatcher } from './grammar.mjs'

export const name = 'flint'
export const port = 11600
export const model = 'models/flint-v1.1'

const SPECIAL = ['<|begin_of_text|>', '<|end_of_text|>', '<|system|>', '<|developer|>', '<|user|>', '<|assistant|>', '<|observation|>']
const [THINK, THINK_END, CALL, CALL_END, KEY, KEY_END, VAL, VAL_END] = [150006, 150007, 150010, 150011, 150012, 150013, 150014, 150015]
const TOOLS_HEAD = '<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>'
const TOOLS_TAIL = '</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n'

const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }

const pj = v => v === null || typeof v !== 'object' ? JSON.stringify(v)
  : Array.isArray(v) ? '[' + v.map(pj).join(', ') + ']'
    : '{' + Object.entries(v).map(([k, x]) => JSON.stringify(k) + ': ' + pj(x)).join(', ') + '}'
const clean = s => SPECIAL.reduce((t, sp) => t.replaceAll(sp, '&lt;' + sp.slice(1, -1) + '&gt;'), s.replace(/\x00|<\/?think>/g, ''))
const text = c => c == null ? '' : typeof c === 'string' ? c
  : Array.isArray(c) ? c.map(p => p?.type === 'text' && typeof p.text === 'string' ? p.text : bad('only text content parts are supported', 'messages')).join('')
    : bad('invalid message content', 'messages')

function renderCall(c) {
  const f = c?.function
  if (typeof f?.name !== 'string') bad('invalid tool call', 'messages')
  let a = f.arguments ?? {}
  if (typeof a === 'string') try { a = JSON.parse(a || '{}') } catch { bad('tool call arguments are not valid JSON', 'messages') }
  if (!a || typeof a !== 'object' || Array.isArray(a)) bad('tool call arguments must be an object', 'messages')
  return `<tool_call>${f.name}` + Object.entries(a).map(([k, v]) => `<arg_key>${k}</arg_key><arg_value>${typeof v === 'string' ? v : pj(v)}</arg_value>`).join('') + '</tool_call>'
}

export function render(b, tools) {
  if (!Array.isArray(b.messages) || !b.messages.length) bad('messages must be a non-empty array', 'messages')
  const parts = b.messages.map(m => {
    switch (m?.role) {
      case 'system': case 'developer': case 'user': return `<|${m.role}|>` + clean(text(m.content))
      case 'tool': return '<|observation|><tool_response>' + clean(text(m.content)) + '</tool_response>'
      case 'assistant': {
        const r = m.reasoning_content ?? m.reasoning
        if (m.tool_calls != null && !Array.isArray(m.tool_calls)) bad('tool_calls must be an array', 'messages')
        return '<|assistant|>' + (r ? `<think>${text(r)}</think>` : '') + text(m.content) + (m.tool_calls ?? []).map(renderCall).join('')
      }
      default: return bad(`invalid role ${JSON.stringify(m?.role)}`, 'messages')
    }
  })
  if (tools.length) {
    const i = b.messages.findIndex(m => m.role !== 'system')
    parts.splice(i < 0 ? parts.length : i, 0, TOOLS_HEAD + tools.map(t => pj(t.function)).join('') + TOOLS_TAIL)
  }
  return parts.join('') + '<|assistant|>'
}

const types = s => [s?.type ?? [], ...(s?.anyOf ?? s?.oneOf ?? []).map(x => x?.type ?? [])].flat()
const parseJSON = s => { try { return JSON.parse(s) } catch { return s } }

export function parser(chat, tools, stops, onStop) {
  const dc = new TextDecoder(), dr = new TextDecoder()
  const P = { stopped: false, calls: 0 }
  let mode = 0, call = null, pend = ''
  const d = (k, s) => s ? { [k]: s } : {}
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
  const flush = () => { const s = content(dc.decode()); const r = P.stopped ? s : s + pend; pend = ''; return r }
  const finish = () => {
    const name = Buffer.concat(call.name).toString()
    const props = tools.find(t => t?.function?.name === name)?.function?.parameters?.properties ?? {}
    const args = call.args.map(({ k, v }) => {
      const key = Buffer.concat(k).toString(), val = Buffer.concat(v).toString()
      const ty = types(Object.hasOwn(props, key) ? props[key] : null)
      return [key, ty.includes('string') ? val : val === 'null' && ty.includes('null') ? null : parseJSON(val)]
    })
    return { index: P.calls++, id: 'call_' + randomBytes(12).toString('hex'), type: 'function', function: { name, arguments: JSON.stringify(Object.fromEntries(args)) } }
  }
  P.tok = (id, b) => {
    if (P.stopped) return {}
    if (chat && mode === 2) {
      if (id === CALL_END) { mode = 0; return { tool_calls: [finish()] } }
      if (id === KEY) call.cur = (call.args[call.args.length] = { k: [], v: [] }).k
      else if (id === VAL) call.cur = call.args.at(-1)?.v ?? null
      else if (id === KEY_END || id === VAL_END) call.cur = null
      else (call.cur ?? (call.args.length ? null : call.name))?.push(b)
      return {}
    }
    if (chat && id === THINK) { mode = 1; return {} }
    if (chat && id === THINK_END) { mode = 0; return d('reasoning_content', dr.decode()) }
    if (chat && id === CALL) { mode = 2; call = { name: [], args: [], cur: null }; return d('content', flush()) }
    return mode === 1 ? d('reasoning_content', dr.decode(b, { stream: true })) : d('content', content(dc.decode(b, { stream: true })))
  }
  P.end = () => ({ ...d('reasoning_content', dr.decode()), ...d('content', flush()) })
  return P
}
