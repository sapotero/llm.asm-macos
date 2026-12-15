import { randomBytes } from 'node:crypto'

export const name = 'nanbeige'
export const port = 11601
export const model = 'models/nanbeige-4.3-33b'

const [THINK_END, CALL, CALL_END] = [166104, 166105, 166106]
const SYSTEM = '你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。'
const TOOL_SYSTEM = '你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。'
const TOOLS_HEAD = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>'
const TOOLS_TAIL = '\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call><|im_end|>\n'

const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }

const pj = v => v === null || typeof v !== 'object' ? JSON.stringify(v)
  : Array.isArray(v) ? '[' + v.map(pj).join(', ') + ']'
    : '{' + Object.entries(v).map(([k, x]) => JSON.stringify(k) + ': ' + pj(x)).join(', ') + '}'
const text = c => c == null ? '' : typeof c === 'string' ? c
  : Array.isArray(c) ? c.map(p => p?.type === 'text' && typeof p.text === 'string' ? p.text : bad('only text content parts are supported', 'messages')).join('')
    : bad('invalid message content', 'messages')

function renderCall(c, i, content) {
  const f = c?.function ?? c
  if (typeof f?.name !== 'string') bad('invalid tool call', 'messages')
  let a = f.arguments ?? {}
  if (typeof a === 'string') try { a = JSON.parse(a || '{}') } catch { bad('tool call arguments are not valid JSON', 'messages') }
  if (!a || typeof a !== 'object' || Array.isArray(a)) bad('tool call arguments must be an object', 'messages')
  return (i ? '\n' : content ? '\n\n' : '') + `<tool_call>\n<function=${f.name}>\n`
    + Object.entries(a).map(([k, v]) => `<parameter=${k}>\n${typeof v === 'string' ? v : pj(v)}\n</parameter>\n`).join('') + '</function>\n</tool_call>'
}

export function render(b, tools) {
  const ms = b.messages
  if (!Array.isArray(ms) || !ms.length) bad('messages must be a non-empty array', 'messages')
  const sys = ms[0]?.role === 'system' ? text(ms[0].content) : null
  let out = tools.length ? `<|im_start|>system\n${sys != null ? sys + '\n\n' : TOOL_SYSTEM}${TOOLS_HEAD}${tools.map(t => '\n' + pj(t)).join('')}${TOOLS_TAIL}`
    : `<|im_start|>system\n${sys ?? SYSTEM}<|im_end|>\n`
  ms.forEach((m, i) => {
    switch (m?.role) {
      case 'system': if (i) bad('system message must be at the beginning', 'messages'); break
      case 'user': out += `<|im_start|>user\n${text(m.content)}<|im_end|>\n`; break
      case 'tool':
        if (ms[i - 1]?.role !== 'tool') out += '<|im_start|>user'
        out += `\n<tool_response>\n${text(m.content)}\n</tool_response>`
        if (ms[i + 1]?.role !== 'tool') out += '<|im_end|>\n'
        break
      case 'assistant': {
        let c = text(m.content), r = m.reasoning_content ?? m.reasoning
        if (typeof r !== 'string' && c.includes('</think>')) {
          r = c.split('</think>')[0].split('<think>').at(-1)
          c = c.split('</think>').at(-1)
        }
        c = c.trim()
        if (m.tool_calls != null && !Array.isArray(m.tool_calls)) bad('tool_calls must be an array', 'messages')
        out += `<|im_start|>assistant\n<think>\n${(typeof r === 'string' ? r : '').trim()}\n</think>\n\n${c}`
          + (m.tool_calls ?? []).map((t, k) => renderCall(t, k, c)).join('') + '<|im_end|>\n'
        break
      }
      default: bad(`invalid role ${JSON.stringify(m?.role)}`, 'messages')
    }
  })
  return out + '<|im_start|>assistant\n<think>\n'
}

const types = s => [s?.type ?? [], ...(s?.anyOf ?? s?.oneOf ?? []).map(x => x?.type ?? [])].flat()
const parseJSON = s => { try { return JSON.parse(s) } catch { return s } }

function parseCall(body, tools) {
  const m = /<function=([^>\n]+)>([\s\S]*?)(?:<\/function>|$)/.exec(body)
  if (!m) return null
  const name = m[1].trim()
  const props = tools.find(t => t?.function?.name === name)?.function?.parameters?.properties ?? {}
  const args = [...m[2].matchAll(/<parameter=([^>\n]+)>\n?([\s\S]*?)\n?<\/parameter>/g)].map(([, k, v]) => {
    const ty = types(Object.hasOwn(props, k) ? props[k] : null)
    return [k, ty.includes('string') ? v : v === 'null' && ty.includes('null') ? null : parseJSON(v)]
  })
  return { name, arguments: JSON.stringify(Object.fromEntries(args)) }
}

export function parser(chat, tools, stops, onStop) {
  const dc = new TextDecoder(), dr = new TextDecoder()
  const P = { stopped: false, calls: 0 }
  let mode = chat ? 1 : 0, call = null, pend = '', lead = true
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
  P.tok = (id, b) => {
    if (P.stopped) return {}
    if (mode === 2) {
      if (id === CALL_END) { mode = 0; return finish() }
      call.push(b)
      return {}
    }
    if (chat && mode === 1 && id === THINK_END) { mode = 0; return d('reasoning_content', dr.decode().trimEnd()) }
    if (chat && mode === 0 && id === CALL) { mode = 2; call = []; return d('content', flush()) }
    return mode === 1 ? d('reasoning_content', dr.decode(b, { stream: true })) : d('content', content(dc.decode(b, { stream: true })))
  }
  P.end = () => ({ ...d('reasoning_content', dr.decode()), ...d('content', flush()) })
  return P
}
