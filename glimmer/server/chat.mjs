import { randomBytes } from 'node:crypto'

export const name = 'glimmer'
export const port = 11605
export const model = 'models/muse-glimmer-1.5-30b'
export const sampling = { temperature: 1, top_p: 0.95, top_k: 64 }
export const formats = ['json_schema']

const [EOM, START, MESSAGE] = [200007, 200022, 200023]
const EFFORT = { low: 8, medium: 32, high: 256, xhigh: 512 }
const TEXT_PARTS = ['text', 'input_text', 'output_text']
const TOOLS_HEAD = 'In this environment you have access to a set of tools you can use to answer the user\'s question.\n\n'
  + 'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
  + '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n'
  + 'String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n'
  + 'Here are the functions available in JSONSchema format:\n// Tool metadata\n{"name": "", "description": ""}\n// Function schemas'
const TOOLS_TAIL = '\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n'
  + '(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n'
  + 'to=example_tool_name_1.example_function_name_1\n\n'
  + '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
  + '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
  + '</atem:invoke>\n</atem:function_calls>\n\n'
  + 'to=example_tool_name_2.example_function_name_2\n\n'
  + '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
  + '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
  + '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
  + '</atem:invoke>\n</atem:function_calls>\n\n'
  + 'Tool Use Constraints:\n'
  + 'You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.'

const bad = (message, param = null) => { throw Object.assign(new Error(message), { status: 400, param }) }
const isObj = x => x !== null && typeof x === 'object' && !Array.isArray(x)

const pj = v => v === null || typeof v !== 'object' ? JSON.stringify(v)
  : Array.isArray(v) ? '[' + v.map(pj).join(', ') + ']'
    : '{' + Object.entries(v).map(([k, x]) => JSON.stringify(k) + ': ' + pj(x)).join(', ') + '}'
const esc = s => String(s).replaceAll('<|', '< |').replaceAll('<image>', '< image>').replaceAll('<video>', '< video>')
const head = s => esc(s).replace(/[\r\n]/g, ' ')
const attr = s => head(s).replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll("'", '&#39;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
const unattr = s => s.replaceAll('&quot;', '"').replaceAll('&#39;', "'").replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&')
const text = c => c == null ? '' : typeof c === 'string' ? esc(c)
  : Array.isArray(c) ? c.map(p => TEXT_PARTS.includes(p?.type) && typeof p.text === 'string' ? esc(p.text) : bad(`only text content parts are supported, got ${JSON.stringify(p?.type)}`, 'messages')).join('')
    : bad('invalid message content', 'messages')

function fnLine(f) {
  const p = f.parameters ?? {}
  if (!isObj(p)) bad(`invalid parameters for tool ${f.name}`, 'tools')
  const s = !Object.keys(p).length ? '{"type": "object", "properties": {}, "additionalProperties": false}'
    : 'additionalProperties' in p ? pj(p) : pj(p).slice(0, -1) + ', "additionalProperties": false}'
  return `\n{"name": ${esc(pj(f.name))}, "description": ${esc(pj(f.description || ''))}, "parameters": ${esc(s)}}`
}

function renderCall(c) {
  const f = c?.function
  if (typeof f?.name !== 'string') bad('invalid tool call', 'messages')
  let a = f.arguments ?? {}
  if (typeof a === 'string') try { a = JSON.parse(a || '{}') } catch { bad('tool call arguments are not valid JSON', 'messages') }
  if (!isObj(a)) bad('tool call arguments must be an object', 'messages')
  return `<|start|>assistant to=${head(f.name)}<|message|><atem:function_calls>\n<atem:invoke name="${attr(f.name)}">\n`
    + Object.entries(a).map(([k, v]) => `<atem:parameter name="${attr(k)}">${esc(v !== null && typeof v === 'object' ? pj(v) : v)}</atem:parameter>\n`).join('')
    + '</atem:invoke>\n</atem:function_calls>'
}

export function render(b, tools) {
  const ms = b.messages
  if (!Array.isArray(ms) || !ms.length) bad('messages must be a non-empty array', 'messages')
  const effort = b.reasoning_effort || 'xhigh'
  if (typeof effort !== 'string' || !Object.hasOwn(EFFORT, effort)) bad('reasoning_effort must be one of low, medium, high, xhigh', 'reasoning_effort')
  const date = b.current_date ?? new Date().toLocaleDateString('sv')
  if (!/^\d{4}-\d\d-\d\d$/.test(date)) bad('current_date must be YYYY-MM-DD', 'current_date')
  const rf = b.response_format
  if (rf?.type === 'json_schema' && !isObj(rf.json_schema?.schema)) bad('json_schema.schema is required', 'response_format')
  const first = ['system', 'developer'].includes(ms[0]?.role)
  const ins = first ? text(ms[0].content).replaceAll('Reasoning effort', 'Reasoning strength').replaceAll('Reasoning Effort', 'Reasoning Strength')
    .replaceAll('reasoning effort', 'reasoning strength').replaceAll('REASONING EFFORT', 'REASONING STRENGTH') : ''
  const sys = ['You are an open source large language model trained by Meta Superintelligence Labs', 'Knowledge cutoff: 2026-02-28.', `Current date: ${date}.`]
  if (ins) sys.push(ins)
  if (tools.length) sys.push(TOOLS_HEAD + tools.map(t => fnLine(t.function)).join('') + TOOLS_TAIL)
  if (rf?.type === 'json_schema') sys.push("In your final response to the user's latest message the output must adhere to the following json schema: " + esc(pj(rf.json_schema.schema)))
  if (!ins.toLowerCase().includes('reasoning strength:')) sys.push(`Reasoning strength: ${EFFORT[effort]}.`)
  sys.push('Use the appropriate recipient for each message:\n\n'
    + '- "self": private reasoning and tool planning.\n'
    + '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
    + (tools.length ? '- "tool" or "[tool name]": the name of the tool to call.\n' : '')
    + '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n'
    + '\n# Valid recipients: "self", "commentary", ' + (tools.length ? `"${head(`[func_name] (e.g., ${tools[0].function.name})`)}", ` : '') + '"user".')
  const rest = ms.slice(first ? 1 : 0)
  return `<|begin_of_text|><|start|>system<|message|>${sys.join('\n\n')}<|eot|>` + rest.map((m, i) => {
    switch (m?.role) {
      case 'system': case 'developer': case 'user': return `<|start|>${m.role}<|message|>${text(m.content)}<|eot|>`
      case 'tool': {
        const id = m.tool_call_id
        const n = m.name || ms.flatMap(x => x?.tool_calls ?? []).findLast(c => id != null && c?.id === id)?.function?.name || id
        if (typeof n !== 'string' || !n) bad('tool message has no name and no matching tool_call_id', 'messages')
        return `<|start|>tool ${head(n)}<|message|><tool_output name="${attr(n)}">\n${text(m.content)}\n</tool_output><|eot|>`
      }
      case 'assistant': {
        const r = m.reasoning_content || m.reasoning, body = text(m.content)
        if (m.tool_calls != null && !Array.isArray(m.tool_calls)) bad('tool_calls must be an array', 'messages')
        const calls = m.tool_calls ?? [], end = rest[i + 1]?.role === 'assistant' ? '<|eom|>' : '<|eot|>'
        return (r ? `<|start|>assistant to=self<|message|>${text(r)}<|eom|>` : '')
          + (calls.length ? (body ? `<|start|>assistant to=commentary<|message|>${body}<|eom|>` : '') + calls.map((c, k) => renderCall(c) + (k === calls.length - 1 ? end : '<|eom|>')).join('')
            : body || !r ? `<|start|>assistant to=user<|message|>${body}<|eot|>` : '')
      }
      default: return bad(`invalid role ${JSON.stringify(m?.role)}`, 'messages')
    }
  }).join('') + '<|start|>assistant'
}

const types = s => [s?.type ?? [], ...(s?.anyOf ?? s?.oneOf ?? []).map(x => x?.type ?? [])].flat()
const parseJSON = s => { try { return JSON.parse(s) } catch { return s } }
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)

function valid(s, v) {
  if (!isObj(s)) return true
  if (Array.isArray(s.anyOf) && !s.anyOf.some(x => valid(x, v))) return false
  if ('const' in s && !same(s.const, v)) return false
  if (Array.isArray(s.enum) && !s.enum.some(x => same(x, v))) return false
  const t = v === null ? 'null' : Array.isArray(v) ? 'array' : Number.isInteger(v) ? 'integer' : typeof v
  if ('type' in s && ![].concat(s.type).some(x => x === t || (x === 'number' && t === 'integer'))) return false
  if (t === 'array') return v.every(x => valid(s.items, x))
  if (t !== 'object') return true
  const props = isObj(s.properties) ? s.properties : {}
  return (Array.isArray(s.required) ? s.required : []).every(k => Object.hasOwn(v, k))
    && Object.entries(v).every(([k, x]) => Object.hasOwn(props, k) ? valid(props[k], x) : s.additionalProperties !== false)
}

function parseCall(body, to, tools) {
  const name = unattr(/<atem:invoke name="([^"]*)">/.exec(body)?.[1] ?? to)
  const props = tools.find(t => t?.function?.name === name)?.function?.parameters?.properties ?? {}
  const args = [...body.matchAll(/<atem:parameter name="([^"]*)">([\s\S]*?)<\/atem:parameter>(?=\s*(?:<atem:parameter name="|<\/atem:invoke>|$))/g)].map(([, k, v]) => {
    const key = unattr(k), ty = types(Object.hasOwn(props, key) ? props[key] : null)
    return [key, ty.includes('string') ? v : v === 'null' && ty.includes('null') ? null : parseJSON(v)]
  })
  return { name, arguments: JSON.stringify(Object.fromEntries(args)) }
}

export function parser(chat, tools, stops, onStop, b) {
  const schema = chat && b?.response_format?.type === 'json_schema' ? b.response_format.json_schema.schema : null
  const dec = new TextDecoder()
  const P = { stopped: false, calls: 0 }
  const seen = {}
  let mode = chat ? 'head' : 'content', to = '', buf = [], pend = '', sep = '', json = ''
  const d = (k, s) => s ? { [k]: s } : {}
  const content = s => {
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
  const emit = s => {
    if (!s) return {}
    s = sep + s
    sep = ''
    seen[mode] = true
    if (mode !== 'content') return { reasoning_content: s }
    s = content(s)
    json += s
    return d('content', s)
  }
  const close = stopped => {
    if (mode === 'head') return {}
    if (mode !== 'call') return emit(dec.decode())
    const body = Buffer.concat(buf).toString()
    if (!stopped && !/<\/atem:invoke>\s*(?:<\/atem:function_calls>\s*)?$/.test(body)) return {}
    return { tool_calls: [{ index: P.calls++, id: 'call_' + randomBytes(12).toString('hex'), type: 'function', function: parseCall(body, to, tools) }] }
  }
  P.tok = (id, bytes) => {
    if (P.stopped) return {}
    if (!chat) return emit(dec.decode(bytes, { stream: true }))
    if (id === EOM || id === START) { const r = close(true); mode = 'head'; buf = []; return r }
    if (mode === 'head' && id === MESSAGE) {
      to = /to=(\S+)/.exec(Buffer.concat(buf).toString())?.[1] ?? 'user'
      mode = to === 'self' || (schema && to === 'commentary') ? 'reasoning_content' : to === 'user' || to === 'commentary' ? 'content' : 'call'
      buf = []
      sep = seen[mode] ? '\n\n' : ''
      return {}
    }
    if (mode === 'head' || mode === 'call') { buf.push(bytes); return {} }
    return emit(dec.decode(bytes, { stream: true }))
  }
  P.end = e => {
    const r = P.stopped ? {} : chat ? close(e.stop > 0) : emit(dec.decode())
    const c = (r.content ?? '') + pend
    json += pend
    pend = ''
    if (schema && e.stop > 0 && !P.calls && !P.stopped) {
      const v = parseJSON(json)
      if (v === json || !valid(schema, v)) throw new Error('model output does not match response_format.json_schema')
    }
    return { ...r, ...d('content', c) }
  }
  return P
}
