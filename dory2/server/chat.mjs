import { bad, pj, text, callArgs, xmlParser } from '../../lib/server/toolcall.mjs'

export const name = 'dory2'
export const port = 11606
export const model = 'models/dory2.0-4b'
export const sampling = { temperature: 1, top_p: 0.95, top_k: 0 }

const [THINK_END, CALL, CALL_END] = [13, 14, 15]
const TOOLS_HEAD = '# Tools\n\nYou have access to the following functions:\n\n<tools>'
const TOOLS_TAIL = '\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>'

const opt = (b, k, def) => b[k] ?? b.chat_template_kwargs?.[k] ?? def
const isObj = x => x !== null && typeof x === 'object' && !Array.isArray(x)
const quote = (s, q = s.includes("'") && !s.includes('"') ? '"' : "'") =>
  q + s.replaceAll('\\', '\\\\').replaceAll(q, '\\' + q).replaceAll('\n', '\\n').replaceAll('\r', '\\r').replaceAll('\t', '\\t') + q
const repr = v => typeof v === 'string' ? quote(v) : Array.isArray(v) ? '[' + v.map(repr).join(', ') + ']'
  : isObj(v) ? '{' + Object.entries(v).map(([k, x]) => quote(k) + ': ' + repr(x)).join(', ') + '}'
    : v === null ? 'None' : v === true ? 'True' : v === false ? 'False' : String(v)
const str = v => typeof v === 'string' ? v : repr(v)
const val = v => v !== null && typeof v === 'object' ? pj(v) : str(v)
const extra = (o, skip) => isObj(o) ? Object.entries(o).filter(([k]) => !skip.includes(k)).map(([k, v]) => `\n<${k}>${val(v)}</${k}>`).join('') : ''

function renderTool({ function: f }) {
  const p = f.parameters
  let s = `\n<function>\n<name>${f.name}</name>`
  if ('description' in f) s += `\n<description>${str(f.description).trim()}</description>`
  s += '\n<parameters>'
  if (isObj(p) && isObj(p.properties)) for (const [k, q] of Object.entries(p.properties)) {
    const d = isObj(q) ? q : {}
    s += `\n<parameter>\n<name>${k}</name>`
    if ('type' in d) s += `\n<type>${str(d.type)}</type>`
    if ('description' in d) s += `\n<description>${str(d.description).trim()}</description>`
    if ('enum' in d) s += `\n<enum>${pj(d.enum)}</enum>`
    s += extra(d, ['name', 'type', 'description', 'enum']) + '\n</parameter>'
  }
  s += extra(p, ['type', 'properties', 'required'])
  if (isObj(p) && 'required' in p) s += `\n<required>${pj(p.required)}</required>`
  return s + '\n</parameters>' + extra(f, ['type', 'name', 'description', 'parameters']) + '\n</function>'
}

function renderCall(c) {
  const [name, args] = callArgs(c)
  return `<tool_call>\n<function=${name}>\n` + args.map(([k, v]) => `<parameter=${k}>\n${val(v)}\n</parameter>\n`).join('') + '</function>\n</tool_call>\n'
}

export function render(b, tools) {
  const ms = b.messages
  if (!Array.isArray(ms) || !ms.length) bad('messages must be a non-empty array', 'messages')
  const first = ms[0]?.role === 'system', sys = first ? text(ms[0].content) : ''
  const rest = ms.slice(first ? 1 : 0), lastUser = rest.findLastIndex(m => m?.role === 'user')
  const trunc = opt(b, 'truncate_history_thinking', true)
  let out = `<|im_start|>system\n${sys}` + (tools.length ? (sys ? '\n\n' : '') + TOOLS_HEAD + tools.map(renderTool).join('') + TOOLS_TAIL : '') + '<|im_end|>\n'
  rest.forEach((m, i) => {
    switch (m?.role) {
      case 'system': case 'user':
        out += `<|im_start|>${m.role}\n${text(m.content)}${m.role === 'user' && i === lastUser && opt(b, 'medium_effort', false) ? '\n\n{reasoning effort: efficient}' : ''}<|im_end|>\n`
        break
      case 'tool':
        out += (i && rest[i - 1]?.role !== 'tool' ? '<|im_start|>user\n' : '') + `<tool_response>\n${text(m.content)}\n</tool_response>\n` + (rest[i + 1]?.role !== 'tool' ? '<|im_end|>\n' : '')
        break
      case 'assistant': {
        const r = m.reasoning_content ?? m.reasoning, body = text(m.content), old = trunc && i < lastUser
        if (m.tool_calls != null && !Array.isArray(m.tool_calls)) bad('tool_calls must be an array', 'messages')
        let c = typeof r === 'string' && r.trim() ? `<think>\n${r}</think>${body}` : body.includes('<think>') || body.includes('</think>') ? body : '<think></think>' + body
        if (m.tool_calls?.length) {
          c = !old ? c.trim() : '<think></think>' + (c.includes('</think>') ? c.split('</think>').at(-1) : c.split('<think>')[0])
          out += `<|im_start|>assistant\n${c}\n${m.tool_calls.map(renderCall).join('')}<|im_end|>\n`
        } else {
          if (old && c.includes('<think>') && c.includes('</think>')) c = '<think></think>' + c.split('</think>').at(-1)
          out += `<|im_start|>assistant\n${c.trim()}<|im_end|>\n`
        }
        break
      }
      default: bad(`invalid role ${JSON.stringify(m?.role)}`, 'messages')
    }
  })
  return out + (opt(b, 'enable_thinking', true) ? '<|im_start|>assistant\n<think>\n' : '<|im_start|>assistant\n<think></think>')
}

export const parser = xmlParser([THINK_END, CALL, CALL_END], b => opt(b, 'enable_thinking', true))
