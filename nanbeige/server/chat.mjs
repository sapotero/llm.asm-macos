import { bad, pj, text, callArgs, xmlParser } from '../../lib/server/toolcall.mjs'

export const name = 'nanbeige'
export const port = 11601
export const model = 'models/nanbeige-4.3-33b'

const SYSTEM = '你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。'
const TOOL_SYSTEM = '你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。'
const TOOLS_HEAD = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>'
const TOOLS_TAIL = '\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call><|im_end|>\n'

function renderCall(c, i, content) {
  const [name, args] = callArgs(c)
  return (i ? '\n' : content ? '\n\n' : '') + `<tool_call>\n<function=${name}>\n`
    + args.map(([k, v]) => `<parameter=${k}>\n${typeof v === 'string' ? v : pj(v)}\n</parameter>\n`).join('') + '</function>\n</tool_call>'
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

export const parser = xmlParser([166104, 166105, 166106])
