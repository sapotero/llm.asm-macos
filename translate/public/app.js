const $ = id => document.getElementById(id)
const panes = ['a', 'b']
const other = p => p === 'a' ? 'b' : 'a'
const msgs = new Map()
const notes = {}
let cfg = { a: 'es', b: 'en' }
const hints = {
  es: 'Escribe un mensaje', en: 'Type a message', ru: 'Напишите сообщение', de: 'Nachricht schreiben', fr: 'Écrivez un message', pt: 'Escreva uma mensagem',
  it: 'Scrivi un messaggio', zh: '输入消息', ja: 'メッセージを入力', ko: '메시지 입력', tr: 'Mesaj yazın', uk: 'Напишіть повідомлення',
}

const note = (key, text) => {
  notes[key] = text
  const all = Object.values(notes).filter(Boolean).join(' ')
  $('notice').textContent = all
  $('notice').hidden = !all
}
const post = async (p, body) => {
  const r = await fetch(p, { method: 'POST', body })
  if (!r.ok) throw new Error((await r.json()).error)
}
const send = (p, o) => post(p, JSON.stringify(o)).then(() => note('send', ''), e => note('send', `Could not send: ${e.message}.`))

const el = (tag, cls, parent) => {
  const e = document.createElement(tag)
  e.className = cls
  parent.append(e)
  return e
}
const make = list => {
  const row = el('div', 'row', list), bubble = el('div', 'bubble', row), text = el('div', 'text', bubble), dots = el('div', 'dots', bubble)
  dots.setAttribute('aria-hidden', 'true')
  for (let i = 0; i < 3; i++) el('i', '', dots)
  return { row, text, err: el('div', 'err', row) }
}
const draw = m => {
  m.rows ??= Object.fromEntries(panes.map(p => [p, make($('list-' + p))]))
  $('clear').hidden = false
  for (const p of panes) {
    const r = m.rows[p], own = p === m.pane, text = own ? m.text : m.tr
    r.row.className = `row${own ? ' own' : ''}${!m.error && own && !m.final ? ' pending' : ''}${!m.error && !text ? ' waiting' : ''}`
    r.row.hidden = !!m.error && !text
    r.text.textContent = text
    r.err.textContent = own && m.error ? m.error : ''
    r.row.parentNode.scrollTop = r.row.parentNode.scrollHeight
  }
}
const upd = (id, patch) => {
  const m = msgs.get(id) ?? { text: '', tr: '' }
  msgs.set(id, Object.assign(m, patch))
  draw(m)
}

const es = new EventSource('api/events')
const on = (ev, fn) => es.addEventListener(ev, e => fn(JSON.parse(e.data)))
es.onopen = () => note('link', '')
on('config', c => {
  cfg = c
  for (const p of panes) {
    const s = $('lang-' + p)
    if (!s.options.length) for (const l of c.languages) s.add(new Option(l.name, l.code))
    s.value = c[p]
    $('draft-' + p).placeholder = hints[c[p]] ?? ' '
    $('list-' + p).lang = c[p]
  }
})
on('status', s => {
  note('speech', s.speech ? '' : 'The speech model server is not answering, so speech is not transcribed. Typed messages still work.')
  note('translation', s.translation ? '' : 'The translation model server is not answering, so messages are not translated.')
})
on('partial', e => upd(e.id, { pane: e.pane, text: e.text, lang: e.language }))
on('final', e => { note('error', ''); upd(e.id, { pane: e.pane, text: e.text, lang: e.language, typed: e.typed, final: true, to: cfg[other(e.pane)] }) })
on('translation', e => { const m = msgs.get(e.id); if (m) upd(e.id, { tr: m.tr + e.delta }) })
on('translation_done', e => { if (msgs.has(e.id)) upd(e.id, { tr: e.text, done: true }) })
on('discard', e => { for (const r of Object.values(msgs.get(e.id)?.rows ?? {})) r.row.remove(); msgs.delete(e.id) })
es.addEventListener('error', e => {
  if (e.data === undefined) return note('link', 'Lost the connection to the app server. Check that "make translate" is still running; reconnecting.')
  const { id, message } = JSON.parse(e.data)
  msgs.has(id) ? upd(id, { error: message }) : note('error', `${message}.`)
})

for (const p of panes) {
  $('lang-' + p).addEventListener('change', () => send('api/config', { a: $('lang-a').value, b: $('lang-b').value }))
  $('form-' + p).addEventListener('submit', e => {
    e.preventDefault()
    const text = $('draft-' + p).value.trim()
    if (!text) return
    $('draft-' + p).value = ''
    send('api/text', { pane: p, text })
  })
}
$('clear').addEventListener('click', () => {
  msgs.clear()
  for (const p of panes) $('list-' + p).replaceChildren()
  $('clear').hidden = true
})

let mic = null, queue = Promise.resolve()
const audio = (q, body) => { queue = queue.then(() => post('api/audio' + q, body)).catch(() => {}) }
const start = async () => {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } })
  const ctx = new AudioContext()
  mic = { stream, ctx }
  await ctx.audioWorklet.addModule('worklet.js')
  const node = new AudioWorkletNode(ctx, 'pcm16k', { numberOfOutputs: 0 })
  node.port.onmessage = e => audio('', e.data)
  ctx.createMediaStreamSource(stream).connect(node)
  await ctx.resume()
}
const stop = () => {
  for (const t of mic.stream.getTracks()) t.stop()
  mic.ctx.close()
  mic = null
  audio('?end=1', '')
}
$('mic').addEventListener('click', async () => {
  $('mic').disabled = true
  try {
    mic ? stop() : await start()
    note('mic', '')
  } catch (e) {
    if (mic) stop()
    note('mic', e.name === 'NotAllowedError' ? 'Microphone access was denied. Allow the microphone for this page in the browser settings, or type instead.'
      : !navigator.mediaDevices ? 'This browser gives no microphone access to this page. Open it on http://127.0.0.1 or http://localhost, or type instead.'
      : `Microphone unavailable: ${e.message}. You can type instead.`)
  }
  $('mic').disabled = false
  $('mic').setAttribute('aria-pressed', String(!!mic))
  $('mic').setAttribute('aria-label', mic ? 'Stop listening' : 'Start listening')
})
