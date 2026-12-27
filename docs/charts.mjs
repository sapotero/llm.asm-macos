import { mkdirSync, writeFileSync } from 'node:fs'

const themes = {
  light: { ink: '#191919', dim: '#666666', axis: '#c2c2c2', ours: '#257de0', ref: '#f47230', ref2: '#2a9d6f' },
  dark: { ink: '#efefef', dim: '#9c9c9c', axis: '#474747', ours: '#338ced', ref: '#e76624', ref2: '#3bb583' },
}

const charts = {
  qwen3: {
    ref: 'llama.cpp',
    rows: ['1 thread', '4 threads', '14 threads'],
    panels: [
      { title: 'Decode, tok/s', note: 'higher is better', data: [['95.80', '73.74'], ['267.85', '155.75'], ['253.72', '102.49']] },
      { title: 'Prompt processing, tok/s', note: 'higher is better', data: [['252.39', '219.00'], ['930.36', '818.49'], ['1819.92', '1019.17']] },
    ],
  },
  flint: {
    ref: 'rec',
    rows: ['300-token chat', '2000-token chat', 'tool call'],
    panels: [
      { title: 'Time to first token, ms', note: 'lower is better', data: [['557', '808'], ['2330', '2612'], ['444', '633']] },
      { title: 'Decode, tok/s', note: 'higher is better', data: [['102.9', '131.2'], ['98.1', '124.0'], ['105.5', '138.8']] },
    ],
  },
  nanbeige: {
    ref: 'mlx-lm',
    rows: ['402-token chat', '2517-token chat', '9946-token chat', 'file edit', 'prose'],
    panels: [
      { title: 'Decode, tok/s', note: 'higher is better', data: [['18.69', '13.02'], ['14.03', '12.25'], ['12.21', '11.11'], ['46.39', '12.51'], ['13.80', '12.83']] },
      { title: 'Time to first token, s', note: 'lower is better', data: [['4.07', '3.78'], ['25.2', '24.7'], ['106.2', '105.0'], ['17.7', '16.6'], null] },
    ],
  },
  glimmer: {
    refs: ['llama.cpp', 'MLX'],
    rows: ['159-token chat', '1328-token chat', '5162-token chat'],
    panels: [
      { title: 'Decode, tok/s', note: 'higher is better', data: [['17.35', '15.89', '14.62'], ['17.16', '15.75', '13.80'], ['16.93', '15.40', '13.69']] },
      { title: 'Prompt processing, tok/s', note: 'higher is better', data: [['125.76', '122.2', '120.7'], ['127.88', '125.8', '120.5'], ['126.74', '123.5', '114.4']] },
    ],
  },
  dory2: {
    ref: 'llama.cpp',
    rows: ['200-token prompt', '1901-token prompt', '3166-token prompt'],
    panels: [
      { title: 'Decode, tok/s', note: 'higher is better', data: [['22.92', '21.15'], ['22.83', '21.05'], ['22.68', '20.89']] },
      { title: 'Prompt processing, tok/s', note: 'higher is better', data: [['516.99', '405.8'], ['660.27', '495.1'], ['654.93', '496.6']] },
    ],
  },
  whisper: {
    ref: 'mlx-whisper',
    rows: ['Spanish', 'English', 'Russian'],
    panels: [
      { title: 'Time per utterance, ms', note: 'lower is better', data: [['773', '1258'], ['748', '1225'], ['781', '1268']] },
      { title: 'Word error rate, %', note: 'lower is better', data: [['3.2', '3.1'], ['2.9', '2.7'], ['4.1', '4.3']] },
    ],
  },
  hymt: {
    ref: 'mlx-lm',
    rows: ['42-token sentence', '60-token sentence', '314-token paragraph'],
    panels: [
      { title: 'Decode, tok/s', note: 'higher is better', data: [['157.8', '142.2'], ['161.5', '146.7'], ['111.5', '131.6']] },
      { title: 'Time to first token, ms', note: 'lower is better', data: [['114', '95'], ['116', '86'], ['293', '273']] },
    ],
  },
}

const LABEL = 132, PANEL = 350, GAP = 24, TOP = 72, ROW = 46, BAR = 14, TIP = 62
const WIDTH = LABEL + 2 * PANEL + GAP
const FONT = 'system-ui, -apple-system, &quot;Segoe UI&quot;, sans-serif'

function bar(x, y, len, fill) {
  const l = Math.max(len, 4)
  return `<path d="M${x} ${y}h${l - 4}a4 4 0 0 1 4 4v${BAR - 8}a4 4 0 0 1 -4 4H${x}z" fill="${fill}"/>`
}

function render(name, c, t) {
  const refs = c.refs ?? [c.ref]
  const fills = [t.ours, t.ref, t.ref2]
  const bars = (1 + refs.length) * (BAR + 2)
  const row = Math.max(ROW, bars + 14)
  const mid = bars / 2 + 3
  const height = TOP + c.rows.length * row
  const out = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${height}" width="${WIDTH}" height="${height}" role="img" font-family="${FONT}" font-size="12">`,
    `<title>${name}: llm.asm-macos against ${refs.join(' and ')}</title>`,
    `<rect x="${LABEL}" y="6" width="10" height="10" rx="2" fill="${t.ours}"/><text x="${LABEL + 16}" y="15" fill="${t.ink}">llm.asm-macos</text>`,
    ...refs.map((r, i) => `<rect x="${LABEL + 120 + i * 100}" y="6" width="10" height="10" rx="2" fill="${fills[i + 1]}"/><text x="${LABEL + 136 + i * 100}" y="15" fill="${t.ink}">${r}</text>`),
  ]
  c.rows.forEach((label, i) => {
    out.push(`<text x="${LABEL - 12}" y="${TOP + i * row + mid}" text-anchor="end" fill="${t.ink}">${label}</text>`)
  })
  c.panels.forEach((p, k) => {
    const x = LABEL + k * (PANEL + GAP)
    const max = Math.max(...p.data.flat().filter(Boolean).map(Number))
    out.push(`<text x="${x}" y="48" font-size="13" font-weight="600" fill="${t.ink}">${p.title}<tspan dx="8" font-weight="400" font-size="12" fill="${t.dim}">${p.note}</tspan></text>`)
    out.push(`<path d="M${x - 0.5} ${TOP - 8}V${height - 8}" stroke="${t.axis}"/>`)
    p.data.forEach((pair, i) => {
      const y = TOP + i * row
      if (!pair) return out.push(`<text x="${x + 8}" y="${y + mid}" fill="${t.dim}">not measured</text>`)
      pair.forEach((v, s) => {
        if (v == null) return
        const len = (Number(v) / max) * (PANEL - TIP)
        const by = y + s * (BAR + 2)
        out.push(bar(x, by, len, fills[s]))
        out.push(`<text x="${x + Math.max(len, 4) + 6}" y="${by + 11}"${s ? '' : ' font-weight="600"'} fill="${t.ink}">${v}</text>`)
      })
    })
  })
  return out.join('\n') + '\n</svg>\n'
}

const dir = new URL('img/', import.meta.url)
mkdirSync(dir, { recursive: true })
for (const [name, c] of Object.entries(charts))
  for (const [mode, t] of Object.entries(themes))
    writeFileSync(new URL(`${name}-${mode}.svg`, dir), render(name, c, t))
