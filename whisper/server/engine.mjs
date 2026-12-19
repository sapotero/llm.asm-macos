import path from 'node:path'
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

export function start(onExit) {
  const child = spawn(path.join(root, 'build/asm-whisper'), ['--serve-stdio'], { cwd: root, stdio: ['pipe', 'pipe', 'inherit'] })
  const queue = []
  let buf = Buffer.alloc(0), cur = null
  const engine = { ready: false, kill: () => child.kill('SIGKILL') }
  const next = () => {
    if (cur || !engine.ready || !queue.length) return
    cur = queue.shift()
    child.stdin.write(`T ${cur.pcm.length / 2} ${cur.languages || '-'}\n`)
    child.stdin.write(cur.pcm)
  }
  child.on('error', e => onExit(e.message))
  child.on('exit', (code, signal) => onExit(code ?? signal))
  child.stdin.on('error', () => {})
  child.stdout.on('data', d => {
    buf = Buffer.concat([buf, d])
    for (;;) {
      const nl = buf.indexOf(10)
      if (nl < 0) return
      const [kind, ...f] = buf.toString('latin1', 0, nl).split(' ')
      const end = nl + 1 + (kind === 'O' ? Number(f[1]) : 0)
      if (buf.length < end) return
      const text = buf.toString('utf8', nl + 1, end)
      buf = buf.subarray(end)
      if (kind === 'R') engine.ready = true
      else {
        const done = cur
        cur = null
        if (kind === 'O') done.resolve({ language: f[0], text, tokens: f.slice(2).map(Number) })
        else done.reject(Object.assign(new Error(f.join(' ')), { status: f[0] === 'unknown' ? 400 : 500 }))
      }
      next()
    }
  })
  engine.transcribe = (pcm, languages) => new Promise((resolve, reject) => {
    queue.push({ pcm, languages, resolve, reject })
    next()
  })
  return engine
}
