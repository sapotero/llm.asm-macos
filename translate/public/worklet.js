registerProcessor('pcm16k', class extends AudioWorkletProcessor {
  out = new Int16Array(4000)
  n = 0
  acc = 0
  cnt = 0
  phase = 0

  process(inputs) {
    const step = sampleRate / 16000
    for (const s of inputs[0][0] ?? []) {
      this.acc += s
      this.cnt++
      if (++this.phase < step) continue
      this.phase -= step
      this.out[this.n++] = Math.max(-1, Math.min(1, this.acc / this.cnt)) * 32767
      this.acc = this.cnt = 0
      if (this.n < this.out.length) continue
      const b = this.out.slice().buffer
      this.port.postMessage(b, [b])
      this.n = 0
    }
    return true
  }
})
