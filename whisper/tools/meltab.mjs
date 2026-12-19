import { writeFileSync } from "node:fs";

const SR = 16000, N_FFT = 400, N_BINS = N_FFT / 2 + 1, N_MELS = 128;
const F_SP = 200 / 3, LOG_HZ = 1000, LOG_MEL = LOG_HZ / F_SP, LOG_STEP = Math.log(6.4) / 27;

const hzToMel = (f) => (f < LOG_HZ ? f / F_SP : LOG_MEL + Math.log(f / LOG_HZ) / LOG_STEP);
const melToHz = (m) => (m < LOG_MEL ? m * F_SP : LOG_HZ * Math.exp(LOG_STEP * (m - LOG_MEL)));

const out = new Float32Array(N_BINS * N_FFT * 2 + N_MELS * N_BINS);
for (let k = 0; k < N_BINS; k++)
  for (let n = 0; n < N_FFT; n++) {
    const hann = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT);
    const angle = (2 * Math.PI * ((k * n) % N_FFT)) / N_FFT;
    out[k * N_FFT * 2 + n] = hann * Math.cos(angle);
    out[k * N_FFT * 2 + N_FFT + n] = hann * Math.sin(angle);
  }

const top = hzToMel(SR / 2);
const edges = Array.from({ length: N_MELS + 2 }, (_, i) => melToHz((top * i) / (N_MELS + 1)));
for (let m = 0; m < N_MELS; m++)
  for (let k = 0; k < N_BINS; k++) {
    const f = (k * SR) / N_FFT;
    const lower = (f - edges[m]) / (edges[m + 1] - edges[m]);
    const upper = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
    out[N_BINS * N_FFT * 2 + m * N_BINS + k] = (Math.max(0, Math.min(lower, upper)) * 2) / (edges[m + 2] - edges[m]);
  }

writeFileSync(process.argv[2], Buffer.from(out.buffer));
