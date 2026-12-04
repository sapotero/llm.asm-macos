# GPU experiments

Measured changes to the Metal path of the Flint engine. Current design: [../README.md](../README.md); CPU work: [experiments-cpu.md](experiments-cpu.md).

Unless noted: Apple M4 Pro, 48 GB, High Power mode, 10 CPU threads. The GPU processes prompts only. On 2026-12-03 (Flint 1.1) a 300-token prompt takes 481 ms (623.1 tok/s) and a 2000-token prompt 2284 ms (875.5 tok/s). Entries before [Flint 1.1](#flint-11) were measured on Flint 1.0, whose weights use groups of 64 inputs.

## Memory bandwidth

Streaming the output-head matrix: 214 GB/s on the CPU, 226 GB/s on the GPU (135 GB/s as a single dispatch), 256 GB/s on both at once. CPU and GPU share one bandwidth budget; their rates do not add.

## Metal host costs

- `newBufferWithBytesNoCopy` accepts a read-only, file-backed mapping of a shard: a 4.75 GB shard is wrapped in 0.16 ms without a copy.
- Shader compile takes 85 ms.
- One command buffer commit and wait costs about 105 us; each extra dispatch inside a buffer about 1 us. 300 separate buffers cost 6.8 ms, or 32 ms with a wait after each.

Hence one command buffer per stage.

## Kernel speed by batch size

ns per row and input at in_dim 2048: one input takes 38.8 on the GPU against 5.3 on the CPU, which is why decode stays on the CPU. 16 inputs take 4.50, 64 take 1.52, 256 take 1.07 with half-precision tiles (error 2e-4, overflow above 65504). Routed experts run at 5.0-5.5 for 64-256 inputs.

## Assembly host

Metal driven from `../lib/gpu.S`: float tiles run at 2.44 ns per row and input at 64 inputs, 1.58 at 256. Setup: 113.8 ms cold, 17.1 ms with a warm shader cache.

## Matrix products on the GPU

Prefill 141.7 to 304.8 tok/s on 300 tokens, 149.9 to 424.0 on 2000. This needed:

- weights mapped `MAP_SHARED`; with `MAP_PRIVATE` the first GPU stage of each layer cost about 190 ms and startup 6-10 s;
- a residency set holding every wrapped buffer, which saved 270 ms;
- touching every weight page at startup; without it decode fell to 86 tok/s after a GPU prefill.

The minimum block is 32 tokens (`GPU_MIN_BLOCK`). GPU against CPU tok/s: 88 and 81 at 24 tokens, 130 and 96 at 32, 143 and 103 at 48, 166 and 111 at 64. The maximum block is 2048 tokens (`GPU_MAX_BLOCK`), which beat 1024 (423 against 385 tok/s).

## Attention

Kernel `attn`: one threadgroup per 8 tokens and key/value head, 64-key fp16 tiles, online softmax. The attention stage at 2000 tokens went from 1106 to 280 ms and prefill from 424 to 518 tok/s. Kept.

## Matrix kernel rewrite

Kernel `mm` holds raw 4-bit values minus 8 as exact halves, applies scale and bias once per group, keeps inputs and accumulators in float, uses 64-by-32 tiles and skips empty sub-tiles. It runs at 0.909 ns per row and input at 256 inputs. Matrix stages went from 2892 to 1818 ms, prefill from 517.9 to 718.1 tok/s on 2000 tokens and from 314.1 to 470.8 on 300. Kept.

Dropped: half-precision inputs (0.1 s faster, but layer-5 error 2.84e-3, over the 2e-3 limit), a hi+lo half split of the inputs, 128-by-64 tiles, and one dispatch for all 256 experts (831 against 781 ms).

## Router on the GPU

Kernel `rt` for router scores: stage 519 to 97 ms, prefill 719 to 838 tok/s. Kept. Where the 6th and 7th scores are closer than 2^-8 (3.3-4.0% of tokens), the token is recomputed on the CPU so expert choices match the CPU path exactly.

## CPU steps under pending buffers

`_gpu_commit` and `_gpu_wait` in `../lib/gpu.S` (`gcommit`, `gsync` in `src/model.S`) let the CPU work while a command buffer runs: the key/value cache store under the o_proj buffer, top-k, grouping and gathering under the shared-expert gate/up buffer, the shared-expert SiLU under the expert gate/up buffer. Prefill 844 to 880 tok/s on 2000 tokens (about 2.27 s), 520 to 528 on 300. Kept.

## Small token batches

On a 300-token prompt the expert products took 296 of 546 ms: 30.3k dispatches with a median of 5 tokens per expert. Kernel `mm` stages weights once per 64-by-32 tile whatever the token count.

Kernel `ms` takes 2 to 16 tokens (`MS_MAX_BATCH` in `../lib/gpu.S`); `mv` still takes one token and `mm` larger blocks. It uses no threadgroup memory and no barriers: each simdgroup computes 8 rows and dequantizes the 4-bit weights straight into 8-by-8 matrix registers. A 300-token prompt went from 565 to 502 ms, a 2000-token prompt from 884 to 900 tok/s (about 2.22 s). Kept.

Upper bound tried: 8 gave 503.5 ms and 894 tok/s, 16 gave 503.8 ms and 898 tok/s, 32 gave 512.6 ms and 897 tok/s. Dropped: 32 rows per simdgroup (650 ms on 300 tokens).

`gpu_driver` (`make gputest`) checks token counts 1, 2, 7, 8, 9, 31, 32, 64 and 256.

## Hardening

- A cancel inside a GPU block is checked after every layer and stops within one layer (26 ms on an 1828-token prompt).
- A 5000-token prompt with and without the GPU: logit cosine 0.99998, same top token, 6.4 s against 34.2 s (`long-5000` in `make check`).
- The encode calls and `_gpu_wait` return nonzero on failure (a pointer outside every GPU buffer, a block product whose row count is not a multiple of 64, a small-batch product whose input size is not a multiple of 64 or is above 8192, a failed command buffer); the engine then prints `[asm-llm] gpu: dispatch failed` and exits (`gpu_fail` in `src/model.S`).

## Long prompts, GPU against CPU

The same prompt on the GPU path and on the CPU-only path (`--no-gpu`), 1 - cosine of the final logits:

- 1024 tokens: 4.5e-6
- 2050 tokens: 9.0e-8
- 4096 tokens: 1.77e-5
- 5000 tokens: 1.90e-5

The top token is the same everywhere. The difference comes from routing: two experts with nearly equal router scores swap places 6 and 7. The first swaps have score gaps below 1e-3 and start at layer 2; later ones follow through attention. Against the reference fixtures both paths are equally close: fixture 02 cosine 0.999992 on both, fixture 03 1.000000 on both. `make check` runs all four lengths (`long-1024`, `long-2050`, `long-4096`, `long-5000`) and requires the same top token and a cosine of at least 0.999.

## Keep-warm between requests

The GPU clocks down after about 2 s idle, and the next request pays about 200 ms. The serve loop commits an empty command buffer every 500 ms for 60 s after each request (`src/serve.S`). Time to first delta over HTTP: 659 ms best, 705 ms median for a chat request of about 365 tokens; 562 ms best, 621 ms median for a tool request. Kept.

## Prompt cache after a cancel

A request cancelled during decode keeps its caches (`Lcancel` in `src/serve.S`). The next request with the same 1828-token prefix took 80 ms of prompt processing instead of 2114 ms. A cancel during prompt processing still drops everything past the last snapshot. Kept.

## Persistent polling kernel: forbidden

A long-running kernel polling a job flag in shared memory never saw the CPU's later writes, ignored its stop signal, survived `kill -9` and held the GPU at 100% until a reboot. Every kernel loop now has a fixed bound; see [../RISKS.md](../RISKS.md).

## Flint 1.1

2026-12-03. Flint 1.1 weights carry one BF16 scale and bias per 32 inputs instead of 64. Kernels `mm`, `ms` and `mv` in `../lib/gpu.metal` follow group 32: `mm` keeps its 64-input steps and applies scale, bias and input sum to each 32-input half; there is no group-64 path. A 300-token prompt went from 502 ms (Flint 1.0, 2026-12-02) to 481 ms (623.1 tok/s), a 2000-token prompt from about 2.22 s (900 tok/s) to 2284 ms (875.5 tok/s), best of 3. Decode, on the CPU, went from about 113 to 101-104 tok/s. A 130000-token prompt at the default context of 131072: prefill 581.5 s (223.55 tok/s), decode 18.95 tok/s. The fixtures were regenerated from the CPU path ([experiments-cpu.md](experiments-cpu.md#flint-11)).

## Tiling of the attention kernel

2026-12-03, Flint 1.1, prompt of 16000 tokens, prompt time in ms, base and variant alternated, median of three. `gpu_driver` passed for every variant.

- 32-key tiles (`AK` 64 to 32): 23959 to 28087 (+17.2%). Reverted.
- Query fragments loaded once before the key loop: 23878 to 28825 (+20.7%). Reverted.
- 16 tokens per threadgroup with 32-key tiles, 512 threads: 23844 to 27924 (+17.1%). Reverted.

## Decode on the GPU with the existing kernels

2026-12-03, Flint 1.1, `build/gpu_driver models/flint-v1.1 decode`, existing pipelines only, medians.

- One `mv` dispatch per command buffer, commit and wait: 116 to 132 us, minimum 96 us.
- Dispatches chained in one command buffer: 2.71 us each for a 512x2048 product, 3.0 us each for a different expert matrix per dispatch (218 GB/s), 19.4 us each for 4096x2048.
- lm_head as one `mv` dispatch: 0.902 ms, 213 GB/s (CPU 0.840 ms, 229 GB/s). Sixteen q_proj matrices chained: 164 GB/s.
- All matmuls of one token (1237 dispatches, 1606 MB) with no ordering between them: 8.466 ms. With commit and wait after each of the 242 dependent stages: 36.305 ms. The CPU decodes a full token in 9.5 ms.
- CPU and GPU reading lm_head at the same time: 139 GB/s each, 278 GB/s together.

A token needs about 291 ordering points, so each may cost at most 3.5 us to match the CPU. No kernel was changed.
