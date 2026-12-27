# Dory2 on Apple Silicon

NVIDIA Nemotron-Labs Dory2.0-4B on the shared assembly + Metal engine, everything on the GPU. Weights: the official BF16 GGUF or the official NVFP4 safetensors, mapped in place into no-copy Metal buffers.

52 physical layers: a 14-layer input block, a 24-layer block run K times per token, a 14-layer output block. 23 Gated DeltaProduct layers (3 Householder steps per token, 96 value heads of 32 over 8 key heads of 64, causal convolution of width 4), 6 attention layers (24 query heads over 8 key/value heads of 128, no positional encoding), 23 MLP layers (relu squared, 12288 wide). Hidden size 3072, vocabulary 131072, context 262144. Each pass of the loop block and each output layer takes a scale, shift, gate and rank-256 adapter from a code of the loop position and the loop count; the engine computes them once at load. KV caches are per loop (9 at K=2), the GDP and convolution state is per virtual layer.

## Requirements

An Apple Silicon Mac with 16 GB of memory, the Command Line Tools and Node 20 or later. `scripts/download.sh` fetches the GGUF (8.24 GB) and the tokenizer, config and chat template files at pinned revisions. `scripts/download.sh --nvfp4` fetches the NVFP4 release (two safetensors shards, 3.50 GB, revision f022d0a) with its tokenizer and config files into `models/dory2.0-4b-nvfp4`.

## Build and run

```sh
scripts/download.sh
make tok
scripts/run.sh
```

`--loops K` (1 to 4, default 2) sets the loop count; `LOOPS=K` does the same for the server.

The NVFP4 set:

```sh
scripts/download.sh --nvfp4
make tok
MODEL=models/dory2.0-4b-nvfp4 scripts/run.sh
```

The engine reads the GGUF when the model directory holds it and the two safetensors shards otherwise. `MODEL=models/dory2.0-4b-nvfp4 make serve` serves the NVFP4 set.

## Server

`make serve` runs `node ../lib/server/server.mjs` with `server/chat.mjs` on `http://127.0.0.1:11606/v1`, model `dory2`. The prompt is rendered byte-identically to the official chat template. Reasoning comes back as `reasoning_content`, `<tool_call><function=...><parameter=...>` blocks as `tool_calls` (parser in `lib/server/toolcall.mjs`, shared with Nanbeige). `enable_thinking` false, top level or in `chat_template_kwargs`, turns reasoning off. Stops on `<|im_end|>` and `</s>`. The server snapshots the GDP and convolution state (52 MB) after each `<|im_end|>` of a prompt and keeps the first one and the newest 8; `SNAPS=N` sets the count (1 to 64, default 9, 469 MB when full). A new prompt restores the newest snapshot inside its common token prefix with the tokens in the KV caches and runs the rest: a new session with the same system message, a follow-up turn, an edited last message. `cached_tokens` in the usage is the restored length. A prompt without `<|im_end|>` gets one snapshot 6 tokens before its end. Drafts are off for this model.

## Use with opencode

```sh
OPENCODE_CONFIG=/path/to/llm.asm-macos/dory2/opencode.jsonc opencode -m asm/dory2
```

The config defines a provider `asm` with `baseURL` `http://127.0.0.1:11606/v1` and a model `dory2` with a 262144-token context and `max_completion_tokens` 8192. opencode 2.1.4, `opencode run --standalone --auto "Fix the bug in calc.py so add returns the sum. Edit the file."` on a two-line file, a system message of about 13,500 tokens, High Power mode, temperature 1.0, sessions in a row against one server: fixed in 40.4 s, 14.5 s and 18.2 s, against 49.0 s and 16.6 s on `llama-server`; 36.3 s and 36.2 s before the message snapshots.

## Checks

`make check`:

- `toktest`: 18 fixtures against HF `tokenizers` 1.0.0 (prose, code with CRLF, numbers, unicode marks, CJK, emoji, special tokens);
- `build/forward_driver`: the 3 fixtures in `tests/fixtures/gen/` (23, 26 and 210 tokens) against llama.cpp logits on the same GGUF at K=2: cosine 0.999982, 0.999991, 0.999991, same argmax, 32 of 32 greedy ids free-running and teacher-forced; the 210-token prompt in blocks of 77 against one block and a restored snapshot run again, largest logit difference 0; a snapshot after 100 shared tokens restored under the caches of another prompt, 32 other tokens against a cold run, largest logit difference 0;
- K=1 against `tests/ref.c`, a C reference of the whole model: cosine 1.000000, 32 of 32 greedy ids;
- stop on `<|im_end|>`, and `tests/server_test.mjs` (16 render fixtures, reasoning, tool calls, parallel and truncated tool calls, thinking off, stop, errors);
- `tests/snap_test.mjs`, the engine behind the server with `SNAPS=3`: the same system message with another user message (405 of 422 tokens reused), a follow-up turn, the same history with another user message (423 of 439), the first prompt again, another system message, a repeated prompt without messages; `cached_tokens` equals the token count up to the restored `<|im_end|>`, 252 logprobs (6 tokens with 20 alternatives, two prompts) against cold runs of the same prompts, largest difference 0.

`make longtest`: 3166 tokens, cosine 0.999994, 32 of 32 greedy ids. `make reftest`: `tests/ref.c` against llama.cpp, cosine 0.999982 to 0.999992, 32 of 32 greedy ids at K=1 and K=2 on the three fixtures.

## Numbers

Apple M4 Pro, 48 GB, High Power mode (`pmset -g` `powermode 2`), 2026-12-27. `build/asm-llm --tokens <ids> -n 64 --temp 0`, the first 200, 1901 and 3166 ids of fixture 04, best of 3:

- K=2: prefill 486.78 / 574.93 / 573.11 tok/s, decode 22.08 / 22.26 / 22.15 tok/s
- K=1, 1901 tokens: prefill 841.11 tok/s, decode 31.69 tok/s
- K=4, 1901 tokens: prefill 350.26 tok/s, decode 13.96 tok/s

Weights read per decoded token: 7.23 GB at K=1, 10.19 GB at K=2, 16.11 GB at K=4. Memory at the default context: 8.1 GB resident (the mapped GGUF), 220 MB footprint; KV caches 36,864 bytes per token at K=2.

Server, time to the first token, a system message of 13,448 tokens with a user message, then the same system message with another user message, then the first prompt again (13,468, 13,470 and 13,468 tokens), each engine alone:

- 25.00 s, 0.22 s, 0.22 s, 13,448 cached tokens in the second and third
- before the message snapshots: 24.62 s, 24.44 s, 24.69 s
- `llama-server`: 28.85 s, 0.19 s, 0.15 s

Engine footprint with 9 snapshots after three opencode sessions and 19,000 tokens in the caches: 621 MB.

## NVFP4

`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`, recipe `searched-3p5gb`: 1382 tensors, one of three formats per matrix (`quantization_allocation.json`).

- NVFP4, 208 matrices: `weight` U8 [out, in/2], two E2M1 codes per byte, low nibble first; `weight_scale` F8_E4M3 [out, in/16]; `weight_scale_2` F32 scalar; w = e2m1 x e4m3(scale) x scale_2.
- MXFP8, 192 matrices, lm_head among them: `weight` F8_E4M3 [out, in]; `weight_scale` U8 [out, in/32]; w = e4m3 x 2^(scale - 127).
- BF16: the embedding, 67 small matrices, norms, biases, the convolution, A_log and dt_bias. Vectors are widened to f32 at load into a 16 MB buffer, A_log as -exp(A_log).
- Weight-only dequantization. Activations stay f32; the files hold no activation scales (`"activations": "bfloat16"` in `config.json`).

Kernels in `lib/gpu.metal`: `mv8` and `mv4` for one token, `mb8` and `mb4` for blocks, picked per matrix by a 2-bit tag on the weight pointer; the BF16 kernels `mvb` and `mb` serve the BF16 matrices. The conditioning matrices are dequantized on the CPU at load.

Checks:

- `make nvfp4test`, part of `make check` when the shards are present: the engine against `tests/ref.c` on the same files at K=2 (fixtures in `tests/fixtures/nvfp4`, written by `make nvfp4ref`): cosine 1.000000 on 01, 02 and 03, largest logit difference 0.0036, 0.0029, 0.0051, same argmax, 32 of 32 greedy ids free-running and teacher-forced; blocks of 77 against one block, a restored snapshot and a snapshot restored under the caches of another prompt, largest logit difference 0.
- `make nvfp4quality`: NVFP4 against the BF16 llama.cpp logits at K=2 on 01 to 04 (23, 26, 210, 3166 tokens): cosine 0.977110, 0.984100, 0.957918, 0.980142, largest logit difference 3.90, 3.02, 4.16, 2.70, same argmax, 32 of 32 BF16 greedy ids teacher-forced on all four.

Numbers with the command of the Numbers section, both sets in one session, BF16 against NVFP4, best of 3:

- K=2, 200 tokens: prefill 491.24 against 495.81 tok/s, decode 22.94 against 50.78 tok/s
- K=2, 1901 tokens: prefill 582.75 against 587.19 tok/s, decode 22.87 against 50.09 tok/s
- K=2, 3166 tokens: prefill 578.89 against 586.53 tok/s, decode 22.65 against 50.26 tok/s
- K=1, 1901 tokens: prefill 851.70 against 862.60 tok/s, decode 32.20 against 71.51 tok/s
- K=4, 1901 tokens, 30 s between runs: prefill 357.48 against 360.50 tok/s, decode 14.43 against 31.39 tok/s; BF16 prefill without the pauses 274.09 tok/s

Weights read per decoded token: 2.59 GB at K=1, 3.68 GB at K=2 (1.93 GB NVFP4, 1.68 GB MXFP8, 0.08 GB BF16), 5.87 GB at K=4; 185 GB/s at K=2 against 233 GB/s for BF16. Memory with the 1901-token prompt (`/usr/bin/time -l`): 3.62 GB resident and 193 MB footprint against 8.34 GB and 179 MB for BF16.

## Against llama.cpp

Same session, each engine alone on the machine. llama.cpp is NVIDIA's Dory2 branch (`shan18/llama.cpp` c7a2009) with Metal on the same GGUF, `llama-server` with the options of the model card (flash attention, f16 cache, `dory2.num_loops=int:2`, `per_loop`), prompts sent as token ids, `n_predict` 64, temperature 0, best of 3:

- 200 tokens: prefill 486.78 against 403.0 tok/s, decode 22.08 against 20.99 tok/s
- 1901 tokens: prefill 574.93 against 492.6 tok/s, decode 22.26 against 20.89 tok/s
- 3166 tokens: prefill 573.11 against 494.1 tok/s, decode 22.15 against 20.71 tok/s

## Profile

Low Power mode, prompt of 1901 tokens at K=2: matrix products take about 91 % of the time (MLP 48.6 %, GDP projections 30.1 %, GDP output 6.3 %, attention 4.3 %, adapters 2.1 %), the delta rule 3.9 %. Single-token decode: the matrix kernels read at 236 to 250 GB/s; lm_head 3.2 ms per 805 MB.

## Measurements

Low Power mode, K=2, 1901 tokens unless noted.

- Kept: delta rule with each state column over 8 lanes of 8 floats, partial dots joined by `simd_shuffle_xor`, keys read again instead of cached. ms per layer by floats per thread: 64 with a key copy 38.7, 64 29.3, 32 7.4, 16 7.46, 8 6.1 to 6.7, 4 12.5.
- Kept: the convolution stage also computes silu(z) and the decay and beta gates (`cv`), and the key convolution with its L2 norm (`ck`): 4.1 to 2.5 ms per layer against one combined kernel; with the delta-rule split, prefill 300.0 to 335.8 tok/s. Without the split: 302.0 against 299.2.
- Kept: single-token attention reads each key once per group of 3 query heads (`as3` with `aj`), 64-key chunks in parallel: decode 16.44 to 17.34 tok/s, 0.467 to 0.190 ms per layer.
- Kept: BF16 weight tiles in `mb` (`simdgroup_bfloat8x8`) and no matrix work for simdgroups past the end of a block: prefill 338.0 to 346.5 tok/s.
- Rejected: single-token attention through `attn`, 0.52 against 0.43 ms; `mb` with 128x64 tiles, 263.7 against 300.7 tok/s; a per-simdgroup loop count, 130 tok/s; transposed loads, +7 % time; 64-wide chunks, +11 %; half activations, 4 to 7 % faster and not exact; `mvb` with 8 rows per simdgroup, 16.6 against 16.9 to 17.4 tok/s; no barriers between stages (timing only), 18.1 against 17.8 tok/s.

High Power mode, K=2, BF16, server.

- Kept: state snapshots after `<|im_end|>`, the first of a prompt and the newest 8, restored inside the common prefix with the cached tokens: first token of a new session on a 13,448-token system message 24.44 to 0.22 s; opencode task, second session 36.2 to 14.5 s. One snapshot 6 tokens before the end of the prompt before.

High Power mode, K=2, NVFP4 set, decode on fixture 01 unless noted.

- Kept: E2M1 through a table of 256 float pairs, one lookup per byte, in `mv4`: decode 45.4 to 49.6 tok/s against shifts and a select per code.
- Kept: E4M3 fields shifted into place before the split into four floats: 49.6 to 50.1 tok/s.
- Kept: 16 weights per lane step in `mv8`, 4 before: 49.6 to 50.3 tok/s on fixture 01, 49.4 to 50.8 on fixture 03; 8 per step, 51.3 and 51.0.
- Kept: bfloat weight tiles in `mb8` and `mb4`, `weight_scale_2` applied to the output: prefill 559.0 to 589.0 tok/s at 1901 tokens.
- Rejected: E4M3 weights through a 256-entry table, 48.4 against 49.6 tok/s; a branch around the E4M3 subnormal case, 43.1 against 49.6; the table for the NVFP4 block scales, 49.5 against 49.6; float pairs joined into four floats before the products, 49.3 against 50.1.

## Known limits

- NVFP4 set: weight-only dequantization with f32 activations; `config.json` marks execution `requires_per_matrix_serving_qualification`.
- NVFP4 set: the embedding has to be BF16 and every tensor 4-byte aligned in its shard; other files are rejected at load.
- The llama.cpp comparison and the opencode task ran on BF16 only.
- Per-loop KV caching only; last-loop caching and self-speculative decoding are not implemented.
- The loop count is set per process, not per request.
- JSON-schema constrained decoding and `tool_choice: required` are not implemented.
- The opencode task is three sessions on this engine and two on `llama-server` at temperature 1.0.
- The KV caches hold one token sequence: a prompt with another system message drops the snapshots past the common prefix.

## Links

- Model: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, GGUF: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF, NVFP4: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4
- Paper: https://arxiv.org/abs/2610.12582
- Blog: https://research.nvidia.com/labs/nemotron/dory2.0/
- llama.cpp Dory2 support: https://github.com/ggml-org/llama.cpp/pull/32766, branch used: https://github.com/shan18/llama.cpp/tree/nemotron-academia
