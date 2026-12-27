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

`make serve` runs `node ../lib/server/server.mjs` with `server/chat.mjs` on `http://127.0.0.1:11606/v1`, model `dory2`. The prompt is rendered byte-identically to the official chat template. Reasoning comes back as `reasoning_content`, `<tool_call><function=...><parameter=...>` blocks as `tool_calls` (parser in `lib/server/toolcall.mjs`, shared with Nanbeige). `enable_thinking` false, top level or in `chat_template_kwargs`, turns reasoning off. Stops on `<|im_end|>` and `</s>`. The server snapshots the GDP and convolution state (52 MB) after each `<|im_end|>` of a prompt and keeps the first one and the newest 8; `SNAPS=N` sets the count (1 to 64, default 9, 469 MB when full). A new prompt restores the newest snapshot inside its common token prefix with the tokens in the KV caches and runs the rest: a new session with the same system message, a follow-up turn, an edited last message. `cached_tokens` in the usage is the restored length. A prompt without `<|im_end|>` gets one snapshot 6 tokens before its end.

Prompt-lookup drafts as in Nanbeige and Glimmer (`DRAFT_MAX` 31, a match of at least 5 tokens): a block of 2 to 32 tokens runs in one pass and one command buffer, lm_head runs for every row into a second logits buffer. A draft pass reads the GDP and convolution state from one region and writes it to a second one, and keeps the inputs of `cv`, `ck` and `gd` of every GDP layer; after a rejected draft token these three kernels run again over the accepted rows from the state before the block, then the next token runs as usual. `DRAFT=0` turns drafts off. Draft buffers: 160 MB mapped (second state region 52 MB, kernel inputs 91 MB, logits 17 MB), 103 MB written at K=2.

## Use with opencode

```sh
OPENCODE_CONFIG=/path/to/llm.asm-macos/dory2/opencode.jsonc opencode -m asm/dory2
```

The config defines a provider `asm` with `baseURL` `http://127.0.0.1:11606/v1` and a model `dory2` with a 262144-token context and `max_completion_tokens` 8192. opencode 2.1.4, `opencode run --standalone --auto "Fix the bug in calc.py so add returns the sum. Edit the file."` on a two-line file, a system message of about 13,500 tokens, High Power mode, temperature 1.0, sessions in a row against one server: fixed in 37.9 s and 13.0 s, against 49.0 s and 16.6 s on `llama-server`; 40.4 s, 14.5 s and 18.2 s before the drafts, 36.3 s and 36.2 s before the message snapshots.

## Checks

`make check`:

- `toktest`: 18 fixtures against HF `tokenizers` 1.0.0 (prose, code with CRLF, numbers, unicode marks, CJK, emoji, special tokens);
- `build/forward_driver`: the 3 fixtures in `tests/fixtures/gen/` (23, 26 and 210 tokens) against llama.cpp logits on the same GGUF at K=2: cosine 0.999982, 0.999991, 0.999991, same argmax, 32 of 32 greedy ids free-running and teacher-forced; the 210-token prompt in blocks of 77 against one block and a restored snapshot run again, largest logit difference 0; a snapshot after 100 shared tokens restored under the caches of another prompt, 32 other tokens against a cold run, largest logit difference 0; one and two draft blocks of 12 tokens with 0, 3, 6, 9 and 12 rows kept against one block of the kept tokens, largest logit difference 5.5e-05 in the last kept row and 0 in the 2 tokens after it;
- K=1 against `tests/ref.c`, a C reference of the whole model: cosine 1.000000, 32 of 32 greedy ids;
- stop on `<|im_end|>`, and `tests/server_test.mjs` (16 render fixtures, reasoning, tool calls, parallel and truncated tool calls, thinking off, stop, errors);
- `tests/snap_test.mjs`, the engine behind the server with `SNAPS=3`: the same system message with another user message (405 of 422 tokens reused), a follow-up turn, the same history with another user message (423 of 439), the first prompt again, another system message, a repeated prompt without messages; `cached_tokens` equals the token count up to the restored `<|im_end|>`, 252 logprobs (6 tokens with 20 alternatives, two prompts) against cold runs of the same prompts, largest difference 0;
- `tests/draft_test.mjs`, the engine on BF16 and on NVFP4 when the shards are present: a prompt that asks to repeat a file, one that asks for it with `v` renamed to `value` and a plain one, 96 tokens each at temperature 0 with thinking off, with `DRAFT=0` and with drafts; the ids must be equal, or every candidate probability at the first difference within 0.002, and drafts must have been used. Ids equal in all runs, 88 of 88 and 31 of 171 drafted tokens accepted; BF16 23.1 to 202.5, 23.1 to 31.0 and 23.2 to 23.1 tok/s, NVFP4 51.3 to 275.9, 50.8 to 57.9 and 50.8 to 51.4 tok/s.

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

Drafts over HTTP (`PORT=11626 CTX=16384 node ../lib/server/server.mjs`, streamed, temperature 0, thinking off, rate from the first to the last delta, one run each, each engine alone): a request to rename the function `uni` to `uniform` in the 154-line `../lib/tests/bench_attn.c` and return the whole file, 2565 prompt tokens, 2519 generated, the same text in every run, equal to the file with the name replaced:

- BF16: 115.9 s at 22.63 tok/s with `DRAFT=0`, 15.6 s at 230.88 tok/s with drafts, 2373 of 2540 drafted tokens accepted, first delta after 4.6 s
- NVFP4: 55.5 s at 49.40 tok/s with `DRAFT=0`, 13.2 s at 292.53 tok/s with drafts, 2373 of 2540 accepted, first delta after 4.5 s
- `llama-server` on the BF16 GGUF (the options of the comparison below, `--ctx-size 65536`, `--reasoning on`, 2520 generated): 125.6 s at 20.94 tok/s, first delta after 5.3 s
- engine footprint after the request, NVFP4: 302 MB with drafts, 286 MB with `DRAFT=0`

Plain prose over HTTP (an essay of about 900 words, `max_tokens` 700, temperature 0, thinking off, the same text with and without drafts): BF16 700 tokens at 22.95 tok/s with `DRAFT=0` and 22.85 with drafts (2 of 62 drafted tokens accepted); NVFP4 629 tokens at 50.74 and 50.66 tok/s (no draft block).

One pass after 400 tokens, best of 5, BF16 and NVFP4:

- one token: 44.2 and 19.4 ms
- a draft block of 2 / 8 / 16 / 32 rows: 75.3 / 76.8 / 78.4 / 94.9 ms and 59.4 / 61.1 / 63.6 / 84.7 ms
- one token after a draft block with 1 row kept: 44.7 to 45.1 and 19.7 to 20.2 ms; with all rows but the last kept, 2 to 32 rows: 44.8 to 47.4 and 20.1 to 23.0 ms

## NVFP4

`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`, recipe `searched-3p5gb`: 1382 tensors, one of three formats per matrix (`quantization_allocation.json`).

- NVFP4, 208 matrices: `weight` U8 [out, in/2], two E2M1 codes per byte, low nibble first; `weight_scale` F8_E4M3 [out, in/16]; `weight_scale_2` F32 scalar; w = e2m1 x e4m3(scale) x scale_2.
- MXFP8, 192 matrices, lm_head among them: `weight` F8_E4M3 [out, in]; `weight_scale` U8 [out, in/32]; w = e4m3 x 2^(scale - 127).
- BF16: the embedding, 67 small matrices, norms, biases, the convolution, A_log and dt_bias. Vectors are widened to f32 at load into a 16 MB buffer, A_log as -exp(A_log).
- Weight-only dequantization. Activations stay f32; the files hold no activation scales (`"activations": "bfloat16"` in `config.json`).

Kernels in `lib/gpu.metal`: `mv8` and `mv4` for one token, `mb8` and `mb4` for blocks, picked per matrix by a 2-bit tag on the weight pointer; the BF16 kernels `mvb` and `mb` serve the BF16 matrices. The conditioning matrices are dequantized on the CPU at load.

Checks:

- `make nvfp4test`, part of `make check` when the shards are present: the engine against `tests/ref.c` on the same files at K=2 (fixtures in `tests/fixtures/nvfp4`, written by `make nvfp4ref`): cosine 1.000000 on 01, 02 and 03, largest logit difference 0.0036, 0.0029, 0.0051, same argmax, 32 of 32 greedy ids free-running and teacher-forced; blocks of 77 against one block, a restored snapshot and a snapshot restored under the caches of another prompt, largest logit difference 0; draft blocks with 0 to 12 rows kept, 4.6e-05 in the last kept row and 0 in the 2 tokens after it.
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

High Power mode, K=2, drafts, BF16 and NVFP4; file rewrite and prose as in Numbers.

- Kept: a draft pass writes the state to a second region and keeps the `cv`, `ck` and `gd` inputs of the block per GDP layer; a rejected token runs the three kernels again over the accepted rows: one token after a rejected draft 44.7 to 47.4 against 44.2 ms and 19.7 to 23.0 against 19.4 ms; file rewrite 115.9 to 15.6 s and 55.5 to 13.2 s.
- Kept: one command buffer for a block of up to 32 rows, one per layer before: a block of 2 / 8 / 16 / 32 rows 87.3 / 88.8 / 90.7 / 105.1 to 74.7 / 76.1 / 77.5 / 92.7 ms (BF16).
- Kept: `DRAFT_MAX` 31. File rewrite, BF16 with a match of 3: 18.4 s with 15, 13.3 s with 31, 11.7 s with 63; with a match of 5: 15.5 and 14.0 s with 31 and 63 (BF16), 13.2 and 12.1 s (NVFP4). A block of 33 / 48 / 64 rows 116.3 / 120.0 / 138.5 ms (BF16). Kernel inputs and logits 72 MB written at K=2 with 31, 144 MB with 63.
- Kept: `DRAFT_MIN_MATCH` 5. Prose, NVFP4, 629 tokens: 49.14 tok/s with 3 (4 of 310 drafted tokens accepted), 50.25 with 4 (0 of 124), 50.66 with 5 (no draft block), 50.74 and 51.35 with `DRAFT=0`; BF16, 700 tokens: 22.71 with 3 (10 of 414), 22.85 with 5 (2 of 62), 22.42 with 8 (no draft block), 22.95 with `DRAFT=0`. File rewrite, BF16: 13.3 s with 3, 15.5 to 15.7 s with 5, 14.6 s with 8; NVFP4: 12.2 s with 3, 12.3 s with 4, 13.2 s with 5.
- Rejected: a rejected draft run again through the whole model as a block: a block of 2 to 32 rows 74.7 to 93.0 ms against 44.2 ms for one token (BF16), 58.5 to 81.3 against 19.4 ms (NVFP4).
- Rejected: the delta-rule state written after every position (timing only, one set of 32 slots for all layers): a draft block of 16 and 32 rows 78.4 to 80.3 and 94.9 to 98.0 ms (BF16), 63.6 to 64.6 and 84.7 to 87.9 ms (NVFP4); 31 slots for the 34 GDP passes of K=2 hold 829 MB against 31 MB for the second state region and 55 MB for the kernel inputs.
- Rejected, not built: loop drafts, K=1 drafts with the same weights verified at K=2. The K=1 argmax equals the K=2 greedy token at 349 of 400 positions of an essay; one token 31.1 ms at K=1 and 44.2 ms at K=2, a K=2 block of 2 to 16 rows 75 to 78 ms (BF16): 4 drafted tokens and one block give 3.88 tokens in 203 ms on average, 52.3 ms per token against 44.2; 8 drafted tokens 5.55 tokens in 327 ms, 58.9 ms per token.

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
- Per-loop KV caching only; last-loop caching and loop drafts (K=1 drafts verified at K=2) are not implemented.
- Drafts come from earlier tokens of the same sequence only. A draft block costs 1.7 to 2.1 single tokens on BF16 and 3.1 to 4.4 on NVFP4; the draft length is fixed, not adapted to the accepted run.
- The file rewrite and prose numbers are one run each; `llama-server` ran the BF16 GGUF only. With `enable_thinking` false and the request worded "Return this file with the function uni renamed to uniform" the model returned the file unchanged, with and without drafts (BF16).
- The loop count is set per process, not per request.
- JSON-schema constrained decoding and `tool_choice: required` are not implemented.
- The opencode task is two sessions with drafts, three before, and two on `llama-server`, at temperature 1.0.
- The KV caches hold one token sequence: a prompt with another system message drops the snapshots past the common prefix.

## Links

- Model: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, GGUF: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF, NVFP4: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4
- Paper: https://arxiv.org/abs/2610.12582
- Blog: https://research.nvidia.com/labs/nemotron/dory2.0/
- llama.cpp Dory2 support: https://github.com/ggml-org/llama.cpp/pull/32766, branch used: https://github.com/shan18/llama.cpp/tree/nemotron-academia
