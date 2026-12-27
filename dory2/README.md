# Dory2 on Apple Silicon

NVIDIA Nemotron-Labs Dory2.0-4B on the shared assembly + Metal engine, everything on the GPU. Weights: the official BF16 GGUF, mapped in place into a no-copy Metal buffer.

52 physical layers: a 14-layer input block, a 24-layer block run K times per token, a 14-layer output block. 23 Gated DeltaProduct layers (3 Householder steps per token, 96 value heads of 32 over 8 key heads of 64, causal convolution of width 4), 6 attention layers (24 query heads over 8 key/value heads of 128, no positional encoding), 23 MLP layers (relu squared, 12288 wide). Hidden size 3072, vocabulary 131072, context 262144. Each pass of the loop block and each output layer takes a scale, shift, gate and rank-256 adapter from a code of the loop position and the loop count; the engine computes them once at load. KV caches are per loop (9 at K=2), the GDP and convolution state is per virtual layer.

## Requirements

An Apple Silicon Mac with 16 GB of memory, the Command Line Tools and Node 20 or later. `scripts/download.sh` fetches the GGUF (8.24 GB) and the tokenizer, config and chat template files at pinned revisions.

## Build and run

```sh
scripts/download.sh
make tok
scripts/run.sh
```

`--loops K` (1 to 4, default 2) sets the loop count; `LOOPS=K` does the same for the server.

## Server

`make serve` runs `node ../lib/server/server.mjs` with `server/chat.mjs` on `http://127.0.0.1:11606/v1`, model `dory2`. The prompt is rendered byte-identically to the official chat template. Reasoning comes back as `reasoning_content`, `<tool_call><function=...><parameter=...>` blocks as `tool_calls` (parser in `lib/server/toolcall.mjs`, shared with Nanbeige). `enable_thinking` false, top level or in `chat_template_kwargs`, turns reasoning off. Stops on `<|im_end|>` and `</s>`. The server snapshots the GDP and convolution state with the logits 6 tokens before the end of each prompt and reuses it for a repeated prompt or a follow-up turn. Drafts are off for this model.

## Use with opencode

```sh
OPENCODE_CONFIG=/path/to/llm.asm-macos/dory2/opencode.jsonc opencode -m asm/dory2
```

The config defines a provider `asm` with `baseURL` `http://127.0.0.1:11606/v1` and a model `dory2` with a 262144-token context and `max_completion_tokens` 8192. opencode 2.1.4, `opencode run --standalone --auto "Fix the bug in calc.py so add returns the sum. Edit the file."` on a two-line file, High Power mode, one run, temperature 1.0: fixed in 45.6 s with 5 model turns, against 49.0 s with 5 model turns on `llama-server`.

## Checks

`make check`:

- `toktest`: 18 fixtures against HF `tokenizers` 1.0.0 (prose, code with CRLF, numbers, unicode marks, CJK, emoji, special tokens);
- `build/forward_driver`: the 3 fixtures in `tests/fixtures/gen/` (23, 26 and 210 tokens) against llama.cpp logits on the same GGUF at K=2: cosine 0.999982, 0.999991, 0.999991, same argmax, 32 of 32 greedy ids free-running and teacher-forced; the 210-token prompt in blocks of 77 against one block and a restored snapshot run again, largest logit difference 0;
- K=1 against `tests/ref.c`, a C reference of the whole model: cosine 1.000000, 32 of 32 greedy ids;
- stop on `<|im_end|>`, and `tests/server_test.mjs` (16 render fixtures, reasoning, tool calls, parallel and truncated tool calls, thinking off, stop, errors).

`make longtest`: 3166 tokens, cosine 0.999994, 32 of 32 greedy ids. `make reftest`: `tests/ref.c` against llama.cpp, cosine 0.999982 to 0.999992, 32 of 32 greedy ids at K=1 and K=2 on the three fixtures.

## Numbers

Apple M4 Pro, 48 GB, High Power mode (`pmset -g` `powermode 2`), 2026-12-27. `build/asm-llm --tokens <ids> -n 64 --temp 0`, the first 200, 1901 and 3166 ids of fixture 04, best of 3:

- K=2: prefill 486.78 / 574.93 / 573.11 tok/s, decode 22.08 / 22.26 / 22.15 tok/s
- K=1, 1901 tokens: prefill 841.11 tok/s, decode 31.69 tok/s
- K=4, 1901 tokens: prefill 350.26 tok/s, decode 13.96 tok/s

Weights read per decoded token: 7.23 GB at K=1, 10.19 GB at K=2, 16.11 GB at K=4. Memory at the default context: 8.1 GB resident (the mapped GGUF), 220 MB footprint; KV caches 36,864 bytes per token at K=2.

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

## Known limits

- BF16 weights only; the NVFP4 release is not used.
- Per-loop KV caching only; last-loop caching and self-speculative decoding are not implemented.
- The loop count is set per process, not per request.
- JSON-schema constrained decoding and `tool_choice: required` are not implemented.
- The opencode task is one run per engine at temperature 1.0.

## Links

- Model: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, GGUF: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF
- Paper: https://arxiv.org/abs/2610.12582
- Blog: https://research.nvidia.com/labs/nemotron/dory2.0/
- llama.cpp Dory2 support: https://github.com/ggml-org/llama.cpp/pull/32766, branch used: https://github.com/shan18/llama.cpp/tree/nemotron-academia
