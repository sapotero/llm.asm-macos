# Glimmer on Apple Silicon

An inference engine for Meta Muse-Glimmer-1.5-30B, a dense 30B model with 4-bit weights (GGUF Q4_K), on the shared assembly engine in [`../lib/`](../lib). Every block runs on the GPU through the Metal kernels in `../lib/gpu.metal`: prompt blocks of 32 to 2048 tokens, blocks of 2 to 8 tokens and single-token decode. `../lib/server/server.mjs` puts an OpenAI-compatible HTTP API in front of it.

`glimmer/` holds only what differs from the other models: `src/defs.h` (constants), `src/load.S` (tensor table and caches), `src/model.S` (forward pass), `src/pretok.S`, `tools/gguf2glimmer.c` (repack of the GGUF into `weights.asmbin`), `server/chat.mjs` (chat template, reasoning and tool calls), scripts and fixtures. Commands below run from `glimmer/`.

## What differs from Nanbeige

- 52 layers of width 6656, 32 query heads of 128 on 2 key/value heads (16 query heads per key/value head; the `ar16` kernel serves blocks of 1 to 8 tokens), MLP width 19968, vocabulary 202048.
- Layers 3, 7, ..., 51 attend to the whole context and use no positional encoding. The other 39 layers use RoPE (base 500000, pairs of neighbouring dimensions) and attend to the last 2048 positions, the current one included: a key at position `p0` is visible from `p1` when `0 <= p1 - p0 < 2048`, as in `is_masked_swa` of llama.cpp.
- The sliding layers keep 4096 slots of K and V per head (164 MB in total), not the context. A block is written after the keys before it; when it would not fit, the last 2047 keys move to the start of the buffer. The position of slot 0 lives in the first word of the region, so the server's snapshot of the prompt state carries it. Only the 13 global layers reserve the context: 13 KB per token.
- Q and K get a per-head RMSNorm with stored weights, then RoPE (`qn` kernel). The attention output is multiplied by the sigmoid of a fourth projection of the normed input (`gm`). Each sublayer output gets an RMSNorm (eps 1e-8) and a weight before the residual add; the `pn` kernel does that, the add and the next pre-norm in one pass.
- The logits are scaled by 0.196 and soft-capped at 20 (`tc` kernel) inside the command buffer.
- `weights.asmbin` holds every matrix as 4-bit codes with two sets of scales: scale and bias per 64 weights as bfloat16 for the prompt and block kernels (`mh`, `mq`) and the embedding rows, and one fp16 pair of scale and bias per 256 weights, which is the granularity of the published weights (all eight sub-block scales and mins of every Q4_K block are equal, `sc` is always 1), for the single-token kernel `mv256`. A decode token reads 0.516 bytes per weight, 13.67 GB, against 0.5625 and 14.91 GB with the scales per 64 weights.
- There is no CPU forward pass: `--no-gpu` ends with an error. The CPU dequantises the embedding rows, normalises them and fills the RoPE table before each block.
- In the last layer of a prompt block only K and V are computed for every token. The rest of that layer runs for the last token alone through the single-token kernels (the block buffers are shifted to its row), or is skipped when the caller wants no logits.
- Prompt-lookup drafts as in Nanbeige (`DRAFT_MAX` 7, a match of at least 3 tokens): a block of 2 to 8 tokens goes through `mq` and `ar16`, lm_head runs for every row into a second logits buffer and `tc` caps all rows. `DRAFT=0` turns them off. `server/chat.mjs` defines no grammar, so no token mask ever disables them, and tool-call parameters are written as plain text with the escaping the prompt uses, so file content read earlier matches token for token.

## Requirements

- Apple Silicon with FEAT_DotProd, FEAT_FP16 and FEAT_I8MM, the Command Line Tools, `node` 20 or later.
- 32 GB of memory or more: the weights are 16.1 GB, mapped from `weights.asmbin`. The model directory needs 31.8 GB of disk, the GGUF and the repacked file.
- `scripts/download.sh` fetches `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from `meta-models/Muse-Glimmer-1.5-30B-GGUF` (revision `916bf4e6737f6e99751310a7d4c569f21da516aa`) and `tokenizer.json`, `config.json`, `generation_config.json`, `chat_template.jinja` from `meta-models/Muse-Glimmer-1.5-30B` (revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) into `models/muse-glimmer-1.5-30b/` and checks their sha256.

## Build and run

```sh
scripts/download.sh
make weights tok && make
PROMPT='Explain RoPE in two sentences.' N=256 scripts/run.sh --temp 0
```

`make weights` runs `build/gguf2glimmer` (50 s), which does nothing when `weights.asmbin` already carries the header of this build (`GLIMMER2`) and its recorded size; a file of an older layout is rebuilt. The targets that need the weights run it first.

The flags are the shared engine's (`build/asm-llm -h`), with these defaults: `-m models/muse-glimmer-1.5-30b`, `-c 131072` (at most 262144), temperature 1.0, top-p 0.95, top-k 64, the prompt wrapped as `<|begin_of_text|><|start|>user<|message|>...<|eot|><|start|>assistant` unless `--raw`. The engine adds no token of its own; special-token text in the prompt maps to ids. Generation stops at `<|end_of_text|>` (200001) or `<|eot|>` (200008); `<|eom|>`, `<|start|>` and `<|message|>` are printed as text and generation goes on.

## Server

```sh
make serve
```

`node ../lib/server/server.mjs` with `server/chat.mjs` listens on `http://127.0.0.1:11605/v1` and serves the model `glimmer`. `reasoning_effort` is `low`, `medium`, `high` or `xhigh` (the default). Messages the model addresses to `self` come back as `reasoning_content`, `<atem:function_calls>` blocks as `tool_calls`. `opencode.jsonc` defines `asm/glimmer` on this port.

## Use with opencode

```sh
make serve
OPENCODE_CONFIG=/path/to/llm.asm-macos/glimmer/opencode.jsonc opencode -m asm/glimmer
```

The config defines a provider `asm` with `baseURL` `http://127.0.0.1:11605/v1` and a model `glimmer` with a 131072-token context and `max_completion_tokens` 8192. opencode 2.1.4, `opencode run --auto "Fix the bug in calc.py so add returns the sum. Edit the file."` on a two-line file, High Power mode, one run: fixed in 126 s with 5 model turns (240 s in Low Power mode before the decode changes).

## Checks

`make check` (`scripts/check.sh`, loads the model five times) runs:

- the kernel tests of `../lib`, the tokenizer fixtures and `weightstest` (8 rows of 26 matrices of the repacked file against the GGUF: the codes, both sets of scales against their rounding bounds, and the `mv` and `mv256` kernels on the mapped file against a CPU product);
- `build/forward_driver`: the `ar16` and `apw` kernels with uniform attention over 2100 keys whose values hold the key index, so a window one key too long or too short moves the result by 0.5; the forward pass on the three fixtures in `tests/fixtures/gen/` (logit cosine at least 0.9995 and the same top token as llama.cpp on the same GGUF); 32 greedy tokens per fixture, the reference tokens fed back, with the count of equal tokens before the first difference (free-running) and over all 32 (teacher-forced), and no difference allowed where our own top logit leads the reference token by more than 0.3;
- the window through the engine: a 4096-token prompt, one more token that makes the sliding caches move (the 2047 kept keys and values of every sliding layer are compared byte for byte), then blocks of 1, 8 and 40 tokens at position `p`, each run three times: as is, with every sliding-layer key and value at positions up to `p - 2048` overwritten (the logits must be bit-identical) and with position `p - 2047` overwritten (the logits must change);
- generation that must end by itself on 200008 and print `<|eom|><|start|>assistant to=user<|message|>` as text;
- `tests/draft_test.mjs`: a prompt that asks to repeat a file and a plain one, 96 tokens each at temperature 0, with `DRAFT=0` and with drafts; the ids must be equal, or every candidate probability at the first difference within 0.002, and drafts must have been used;
- `tests/server_test.mjs` against `server/fake-engine.mjs`.

`make longtest` (not part of `make check`) runs `build/forward_driver` on fixtures 04 and 05 (3161 and 5162 tokens, the second moves the sliding caches at 4096 positions) against their llama.cpp logits and 32 greedy ids with the same limits: cosine 0.999819 and 0.999968; 32 of 32 greedy ids on fixture 04; on fixture 05 the fourth token differs (teacher-forced 31 of 32) where our top logit leads the reference token by 0.0017.

Agreement with llama.cpp: logit cosine 0.999996 (159 tokens), 0.999974 (454), 0.999956 (1328); largest absolute logit difference 0.15, 0.32, 0.32; all 32 greedy ids equal on the three fixtures, free-running and teacher-forced. Before the fp16 pairs the cosines were 0.999995, 0.999973, 0.999954, 0.999818 and 0.999967 on the five fixtures. These logits come from the prompt kernels with bfloat16 scales (at most 5.8 % of a quantisation step of weight error, 2.2 % on average); only the last layer of the last token and lm_head use the fp16 pairs (the scale is exact, the bias is at most 0.68 % of a step off, 0.14 % on average). With the whole prompt fed one token at a time through the single-token kernels (a build of `tests/forward_driver.c` with blocks of 1) the cosine is 1.000000 on the 159- and 454-token fixtures and the largest logit difference 0.026 and 0.049, so the remaining difference from llama.cpp is the bfloat16 rounding in `mh`.

## Numbers

Apple M4 Pro, 48 GB, High Power mode (`pmset -g` `powermode 2`), 10 threads, 2026-12-19. Single-token decode encodes all 52 layers, the final norm, lm_head and the logit scale and soft cap into one command buffer (one commit and wait per token); the CPU only samples from the logits. Q, K, V and the attention gate are four `mv256` dispatches with no barrier between them, as are the MLP gate and up.

`build/asm-llm --tokens "$(cat tests/fixtures/gen/NN.ids)" -n 32 --temp 0`, default context 131072, `powermode 2`, best of 3 (the three runs differ by less than 1 %); in brackets the build before the fp16 pairs and the `ar16` single-token attention, then llama.cpp and MLX on the same Mac (measured earlier the same day, not run again):

- 159-token prompt: prefill 126.09 tok/s, decode 17.37 tok/s (20 tokens, then `<|eot|>`) (125.88 and 15.25; 122.2 and 15.87; 119.7 and 14.44)
- 454-token prompt: prefill 122.81 tok/s, decode 17.31 tok/s (122.73 and 15.21; 120.0 and 15.84; 115.1 and 13.41)
- 1328-token prompt: prefill 127.82 tok/s, decode 17.12 tok/s (127.84 and 14.58; 125.1 and 15.73; 119.0 and 13.61)
- 3161-token prompt: prefill 127.54 tok/s, decode 16.99 tok/s (127.54 and 13.90; 123.6 and 15.21; 112.6 and no decode figure)
- 5162-token prompt: prefill 126.48 tok/s, decode 16.91 tok/s (126.43 and 13.59; 121.7 and 15.25; 112.8 and 13.39)
- 1328-token prompt, `powermode 2`: peak resident set 16.18 GB, peak memory footprint 0.14 GB (`/usr/bin/time -l`)

A decode token after the 5162-token prompt takes 59.1 ms, 2.7 % more than the 57.6 ms after the 159-token prompt (before: 73.6 against 65.6 ms, 12 %).

Drafts over HTTP (`PORT=11612 CTX=16384 node ../lib/server/server.mjs`, streamed, temperature 0, `reasoning_effort` low, `powermode 2`, rate from the first to the last delta, one run each): a request to return the 154-line `../lib/tests/bench_attn.c` with the function `uni` renamed to `uniform` (2563 prompt tokens, 2443 generated) takes 143.9 s at 16.97 tok/s with `DRAFT=0` and 31.5 s at 77.46 tok/s with drafts, 2051 of 2107 drafted tokens accepted, the same text, equal to the file with the name replaced; the first delta comes after 20.5 s and 20.4 s. Before the changes above a request of 2564 prompt tokens measured 13.81 and 74.51 tok/s. In `tests/draft_test.mjs` (`powermode 2`) the repeat prompt runs at 17.4 tok/s without drafts and 82.8 tok/s with (81 of 81 accepted), the plain one at 17.5 and 17.5. A drafted block is computed with the bfloat16 scales of `mq` and a single token with the fp16 pairs; the ids are equal on both prompts of `draft_test` and the text is the same in the edit request.

In Low Power mode (`powermode 1`) the same binary before the changes of this section measured: prefill 85.25, 75.02 and 70.53 tok/s and decode 10.24, 9.91 and 9.47 tok/s on the 159-, 454- and 1328-token prompts; over HTTP (`make serve`, streamed) "What is the capital of France?" with `reasoning_effort` low, 159 prompt tokens, first delta after 2.34 s, 68 tokens in 8.9 s, and the same request again at temperature 0 reuses the 159 cached tokens and answers after 0.32 s with the same 19 tokens.

## Against llama.cpp and MLX

One session on 2026-12-19, High Power mode, each engine alone on the machine, run one after the other by a separate measuring pass. llama.cpp is master of that day built with Metal, on the same GGUF, through a 60-line program on `libllama` that feeds the prompt ids and decodes 32 tokens greedily (best of 2). MLX is mlx-vlm 0.8.5 with `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`, a different 4-bit quantisation of the same model, driven the same way from Python (better of 2). Ours is `build/asm-llm --tokens ... -n 32 --temp 0`, best of 3. Ours, llama.cpp, MLX:

- 159-token prompt: prompt 125.76, 122.2, 120.7 tok/s; decode 17.35, 15.89, 14.62 tok/s
- 454-token prompt: prompt 122.90, 121.0, 116.4 tok/s; decode 17.32, 15.87, 14.09 tok/s
- 1328-token prompt: prompt 127.88, 125.8, 120.5 tok/s; decode 17.16, 15.75, 13.80 tok/s
- 3161-token prompt: prompt 127.56, 124.9, 117.7 tok/s; decode 16.99, 15.58, 13.72 tok/s
- 5162-token prompt: prompt 126.74, 123.5, 114.4 tok/s; decode 16.93, 15.40, 13.69 tok/s

Over HTTP, `make serve` against `llama-server -ngl 999 -fa on --jinja`, streamed, temperature 0, `reasoning_effort` low, a random number in front of the user text so that no request repeats; ours, llama.cpp:

- 167-token chat, 64 tokens, best of 3: first token 1737 ms, 696 ms; decode 19.66, 16.14 tok/s. llama.cpp keeps the system prompt of the previous request; this server reuses a cached prompt only when the new prompt continues it, so it processed all 167 tokens (`cached` 0).
- 1343-token chat, 128 tokens, best of 2: first token 10.57 s, 10.09 s; decode 18.19, 15.59 tok/s; whole request 17.5 s, 18.2 s
- file edit (the 155-line `../lib/tests/bench_attn.c` with `uni` renamed, 2575 prompt tokens, 2471 and 2478 generated), one run: first token 20.4 s, 21.3 s; decode 78.69, 14.69 tok/s; whole request 51.8 s, 189.9 s

The opencode task was not measured on `llama-server`: in one attempt the server was stopped during the task, in the other opencode sent no request in 25 minutes.

## Profile

`--profile` commits and waits after every stage of this model, so each stage gets its own time; without the flag a stage boundary costs one untaken branch. The numbers below are `powermode 2`. An empty command buffer takes 0.125 ms (decode) to 0.16 ms (prompt) to commit and wait, so in decode every stage carries that floor: the 679 command buffers of a profiled token take 149 ms against 58.4 ms for the one buffer of a normal token.

One decode token after a 1328-token prompt (`--tokens "$(cat tests/fixtures/gen/03.ids)" -n 33 --profile`, mean of 32 tokens): ms per token as measured, ms after the floor of 0.125 ms per command buffer is taken off, share of the 65.8 ms that remain:

- MLP gate+up: 37.70, 31.20, 47.4 %
- MLP down: 21.65, 15.15, 23.0 %
- q: 9.92, 3.42, 5.2 %
- o: 9.88, 3.38, 5.1 %
- attention gate projection: 9.85, 3.35, 5.1 %
- lm_head: 2.91, 2.78, 4.2 %
- norm and residual (`pn`, 105 per token): 14.68, 1.56, 2.4 %
- attention, 39 sliding layers (`ar16` and `aj`): 6.19, 1.32, 2.0 %
- SiLU and multiply: 7.68, 1.18, 1.8 %
- k: 7.36, 0.86, 1.3 %
- v: 7.30, 0.80, 1.2 %
- attention, 13 global layers: 2.06, 0.44, 0.7 %
- per-head norm and RoPE (`qn`): 6.74, 0.24, 0.4 %
- gate multiply (`gm`): 6.62, 0.12, 0.2 %
- soft cap: 0.17, 0.04, 0.1 %
- CPU: encoding 2.25 ms (with 679 command buffers), embedding row and RoPE table 0.003 ms, sampling 0.017 ms, output 0.14 ms

A stage alone in its command buffer runs slower than inside a token, so the 65.8 ms overstate the 58.4 ms of a normal token. The normal token, measured three other ways:

- Timestamps of the one command buffer per token (`GPUStartTime`, `GPUEndTime` and the CPU clock around encode, commit and wait, in a build of `../lib/gpu.S` made for this measurement, 159-token prompt): wall 57.3 to 59.6 ms per token, GPU busy 56.8 to 59.1 ms, GPU idle between two tokens 0.46 to 0.55 ms, of which encoding the 52 layers 0.24 to 0.26 ms, commit to GPU start 0.08 to 0.11 ms, GPU end to the return of the wait 0.08 to 0.12 ms, the rest sampling and output.
- A synthetic token (random weights of the model's shapes, the dispatches and barriers of `src/model.S`, 20 to 30 tokens interleaved in one process): the matrix products alone take 55.5 to 57.4 ms on average and 54.9 to 55.8 ms at best (13.67 GB at 245 to 249 GB/s); all other stages add 1.8 ms: `pn` 0.9, attention at 160 keys 0.7, `qn` 0.2, `gm` 0.14, SiLU 0.15, soft cap 0.05.
- Each small kernel with its barrier, back to back: `pn` 6.1, `qn` 2.7 to 3.2, `gm` 2.0 to 2.3, SiLU 2.4 to 2.7 microseconds; a token has 575 dispatch groups separated by barriers.

So a decode token after the 159-token prompt (57.6 ms) is 3 to 4 % above its matrix products: 1.8 ms of other stages and 0.5 ms of GPU idle.

Single-token attention, one layer of this model's shape on a random cache with a CPU reference check, microseconds at 159, 2048 and 5162 keys: the former `as16` and `aj` 43, 130 and 328 (with 64 splits 92 at 2048 keys, with 128 splits 190 at 5162); `ar16` with one query and `aj` 13.3, 29.4 and 61.2 with at most 16 splits, 46.2 and 135 with one 16-key block per split. `as16` ran one key at a time for 16 heads in each simdgroup, about 1.5 to 2 microseconds per key, and all 32 lanes computed the same two exponentials per key and head; `ar16` computes scores and values for 16 keys with 8 by 8 matrix products. With 2, 4 and 8 queries `ar16` is also fastest at 16 to 32 splits (2048 keys: 29.8, 47.5 and 71.9 at 16 splits against 59.1, 87.0 and 143.0 at 128), so every block of 1 to 8 tokens now uses at most 16.

One prompt block (`-n 1 --profile` on the first 512 and the first 2048 ids of fixture 04, an empty cache), ms per token and share; 512 tokens take 8.158 ms per token (measured before the last-layer shortcut), 2048 tokens 7.847 ms per token:

- MLP gate+up: 4.195 and 4.112 ms, 51.42 % and 52.40 % (165.1 ms per layer over the 51 full layers at 2048 tokens, 6.59 TFLOPS)
- MLP down: 2.157 and 2.084 ms, 26.44 % and 26.56 % (83.7 ms per layer, 6.50 TFLOPS)
- q: 0.481 and 0.435 ms, 5.90 % and 5.55 %
- attention gate projection: 0.461 and 0.429 ms, 5.65 % and 5.46 %
- o: 0.450 and 0.424 ms, 5.51 % and 5.40 %
- k: 0.059 and 0.035 ms, 0.72 % and 0.45 %
- v: 0.057 and 0.034 ms, 0.70 % and 0.43 %
- attention, sliding layers (`apw`): 0.041 and 0.103 ms, 0.50 % and 1.32 % (5.43 ms per layer at 2048 tokens)
- attention, global layers (`apw` without a window): 0.014 and 0.032 ms, 0.17 % and 0.41 %
- norm and residual: 0.078 and 0.055 ms, 0.96 % and 0.70 %
- SiLU and multiply: 0.075 and 0.055 ms, 0.92 % and 0.71 %
- gate multiply: 0.037 and 0.026 ms, 0.45 % and 0.33 %
- per-head norm and RoPE: 0.023 and 0.011 ms, 0.28 % and 0.15 %
- lm_head and soft cap: 0.006 and 0.002 ms
- empty command buffers (one per layer): 0.014 and 0.004 ms, 0.17 % and 0.05 %
- CPU: embedding rows and RoPE table 0.003 ms per token, encoding 0.008 and 0.003 ms, the slide 0.00 ms

The matrix products are 96.2 % of a 2048-token block and run at the rate of the kernel alone.

Kernel ceilings, `powermode 2`, `../lib/build/bench_mv` on random weights of the Nanbeige shapes: `mv` (`bench_mv 64`) qkv 234.9, o 233.8, gate_up 246.4, down 226.7, k alone 181.0 GB/s; `mh` (`bench_mv 64 2048 h`) qkv 6.58, o 6.57, gate_up 6.57, down 6.47 TFLOPS; `mq` (`bench_mv 64 8 q`) qkv 5.06, o 4.98, gate_up 5.34, down 4.85 TFLOPS. Back-to-back dispatches of the 6656 by 19968 product for 5 s hold 245 GB/s (`mv`) and 6.5 TFLOPS (`mh`, 512 tokens).

In `powermode 1` the GPU is power-limited after about one second of load: the same back-to-back dispatches start at 250 GB/s and 6.5 TFLOPS and settle at 150 GB/s and 3.9 to 4.2 TFLOPS, while `bench_mv`, whose runs are shorter than that, still reports 238 to 252 GB/s for `mv`; `bench_mv 64 N h` reports 4.40 TFLOPS at 160 tokens, 4.14 at 512, 3.83 at 2048. A decode token there took 99 ms with the scales per 64 weights, which is 14.9 GB at 150 GB/s. The 3161-token prompt profiled in `powermode 1` spends 95.9 % in the matrix products at 3.6 to 3.7 TFLOPS, 2.4 % in attention (sliding 1.73 %, global 0.66 %), 0.65 % in `pn`, 0.59 % in SiLU, 0.26 % in `gm`, 0.05 % on the CPU and nothing in the slide; two runs in a row gave 69.88 and 67.66 tok/s. So the lower prompt rate on long prompts in that mode (64.2 tok/s at 3161 tokens against 85 at 159) is the power limit on the matrix products, not attention, block size, the slide or CPU work. In `powermode 2` the rate does not fall with length.

## Measurements

All `powermode 2` unless a line says otherwise; decode rates are after the 159-token prompt, alternating binaries.

- Kept: in the last layer of a prompt block only K and V are computed for all tokens; q, the gate projection, attention, o and the MLP run for the last token alone through the single-token kernels, or not at all when no logits are wanted. Alternating old and new binaries, three runs each: prefill 123.26, 123.55, 123.50 against 125.40, 125.63, 126.11 tok/s at 159 tokens, 120.47, 120.45, 120.37 against 122.81, 122.81, 122.66 at 454, 125.38, 125.42, 125.39 against 127.75, 127.87 at 1328 (1.9 %); the logit cosines against llama.cpp are unchanged.
- Kept: drafts (see Numbers).
- Kept: one fp16 pair of scale and bias per 256 weights and the `mv256` kernel for single-token products and lm_head (0.516 bytes per weight instead of 0.5625). Alternating old and new binaries after the 159-token prompt: decode 16.44 and 16.59 against 15.08 and 15.06 tok/s (9.5 %); prefill 124.47 and 126.78 against 125.67 and 126.65.
- Kept: single-token attention through `ar16` and `aj` with at most 16 splits; `as16` is removed. Alternating: 17.07 and 17.10 against 16.57 and 16.56 tok/s after 159 tokens, 16.65 and 16.90 against 14.59 after 5162.
- Not kept: `pn` with float4 loads and the values held in registers between its three passes: 17.45, 17.49 and 17.43 against 17.32, 17.37 and 17.36 tok/s (0.6 %), 5.0 against 6.1 microseconds per dispatch, but the other summation order moved the logit cosines to 0.999996, 0.999965 and 0.999972, the second below the 0.999973 from before. A variant that keeps the summation order with the values in registers took 7.8 microseconds per dispatch.
- Not kept: the gate multiply folded into a join kernel (one dispatch and one barrier fewer per layer): 17.42, 17.47 and 17.49 against 17.45, 17.44 and 17.47 tok/s.
- Not built: SiLU folded into the gate and up products; the bound is the 2.4 to 2.7 microseconds of its dispatch and barrier, 0.13 ms per token, the size of the gate multiply that measured nothing.
- Not built: encoding the next token's command buffer while the GPU runs the current one, argument buffers, fewer bindings; encoding is 0.25 ms of the 0.5 ms the GPU idles between tokens (0.4 % of a token).
- Bench only, single-token attention, microseconds at 159, 2048 and 5162 keys: one threadgroup of 1024 threads per query head with the scores in device memory 8.0, 44.9 and 120 (each head reads K and V again, 85 MB per layer at 5162 keys); a split kernel with one thread per key for the scores and the softmax weights in threadgroup memory 70, 85 and 170 (512 loads of Q per key, about 55 microseconds per 32 keys in a simdgroup).
- Not built: a variant of `ar16` with two simdgroups per threadgroup for one token (16 rows; `ar16` runs four, two of them without rows); at 5162 keys the kernel is bound by the number of simdgroups, so the estimate is half of its 61 microseconds on the 13 global layers and a third of its 29 on the 39 sliding ones, about 0.75 ms per token after long prompts.
- Not built, bounded by removing the dispatch and its barrier from the decode path (timing only, the output is wrong; measured before the fp16 pairs, with the former `as16`): no gate multiply 15.27 and 15.28 tok/s against 15.24 and 15.24, so folding `gm` into `aj` gains at most 0.2 %; no SiLU pass 15.24 and 15.24, nothing to gain from folding it into gate+up; no post-attention `pn` 15.34 and 15.36 (0.7 %); no `qn`, `as16` and `aj` at all 15.83 and 15.92 (4.1 % for three dispatches that include the attention itself). In `powermode 1` the same four gave 9.86, 9.98, 10.15 and 10.07 against 10.13 and 9.93.
- One dispatch for q, k, v and the gate projection was not repeated: Nanbeige measured it equal for three tensors, and `k` alone runs at 181 GB/s here, so the bound is 5 microseconds per merged dispatch, 0.8 % of a token.
- `mv` with half-precision products (weights and activations as half4, float sums): 248 GB/s against 250 on the 6656 by 19968 product, back-to-back for 2 s (137 against 153 in `powermode 1`); not kept.
- `mv` with 8 rows per simdgroup: 223 GB/s against 251 (133 against 154 in `powermode 1`); not kept.
- `mh` with half-precision accumulators per 32 inputs, summed in float (timing only): 6.46 TFLOPS against 6.57 at 512 tokens (3.2 against 4.0 in `powermode 1`); not kept.
- Folding `gm` into `apw` and a faster SiLU were not tried: the two passes are 0.33 % and 0.71 % of a 2048-token block.
