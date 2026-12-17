# Nanbeige on Apple Silicon

An inference engine for Nanbeige4.3-33B, a dense 33B Llama-architecture model with 4-bit weights, on the shared assembly engine in [`../lib/`](../lib). Every block runs on the GPU through the Metal kernels in `../lib/gpu.metal`: prompt blocks of 32 to 2048 tokens, blocks of 2 to 8 tokens and single-token decode. The server drafts tokens from n-grams already in the context and verifies them in one block. `../lib/server/server.mjs` puts an OpenAI-compatible HTTP API in front of it.

`nanbeige/` holds only what differs from [Flint](../flint/README.md): `src/defs.h` (constants), `src/load.S` (tensor table), `src/model.S` (dense forward pass), `src/pretok.S`, `server/chat.mjs` (ChatML template, XML tool calls), scripts and fixtures. Design notes and the differences from Flint are in [PLAN.md](PLAN.md). Commands below run from `nanbeige/`.

## Requirements

- Apple Silicon with FEAT_DotProd, FEAT_FP16 and FEAT_I8MM, the Command Line Tools, `node` 20 or later.
- 32 GB of memory or more: the weights are 18.7 GB. The KV cache takes 208 KB per token of context (fp16, 52 layers, 8 key/value heads of 128), reserved for the whole context and touched as it fills.
- The model `Nurymanau/Nanbeige4.3-33B-MLX-4bit` at revision `604f4abb0d4ef97550aa76327dfc3953229b9d74` in `models/nanbeige-4.3-33b/` (`scripts/download.sh`), then `make tok`.

## Build and run

```sh
make tok && make
PROMPT='Explain RoPE in two sentences.' N=128 scripts/run.sh --temp 0
```

The flags are the shared engine's (`build/asm-llm -h`, see [Flint](../flint/README.md#running-the-engine-directly)), with these defaults: `-m models/nanbeige-4.3-33b`, `-c 65536` (at most 262144), the prompt wrapped as `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n` unless `--raw`. Generation stops at `<|im_end|>` (166101) or `<|endoftext|>` (166102).

## Server

```sh
make serve
```

`node ../lib/server/server.mjs` with `server/chat.mjs` listens on `http://127.0.0.1:11601/v1` and serves the model `nanbeige`. The prompt follows the template in `tokenizer_config.json`: the default system prompt, a tools block in the system message when `tools` are given, assistant turns with `<think>` reasoning, tool results as `<tool_response>` in a user turn, and generation that opens with `<think>\n`. Text before `</think>` comes back as `reasoning_content`; `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` comes back as `tool_calls` (values typed by the tool's JSON schema). There are no grammar masks: `tool_choice` `required` or a named function and `response_format` other than `text` return 400.

Prompt-lookup drafts: after each sampled token the engine looks for the longest earlier run of tokens (3 to 32) equal to the end of the context, takes up to 7 tokens that followed it as a draft, runs them with the sampled token as one block of 8 and samples from the logits of each position in order with the usual penalties, seed stream and logprobs. A draft token is accepted while the sampled token equals it; after the first other token the rest of the block is dropped and the cache length rolled back. A block whose first draft is rejected turns drafts off for 16 tokens, doubling up to 512 while that repeats. Requests with a grammar mask do not draft. `DRAFT=0` in the environment turns drafts off; with drafts, the engine prints `drafts: A of N accepted` per request on stderr. The block pass and the single-token pass sum in a different order, so logits differ in about the fourth decimal of a log probability: a sampled token can change where the draw falls that close to a boundary, and a greedy token where the top two are that close.

## Use with opencode

```sh
OPENCODE_CONFIG=/path/to/llm.asm-macos/nanbeige/opencode.jsonc opencode -m asm/nanbeige
```

The config defines `asm/nanbeige` (this engine, port 11601) and `mlx/default_model` (the reference, `mlx_lm.server --model models/nanbeige-4.3-33b --port 11602`; mlx-lm serves its command-line model under the id `default_model`), both with a 65536-token context and `max_completion_tokens` 8192.

## Checks

`make check` (`scripts/check.sh`, about 4 minutes, loads the model several times) runs the kernel tests, the tokenizer fixtures, the forward pass on the three fixtures in `tests/fixtures/gen/` (01 on the CPU path, 02 and 03 on the GPU path; logit cosine at least 0.999 and the same top token as MLX), greedy decoding of 32 tokens per fixture (at least the first 24 ids equal to MLX; the 18 tokens of 01 run as GPU blocks of 8, 8 and 2) and `tests/draft_test.mjs`: six requests of 96 tokens (a prompt that asks to repeat a file and a plain one, at temperature 0 and at 0.7 with seeds 1234 and 99) with `DRAFT=0` and with drafts must give the same ids; where they differ the test prints the token and passes only if every candidate probability at that position agrees within 0.002.

The fixtures come from MLX: `uvx --from mlx-lm python -I tools/mlxref.py models/nanbeige-4.3-33b tests/fixtures/gen/01.ids ...` writes `NN.logits` (fp32 logits after the prompt) and `NN.greedy` (32 greedy ids) next to each `NN.ids`. The prompts are ChatML user turns tokenized by this engine: a short question (18 tokens), `tests/fixtures/prompts/short.txt` (370 tokens) and the first 40 lines of `tests/fixtures/prompts/long.txt` (1487 tokens).

Agreement with MLX: logit cosine 0.999858 (01, CPU), 0.999972 (02, GPU), 0.999964 (03, GPU); largest absolute logit difference 1.11, 0.58, 0.73; greedy ids equal over all 32 tokens on the three fixtures.

## Numbers

Apple M4 Pro, 48 GB, High Power mode (`pmset` `powermode 2`), 10 threads. Single-token decode encodes all 52 layers, the last residual add, the final norm and lm_head into one command buffer (one commit and wait per token); the CPU only samples from the logits. Blocks of 2 to 8 tokens are encoded the same way.

Over HTTP against `mlx_lm.server` (mlx-lm 0.32.2) on the same files, 2026-12-17, both servers in one session, streamed, temperature 0, drafts on; ours vs mlx-lm. The chats are `tests/fixtures/prompts/short.txt`, `long.txt` and four copies of `long.txt` with a random first line, 64 tokens generated:

- 402-token chat, best of 2: first token 4.07 s vs 3.78 s, decode 18.69 vs 13.02 tok/s (14.93 and 12.72 in the other run; our rate depends on the drafts accepted)
- 2517-token chat, best of 2: first token 25.2 s vs 24.7 s, decode 14.03 vs 12.25 tok/s
- 9946-token chat, one run: first token 106.2 s vs 105.0 s, decode 12.21 vs 11.11 tok/s
- returning a 143-line C file with one function renamed (1744 prompt tokens, 1024 generated), one run: first token 17.7 s vs 16.6 s, decode 46.39 vs 12.51 tok/s
- prose (48 prompt tokens, 256 generated), one run: decode 13.80 vs 12.83 tok/s
- opencode 2.1.4, `opencode run --auto "Fix the bug in calc.py so add returns the sum. Edit the file."` on a two-line file, one run: fixed and verified in 185 s vs 211 s, 4 model turns each

`build/asm-llm --tokens "$(cat tests/fixtures/gen/NN.ids)" -n 64 --temp 0`, measured 2026-12-17 with a browser running on the machine, alternating with the binary of the commit before the `ap` and block kernels (in brackets), best of 3 (of 7 on the 1487-token prompt):

- 370-token prompt: prefill 370 tok in 3764 ms (98.29 tok/s), decode 64 tok 13.26 tok/s (97.65 and 13.24)
- 1487-token prompt: prefill 1487 tok in 14734 ms (100.92 tok/s), decode 64 tok 13.02 tok/s (99.46 and 12.99); peak resident set 19.40 GB, peak footprint 0.86 GB (19.40 and 0.87)
- 10403-token prompt, `-c 16384`, one run: prefill 10403 tok in 112907 ms (92.14 tok/s), decode 64 tok 11.62 tok/s (85.87 and 11.54)

The 64 greedy ids are the same as before on the three prompts.

One decode token (`build/forward_driver` on a 1-token prompt) takes about 80 ms: 1 ms to encode, the rest waiting on the GPU. Moving lm_head (3.4 ms/token on the CPU at 194 GB/s) into the decode command buffer raised decode, alternating old and new binaries, best of 3, from 12.11 to 12.48 tok/s on the 370-token prompt and from 10.96 to 11.15 tok/s on the 1487-token prompt.

Single-token attention runs as two kernels. `as` cuts the keys of each KV head into blocks (keys / 16, at least 4, at most 32); one simdgroup per block reads each K and V row once for the 7 query heads of the group and writes a partial output, sum and maximum per head. `aj` merges the blocks per query head. One layer on a random cache with a CPU reference check (`../lib/build/bench_attn KEYS`), microseconds: 17.6 at 370 keys, 39.5 at 1487, 234 at 10403, 360 at 16384, 1381 at 65536, against 72, 269, 1795, 2813 and 11096 for the `attn` kernel. At 10403 keys 16 blocks take 374, 32 take 234, 64 take 248, 128 take 287 and 256 take 341; 32 is also the fastest count at 1487, 16384 and 65536 keys.

A 10403-token prefill (`build/forward_driver` with context 16384) takes 112.2 s and spends on the GPU: gate_up 52192 ms, down 26586, attention 12277, qkv 11004, o 8561 (123.5 s with the `attn` kernel: 53051, 27221, 21711, 11180, 8594; 135.3 s with the `mm` kernel: 59513, 30212, 21677, 12541, 9656). A 1487-token prefill with the `mm` kernel spent gate_up 8646 ms, down 4407, qkv 1824, o 1392, attention 514.

The `mh` kernel carries the prompt matrix products of this model (`_gpu_matmul4_64h`, group 64 only). It has the layout of `mm` with 16-bit tiles and float accumulation: the weight tile in half precision, stored transposed, and the activation tile in bfloat16, which has the range of float. `../lib/build/bench_mv 64 1487 h`, TFLOPS: qkv 6.53, o 6.51, gate_up 6.53, down 6.48, against 5.73, 5.74, 5.62, 5.59 for `mm` in the same session. On o, a bfloat16 weight tile measured 6.36, 64 inputs per step 5.23, 16 inputs per step 6.09, and 64-token tiles with 16 accumulators per simdgroup 5.78. The bench input holds values of 1e6; the result is checked against the bfloat16 rounding bound (2.2e-3 of the sum of magnitudes).

Prompt attention is the `ap` kernel, a port of MLX `steel_attention` as MLX dispatches it for a 128-wide head without NAX: one threadgroup of 4 simdgroups per 32 queries of one head, the Q tile and a K or V tile of 16 keys in threadgroup memory as half, 8 by 8 float fragments, the softmax in registers with `exp2`, the causal bound per query block. K and V of the block are written to the cache before the dispatch, so the kernel reads one buffer. `../lib/build/bench_attn 10403 2048 40` (2048 queries at the end of 10403 keys, checked against a CPU reference to 1e-3): 82.1 ms best and 82.4 ms mean over 40 s of back-to-back dispatches, against 143.5 and 146.3 for `attn`; 9.3 ms at 2048 keys. MLX 0.32.5 `scaled_dot_product_attention` in bfloat16 on the same machine: 82.9 ms, 85.0 ms sustained, 9.5 ms. That is 6.7 TFLOPS, above the 6.5 of `mh`, so one K and V read for the 7 heads of a group was not tried. A float Q tile measured 96.4 ms and a bfloat16 one 82.2 ms. An earlier kernel of our own design (8 tokens by 7 heads per threadgroup, the head dimension split over two simdgroups, K and V tiles of 32 keys) measured 4.25 TFLOPS against 3.78 on a cool machine and 3.5 against 3.5 under sustained load.

Blocks of 2 to 8 tokens use row versions of the single-token kernels: `nr` (RMSNorm), `rr` (RoPE and cache store), `ar` with `aj` (attention) and `mq` (matrix product); a longer tail is cut into blocks of 8. `mq` follows MLX `affine_qmv_mma`: 16 output rows per threadgroup, 4 simdgroups that each take every fourth run of 128 inputs, weights dequantized in registers, float activations read from device memory, 8 token columns per pass. `../lib/build/bench_mv 64 8 q`, microseconds per layer for 8 tokens against `mv` for one: qkv 208 and 152, o 164 and 122, gate_up 927 and 707, down 509 and 368 (5.0 to 5.45 TFLOPS), 1.34 times in total. With 2 or 8 simdgroups per threadgroup gate_up took 938; with 8 or 32 rows per threadgroup 1105 and 1220; 16 token columns per pass took 2679 (3.77 TFLOPS), more than two passes of 8, so a block holds at most 8 tokens. `ar` flattens the 7 heads of a KV head times the tokens into rows, 32 per threadgroup, and cuts the keys into at most 32 splits (256 threadgroups in total) that `aj` merges; its Q tile is float. 8 queries, microseconds per layer (`../lib/build/bench_attn KEYS 8`): 53 at 370 keys, 93 at 1487, 550 at 10403, against 17.6, 39.5 and 234 for one query. One block on an empty cache (`build/forward_driver` on an n-token prompt), milliseconds, mean of 2: 84 for 1 token, 113 for 2, 112 for 4, 114 for 8 (1.37 times one token), 209 for 16, 402 for 31; before, with blocks of 4 and 8 on the CPU: 85, 159, 291, 554, 1094, 2220.

Drafts over HTTP (`PORT=11611 node ../lib/server/server.mjs`, streamed, temperature 0, rate from the first to the last token), `DRAFT=0` against drafts. A request to return a 143-line C file with one function renamed (1744 prompt tokens, 1024 generated): 12.84 and 47.48 tok/s, 793 of 848 drafted tokens accepted, the same text; the run straight after the one without drafts gave 39.06 tok/s and a first token after 28.6 s instead of 17.3 s. A prose request (48 prompt tokens, 256 generated), twice per server: 13.18 and 13.23 tok/s without drafts, 13.83 and 13.85 with (13.42 and 13.42 in the slower run), 13 of 42 accepted, the same text. Minimum match lengths of 2 and 5 tokens gave 43.0 and 42.1 tok/s on the edit request against 47.3 for 3 in the same session. In `tests/draft_test.mjs` five of six requests give the same 96 ids with and without drafts; at temperature 0.7 with seed 1234 the repeat prompt differs at token 26, where the two candidates have log probabilities -0.63878 and -0.95345 without drafts and -0.63927 and -0.95284 with.

Encoding the next single-token command buffer while the current one runs, and committing it after sampling, measured 13.09 and 12.90 tok/s against 13.04 and 12.93 on the 370-token and 1487-token prompts (best of 3 and of 2); it was not kept.

The `mm` kernel (prompt 4-bit matrix product, 64 rows by 32 tokens per threadgroup, 32 inputs per step with the weights dequantized to float in threadgroup memory) on random weights, `make -C ../lib bench`, 1487 tokens, best of 3, TFLOPS at group 64: qkv 5.79, o 5.76, gate_up 5.77, down 5.67 (5.20, 5.17, 5.18, 5.15 with the previous kernel, which kept integer weights in half precision and applied scales per 32 inputs from a second accumulator); at group 32 the same within 2%. A half-precision weight tile (dequantized `q*s+b`) reached 6.5 TFLOPS but misses the 1e-4 error bound of Flint `gputest` on down_proj (1.5e-4), and a half-precision activation tile overflows on the x1e6 input test; neither was kept.

The `mv` kernel (single-token 4-bit matrix-vector product, four rows per simdgroup) on random weights, `make -C ../lib bench`, best of 3, GB/s counting weights, scales and biases, with q, k, v and gate, up dispatched together as in decode: qkv 240, o 237, gate_up 254, down 244; k alone 173 (dispatch overhead bound). One dispatch for q, k, v and one for gate, up (a kernel taking all three tensors) measured the same, qkv 239 and gate_up 252 against 242 and 252.5 dispatched separately, and decode the same (12.46 and 11.09 tok/s), because the concurrent encoder already overlaps the separate dispatches; it was not kept.
