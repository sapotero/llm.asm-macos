# Nanbeige on Apple Silicon

An inference engine for Nanbeige4.3-33B, a dense 33B Llama-architecture model with 4-bit weights, on the shared assembly engine in [`../lib/`](../lib). Prompt blocks of 32 tokens or more and single-token decode run on the GPU through the Metal kernels in `../lib/gpu.metal`; short prompt blocks run on the CPU. `../lib/server/server.mjs` puts an OpenAI-compatible HTTP API in front of it.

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

## Checks

`make check` (`scripts/check.sh`, about 2 minutes, loads the model several times) runs the kernel tests, the tokenizer fixtures, the forward pass on the three fixtures in `tests/fixtures/gen/` (01 on the CPU path, 02 and 03 on the GPU path; logit cosine at least 0.999 and the same top token as MLX) and greedy decoding of 32 tokens per fixture (at least the first 24 ids equal to MLX).

The fixtures come from MLX: `uvx --from mlx-lm python -I tools/mlxref.py models/nanbeige-4.3-33b tests/fixtures/gen/01.ids ...` writes `NN.logits` (fp32 logits after the prompt) and `NN.greedy` (32 greedy ids) next to each `NN.ids`. The prompts are ChatML user turns tokenized by this engine: a short question (18 tokens), `tests/fixtures/prompts/short.txt` (370 tokens) and the first 40 lines of `tests/fixtures/prompts/long.txt` (1487 tokens).

Agreement with MLX: logit cosine 0.999858 (01, CPU), 0.999976 (02, GPU), 0.999966 (03, GPU); largest absolute logit difference 1.11, 0.54, 0.65; greedy ids equal over all 32 tokens on 01 and 03, over the first 28 on 02.

## Numbers

Apple M4 Pro, 48 GB, measured 2026-12-15 in High Power mode (`pmset` `powermode 2`), 10 threads. Single-token decode encodes all 52 layers, the last residual add, the final norm and lm_head into one command buffer (one commit and wait per token); the CPU only samples from the logits.

`build/asm-llm --tokens "$(cat tests/fixtures/gen/NN.ids)" -n 64 --temp 0`, best of 3:

- 370-token prompt: prefill 370 tok in 4238 ms (87.31 tok/s), decode 64 tok 12.48 tok/s; peak resident set 18.85 GB, peak footprint 0.31 GB
- 1487-token prompt: prefill 1487 tok in 16895 ms (88.01 tok/s), decode 64 tok 11.15 tok/s; peak resident set 19.40 GB, peak footprint 0.87 GB

One decode token (`build/forward_driver` on a 1-token prompt) takes about 80 ms: 1 ms to encode, the rest waiting on the GPU. Moving lm_head (3.4 ms/token on the CPU at 194 GB/s) into the decode command buffer raised decode, alternating old and new binaries, best of 3, from 12.11 to 12.48 tok/s on the 370-token prompt and from 10.96 to 11.15 tok/s on the 1487-token prompt.

The 1487-token prefill (`build/forward_driver models/nanbeige-4.3-33b tests/fixtures 03`) spends on the GPU: gate_up 8646 ms, down 4407, qkv 1824, o 1392, attention 514 (before the `mm` change below: 9533, 4870, 2027, 1547, 511).

The `mm` kernel (prompt 4-bit matrix product, 64 rows by 32 tokens per threadgroup, 32 inputs per step with the weights dequantized to float in threadgroup memory) on random weights, `make -C ../lib bench`, 1487 tokens, best of 3, TFLOPS at group 64: qkv 5.79, o 5.76, gate_up 5.77, down 5.67 (5.20, 5.17, 5.18, 5.15 with the previous kernel, which kept integer weights in half precision and applied scales per 32 inputs from a second accumulator); at group 32 the same within 2%. A half-precision weight tile (dequantized `q*s+b`) reached 6.5 TFLOPS but misses the 1e-4 error bound of Flint `gputest` on down_proj (1.5e-4), and a half-precision activation tile overflows on the x1e6 input test; neither was kept.

The `mv` kernel (single-token 4-bit matrix-vector product, four rows per simdgroup) on random weights, `make -C ../lib bench`, best of 3, GB/s counting weights, scales and biases, with q, k, v and gate, up dispatched together as in decode: qkv 240, o 237, gate_up 254, down 244; k alone 173 (dispatch overhead bound). One dispatch for q, k, v and one for gate, up (a kernel taking all three tensors) measured the same, qkv 239 and gate_up 252 against 242 and 252.5 dispatched separately, and decode the same (12.46 and 11.09 tok/s), because the concurrent encoder already overlaps the separate dispatches; it was not kept.

The measurements below were taken on 2026-12-14 in Low Power mode (`pmset` `powermode 1`), before decode moved into one command buffer; both engines are slower in that mode (Flint decodes at about 37 tok/s there against 103 tok/s in High Power mode).

On the 18-token prompt, decode on the CPU path (`--no-gpu`) measured 3.57, 3.54 and 3.49 tok/s at 8, 10 and 14 threads; the matrix products ran at 62 to 66 GB/s. Decode through the `mv` kernel measured 5.01 tok/s on the same prompt.

Over HTTP against `mlx_lm.server` (mlx-lm 0.32.2) on the same files, same mode, one chat request with `max_tokens` 128 and temperature 0, best of 3 (`tests/fixtures/prompts/short.txt` and `long.txt` with a random first line):

- 402-token chat: first token 8.37 s, decode 4.9 tok/s; mlx-lm 6.39 s, 7.7 tok/s
- 2517-token chat: first token 55.3 s, decode 4.0 tok/s; mlx-lm 43.2 s, 7.4 tok/s
- opencode 2.1.4, `opencode run --auto "Fix the bug in calc.py so add returns the sum. Edit the file."` on a two-line file: fixed and verified in 564 s (5 model turns); mlx-lm 343 s (4 turns)
