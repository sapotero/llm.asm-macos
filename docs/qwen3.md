# Qwen3-0.6B on the CPU

`build/asm-llm` runs Qwen3-0.6B with Q8_0 weights on Apple Silicon. It is a native Mach-O binary written in AArch64 assembly: multi-threaded, with batched prompt processing, greedy or temperature sampling, a reasoning mode, a chat that keeps its KV cache, and a per-operation profiler. It is the macOS port of Phase 01 (`01-qwen3-inference`) of [llm.asm](https://github.com/alesha-pro/llm.asm).

Back to the [repository README](../README.md). Commands run from the repository root. Speed is under [Numbers](#numbers), the test suite under [Tests](#tests).

## Requirements

- Apple Silicon Mac in a native arm64 shell, with FEAT_DotProd, FEAT_FP16 and FEAT_I8MM.
- Command Line Tools (`clang`, `make`, `lldb`) and `curl`.
- `models/Qwen3-0.6B-Q8_0.gguf` from `Qwen/Qwen3-0.6B-GGUF`, 639,446,688 bytes; the prepare script downloads it.
- `uv`, only for the llama.cpp comparison.

## Quick start

```sh
scripts/prepare.sh --download
make
scripts/run.sh
scripts/run.sh chat
```

`prepare.sh` prints one `ok` or `MISSING` line per item and exits non-zero when something is missing. With `--download` it fetches the GGUF when it is absent or has the wrong size, and it runs `make convert` when the `.asmbin` is missing. `make` builds `build/asm-llm`.

`scripts/run.sh` answers one prompt, by default `Explain how a CPU cache works in 3 concise sentences.` with 128 new tokens on one thread per P-core. `scripts/run.sh chat` starts the chat with `-n 4096`, so answers are limited only by the context. Both read `MODEL`, `N` and `T` from the environment (the one-shot form also `PROMPT`) and pass any further arguments to the engine:

```sh
PROMPT="Hi" N=16 scripts/run.sh --temp 0.7 --seed 7
T=4 scripts/run.sh chat --think -c 4096
```

Without the script: `build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Hi" -n 16`.

## Converting the model

`make convert` builds `build/gguf2asmbin` from `tools/gguf2asmbin.c` and writes `models/qwen3-0.6b-q8_0.asmbin` (643,469,504 bytes) in about 3 seconds. Nothing is quantized again: each Q8_0 block of the GGUF (an fp16 scale and 32 int8 values) is copied, and each row is regrouped as all its int8 values followed by all its scales.

The converter then checks the new file against the GGUF: every row dequantized bit-exact, every norm vector, the tokenizer section and the header byte-exact. On a mismatch it deletes the file and exits non-zero. `build/gguf2asmbin --verify models/Qwen3-0.6B-Q8_0.gguf models/qwen3-0.6b-q8_0.asmbin` repeats the check. Only this model family is accepted: GGUF v3, architecture `qwen3`, tied embeddings, GPT-2 style BPE, and the expected tensor names, types and shapes.

## Building

`make` assembles the nine `.S` files in `src/` with clang and links a stripped binary. libSystem is used only outside the hot loops: files and `mmap`, pthreads, `os_sync_wait_on_address`, `strtol`, `strtof`, `getline`, `dprintf`, and `pow`, `cos`, `sin` for the RoPE table. `make debug` rebuilds with `-g` and without stripping, `make -B` returns to the stripped build, and `make clean` removes `build/`.

## Flags

- `-m <model.asmbin>` model file, required
- `-p <prompt>` prompt text, default `Hello!`; with `--chat` it becomes the first turn
- `-n <count>` maximum new tokens per answer, default 128
- `-t <threads>` default `hw.perflevel0.physicalcpu` (10 on the test machine), at most 64
- `-c <tokens>` context length, which sizes the KV cache; default 2048, at most the model's 4096
- `--chat` multi-turn chat on stdin
- `--think` leave the empty think block out of the template, so the model reasons between `<think>` and `</think>` before answering
- `--raw` encode the prompt as is, without the chat template
- `--tokens <csv>` exact token ids instead of a prompt; one-shot only
- `--temp <float>` temperature; 0 (the default) or less means greedy
- `--topp <float>` sampling cut-off, default 0.95, used only when `--temp` is above 0
- `--seed <uint>` random seed, default 42; 0 becomes 1
- `--print-tokens` `PROMPT_TOKENS:` and `GEN_TOKENS:` as csv on stderr
- `--dump-logits <path>` the fp32 logits after prefill (151,936 values); in chat mode the file is rewritten every turn
- `--profile` time per operation for prefill and decode on stderr
- `--prefill-block <n>` prompt tokens per forward pass, 1 to 64, default 64
- `-h`, `--help` the usage text

The answer streams to stdout. Stderr gets `[asm-llm] prefill: N tok in X ms (Y tok/s)` and `[asm-llm] decode : N tok in X ms (Y tok/s, threads=T)`; the decode rate counts the forward passes after the first generated token. A bad argument, model or prompt exits with code 1 and `error: ...` or the usage text.

The template is `<|im_start|>user\n`, the text, `<|im_end|>\n<|im_start|>assistant\n`, then the empty think block `<think>\n\n</think>\n\n`. Generation stops at `<|im_end|>`, `<|endoftext|>`, `-n` or the end of the context.

## Chat

Each line on stdin is one user turn; surrounding blanks are trimmed and empty lines skipped. The prompt `asm-llm> ` and status lines go to stderr, answers to stdout. A turn's tokens are appended at the current KV cache position, so earlier turns are never recomputed, and the decode line ends with `ctx=X/N`, the used and total cache positions.

- `/clear`, `/new` and `/reset` forget the history.
- `/think` and `/nothink` switch the think mode for the following turns.
- `/quit`, `/exit`, `exit` or Ctrl-D leave with exit code 0.

When the history plus the new turn plus 64 tokens of room reach `-c`, the engine prints `[chat] context full, resetting KV-cache` and answers with an empty history. A single turn longer than the context is skipped with an error. Waiting for input costs no CPU.

## Server

`make serve` (`node server/server.mjs`, Node 20 or later, standard library only) puts an OpenAI-compatible API on `http://127.0.0.1:11500/v1`: `GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/completions`, with or without `stream`. It accepts `max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `seed` and `stream_options.include_usage`; a `reasoning_effort` other than `none` turns on `--think`. `PORT`, `MODEL`, `ENGINE`, `CTX` (default 4096) and `T` (threads, default the engine's) change the defaults.

Each request runs one `build/asm-llm -p` process, one request at a time; the weights are mmap'd, so after the first request the start costs milliseconds. `-p` takes a single user turn and `--raw` does not turn `<|im_start|>` back into a special token, so the messages before the last user message are folded into that turn as plain text (`Instructions:`, `User:`, `Assistant:`), and no KV cache is kept between requests. `make servertest` runs `server/server-test.mjs` against a fake engine.

```sh
curl -s localhost:11500/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a CPU cache in one sentence."}]}'
```

## How it works

### Forward pass

`model_forward` takes up to 64 token ids and their first position: prompt tokens in blocks, generated tokens one at a time. For each token: one embedding row, then in each of the 28 layers RMSNorm, one fused q+k+v matmul (4096 rows), per-head QK-norm, RoPE, a store into the fp32 KV cache laid out `[layer][kv_head][position][128]`, attention, o_proj, RMSNorm, one fused gate+up matmul (6144 rows), SiLU and down; finally the norm and the LM head on the tied embedding (151,936 rows).

Activations are quantized to int8 once per matmul. `matmul_q8_rows` reads 2 weight rows per pass, 128 bytes per row per step; attention reads 4 cached positions per pass.

### Batched prefill

Within a block each layer reads its weights once for all tokens. Each token row is quantized with `quantize_x_q8`, and `pack_q8_pairs` interleaves two tokens. In `matmul_q8_tokens` one `smmla` (FEAT_I8MM) multiplies 16 bytes of 2 weight rows by 16 bytes of 2 tokens into 4 int32 sums; a pass over a chunk of rows covers 8 tokens with 16 fp32 accumulators in registers. Every (row, token) result uses the float operations of `matmul_q8_rows` in the same order, so logits do not depend on `--prefill-block`. The final norm and LM head run only for the last token. The shape check requires dim, hidden size and head_dim to be multiples of 128 (here 1024, 3072 and 128).

### Threads

The main thread is worker 0; `-t` minus 1 pthreads are created once, all at QoS user-interactive. A job's units (matmul rows, attention heads or tokens) are split into one contiguous range per thread, so each thread streams its weights sequentially. A thread takes its range in 4 chunks of at most 1024 rows and, when done, takes chunks from the others, so a slow core does not hold up the job. Idle workers poll 65,536 times with `yield`, then sleep in `os_sync_wait_on_address`. Each row and head is always computed by one thread in a fixed order, so output is byte-identical for any `-t`.

### Sampling

Greedy decoding takes the first largest logit. With `--temp` above 0 (`src/sample.S`): logits are scaled by 1/temp and softmaxed, and a 24-bit uniform u is drawn from xorshift64* (shifts 12, 25, 27, multiplier 0x2545F4914F6CDD1D). Tokens below `max probability * (1 - topp)` are dropped, and the first token where the running sum of the kept probabilities reaches `u * kept sum` wins. So `--topp` cuts relative to the most likely token; it is not a nucleus over sorted probabilities. The sampler runs on the main thread in index order, so a seed gives the same text for every `-t`. It costs 0.18 ms per token: at `-t 4`, `--temp 0.7 --topp 0.9` decodes 128 tokens at 283.86 tok/s against 298.19 tok/s greedy.

## Debugging and profiling

`make debug`, then `lldb build/asm-llm -- -m models/qwen3-0.6b-q8_0.asmbin -p Hi -n 2 -t 1 --temp 0.7` stops on symbols and shows `.S` lines; `-t 1` keeps all work on the main thread. Break on `model_forward`, `sample_top_p`, `run_tokens`, `tok_build_prompt` or `matmul_q8_rows`, or on a line with `breakpoint set -f main.S -l 300` (labels starting with `L` are not symbols). Without a debugger, `--print-tokens`, `--dump-logits` with `build/logitcmp a.bin b.bin`, and `tests/parity.sh "<prompt>"` locate most problems; `sample asm-llm 5 -file build/sample.txt` gives a call tree even on the stripped build.

`--profile` prints one block for prefill and one for decode per run or chat turn: per operation the time, its share, the number of calls, the time the main thread waited for the pool, and GB/s for matmuls. Time comes from `cntvct_el0` (1 GHz here) via `prof_lap` in `src/prof.S`. Compiled in but off, it costs nothing measurable (289.77 against 289.87 tok/s without the code, `-t 10`). In decode the five matmuls take 86% of the time and attention about 10%. In prefill of a 238-token prompt at `-t 4` the four layer matmuls take 83% at 7.5 GB/s of weights and attention 12%: block prefill is limited by computation, not memory.

## Numbers

Apple M4 Pro, 10 P-cores and 4 E-cores, 48 GB, macOS 26.5.2, High Power mode (`pmset -g`: `powermode 2`), 2026-11-30.

### Memory bandwidth

`scripts/speed_test.sh` (about 20 seconds) builds `build/bwprobe` from `tools/bwprobe.c`, reads 32 GiB from a 1 GiB buffer with 128-bit loads, best of 3, and saves the output to `build/speed_test.txt`; `make bwprobe` runs the probe alone. Results: 88.92 GB/s on 1 thread, 227.30 GB/s on 4, 238.43 GB/s on 10, peak 244.46 GB/s on 13 (1 GB = 1e9 bytes). With 643,469,504 bytes read per token, the decode ceiling is 379.9 tok/s at peak and 138.2 tok/s on 1 thread. It assumes one pass over the weights per token and nothing else.

### Decode

`make bench` (`scripts/bench.sh`) runs the probe once, then the engine `RUNS` times per thread count in rotation, and prints median decode and prefill tok/s, GB/s of weights, and the share of the probe and of the ceiling. Variables: `THREADS` (default `1 4 14`), `RUNS` (5), `N` (256), `PROMPT`, `MODEL`, `CEILING_GBS` (244.46).

256 new tokens, median of 5 runs:

- `-t 1`: 98.19 tok/s, 63.2 GB/s of weights, 73% of the probe, 26% of the ceiling
- `-t 4`: 275.32 tok/s, 177.2 GB/s, 78% of the probe, 72% of the ceiling
- `-t 6`: 302.01 tok/s
- `-t 8`: 311.70 tok/s
- `-t 10`: 308.71 tok/s, 81% of the ceiling
- `-t 12`: 274.84 tok/s
- `-t 14`: 253.77-260.24 tok/s

The E-cores slow decode down, so the default thread count is the number of P-cores.

### Prefill

238-token prompt, median of 5 runs, with `--prefill-block 64` and with `--prefill-block 1`:

- `-t 1`: 252.36 and 133.19 tok/s
- `-t 4`: 925.19 and 370.07 tok/s
- `-t 14`: 1786.08 and 303.68 tok/s

### Compared with llama.cpp

`scripts/compare_llamacpp.sh` runs `build/asm-llm` and the llama.cpp CPU backend on a 25-token prompt and on `tests/long_prompt.txt` (238 tokens) and prints median prefill and decode tok/s per thread count (`THREADS` default `1 4 14`, `RUNS` 3, `N` 128). The llama.cpp side is `scripts/llamacpp_baseline.py`, [llama.cpp](https://github.com/ggml-org/llama.cpp) through `llama-cpp-python` 0.3.38 under `uv run`, with the same chat template, greedy decoding and one warm-up run (`--configs metal:10` runs it on the GPU instead). Same Q8_0 weights and prompt tokens, 128 new tokens, median of 3 runs, quiet machine.

Decode, asm-llm against llama.cpp, tok/s:

- `-t 1`: 103.97 against 83.37 (short prompt), 95.80 against 73.74 (long), about 1.25x
- `-t 4`: 269.63 against 168.05, 267.85 against 155.75, 1.6x to 1.7x
- `-t 14`: 272.76 against 132.31, 253.72 against 102.49, 2.1x to 2.5x

Prefill on the 238-token prompt: 252.39 against 219.00 tok/s on 1 thread (1.15x), 930.36 against 818.49 on 4 (1.14x), 1819.92 against 1019.17 on 14 (1.79x). On the 25-token prompt llama.cpp is ahead on 1 and 4 threads (198.74 against 209.37 and 591.67 against 716.32 tok/s) because a single 64-token block is only partly filled; on 14 threads asm-llm leads, 966.46 against 615.93 tok/s.

## Tests

### make test

`build/test_kernels` (`tests/test_kernels.c`) prints 18 `ok` lines and exits non-zero on any failure. Each kernel is compared with a double-precision C reference on random data (fixed seed) and on zeros, all-equal, huge (1e15), tiny (1e-20) and negative inputs.

- Max error, bound 1e-6: exp 2.1e-7, softmax 6.5e-7, silu 3.0e-7, rmsnorm 2.0e-7, rope 1.1e-7, vec_add 6.0e-8, saxpy 5.9e-8, dot 2.9e-8. Matmul 1.4e-7 (bound 1e-5); dequant 0; quantize bit-exact with the C rule; matmul output bit-identical over 480 random splits of the row range.
- `matmul_q8_tokens`: 924 cases with K from 128 to 3072 and 2 to 64 tokens, max error 1.449e-07, all bit-identical to `matmul_q8_rows`; 216 random splits bit-identical.
- `sample_top_p`: 960 draws against a scalar C model; token, generator state and probability buffer bit-identical.
- Size contract: K a multiple of 128 with tokens in pairs for `matmul_q8_tokens` and `pack_q8_pairs`; K a multiple of 32 for `quantize_x_q8`, `matmul_q8_rows`, `dequant_row_q8`; n a multiple of 16 for `rmsnorm_f32`, `vec_add_f32`, `dot_f32`, `saxpy_f32`, of 4 for `silu_mul_f32`; head_dim a multiple of 8 for `rope_apply_f32`; any n for `softmax_f32` and `exp_f32`.
- `matmul_q8_rows` on one thread over 256 MiB of weights: 83.7 GB/s at K=1024, 80.8 at K=2048, 73.2 at K=3072, against 97.6 GB/s for a plain 128-bit read of the same buffer.

### make parity

`make ref` builds `build/ref` from `tests/ref.c`, a scalar single-threaded C implementation that reads the same `.asmbin`: tokenizer, chat template, full forward pass with KV cache, greedy decoding. Flags: `-m`, `-p`, `-n`, `--act fp32|q8`, `--raw`, `--tokens <csv>`, `--print-tokens`, `--dump-logits <path>`. In `--act q8` mode (the default) it quantizes activations per 32 values like the engine, and its float operations follow the order of the NEON kernels, so its logits are bit-identical to the engine's.

`tests/parity.sh [prompt]` runs `ref` in q8 mode and `build/asm-llm --prefill-block 1` with 64 greedy tokens and compares prompt tokens, leading greedy tokens, and the last prefill logits (max and mean abs diff and cosine, via `tests/logitcmp.c`). It fails on any token difference, a max abs diff of 1e-3 or more, or a cosine of 0.9999 or less. `tests/parity.sh --block [prompt]` compares `--prefill-block 1` with `--prefill-block 64` the same way. `make parity` runs both on the default prompt. On the default prompt and on `Hi` both report equal prompt tokens (25 and 13), all greedy tokens equal (55 and 9), max abs diff 0, `parity: OK`.

### Determinism

Text, token ids and dumped logits are byte-identical across `-t 1`, 4 and 14, and across `--prefill-block` 1, 2, 3, 5, 7, 8, 9, 63 and 64 (238-token prompt). With `--temp 0.7 --topp 0.9 --seed 42` and 128 tokens, two runs and `-t 1` against `-t 10` are byte-identical. In chat, the 16 tokens of turn 2 of a two-turn conversation equal those of a single pass over the whole 75-token conversation given with `--tokens`.
