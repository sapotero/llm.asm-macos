# Flint on Apple Silicon

An inference engine for Flint, a 40B-parameter mixture-of-experts model with 4-bit weights, written in AArch64 assembly. Prompt processing runs on the GPU through Metal kernels driven from the assembly host; decode runs on the CPU. `../lib/server/server.mjs` puts an OpenAI-compatible HTTP API in front of the engine.

The model-independent kernels live in [`../lib/`](../lib) and are linked as `lib/build/libasmllm.a`; the command line, server protocol and profiler (`../lib/engine/`) and the HTTP server (`../lib/server/`) are shared too; `flint/` holds only what is specific to Flint (see [Layout](#layout)).

Back to the [repository README](../README.md). Commands below run from `flint/`. Before changing the code, read [RISKS.md](RISKS.md); the measured changes behind the current design are in [docs/experiments-cpu.md](docs/experiments-cpu.md) and [docs/experiments-gpu.md](docs/experiments-gpu.md).

## Quick start

```sh
scripts/prepare.sh --serve
```

The script prints one `ok` or `MISSING` line per requirement, downloads the model when it is missing, runs `make` and `make tok`, and starts the server on `http://127.0.0.1:11600/v1` (`PORT` changes the port). Without `--serve` it stops after the build. The server is ready when `GET /v1/models` answers.

## Use with opencode

With the server running:

```sh
OPENCODE_CONFIG=/path/to/llm.asm-macos/flint/opencode.jsonc opencode -m asm/flint
```

The config defines a provider `asm` with `baseURL` `http://127.0.0.1:11600/v1` (edit the port if you set `PORT`) and a model `flint` with a 131072-token context, the engine default, and `max_completion_tokens` 8192. The `apiKey` is a placeholder; the server does not check it. Tested with opencode v2.1.4 on a file-reading task.

## Requirements and model download

- Apple Silicon with FEAT_DotProd, FEAT_FP16 and FEAT_I8MM, the Command Line Tools (`clang`, `make`), `curl`, `shasum`, `node` 20 or later.
- 32 GB of memory or more: the weights alone are 25.05 GB. The first run after a reboot is slow while they are paged in.
- High Power mode. `prepare.sh` warns otherwise; Low Power mode decodes more slowly ([docs/experiments-cpu.md](docs/experiments-cpu.md#power-mode-and-thread-count)).

The model is Flint 1.1, `RecursiveSI/flint-v1.1-int4` at revision `9f9dcd02462e03e17d9a6c6ecee4885fde852697` (five shards), kept in `models/flint-v1.1/` outside version control. `scripts/download.sh` fetches it with `curl -L -C -`, so an interrupted download resumes, checks every file against its sha256, and skips files that are already correct. `make tok` turns `tokenizer.json` into `models/flint-v1.1/tokenizer.bin`, the index the tokenizer maps at startup.

## Running the engine directly

```sh
make tok && make
PROMPT='Explain RoPE in two sentences.' N=128 scripts/run.sh --temp 0
```

`scripts/run.sh` builds, then runs `build/asm-llm -m "${MODEL:-models/flint-v1.1}" -p "${PROMPT:-Hello!}" -n "${N:-256}"`, adds `-t "$T"` when `T` is set, and passes further arguments on. The answer goes to stdout, the `[asm-llm] prefill: ...` and `[asm-llm] decode : ...` timing lines to stderr. Generation stops at a stop token (ids 150001, 150003, 150005, 150018), at `-n`, or at the end of the context.

Flags, from the usage text in `../lib/engine/main.S`:

- `-m <dir>` model directory, default `models/flint-v1.1`
- `-p <prompt>` prompt text, default `Hello!`
- `-n <count>` maximum generated tokens, default 256
- `-t <threads>` at most 64; default the number of P-cores
- `-c <tokens>` context length, at most 262144, default 131072
- `--raw` do not wrap the prompt in `<|user|>...<|assistant|>`
- `--tokens <csv>` exact comma-separated token ids
- `--temp <float>` temperature, 0 is greedy, default 1.0
- `--topp <float>` top-p, default 0.95
- `--topk <int>` top-k, default 20
- `--seed <uint>` sampling seed, default 42
- `--print-tokens` print `PROMPT_TOKENS:` and `GEN_TOKENS:` to stderr
- `--dump-logits <path>` write the fp32 logits after the prompt to a file
- `--serve-stdio` serve requests on stdin and stdout, for the server
- `--profile` time per operation for prefill and decode, on stderr
- `--no-gpu` process the prompt on the CPU only
- `-h`, `--help` the usage text

## Server and API

`scripts/serve.sh` (or `make serve`) builds and runs `node ../lib/server/server.mjs`, which loads `server/chat.mjs` from the model directory given as its argument (default: the current directory). The server uses only the Node standard library, listens on `127.0.0.1`, and runs one engine child, `ENGINE` (default `build/asm-llm`) with `MODEL` (default `models/flint-v1.1`). `CTX` sets the context size in tokens (default 131072, at most 262144). Requests are served one at a time.

- `GET /v1/models` lists one model, `flint`.
- `POST /v1/chat/completions` accepts `messages`, `tools`, `tool_choice` (`auto`, `none`, `required` or a named function), `response_format` (`text`, `json_object`, `json_schema`), `stream` with `stream_options.include_usage`, `max_tokens` or `max_completion_tokens` (default 4096), `n` (1 to 128), `temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`, `frequency_penalty`, `stop` (a string or up to 4), `logprobs` and `top_logprobs` (0 to 20).
- `POST /v1/completions` takes a raw `prompt` with the same sampling fields; its output is never constrained.

Text inside `<think>` comes back as `reasoning_content`, tool calls as `tool_calls` with `arguments` as a JSON string, the rest as `content`. `usage.prompt_tokens_details.cached_tokens` counts prompt tokens reused from the previous request. A client disconnect or a `stop` match cancels generation. Bad input gets a 400 with an OpenAI error object.

```sh
curl -s http://127.0.0.1:11600/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "temperature": 0
}'
```

Every chat completion is constrained token by token by `server/grammar.mjs` (exported through `server/chat.mjs`). An assistant turn may open with reasoning in `<think>`, continues with text or with JSON as `response_format` asks, and ends with a stop token or with tool calls, as `tool_choice` allows. Tool names and argument keys must match exactly. For tools marked `strict: true`, argument values are checked against the schema and a call closes only after all `required` keys. Supported schema keywords: `type`, `properties`, `required`, `items`, `enum`, `const`, `anyOf`, `description`, `title`, `additionalProperties`. `GRAMMAR=off` turns the constraints off; `tool_choice` `required`, a named function, or a `response_format` other than `text` then return 400.

The server drives `build/asm-llm --serve-stdio` through a line protocol (`../lib/engine/serve.S`): a `G` request line, then `P`, one `T` line plus raw bytes per token and a closing `E` (or `X` on error); with constraints on, the engine asks `N` before each token and reads an `M` bitmask or a `C` cancel. `SIGUSR1` cancels. The engine keeps the caches of the last request and reuses them when the next prompt starts the same way. A request cancelled during decode keeps them too; a cancel during prompt processing drops everything past the last snapshot, the sliding caches saved at the end of a prompt.

## How it works

### The model

Flint has 49 layers, hidden size 2048 and a vocabulary of 150144 (constants in `src/defs.h`, taken from `models/flint-v1.1/config.json`). Attention uses 32 query heads over 4 key/value heads of size 128, with RMSNorm on each q and k head and a learned softmax sink per head. Fourteen layers attend over the full context without RoPE; the other 35 use a 513-position sliding window with RoPE. Layers 0 and 1 have a dense MLP; layers 2 to 48 send each token to 6 of 256 experts chosen by a sigmoid router, plus a shared expert. Weights use MLX affine quantization in groups of 32 inputs with BF16 scales and biases: 4-bit for projections, experts and `lm_head`, 8-bit for the embedding.

### CPU path

At startup `src/load.S` maps the five safetensors shards read-only, finds all 1751 tensors by name, checks their sizes, and carves one anonymous arena for activations, caches and per-thread scratch. Nothing is copied or converted.

Matrix products quantize the activation vector into two int8 parts per input, about 15 bits in total, and multiply them against the 4-bit rows with `usdot` (`../lib/matmul4.S`). Attention (`../lib/attn.S`) handles the 8 query heads that share a key/value head in one pass, splits long key ranges across threads and merges the partial softmax results. Caches are fp16. A sliding layer keeps a ring of 1026 slots per head and writes each position twice, so its 513-position window is always contiguous.

The thread pool (`../lib/threads.S`) runs one worker per P-core. Each worker owns a contiguous range of rows and takes a quarter of what remains at a time; a worker whose range is empty takes work from the others. Idle workers spin briefly, then sleep on `os_sync_wait_on_address`. Prompts on the CPU go through in blocks of 8 tokens, so each dense weight row is read once per block.

Decode, one token per step, always runs on this path.

### GPU path

`../lib/gpu.S` calls Metal from assembly through `objc_msgSend`. The kernel source `../lib/gpu.metal` is embedded with `.incbin` and compiled at startup into five pipelines: `mm` (4-bit matrix times a block of more than 16 tokens), `ms` (matrix times 2 to 16 tokens, `MS_MAX_BATCH`), `mv` (matrix times one token), `attn` (block attention over the cache, with the sink) and `rt` (router scores).

The shards and the cache region of the arena are wrapped as Metal buffers without copying and held in a residency set. Every weight page is touched once at startup, so the first prompt does not pay for page faults.

A prompt block goes to the GPU when at least 32 tokens remain, up to 2048 tokens per block. Per layer the GPU runs the projections, attention, the dense and expert MLPs and the router scores; the CPU pool runs the norms, RoPE, cache stores, residual adds, expert selection, gathering tokens by expert, and the weighted sum of expert outputs. Each stage is one command buffer. CPU steps that do not need a pending buffer run while it executes: the cache store under the o_proj buffer, top-k, grouping and gathering under the shared-expert gate/up buffer, and the shared-expert SiLU under the expert gate/up buffer. A token whose 6th and 7th router scores are closer than 2^-8 is recomputed on the CPU, so expert choices match the CPU path.

If Metal setup fails, the engine prints `[asm-llm] gpu: disabled, ...` and stays on the CPU. If an encode call or a command buffer fails during a prompt, it prints `[asm-llm] gpu: dispatch failed` and exits.

The GPU clocks down after about 2 s idle. With `--serve-stdio` and the GPU enabled, a background thread commits an empty command buffer every 500 ms for 60 s after startup and after each request (`WARM_PERIOD_US`, `WARM_MS` in `src/serve.S`), so the next prompt does not wait for the clocks to come back up.

## Checks

`make check` (`scripts/check.sh`) runs 15 steps and prints `ok` or `FAIL` for each: the 24 kernel tests in `../lib/tests/` against C references (`make test`), loading every tensor (`make loadtest`), the tokenizer and pre-tokenizer against fixtures (`make toktest`, `make pretoktest`), the grammar and server tests in `server/`, the engine protocol (`make servetest`), each Metal kernel against the CPU kernels (`make gputest`), the forward pass on fixtures 01 and 02, four long prompts of 1024, 2050, 4096 and 5000 tokens run on the GPU path and on the CPU-only path (`long-1024` to `long-5000`; both must give the same top token and a logit cosine of at least 0.999), and `tests/e2e_test.mjs` against a live server. `build/forward_driver models/flint-v1.1 tests/fixtures 02` prints the error per layer against `tests/fixtures/layers/`.

The fixtures in `tests/fixtures/gen/` and `tests/fixtures/layers/` are written by this engine's CPU path: they guard against regressions and are not an independent reference. To regenerate them, from `flint/`, one prompt at a time, for `N` in 01, 02 and 03:

```sh
build/forward_driver --no-gpu --write-layers --dump tests/fixtures/gen/$N.logits models/flint-v1.1 tests/fixtures $N
build/asm-llm --no-gpu --tokens "$(cat tests/fixtures/gen/$N.ids)" -c 4096 --temp 0 -n 64 --print-tokens >tests/fixtures/gen/$N.greedy.txt 2>tests/fixtures/gen/$N.greedy
sed -i '' -n 's/^GEN_TOKENS://p' tests/fixtures/gen/$N.greedy
```

`SKIP_REC=1 make bench` measures the engine on the 300- and 2000-token fixtures and the server on chat and tool-call requests.

## Numbers

Apple M4 Pro, 48 GB, High Power mode, 10 threads, Flint 1.1 INT4, `rec` 0.1.3, measured 2026-12-03.

`scripts/bench.sh`, engine (`-t` threads, `-n` generated tokens):

- 300-token prompt, `-t 1 -n 32`: prefill 300 tok 603 ms 497.3 tok/s, decode 32 tok 16.3 tok/s, peak rss 23.46 GiB, footprint 0.28 GiB
- 300-token prompt, `-t 4 -n 128`: prefill 300 tok 486 ms 617.7 tok/s, decode 128 tok 59.0 tok/s, peak rss 23.48 GiB, footprint 0.28 GiB
- 300-token prompt, `-t 10 -n 128`, best of 3: prefill 300 tok 481 ms 623.1 tok/s, decode 128 tok 103.8 tok/s, peak rss 23.48 GiB, footprint 0.29 GiB
- 2000-token prompt, `-t 4 -n 128`: prefill 2000 tok 2341 ms 854.2 tok/s, decode 128 tok 54.4 tok/s, peak rss 23.80 GiB, footprint 0.61 GiB
- 2000-token prompt, `-t 10 -n 128`, best of 3: prefill 2000 tok 2284 ms 875.5 tok/s, decode 128 tok 98.3 tok/s, peak rss 23.80 GiB, footprint 0.61 GiB

`scripts/bench.sh`, server against `rec serve` (ours vs rec):

- 300-token chat: ttft 557 ms vs 808 ms, decode 102.9 vs 131.2 tok/s, total 1791 ms vs 1776 ms, prompt 306 vs 306 tok, gen 128 vs 128 tok
- 2000-token chat: ttft 2330 ms vs 2612 ms, decode 98.1 vs 124.0 tok/s, total 3625 ms vs 3637 ms, prompt 2005 vs 2005 tok, gen 128 vs 128 tok
- tool call: ttft 444 ms vs 633 ms, decode 105.5 vs 138.8 tok/s, total 966 ms vs 1036 ms, prompt 226 vs 226 tok, gen 56 vs 57 tok
- memory after the 2000-token chat: our server tree rss 24.03 GiB, footprint 0.81 GiB (peak 0.81 GiB); rec tree rss 0.63 GiB, footprint 25.94 GiB (peak 28.57 GiB)

CPU only (`--no-gpu`), 300-token prompt: prefill 2391 ms (125.45 tok/s), decode 102.89 tok/s.

Long context, one prompt of 129807 tokens through the HTTP server, 32 generated tokens, temperature 0: first token after 589.462 s (rec 480.473 s). The same request repeated, with 129807 tokens cached on both: first token after 0.166 s and 32 tokens in 1.58 s, about 20 tok/s (rec 0.378 s and 0.68 s, about 47 tok/s). The engine run directly with 130000 prompt tokens at the default context: prefill 581.5 s (223.55 tok/s), decode 18.95 tok/s, maximum resident set size 29.2 GB.

Agreement with rec at temperature 0: identical text over 48 tokens on the 300-token prompt and over 32 tokens on the 129807-token prompt; on the 2000-token prompt the texts diverge at character 93 (cause not investigated).

## Limits

- A cancel during a GPU prompt block takes effect at the next layer.
- On long prompts the GPU path and the CPU-only path give slightly different logits with the same top token: two experts with nearly equal router scores can swap places 6 and 7 ([docs/experiments-gpu.md](docs/experiments-gpu.md#long-prompts-gpu-against-cpu)).
- The GPU path runs at context sizes up to 262144; output above 65536 tokens was compared with rec on one 129807-token prompt only (see [Numbers](#numbers)).
- The GPU path is untested in Low Power mode; output was compared with rec on three prompts only (see [Numbers](#numbers)).

## Open work

- Decode is close to the limit of the CPU path; going faster needs a decode pass on the GPU.
- An all-zero constraint mask makes the engine sample token 0; it should return an error.

## Layout

- `../lib/`: the model-independent kernels, built by `make -C ../lib` into `../lib/build/libasmllm.a`: `matmul4.S`, `attn.S`, `threads.S`, `gpu.S` with `gpu.metal`, `math.S` and `sample.S` (vector math and sampling), `tokenizer.S` (BPE over a `tokenizer.bin` index); shared constants in `lib.h`, kernel tests in `tests/`. `make` and `make clean` in `flint/` build and clean it too.
- `../lib/engine/`: `main.S` command line, `serve.S` engine protocol, `prof.S` profiler; assembled per model with `-Isrc` against the model's `defs.h` into `build/`.
- `../lib/server/server.mjs`: the HTTP server; `../lib/scripts/req.mjs`: one streamed request with timings, used by `bench.sh`.
- `src/`: the Flint engine. `defs.h` model constants (includes `lib.h`), `load.S` weight loading, `model.S` forward pass, `pretok.S` and `unicode_tables.S` pre-tokenizer.
- `server/`: `chat.mjs` (chat template, tool-call parser, model name and port), grammar, their tests and a fake engine.
- `scripts/`: `prepare.sh`, `download.sh`, `run.sh`, `serve.sh`, `check.sh`, `bench.sh`.
- `tests/`: C drivers, Node tests, fixtures.
- `tools/`: tokenizer index builder, Unicode table generator (`make unicode`), reference pre-tokenizer.

## Adding another model

A new model gets its own directory next to `flint/` and supplies:

- `src/defs.h` with the model constants, including `../../lib/lib.h`. `attn.S` and `gpu.metal` assume heads of 128 in groups of at most 8 query heads per key/value head (`ATTN_HEAD_DIM`, `ATTN_GROUP_HEADS`); `_attn_merge` and the `attn` kernel take the number of heads per group.
- A loader that maps the weights and allocates the activation and cache arena (`load.S` here).
- The forward pass (`model.S` here), built from the library calls below.
- `_pretok_split`, the model's pre-tokenizer; `_tok_encode` calls it for each piece of text outside the added tokens. `_tok_load` reads `tokenizer.bin` in the format `lib/tools/tokidx.mjs` writes.
- In `defs.h`, the values the shared engine reads: `VOCAB`, `MAX_CTX`, `DEFAULT_*`, `MAX_TOP_LOGPROBS`, `MASK_BYTES`; stop tokens as `STOP_BASE`, `STOP_SPAN` and `STOP_MASK` (bit `i` stops on token `STOP_BASE + i`, `STOP_SPAN` < 32); `MODEL_NAME`, `DEFAULT_MODEL`, `PROMPT_TEMPLATE` (one `%s`) and `TEMPLATE_HELP` for the command line; `SLIDE_REGION` with `CTX_K_SLIDE`, `CTX_V_SLIDE` (cache bytes the server snapshots after each prompt); `CTX_LOGITS`, `CTX_CTX`; the `PROF_*` op ids, `PROF_ROUTER_BYTES`, `PROF_ROUTER_NAME` and the `prof_lap` macro.
- From `load.S` and `model.S`: `_model_load`, `_model_gpu_init`, `_model_block_len`, `_model_forward`, `_model_forward_block`, `_g_ctx`, `_g_cancel`.
- `server/chat.mjs` exporting `name`, `port`, `model` (default model directory), `render(body, tools)` (request to prompt text), `parser(chat, tools, stops, onStop)` (token stream to `content`, `reasoning_content` and `tool_calls` deltas), and optionally `loadVocab` and `createMatcher` for constrained decoding.
- A `Makefile` that runs `$(MAKE) -C ../lib`, assembles `src/*.S` and `../lib/engine/*.S` with `-Isrc` (`vpath %.S src $(LIB)/engine`), and links them with `../lib/build/libasmllm.a` and `-framework Metal -framework Foundation -lobjc`; `make serve` runs `node ../lib/server/server.mjs`.

From `libasmllm.a` it gets:

- 4-bit matrix products: `_matmul4_prep`, `_matmul4_rows`, `_matmul4_rows_batch` (quantization group 32), `_matmul4_rows64`, `_matmul4_rows_batch64` (group 64), `_embed_row8`, `_embed_row4`, `_dot_bf16_rows`, `_f32_to_f16`.
- Vector math: `_exp_f32`, `_silu_mul_f32`, `_rmsnorm_f32`, `_vec_add_f32`, `_saxpy_f32`, `_sigmoid_f32`, `_rope_half_f32`, `_sumexp_f32`, `_topk_f32`, `_topk_route`.
- Attention over an fp16 cache: `_attn_block`, `_attn_merge`.
- Sampling: `_sample_token`, `_apply_penalties`, `_apply_mask`, `_top_logprobs`.
- Thread pool: `_pool_init`, `_pool_run`, `_pool_prof`.
- Metal: `_gpu_init`, `_gpu_alloc`, `_gpu_begin`, `_gpu_matmul4`, `_gpu_matmul4_64`, `_gpu_attn`, `_gpu_router`, `_gpu_commit`, `_gpu_wait`, `_gpu_commit_wait`.
- Tokenizer: `_tok_load`, `_tok_encode`, `_tok_bytes`.

## Links

- Model: https://huggingface.co/RecursiveSI/flint-v1.1-int4 ([config at the pinned revision](https://huggingface.co/RecursiveSI/flint-v1.1-int4/blob/9f9dcd02462e03e17d9a6c6ecee4885fde852697/config.json))
- Announcement: https://recursive.com/updates/introducing-recursive-flint
- rec, the vendor runtime: https://github.com/recursive-oss/rec
- opencode: https://opencode.ai
