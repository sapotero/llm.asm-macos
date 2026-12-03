# Flint on Apple Silicon

An inference engine for Flint, a 40B-parameter mixture-of-experts model with 4-bit weights, written in AArch64 assembly. Prompt processing runs on the GPU through Metal kernels driven from the assembly host; decode runs on the CPU. `server/server.mjs` puts an OpenAI-compatible HTTP API in front of the engine.

The model-independent kernels live in [`../lib/`](../lib) and are linked as `lib/build/libasmllm.a`; `flint/` holds only what is specific to Flint (see [Layout](#layout)).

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
- 32 GB of memory or more: the weights alone are 22.6 GB. The first run after a reboot is slow while they are paged in.
- High Power mode. `prepare.sh` warns otherwise; Low Power mode decodes at about 40 tok/s (CPU only, measured 2026-12-01).

The model is `RecursiveSI/flint-int4` at revision `3b93f9053b530488405ae9fca51d4900d6ce21f0`, kept in `models/flint/` outside version control. `scripts/download.sh` fetches it with `curl -L -C -`, so an interrupted download resumes, checks every file against its sha256, and skips files that are already correct. `make tok` turns `tokenizer.json` into `models/flint/tokenizer.bin`, the index the tokenizer maps at startup.

## Running the engine directly

```sh
make tok && make
PROMPT='Explain RoPE in two sentences.' N=128 scripts/run.sh --temp 0
```

`scripts/run.sh` builds, then runs `build/asm-llm -m "${MODEL:-models/flint}" -p "${PROMPT:-Hello!}" -n "${N:-256}"`, adds `-t "$T"` when `T` is set, and passes further arguments on. The answer goes to stdout, the `[asm-llm] prefill: ...` and `[asm-llm] decode : ...` timing lines to stderr. Generation stops at a stop token (ids 150001, 150003, 150005, 150018), at `-n`, or at the end of the context.

Flags, from the usage text in `src/main.S`:

- `-m <dir>` model directory, default `models/flint`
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

`scripts/serve.sh` (or `make serve`) builds and runs `node server/server.mjs`. The server uses only the Node standard library, listens on `127.0.0.1`, and runs one engine child, `ENGINE` (default `build/asm-llm`) with `MODEL` (default `models/flint`). `CTX` sets the context size in tokens (default 131072, at most 262144). Requests are served one at a time.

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

Every chat completion is constrained token by token by `server/grammar.mjs`. An assistant turn may open with reasoning in `<think>`, continues with text or with JSON as `response_format` asks, and ends with a stop token or with tool calls, as `tool_choice` allows. Tool names and argument keys must match exactly. For tools marked `strict: true`, argument values are checked against the schema and a call closes only after all `required` keys. Supported schema keywords: `type`, `properties`, `required`, `items`, `enum`, `const`, `anyOf`, `description`, `title`, `additionalProperties`. `GRAMMAR=off` turns the constraints off; `tool_choice` `required`, a named function, or a `response_format` other than `text` then return 400.

The server drives `build/asm-llm --serve-stdio` through a line protocol (`src/serve.S`): a `G` request line, then `P`, one `T` line plus raw bytes per token and a closing `E` (or `X` on error); with constraints on, the engine asks `N` before each token and reads an `M` bitmask or a `C` cancel. `SIGUSR1` cancels. The engine keeps the caches of the last request and reuses them when the next prompt starts the same way. A request cancelled during decode keeps them too; a cancel during prompt processing drops everything past the last snapshot, the sliding caches saved at the end of a prompt.

## How it works

### The model

Flint has 49 layers, hidden size 2048 and a vocabulary of 150144 (constants in `src/defs.h`, taken from `models/flint/config.json`). Attention uses 32 query heads over 4 key/value heads of size 128, with RMSNorm on each q and k head and a learned softmax sink per head. Fourteen layers attend over the full context without RoPE; the other 35 use a 513-position sliding window with RoPE. Layers 0 and 1 have a dense MLP; layers 2 to 48 send each token to 6 of 256 experts chosen by a sigmoid router, plus a shared expert. Weights use MLX affine quantization in groups of 64 with BF16 scales and biases: 4-bit for projections, experts and `lm_head`, 8-bit for the embedding.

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

`make check` (`scripts/check.sh`) runs 15 steps and prints `ok` or `FAIL` for each: the 24 kernel tests in `../lib/tests/` against C references (`make test`), loading every tensor (`make loadtest`), the tokenizer and pre-tokenizer against fixtures (`make toktest`, `make pretoktest`), the grammar and server tests in `server/`, the engine protocol (`make servetest`), each Metal kernel against the CPU kernels (`make gputest`), the forward pass on fixtures 01 and 02, four long prompts of 1024, 2050, 4096 and 5000 tokens run on the GPU path and on the CPU-only path (`long-1024` to `long-5000`; both must give the same top token and a logit cosine of at least 0.999), and `tests/e2e_test.mjs` against a live server. `build/forward_driver models/flint tests/fixtures 02` prints the error per layer against `tests/fixtures/layers/`.

`SKIP_REC=1 make bench` measures the engine on the 300- and 2000-token fixtures and the server on chat and tool-call requests.

## Numbers

Apple M4 Pro, 48 GB, High Power mode, 10 threads, measured 2026-12-02:

- decode about 114 tok/s;
- prompt processing on the GPU about 600 tok/s for a 300-token prompt and about 900 tok/s for a 2000-token prompt, which takes about 2.2 s;
- prompt processing on the CPU alone (`--no-gpu`) 142 tok/s;
- first token over HTTP after about 0.66-0.70 s for a chat request of about 365 tokens, and about 0.56-0.62 s for a small tool-call request.

## Limits

- A cancel during a GPU prompt block takes effect at the next layer (26 ms measured on an 1828-token prompt).
- On long prompts the GPU path and the CPU-only path give slightly different logits (1 - cosine up to 1.9e-5 at 5000 tokens, same top token): two experts with nearly equal router scores can swap places 6 and 7 ([docs/experiments-gpu.md](docs/experiments-gpu.md#long-prompts-gpu-against-cpu)).
- The GPU path runs at context sizes up to 262144; output quality at 65536 and above is unchecked.
- The GPU path is untested in Low Power mode; output quality was checked on three reference prompts and one tool-call fixture.

## Open work

- Decode is close to the limit of the CPU path; going faster needs a decode pass on the GPU.
- An all-zero constraint mask makes the engine sample token 0; it should return an error.

## Layout

- `../lib/`: the model-independent kernels, built by `make -C ../lib` into `../lib/build/libasmllm.a`: `matmul4.S`, `attn.S`, `threads.S`, `gpu.S` with `gpu.metal`, `math.S` and `sample.S` (vector math and sampling), `tokenizer.S` (BPE over a `tokenizer.bin` index); shared constants in `lib.h`, kernel tests in `tests/`. `make` and `make clean` in `flint/` build and clean it too.
- `src/`: the Flint engine. `defs.h` model constants (includes `lib.h`), `main.S` command line, `load.S` weight loading, `model.S` forward pass, `serve.S` engine protocol, `prof.S` profiler, `pretok.S` and `unicode_tables.S` pre-tokenizer.
- `server/`: HTTP server, grammar, their tests and a fake engine.
- `scripts/`: `prepare.sh`, `download.sh`, `run.sh`, `serve.sh`, `check.sh`, `bench.sh`.
- `tests/`: C drivers, Node tests, fixtures.
- `tools/`: tokenizer index builder, Unicode table generator (`make unicode`), reference pre-tokenizer.

## Adding another model

A new model gets its own directory next to `flint/` and supplies:

- `src/defs.h` with the model constants, including `../../lib/lib.h`. `attn.S` and `gpu.metal` assume heads of 128 in groups of 8 query heads per key/value head (`ATTN_HEAD_DIM`, `ATTN_GROUP_HEADS`).
- A loader that maps the weights and allocates the activation and cache arena (`load.S` here).
- The forward pass (`model.S` here), built from the library calls below.
- `_pretok_split`, the model's pre-tokenizer; `_tok_encode` calls it for each piece of text outside the added tokens. `_tok_load` reads `tokenizer.bin` in the format `tools/tokidx.mjs` writes.
- A `Makefile` that runs `$(MAKE) -C ../lib` and links its objects with `../lib/build/libasmllm.a` and `-framework Metal -framework Foundation -lobjc`.

From `libasmllm.a` it gets:

- 4-bit matrix products: `_matmul4_prep`, `_matmul4_rows`, `_matmul4_rows_batch`, `_embed_row8`, `_dot_bf16_rows`, `_f32_to_f16`.
- Vector math: `_exp_f32`, `_silu_mul_f32`, `_rmsnorm_f32`, `_vec_add_f32`, `_saxpy_f32`, `_sigmoid_f32`, `_rope_half_f32`, `_sumexp_f32`, `_topk_f32`, `_topk_route`.
- Attention over an fp16 cache: `_attn_block`, `_attn_merge`.
- Sampling: `_sample_token`, `_apply_penalties`, `_apply_mask`, `_top_logprobs`.
- Thread pool: `_pool_init`, `_pool_run`, `_pool_prof`.
- Metal: `_gpu_init`, `_gpu_alloc`, `_gpu_begin`, `_gpu_matmul4`, `_gpu_attn`, `_gpu_router`, `_gpu_commit`, `_gpu_wait`, `_gpu_commit_wait`.
- Tokenizer: `_tok_load`, `_tok_encode`, `_tok_bytes`.

## Links

- Model: https://huggingface.co/RecursiveSI/flint-int4 ([config at the pinned revision](https://huggingface.co/RecursiveSI/flint-int4/blob/3b93f9053b530488405ae9fca51d4900d6ce21f0/config.json))
- Announcement: https://recursive.com/updates/introducing-recursive-flint
- rec, the vendor runtime: https://github.com/recursive-oss/rec. If it is installed, `scripts/download.sh --from-rec` clones its copy of the weights instead of downloading them.
- opencode: https://opencode.ai
