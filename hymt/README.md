# Hy-MT3 on Apple Silicon

An inference engine for Tencent Hy-MT3-1.8B, a dense 1.8B translation model (32 layers, 16 heads over 4 key/value heads, 4-bit MLX weights), on the shared assembly engine in [`../lib/`](../lib). Every block runs on the GPU through the Metal kernels in `../lib/gpu.metal`: prompt blocks of 32 to 2048 tokens, blocks of 2 to 8 tokens and single-token decode; `--no-gpu` runs everything on the CPU. `../lib/server/server.mjs` puts an OpenAI-compatible HTTP API in front of it.

`hymt/` holds only what differs from [Nanbeige](../nanbeige/README.md): `src/defs.h` (constants), `src/load.S` (tensor table), `src/model.S` (forward pass), `src/pretok.S`, `server/chat.mjs` (chat template), scripts and fixtures. Commands below run from `hymt/`. The differences:

- RMSNorm over each query and key head after the rotary embedding. Prompt blocks do it on the CPU between two GPU passes; blocks of 1 to 8 tokens use the `rk` kernel (RoPE, norm, query scale, K and V cache store).
- Rotary base 10000 * 1000^(128/126) = 11158839.925, input and output embeddings tied, 4 query heads per key/value head. Attention is the `ap` kernel for every block size, so there are no drafts.
- `model.safetensors` has a 90229-byte header, so every tensor starts at an odd file offset and a Metal kernel reads it as garbage. The loader reads the file into the work arena 3 bytes in, which puts every tensor on a 64-byte boundary; the weights are private memory (1.0 GB), not a file mapping.
- The pre-tokenizer splits numbers into runs of up to 3 digits, Han and kana runs, then the word, punctuation and whitespace pattern of `tokenizer.json`. It links the Unicode table of `../flint/src/unicode_tables.S`. Bytes with no token of their own (carriage return, bytes that never occur in UTF-8) are dropped, as `tokenizers` does without an unknown token.

## Requirements

- Apple Silicon with FEAT_DotProd, FEAT_FP16 and FEAT_I8MM, the Command Line Tools, `node` 20 or later.
- 2 GB of free memory: 1.0 GB of weights and a KV cache of 64 KB per token of context (fp16, 32 layers, 4 key/value heads of 128), reserved for the whole context and touched as it fills.
- The model `netprojects/Hy-MT3-1.8B-MLX-4bit` at revision `a572655f84438b228263a278e4da57e79c3a3806` in `models/hy-mt3-1.8b/` (`scripts/download.sh`), then `make tok`.

## Build and run

```sh
make tok && make
scripts/run.sh --temp 0
PROMPT='Translate the following text into German. Note that you should only output the translated result without any additional explanation:

Where is the station?' scripts/run.sh
```

The flags are the shared engine's (`build/asm-llm -h`, see [Flint](../flint/README.md#running-the-engine-directly)), with these defaults: `-m models/hy-mt3-1.8b`, `-c 8192` (the most the model takes), `--temp 0.7 --topp 0.8 --topk 20` from `generation_config.json`, the prompt wrapped as `<｜hy_begin▁of▁sentence｜><｜hy_User｜>...<｜hy_Assistant｜>` unless `--raw`. Generation stops at `<｜hy_place▁holder▁no▁2｜>` (120020). The repetition penalty of 1.05 in `generation_config.json` is not applied.

## Server

```sh
make serve
```

`node ../lib/server/server.mjs` with `server/chat.mjs` listens on `http://127.0.0.1:11604/v1` and serves the model `hymt`. The prompt follows `chat_template.jinja`: an optional first system message, then user and assistant turns; other roles return 400. A request without `temperature`, `top_p` or `top_k` gets 0.7, 0.8 and 20. There are no tools and no grammar masks.

```sh
curl -N http://127.0.0.1:11604/v1/chat/completions -H 'content-type: application/json' -d '{"stream":true,"messages":[{"role":"user","content":"Translate the following text into English. Note that you should only output the translated result without any additional explanation:\n\nHola, ¿a qué hora sale el tren a Sevilla?"}]}'
```

## Checks

`make check` (`scripts/check.sh`, about 20 seconds) runs the kernel tests of `../lib`, the 14 tokenizer fixtures, the 5 chat template fixtures (`tests/render_test.mjs`), the forward pass on the three fixtures in `tests/fixtures/gen/` (01 on the CPU path and all three on the GPU path; logit cosine at least 0.999 and the same top token as MLX) and greedy decoding against the 32 MLX ids of each fixture, at least 24 equal. The fixtures come from mlx-lm (`hunyuan_v1_dense.py`).

The greedy ids are compared one token at a time after the MLX tokens before them, not in a free run. MLX computes in bfloat16, so its logits lie on a grid of 0.125 near 24 (fixture 03 has two top logits of exactly 24.5) and a near tie can fall the other way: in a free run fixture 02 leaves the MLX ids at token 7, where our two best logits are 0.10 apart (`ти` and `лись`), and fixture 01 ends at eos after 13 tokens while the MLX ids go on past eos. The `eos` step checks that the engine stops there with those 13 ids.

Agreement with MLX: logit cosine 0.999885 (01, CPU), 0.999885, 0.999880, 0.999871 (01 to 03, GPU); largest absolute logit difference 0.20, 0.21, 0.39, 0.25; greedy ids equal 32, 32, 31 and 32 of 32.

## Numbers

Apple M4 Pro, 48 GB, Low Power mode (`pmset` `powermode 1`), 10 threads, 2026-12-18. `build/asm-llm --tokens "$(cat tests/fixtures/gen/NN.ids)" -n 64 --temp 0`, best of 3; the time to the first token is the prefill time, without the 0.25 s the process takes to start and read the weights:

- 39-token prompt: GPU first token 83 ms, decode 168 tok/s; `--no-gpu` 226 ms, 92 tok/s
- 57-token prompt: GPU first token 93 ms, decode 164 tok/s; `--no-gpu` 356 ms, 62 tok/s
- 312-token prompt: GPU first token 254 ms (1228 tok/s), decode 129 tok/s; `--no-gpu` 2553 ms (122 tok/s), 60 tok/s

Over HTTP, streamed, temperature 0, 64 tokens at most, best of 2: first token after 117, 131 and 284 ms, decode 144, 140 and 115 tok/s. Peak resident set 1.08 GB on the 312-token prompt.

Against `mlx_lm.server` (mlx-lm 0.32.2, mlx 0.33.0) on the same files, both servers one after the other in one session, streamed, temperature 0, 64 tokens at most, best of 3; ours vs mlx-lm. The requests are the three render fixtures with a random four-digit number put in front of the text to translate, so a prompt cache can only cover the 23 tokens of the instruction (mlx-lm reports 23 cached tokens, this engine processes the whole prompt):

- 42-token prompt, 15 tokens generated: first token 114 ms vs 95 ms, decode 157.8 vs 142.2 tok/s
- 60-token prompt, 64 generated: first token 116 ms vs 86 ms, decode 161.5 vs 146.7 tok/s
- 314-token prompt, 64 generated: first token 293 ms vs 273 ms, decode 111.5 vs 131.6 tok/s
