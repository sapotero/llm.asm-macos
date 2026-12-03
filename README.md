# llm.asm-macos

A native macOS runtime for running large language models on Apple Silicon: an AArch64 assembly engine with a Metal GPU path. To try it, go to [Quick start](#quick-start).

## Goal

Run models at a low level without spending resources on layers they do not need: no language runtime, no Python, no build that pulls in a large tree of libraries. Each engine is one binary built with `clang` and `make`.

## What it can do

- Run Qwen3-0.6B with Q8_0 weights on the CPU, and Flint, a 40B-parameter mixture-of-experts model with 4-bit weights, on the CPU and GPU.
- Multi-threaded CPU kernels in assembly, using the NEON dot-product and I8MM instructions.
- Process Flint prompts on the Metal GPU, driven from assembly.
- Serve Flint through an OpenAI-compatible HTTP server with streaming, tool calls and output constrained to a JSON schema.
- Act as a local model for opencode.
- Read weights in place through `mmap`: Flint's published files as they are, Qwen3's after a one-time regrouping by a small C tool.

## Numbers

Apple M4 Pro, 48 GB, High Power mode.

Qwen3-0.6B, 2026-11-30: decode 308.71 tok/s on 10 threads (256 new tokens); prompt processing 1786.08 tok/s for a 238-token prompt on 14 threads.

Flint 1.1 INT4, 10 threads, against `rec` 0.1.3, 2026-12-03 (`scripts/bench.sh`; all lines in [flint/README.md](flint/README.md#numbers)):

- 300-token prompt, best of 3: prefill 300 tok 481 ms 623.1 tok/s, decode 128 tok 103.8 tok/s;
- 2000-token prompt, best of 3: prefill 2000 tok 2284 ms 875.5 tok/s, decode 128 tok 98.3 tok/s;
- CPU only (`--no-gpu`), 300-token prompt: prefill 2391 ms (125.45 tok/s), decode 102.89 tok/s;
- over HTTP, ours vs rec: 300-token chat ttft 557 ms vs 808 ms, decode 102.9 vs 131.2 tok/s; tool call ttft 444 ms vs 633 ms, decode 105.5 vs 138.8 tok/s.

## Experiments

**Qwen3-0.6B, CPU only.** Code at the repository root. Batched prompt processing on `smmla`, a chat mode that keeps its KV cache, temperature sampling, a per-operation profiler, and parity tests against a scalar C reference. Details: [docs/qwen3.md](docs/qwen3.md).

**Flint, CPU and GPU.** Code under `flint/`: the engine, a dependency-free Node server and an opencode config. Weights come straight from the MLX safetensors shards; the GPU takes prompts, the CPU decodes. Details: [flint/README.md](flint/README.md).

**Shared kernels.** `lib/` holds the model-independent kernels (matrix products, attention, sampling, thread pool, Metal host, tokenizer) that Flint links as a static library; see [Adding another model](flint/README.md#adding-another-model).

## Quick start

Both need an Apple Silicon Mac with the Command Line Tools. Qwen3, from the repository root:

```sh
scripts/prepare.sh --download && make && scripts/run.sh
```

`make serve` then puts Qwen3 behind an OpenAI-compatible API on `http://127.0.0.1:11500/v1` ([docs/qwen3.md](docs/qwen3.md#server)).

Flint needs 32 GB of memory and Node 20 or later; the first run downloads 25.05 GB of weights (Flint 1.1), then serves on `http://127.0.0.1:11600/v1`:

```sh
cd flint && scripts/prepare.sh --serve
```

## Links

- llm.asm, the project this one started from: https://github.com/alesha-pro/llm.asm
- Flint model: https://huggingface.co/RecursiveSI/flint-v1.1-int4
- Flint announcement: https://recursive.com/updates/introducing-recursive-flint
- rec, the Flint vendor runtime: https://github.com/recursive-oss/rec
- opencode: https://opencode.ai

## License

MIT, see [LICENSE](LICENSE).
