# llm.asm-macos

**Large language models on Apple Silicon, in hand-written AArch64 assembly with a Metal GPU path driven from assembly.**

![platform](https://img.shields.io/badge/platform-macOS%20arm64-000000) ![engine](https://img.shields.io/badge/engine-AArch64%20assembly-257de0) ![gpu](https://img.shields.io/badge/GPU-Metal-f47230) ![license](https://img.shields.io/badge/license-MIT-00b894)

No Python, no language runtime, no dependency tree: each model is one binary built with `clang` and `make`, reading the published weight files in place through `mmap`.

One reusable engine and three models with three different architectures:

- **[Qwen3-0.6B](#qwen3-06b)**: small dense transformer, 8-bit weights, CPU. Decodes 1.3x to 2.5x faster than llama.cpp.
- **[Flint 1.1](#flint-11)**: 40B mixture of experts, 4-bit weights, prompt on the GPU and decode on the CPU. First token 11% to 31% sooner than the vendor runtime `rec`.
- **[Nanbeige4.3-33B](#nanbeige43-33b)**: dense 33B transformer, 4-bit weights, everything on the GPU. Decodes 1.1x to 3.7x faster than mlx-lm.

All numbers below: Apple M4 Pro (10 P-cores, 4 E-cores), 48 GB, High Power mode, the same model and prompts on both sides.

## The engine

`lib/` holds everything that does not depend on the model. A model directory adds only what differs: constants, tensor table, forward pass, pre-tokenizer and chat template.

```mermaid
flowchart LR
  client["OpenAI client<br/>opencode, curl"] --> server
  subgraph lib ["lib/ - shared engine"]
    server["HTTP server<br/>streaming, tool calls"] --> cli["command line<br/>and serve loop"]
    cpu["CPU kernels in assembly<br/>matmul, attention, sampling,<br/>thread pool, tokenizer"]
    gpu["Metal host in assembly<br/>GPU kernels"]
  end
  subgraph model ["flint/ or nanbeige/ - only what differs"]
    fwd["constants, tensor table,<br/>forward pass, pre-tokenizer,<br/>chat template"]
  end
  cli --> fwd
  fwd --> cpu
  fwd --> gpu
```

- CPU kernels use the NEON dot-product and I8MM instructions, one worker per P-core.
- The Metal host calls the GPU from assembly through `objc_msgSend`; weights and caches are wrapped as GPU buffers without copying.
- The server speaks the OpenAI API: streaming, tool calls, and for Flint output constrained to a JSON schema.
- Works as a local model for [opencode](https://opencode.ai).

Flint and Nanbeige link `lib/`. Qwen3-0.6B, the first model, carries its own 8-bit kernels in `src/`. To add a model, see [Adding another model](flint/README.md#adding-another-model).

## Qwen3-0.6B

Dense transformer on the CPU: 28 layers, hidden size 1024, vocabulary 151,936, Q8_0 weights (639 MB), context up to 4096 tokens. Prompts run in blocks of 64 tokens on `smmla`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/qwen3-dark.svg">
  <img src="docs/img/qwen3-light.svg" alt="Qwen3-0.6B against llama.cpp on 1, 4 and 14 threads: decode 95.80, 267.85, 253.72 against 73.74, 155.75, 102.49 tok/s; prompt processing 252.39, 930.36, 1819.92 against 219.00, 818.49, 1019.17 tok/s">
</picture>

Against the llama.cpp CPU backend (llama-cpp-python 0.3.38), 238-token prompt, 128 new tokens, median of 3 runs.

- Peak decode: 311.70 tok/s on 8 threads; 308.71 tok/s on 10 threads is 81% of the memory-bandwidth ceiling of the machine (379.9 tok/s).
- Logits bit-identical to a scalar C reference; output byte-identical for any thread count.

```sh
scripts/prepare.sh --download && make && scripts/run.sh
```

`make serve` puts it behind an OpenAI-compatible API on `http://127.0.0.1:11500/v1`. Details: [docs/qwen3.md](docs/qwen3.md).

## Flint 1.1

Mixture of experts, 40B parameters: 49 layers, hidden size 2048, 32 query heads over 4 key/value heads; 14 layers attend over the full context, 35 over a 513-token sliding window; each token goes to 6 of 256 experts plus a shared one. 4-bit MLX weights (25.05 GB), context up to 262,144 tokens. The GPU takes the prompt, the CPU decodes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/flint-dark.svg">
  <img src="docs/img/flint-light.svg" alt="Flint against rec on a 300-token chat, a 2000-token chat and a tool call: time to first token 557, 2330, 444 against 808, 2612, 633 ms; decode 102.9, 98.1, 105.5 against 131.2, 124.0, 138.8 tok/s">
</picture>

Against `rec serve` 0.1.3 over HTTP, 128 generated tokens (56 for the tool call).

- Whole request, ours against rec: 1791 against 1776 ms (300-token chat), 3625 against 3637 ms (2000-token chat), 966 against 1036 ms (tool call).
- Prompt processing: 623.1 tok/s on a 300-token prompt, 875.5 tok/s on a 2000-token prompt; 125.45 tok/s on the CPU alone.
- Memory footprint after the 2000-token chat: 0.81 GiB against 25.94 GiB (resident: 24.03 GiB of mapped weight files against 0.63 GiB).
- 129,807-token prompt: first token after 589 s against 480 s; repeated with the prompt cached, 0.166 s against 0.378 s, then about 20 against 47 tok/s.
- Same text as rec at temperature 0 over 48 tokens on the 300-token prompt.

```sh
cd flint && scripts/prepare.sh --serve
```

Needs 32 GB of memory and Node 20 or later; downloads the weights, then serves on `http://127.0.0.1:11600/v1`. Details: [flint/README.md](flint/README.md).

## Nanbeige4.3-33B

Dense Llama-architecture transformer, 33B parameters: 52 layers, hidden size 7168, 56 query heads over 8 key/value heads, vocabulary 166,912. 4-bit MLX weights (18.7 GB), context up to 262,144 tokens. The GPU processes the prompt and decodes, one command buffer per token. The server drafts up to 7 tokens from text already in the context and verifies them in one GPU pass.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/nanbeige-dark.svg">
  <img src="docs/img/nanbeige-light.svg" alt="Nanbeige against mlx-lm on chats of 402, 2517 and 9946 tokens, a file edit and prose: decode 18.69, 14.03, 12.21, 46.39, 13.80 against 13.02, 12.25, 11.11, 12.51, 12.83 tok/s; time to first token 4.07, 25.2, 106.2, 17.7 against 3.78, 24.7, 105.0, 16.6 s">
</picture>

Against `mlx_lm.server` (mlx-lm 0.32.2) over HTTP, temperature 0. Chats generate 64 tokens; the file edit returns a 143-line C file with one function renamed (1024 tokens); prose generates 256 tokens.

- File edit: 793 of 848 drafted tokens accepted, the same text as without drafts.
- One bug-fix task in opencode: 185 s against 211 s.
- Agreement with MLX: logit cosine 0.99986 to 0.99997, the same 32 greedy tokens on three prompts.

```sh
cd nanbeige && scripts/download.sh && make serve
```

Needs 32 GB of memory and Node 20 or later; serves on `http://127.0.0.1:11601/v1`. Details: [nanbeige/README.md](nanbeige/README.md).

## Requirements

An Apple Silicon Mac with the Command Line Tools (`clang`, `make`). `node docs/charts.mjs` redraws the charts from the numbers in that file.

## Links

- llm.asm, the project this one started from: https://github.com/alesha-pro/llm.asm
- Flint: [model](https://huggingface.co/RecursiveSI/flint-v1.1-int4), [announcement](https://recursive.com/updates/introducing-recursive-flint), [rec](https://github.com/recursive-oss/rec)
- Nanbeige: [model](https://huggingface.co/Nanbeige/Nanbeige4.3-33B), [4-bit MLX files](https://huggingface.co/Nurymanau/Nanbeige4.3-33B-MLX-4bit), [mlx-lm](https://github.com/ml-explore/mlx-lm)
- Qwen3: [GGUF weights](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp)

## License

MIT, see [LICENSE](LICENSE). Parts of `lib/gpu.metal` are adapted from [MLX](https://github.com/ml-explore/mlx), also MIT: [lib/LICENSE.mlx](lib/LICENSE.mlx).
