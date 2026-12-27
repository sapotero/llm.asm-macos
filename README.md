# llm.asm-macos

**Large language models on Apple Silicon, in hand-written AArch64 assembly with a Metal GPU path driven from assembly.**

![platform](https://img.shields.io/badge/platform-macOS%20arm64-000000) ![engine](https://img.shields.io/badge/engine-AArch64%20assembly-257de0) ![gpu](https://img.shields.io/badge/GPU-Metal-f47230) ![license](https://img.shields.io/badge/license-MIT-00b894)

No Python, no language runtime, no dependency tree: each model is one binary built with `clang` and `make`, reading the published weight files in place through `mmap`.

One reusable engine, seven models and one application built on two of them:

- **[Qwen3-0.6B](#qwen3-06b)**: small dense transformer, 8-bit weights, CPU. Decodes 1.3x to 2.5x faster than llama.cpp.
- **[Flint 1.1](#flint-11)**: 40B mixture of experts, 4-bit weights, prompt on the GPU and decode on the CPU. First token 11% to 31% sooner than the vendor runtime `rec`.
- **[Nanbeige4.3-33B](#nanbeige43-33b)**: dense 33B transformer, 4-bit weights, everything on the GPU. Decodes 1.1x to 3.7x faster than mlx-lm.

- **[Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b)**: Meta's 30B coding model from the official 4-bit GGUF, on the GPU. Decodes 1.1x faster than llama.cpp and 1.2x faster than MLX.
- **[Dory2.0-4B](#dory20-4b)**: NVIDIA's 4B looped model from the official BF16 GGUF, on the GPU. Decodes 1.08x faster than llama.cpp and processes prompts 1.27x to 1.33x faster; with NVIDIA's NVFP4 release it decodes at 50 tok/s, and file edits run 8x faster with drafts.
- **[Whisper large-v3-turbo](#whisper-large-v3-turbo)**: speech to text, 32-layer encoder and 4-layer decoder in fp16 on the GPU. Transcribes an utterance 1.6x faster than mlx-whisper at the same accuracy.
- **[Hy-MT3-1.8B](#hy-mt3-18b)**: dense 1.8B translation model, 4-bit weights, on the GPU. Decodes sentences 1.1x faster than mlx-lm and is slower on a long paragraph and to the first token.
- **[Live translation chat](#live-translation-chat)**: two people, one microphone, two languages. Whisper hears, Hy-MT3 translates, one command starts it.

All numbers below: Apple M4 Pro (10 P-cores, 4 E-cores), 48 GB, the same model and prompts on both sides. Qwen3, Flint, Nanbeige, Muse-Glimmer and Dory2 were measured in High Power mode; Whisper and Hy-MT3 in Low Power mode (`pmset` `powermode 1`), where both sides run slower.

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

## Muse-Glimmer-1.5-30B

Meta's 30B model for coding and agents, from the official 4-bit GGUF, everything on the GPU. Works with opencode.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/glimmer-dark.svg">
  <img src="docs/img/glimmer-light.svg" alt="Muse-Glimmer against llama.cpp and MLX on chats of 159, 1328 and 5162 tokens: decode 17.35, 17.16, 16.93 against 15.89, 15.75, 15.40 tok/s for llama.cpp and 14.62, 13.80, 13.69 for MLX; prompt processing 125.76, 127.88, 126.74 against 122.2, 125.8, 123.5 and 120.7, 120.5, 114.4 tok/s">
</picture>

```sh
cd glimmer && scripts/download.sh && make serve
```

Needs 32 GB of memory and Node 20 or later; serves on `http://127.0.0.1:11605/v1`. Details: [glimmer/README.md](glimmer/README.md).

## Dory2.0-4B

NVIDIA's 4B looped model: a 24-layer block of Gated DeltaProduct, attention and MLP layers runs 1 to 4 times per token (2 by default). The official BF16 GGUF mapped in place, everything on the GPU. Works with opencode.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dory2-dark.svg">
  <img src="docs/img/dory2-light.svg" alt="Dory2.0-4B against llama.cpp on prompts of 200, 1901 and 3166 tokens, two loops: decode 22.92, 22.83, 22.68 against 21.15, 21.05, 20.89 tok/s; prompt processing 516.99, 660.27, 654.93 against 405.8, 495.1, 496.6 tok/s">
</picture>

```sh
cd dory2 && scripts/download.sh && make serve
```

Rewriting a 154-line C file with one function renamed (2519 tokens, temperature 0) takes 15.6 s at 230.88 tok/s with prompt-lookup drafts, against 125.6 s at 20.94 tok/s on `llama-server`; the text is the same.

A new session with the same 13,448-token system prompt gets its first token in 0.22 s against 0.19 s on llama.cpp (25.00 s and 28.85 s cold); a cold 16,168-token prompt takes 26.94 s.

NVIDIA's NVFP4 release (3.50 GB, 4-bit and 8-bit matrices) decodes at 50.78 / 50.09 / 50.26 tok/s on the same prompts, prefill level with BF16:

```sh
cd dory2 && scripts/download.sh --nvfp4 && MODEL=models/dory2.0-4b-nvfp4 make serve
```

Needs 16 GB of memory and Node 20 or later; serves on `http://127.0.0.1:11606/v1`. Details: [dory2/README.md](dory2/README.md).

## Whisper large-v3-turbo

OpenAI's speech-to-text model, 809M parameters in fp16 (1.6 GB): log-mel spectrogram, two convolutions, a 32-layer audio encoder over 1500 frames and a 4-layer text decoder, hidden size 1280. All of it runs on the GPU, the spectrogram included; one command buffer per decoded token. The engine picks the language among the ones the caller allows and transcribes greedily.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/whisper-dark.svg">
  <img src="docs/img/whisper-light.svg" alt="Whisper against mlx-whisper on 30 Spanish, 30 English and 30 Russian clips: time per utterance 773, 748, 781 against 1258, 1225, 1268 ms; word error rate 3.2, 2.9, 4.1 against 3.1, 2.7, 4.3 percent">
</picture>

Against `mlx_whisper.transcribe` (mlx-whisper 0.4.3) on 90 read sentences of 3 to 16 s from FLEURS, both in one session: mean time per utterance, ours over HTTP, and word error rate against the FLEURS transcripts.

- One utterance costs about 0.77 s whatever its length: the encoder always runs the 30 s window (about 650 ms), the decoder takes 2 ms per token.
- Language picked correctly on all 90 clips; on their first 2 s, 97.8% for both engines.
- Agreement with MLX in fp32: encoder output cosine 1.000000 on 7 clips, the same tokens and text on 5.

```sh
cd whisper && scripts/download.sh && make serve
```

Needs 2 GB of memory and Node 20 or later; serves `POST /v1/audio/transcriptions` on `http://127.0.0.1:11603`. Details: [whisper/README.md](whisper/README.md).

## Hy-MT3-1.8B

Tencent's translation model for 102 languages: dense transformer, 1.8B parameters, 32 layers, hidden size 2048, 16 query heads over 4 key/value heads, vocabulary 120,818, query and key norms after the rotary embedding. 4-bit MLX weights (1.0 GB), context up to 8192 tokens, everything on the GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hymt-dark.svg">
  <img src="docs/img/hymt-light.svg" alt="Hy-MT3 against mlx-lm on prompts of 42, 60 and 314 tokens: decode 157.8, 161.5, 111.5 against 142.2, 146.7, 131.6 tok/s; time to first token 114, 116, 293 against 95, 86, 273 ms">
</picture>

Against `mlx_lm.server` (mlx-lm 0.32.2) over HTTP, streamed, temperature 0, up to 64 tokens, best of 3; every request translates a different text, so only the 23 tokens of the instruction can come from a prompt cache, which mlx-lm uses and this engine does not.

- A chat sentence is translated in about 0.2 s; on the CPU alone (`--no-gpu`) it decodes at 58 to 92 tok/s.
- Agreement with MLX: logit cosine 0.99987 to 0.99989 on three prompts; 31 to 32 of 32 greedy tokens equal when each step is fed the MLX tokens.

```sh
cd hymt && scripts/download.sh && make serve
```

Needs 2 GB of memory and Node 20 or later; serves on `http://127.0.0.1:11604/v1`. Details: [hymt/README.md](hymt/README.md).

## Live translation chat

Two people who share no language talk through one Mac. Each side of the screen shows the whole conversation in one language: what is said or typed appears as a message on the speaker's side and, translated, on the other. The language of each utterance decides whose message it is.

```sh
make translate
```

Downloads the two models on the first run (2.6 GB), starts both engines and serves the page on `http://127.0.0.1:11700`. Speech appears while it is spoken, about once a second; the translation starts 40 to 110 ms after the sentence is final and streams token by token. Details: [translate/README.md](translate/README.md).

## Requirements

An Apple Silicon Mac with the Command Line Tools (`clang`, `make`). `node docs/charts.mjs` redraws the charts from the numbers in that file.

## Links

- llm.asm, the project this one started from: https://github.com/alesha-pro/llm.asm
- Flint: [model](https://huggingface.co/RecursiveSI/flint-v1.1-int4), [announcement](https://recursive.com/updates/introducing-recursive-flint), [rec](https://github.com/recursive-oss/rec)
- Nanbeige: [model](https://huggingface.co/Nanbeige/Nanbeige4.3-33B), [4-bit MLX files](https://huggingface.co/Nurymanau/Nanbeige4.3-33B-MLX-4bit), [mlx-lm](https://github.com/ml-explore/mlx-lm)
- Muse-Glimmer: [model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp), [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)
- Dory2: [model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), [GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), [paper](https://arxiv.org/abs/2610.12582), [llama.cpp branch](https://github.com/shan18/llama.cpp/tree/nemotron-academia)
- Whisper: [model](https://huggingface.co/openai/whisper-large-v3-turbo), [MLX files](https://huggingface.co/mlx-community/whisper-large-v3-turbo), [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)
- Hy-MT3: [model](https://huggingface.co/tencent/Hy-MT3-1.8B), [4-bit MLX files](https://huggingface.co/netprojects/Hy-MT3-1.8B-MLX-4bit)
- Qwen3: [GGUF weights](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp)

## License

MIT, see [LICENSE](LICENSE). Parts of `lib/gpu.metal` are adapted from [MLX](https://github.com/ml-explore/mlx), also MIT: [lib/LICENSE.mlx](lib/LICENSE.mlx).
