# Plan

Port of Nanbeige4.3-33B to the assembly engine. The code starts as a copy of `flint/` and links `../lib`.

## Model

- `Nurymanau/Nanbeige4.3-33B-MLX-4bit` at revision `604f4abb0d4ef97550aa76327dfc3953229b9d74`, 18.7 GB, downloaded once by `scripts/download.sh` into `models/nanbeige-4.3-33b`.
- `LlamaForCausalLM`, dense: 52 layers, hidden 7168, 56 query heads and 8 key/value heads of 128, MLP 22016, vocabulary 166912, RoPE theta 120000000 on all 128 dimensions of every layer, RMSNorm eps 1e-5, untied `lm_head`, no biases, no q/k norm, no sliding window, no attention sinks.
- MLX affine 4-bit, group 64, bf16 scales and biases. Tensors: `model.embed_tokens`, `model.layers.N.{input_layernorm,post_attention_layernorm}.weight`, `model.layers.N.self_attn.{q,k,v,o}_proj.{weight,scales,biases}`, `model.layers.N.mlp.{gate,up,down}_proj.{weight,scales,biases}`, `model.norm.weight`, `lm_head.{weight,scales,biases}`.
- Chat: ChatML (`<|im_start|>` 166100, `<|im_end|>` 166101), `<think>` 166103, `</think>` 166104, `<tool_call>` 166105, `</tool_call>` 166106. Tool calls are XML text: `<function=NAME><parameter=KEY>VALUE</parameter></function>` between the tool call tokens. Template in `tokenizer_config.json`.

## Differences from Flint and how each is handled

- Group 64 instead of 32: `lib` has group-64 entry points that read the scales and biases in place: `_matmul4_rows64` and `_matmul4_rows_batch64` (the group-32 functions are the same macro instantiated with 32, instruction for instruction unchanged), `_embed_row4` (4-bit embedding row, group as an argument), and `_gpu_matmul4_64`, which passes the group size to the `mm`, `ms` and `mv` kernels in the parameter block. Results are bit-identical to expanding the scales to group 32.
- 7 query heads per key/value head instead of 8: q stays contiguous (56 heads). `_attn_block` reads 8 heads from offset group * 7 heads (the 8th is the next group's first head, or 512 bytes of slack after the last token, and is discarded); `_attn_merge` takes the number of heads to write (x4). The Metal kernels this model runs (`ap`, `ar`, `as`) index 7 query heads per key/value head; `attn`, which takes heads per group (`hg`) in its argument block, is no longer used here.
- No attention sinks: a sink row of -inf on the CPU path; the GPU kernels this model runs have none.
- RoPE on every layer, no `no_rope` layers.
- Dense MLP in every layer; MoE, router, shared expert, sliding cache and sinks are removed.
- Tokenizer: SentencePiece-style BPE (Metaspace, byte fallback, no pre-tokenizer split). `lib/tools/tokidx.mjs` writes token bytes with `▁` as a space byte, so BPE runs on raw text; bytes map to their single-character token or to `<0xHH>`; characters of more than one byte get synthetic prefix merges ranked before all real merges, and leftover synthetic ids expand to their byte tokens. No token contains a newline and no merge uses a byte token, so `_pretok_split` returns the whole text as one piece.
- Server: ChatML template and the XML tool call parser; no grammar masks in the first version.

## Shared engine

One engine for every model. Shared code moves out of `flint/` before the Nanbeige forward pass is written; Flint's tests and its greedy token output stay identical after the move.

- `lib/engine/`: `main.S` (CLI), `serve.S` (engine side of the server protocol), `prof.S`, compiled per model against that model's `src/defs.h` (vocabulary size, stop tokens, prompt template, cache sizes).
- `lib/server/server.mjs`: the HTTP server; the model folder supplies `server/chat.mjs` (template, tool call parser, stop strings, optional grammar).
- `lib/tools/tokidx.mjs`: one tokenizer index tool for byte-level and Metaspace/byte-fallback BPE.
- A model folder keeps only `src/defs.h`, `src/load.S` (tensor table), `src/model.S` (forward pass), `src/pretok.S`, `server/chat.mjs`, `scripts/download.sh`, its tests and fixtures.

## Ports

- 11600: Flint (not touched).
- 11601: this engine (`asm/nanbeige` in opencode).
- 11602: reference, `mlx_lm.server` on the same files (`mlx/default_model` in opencode; mlx-lm serves its command-line model under the id `default_model`).

## Stages

1. Reference: done. `tools/mlxref.py` (`uvx --from mlx-lm python -I tools/mlxref.py models/nanbeige-4.3-33b tests/fixtures/gen/NN.ids`) writes the last-position logits and 32 greedy ids for the three fixtures (18, 370 and 1487 tokens).
2. Tokenizer: done.
3. CPU engine: done. Logit cosine 0.99986 to 0.99998 against MLX, same top token; greedy ids equal MLX over 32 tokens on fixtures 01 and 03, over 28 on 02.
4. Server: done (`server/chat.mjs`, no grammar masks); chat and tool-call requests checked on port 11601.
5. GPU: done. Every block runs on the GPU path: prompt blocks of 32 to 2048 tokens, blocks of 2 to 8 tokens and single tokens.
6. Measurement against stage 1: done in High Power mode, numbers in README.md.

## Next

Measured 2026-12-17, High Power, with a browser running on the machine, unless noted. Prompt prefix reuse between requests works (a repeated 2508-token chat returns `cached_tokens` 2508 in 0.8 s).

- Decode: 13.3 tok/s at 370 tokens, 11.6 tok/s (86 ms/token) at 10403 tokens; 47.5 tok/s on a file edit with prompt-lookup drafts (12.8 without). Over HTTP against mlx-lm in one session: 14.0 vs 12.2 tok/s at 2517 tokens, 12.2 vs 11.1 at 9946, 46.4 vs 12.5 on the file edit.
- Prompt: 98.3 tok/s at 370 tokens, 92.1 tok/s at 10403. First token over HTTP: 25.2 s vs 24.7 s at 2517 tokens, 106.2 s vs 105.0 s at 9946.
- opencode `calc.py` task: 185 s, mlx-lm 211 s, both 4 turns (313 s and 201 s before everything under Done).

Done:

- Single-token attention over a long cache: the two-pass `as` and `aj` kernels, each K and V row read once for the 7 query heads of a group. Decode at 10403 tokens went from 5.86 to 11.31 tok/s.
- Prompt matmul with 16-bit tiles for group 64 (`mh`, half weight tile, bfloat16 activation tile, float accumulation): 6.5 TFLOPS against 5.7, prompt 85.5 to 94.8 tok/s at 1487 tokens. Flint keeps the exact `mm` kernel.
- Prompt attention: `ap`, a port of MLX `steel_attention` (32 queries of one head per threadgroup, 16-key tiles, half Q tile, softmax in registers). 82 ms per layer for 2048 queries over 10403 keys under sustained load against 146 ms for `attn` (MLX 85 ms); attention in the 10403-token prompt went from 21.7 s to 12.3 s and the prompt from 85.9 to 92.1 tok/s.
- Small blocks on the GPU: 2 to 8 tokens in one command buffer (`nr`, `rr`, `ar`, `mq`); an 8-token block takes 114 ms against 84 ms for one token and 554 ms before.
- Prompt-lookup drafts in `lib/engine/serve.S`, behind `DRAFT_MAX` from `src/defs.h` (without it `serve.o` is byte for byte the same): edit request 12.8 to 47.5 tok/s with 94% of drafted tokens accepted, prose 13.2 to 13.8 tok/s with 31% accepted.

Tried and not kept: encoding the next single-token command buffer while the current one runs (13.09 and 12.90 tok/s against 13.04 and 12.93).

Jobs, in order:

1. Block matrix product: an 8-token block costs 1.37 times a single token against a target of 1.3. `mq` runs at 5.0 to 5.45 TFLOPS and 165 to 190 GB/s while `mh` reaches 6.5 TFLOPS and `mv` 250 GB/s; at 6.5 TFLOPS the block would cost about 1.2 times. Other simdgroup counts, rows per threadgroup and 16 tokens per pass were slower (README, Numbers); half or bfloat16 activations would cut the reads of X, which are four times the weight bytes per threadgroup, at the price of logits further from the single-token pass.
2. Block and single-token passes agree to about the fourth decimal of a log probability, and K and V of accepted drafts stay in the cache, so the difference grows to about 1e-3 over tens of tokens; one of six test requests samples a different token. A block kernel with the summation order of `mv` would make drafts exact.
3. Prompt matrix products are 98 s of the 112 s prompt at 10403 tokens and run at 6.5 TFLOPS against 6.7 for MLX.
