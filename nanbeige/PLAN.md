# Plan

Port of Nanbeige4.3-33B to the assembly engine. The code starts as a copy of `flint/` and links `../lib`.

## Model

- `Nurymanau/Nanbeige4.3-33B-MLX-4bit` at revision `604f4abb0d4ef97550aa76327dfc3953229b9d74`, 18.7 GB, downloaded once by `scripts/download.sh` into `models/nanbeige-4.3-33b`.
- `LlamaForCausalLM`, dense: 52 layers, hidden 7168, 56 query heads and 8 key/value heads of 128, MLP 22016, vocabulary 166912, RoPE theta 120000000 on all 128 dimensions of every layer, RMSNorm eps 1e-5, untied `lm_head`, no biases, no q/k norm, no sliding window, no attention sinks.
- MLX affine 4-bit, group 64, bf16 scales and biases. Tensors: `model.embed_tokens`, `model.layers.N.{input_layernorm,post_attention_layernorm}.weight`, `model.layers.N.self_attn.{q,k,v,o}_proj.{weight,scales,biases}`, `model.layers.N.mlp.{gate,up,down}_proj.{weight,scales,biases}`, `model.norm.weight`, `lm_head.{weight,scales,biases}`.
- Chat: ChatML (`<|im_start|>` 166100, `<|im_end|>` 166101), `<think>` 166103, `</think>` 166104, `<tool_call>` 166105, `</tool_call>` 166106. Tool calls are XML text: `<function=NAME><parameter=KEY>VALUE</parameter></function>` between the tool call tokens. Template in `tokenizer_config.json`.

## Differences from Flint and how each is handled

- Group 64 instead of 32: `lib` has group-64 entry points that read the scales and biases in place: `_matmul4_rows64` and `_matmul4_rows_batch64` (the group-32 functions are the same macro instantiated with 32, instruction for instruction unchanged), `_embed_row4` (4-bit embedding row, group as an argument), and `_gpu_matmul4_64`, which passes the group size to the `mm`, `ms` and `mv` kernels in the parameter block. Results are bit-identical to expanding the scales to group 32.
- 7 query heads per key/value head instead of 8: q stays contiguous (56 heads). `_attn_block` reads 8 heads from offset group * 7 heads (the 8th is the next group's first head, or 512 bytes of slack after the last token, and is discarded); `_attn_merge` takes the number of heads to write (x4). The Metal `attn` kernel takes heads per group (`hg`) in its argument block, derives the token stride from the grid, and stores only the first `hg` rows.
- No attention sinks: a sink row of -inf (CPU) and a -inf sink array (GPU; the argument block holds 64 sinks).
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
5. GPU: done. Prompt blocks of 32 tokens or more and single-token decode run on the GPU path (`mv` kernel for decode, faster than the CPU path in the measured Low Power mode).
6. Measurement against stage 1: done in High Power mode, numbers in README.md.

## Next

Measured 2026-12-17, High Power, with a browser running on the machine; mlx-lm numbers are from 2026-12-15. Prompt prefix reuse between requests works (a repeated 2508-token chat returns `cached_tokens` 2508 in 0.8 s).

- Decode: 12.5 tok/s at 370 tokens, 11.3 tok/s (87 ms/token) at 10403 tokens; mlx-lm 12.75 tok/s at 400 tokens, 9.14 tok/s (109 ms/token) at 17374 tokens.
- Prompt: 93.9 tok/s at 370 tokens, 83.7 tok/s at 10403; mlx-lm 85 tok/s at 17374.
- opencode `calc.py` task, before the two jobs below: 313 s, mlx-lm 201 s, both 4 turns.

Done:

- Single-token attention over a long cache: the two-pass `as` and `aj` kernels, each K and V row read once for the 7 query heads of a group. Decode at 10403 tokens went from 5.86 to 11.31 tok/s.
- Prompt matmul with 16-bit tiles for group 64 (`mh`, half weight tile, bfloat16 activation tile, float accumulation): 6.5 TFLOPS against 5.7, prompt 85.5 to 94.8 tok/s at 1487 tokens. Flint keeps the exact `mm` kernel.

Jobs, in order:

1. Prompt attention at long context: 21.7 s of a 123.5 s prompt at 10403 tokens, which is 3.7 TFLOPS; 14 s would need 5.8 TFLOPS, and `mh` reaches 6.5 on a plain matrix product. Measured on the trial kernel (README, Numbers): more than about 14 simdgroup matrices live in a thread costs a factor of 2 (8 query matrices kept in registers: 4.25 to 2.21 TFLOPS), so the 16 output matrices of a 128-wide head have to be split over two simdgroups, which then exchange partial scores through threadgroup memory and a third barrier per key block; 16 keys per block instead of 32 gave 2.91 TFLOPS and 896 threads per threadgroup gave 3.6 to 3.7; the K and V tile reads from device memory are 25 ms of 130 ms per dispatch, and the 32 KB of threadgroup memory rule out both larger key blocks and more tokens per tile. The gain over `attn` disappeared under sustained load.
2. Small prompt blocks: blocks of 2 to 31 tokens run on the CPU because `ms` rejects `down_proj` (in_dim 22016 > 8192). Lift the limit so every block of a turn stays on the GPU.
3. Prompt-lookup speculative decoding (drafts from n-grams already in the context, verified in one GPU block); needs job 2.
