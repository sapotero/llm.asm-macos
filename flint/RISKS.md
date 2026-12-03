# Known pitfalls

Mistakes that are easy to make when changing the Flint engine or server. Setup and architecture are in [README.md](README.md).

To find a broken layer, run `build/forward_driver models/flint-v1.1 tests/fixtures 02`: it compares the residual stream after the embedding and after layers 0, 1, 2, 5 and 48 with `tests/fixtures/layers/`. The first mismatch names the block type: layer 0 is full attention with a dense MLP, 2 is sliding attention with MoE, 5 is full attention with MoE.

## Weights

- In 4-bit data, element `2j` is the low nibble. The wrong order makes logits random from layer 0 on.
- Dequantization is `w = q * scale + bias`; the bias multiplies the sum of the 32 inputs of its group. The kernels have no group-64 path, so Flint 1.0 weights (groups of 64) are not supported.
- Scales and biases are BF16 (shift left by 16 to get fp32), not IEEE half floats. The key/value cache is IEEE fp16.
- Tensor lookup matches the name with its leading `"` and trailing `":{`, so `model.layers.1.` cannot match `model.layers.10.`. Layers 0 and 1 use `mlp.down_proj`; layers 2 to 48 use `mlp.switch_mlp.down_proj` and `mlp.shared_expert.down_proj`.
- `data_offsets` count from the end of the header (`8 + N`) and exceed 32 bits; parse them with `strtoull`.
- Expert `e` of `gate_proj` starts at `e * 512 * 1024` bytes, of `down_proj` at `e * 2048 * 256`; its scales and biases at `e * rows * (inputs / 32) * 2`, 65536 bytes for both. An error here breaks only the MoE layers.

## Attention and routing

- Order: projection, per-head RMSNorm, RoPE, cache write, scale, scores.
- Full-attention layers (0, 1, 5, 9, ..., 45, 48) get no RoPE. Applying it there degrades long prompts while short ones still look fine.
- RoPE pairs are `(i, i + 64)`, not `(2i, 2i + 1)`. Query head `h` reads key/value head `h / 8`.
- The sink `softmax_offset[h]` is one extra logit in the denominator and adds no value vector.
- The sliding window holds 513 keys including the current one. Both ring slots must be written; a bug here shows only after 513 tokens.
- The router uses sigmoid, not softmax, and divides the 6 selected weights by their sum. The shared expert has no gate.
- `lm_head` is its own matrix, not the embedding. There is no BOS token.
- Fixtures match by cosine and argmax, not bit for bit; a greedy sequence can split where the top two logits are close. They come from this engine's CPU path, so a pass shows that the output did not change, not that it is right.
- A single int8 per activation group splits greedy output at the 2nd token, which is why the kernel uses two parts per input ([docs/experiments-cpu.md](docs/experiments-cpu.md)).

## Tokenizer

- `\s` is the Unicode `White_Space` property (includes U+0085, excludes U+FEFF), not JavaScript's `\s`.
- Each split runs on every piece of the previous split as a whole string, so `(?!\S)` succeeds at the end of a piece.
- `Lm`, `Lo` and `M` belong to both of the first two alternatives; the optional leading character is dropped when the match fails with it.
- `"  word"` gives `" "` and `" word"`; `"12345"` gives `"123"` and `"45"`. Contractions are case-insensitive, straight apostrophe only.
- All 144 added tokens, `<think>` and `<tool_call>` included, are matched before any split.
- Merge rank is the index in `merges`; the lowest rank merges first, leftmost on a tie.

## Assembly on macOS

- Variadic arguments (`dprintf`, `snprintf`) go on the stack on Apple arm64; see the calls in `src/main.S`.
- `x18` is reserved, the stack stays 16-byte aligned, data addresses need `@PAGE` and `@PAGEOFF`.
- A pool job writes only its own row range; `scratch` is per thread.

## Engine protocol

- Token bytes can include `\n`; read exactly `n` bytes after a `T` line. A UTF-8 character can span two `T` chunks.
- Send exactly one `M` or `C` per `N`. An unrequested line is read as the next request and both sides hang.
- `SIGUSR1` does not wake an engine blocked waiting for a mask; answer the pending `N` with `C` too.
- Sampling order: penalties, mask, logprobs, sampling. Penalty counts reset per request.
- When the previous answer's reasoning is dropped from the history, prefix reuse must restore the saved sliding caches.
- A cancel during decode keeps the caches. A cancel during prompt processing must drop the saved prompt unless the reused prefix covered it, since the full-attention caches past that prefix have been overwritten.
- Prompt JSON uses `", "` and `": "` separators, unlike `JSON.stringify`. Check rendering byte for byte against `tests/fixtures/render/`.

## Constrained decoding

- Tokens are checked byte by byte, so `"},` can close a string and continue; only marker tokens switch grammar elements.
- A complete number accepts both more digits and whatever may follow the value.
- Used property names and the JSON stack belong to the matcher state and its memo key.
- Token 150005 is allowed only after a tool call, 150018 never.

## GPU

Every kernel loop needs a fixed iteration bound, and no kernel may wait on memory the CPU writes after the dispatch starts. A kernel polling such a flag never sees the write and spins forever. It survives `kill -9` of its process and holds the GPU at 100% until logout or reboot; `ioreg -r -d 1 -c IOAccelerator | grep 'Device Utilization'` shows it.

`_gpu_matmul4`, `_gpu_attn`, `_gpu_router` and `_gpu_wait` return nonzero on failure; check `w0` after each, as `src/model.S` does with `cbnz w0, gpu_fail`. A CPU step placed between `_gpu_commit` and `_gpu_wait` must not read the outputs of that buffer or write its inputs.
