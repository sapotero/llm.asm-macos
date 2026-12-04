# CPU experiments

Measured changes to the CPU path of the Flint engine. Current design: [../README.md](../README.md); GPU work: [experiments-gpu.md](experiments-gpu.md).

Unless noted: Apple M4 Pro, 48 GB, High Power mode, 10 threads. "CPU prefill" means `--no-gpu`. On 2026-12-03 (Flint 1.1) decode is 103.8 tok/s after a 300-token prompt and CPU prefill 125.45 tok/s. Entries before [Flint 1.1](#flint-11) were measured on Flint 1.0, whose weights use groups of 64 inputs.

## Exact fp32 kernel

Nibbles expanded to floats, fp32 multiply-add. Logit cosine against an fp32 MLX reference: 1.000000 at 14 prompt tokens, 0.999992 at 300, 0.999975 at 2000. Decode 12-20 tok/s (Low Power mode). Kept as the correctness reference.

## fp16 cache

The key/value cache in fp16 gives a layer-48 residual error of 1.9e-2 against the fp32 reference; rounding q to fp16 as well moves it by 3.0e-2. Logits and greedy tokens still match the reference. Kept.

## Integer kernel

One int8 per activation group, of 64 or of 32 inputs, kept logit cosine near 0.99998, but greedy output split at the 2nd token. Dropped.

Two int8 parts per input, the rounded value and its residual scaled by 254 (about 15 bits), with 8 `usdot` per row per group (`matmul4_prep`, `matmul4_rows` in `../lib/matmul4.S`): one thread went from 3.3 to 20.8 GB/s and decode from 19.1 to 31.8 tok/s in Low Power mode; a later pass reached 31.5 GB/s. Kept.

## Power mode and thread count

Decode: about 40 tok/s in Low Power mode, about 100 tok/s in High Power mode. `-t 10`, the P-core count, is fastest; `-t 11` and `-t 12` drop to 73-83 tok/s because work lands on efficiency cores. Hence the default of one thread per P-core, and the High Power warning in `scripts/prepare.sh`.

## Decode profile

At about 100 tok/s, 10.5 ms per token: expert gate+up 27%, q/k/v projections 15%, expert down 15%, o_proj 14%, attention 12%, output head 7%, router 5%, serial rest 5%. Matrix products ran at 140-170 GB/s.

## Thread pool

- Job chunks of 4 rows changed nothing; 64 were slower. Dropped.
- Each grab takes a quarter of the remaining range, by the owner or a thief (`../lib/threads.S`): decode 102.6 to 106.9 tok/s, prefill 99.7 to 104.0 tok/s, pool wait 0.84 to 0.45 ms per token. Kept. An eighth instead of a quarter was slower (104.0 tok/s).

## Output head only for the last prompt token

Final norm and output head run only for the last prompt token: prefill 102.7 to 110.7 tok/s. Kept.

## Attention

- `fmlal` (fp16 multiply, fp32 accumulate) failed the 1e-5 test tolerance. Dropped.
- One pass over the 8 query heads of a key/value head, the key range split into min(10, ceil(n/64)) blocks, partial softmax results merged online (`attn_block`, `attn_merge` in `../lib/attn.S`): decode 106.1 to 110.1 tok/s at 300 tokens of context and 106.6 to 117.6 tok/s at 2000; attention 1.07 to 0.64 ms per token. Layer-48 error 1.93e-2 to 2.23e-2, within the 1.95e-2 to 3.4e-2 spread of summation order alone. Kept.
- 64-key tiles lowered cosine to 0.999971. Dropped.

## Batched kernel

`matmul4_rows_batch` (one weight row, several inputs): on 10 threads at in_dim 2048, ns per row and input fall from 5.28 for 1 input to 3.34 for 8, and stay there up to 32; at in_dim 512, from 1.27 to 0.90. On one thread, 8 inputs went from 32.0 to 28.6 ns. Two inputs were slower than two single calls; `usmmla` ran at half the rate of `usdot` and is not used.

## Batched CPU prefill

Prompts processed in blocks of 8 tokens (`MAX_BLOCK` in `src/defs.h`) with batched dense products, output bit-identical to token-by-token processing: prefill 113.7 to 141.5 tok/s on 300 tokens and 117.3 to 150.0 tok/s on 2000. Kept. Blocks of 16 were slower (138.8 against 143.5 tok/s).

## Decode tuning

- Router product with job chunk 2 instead of 8 and four accumulators: 0.464 to 0.372 ms per token, decode 113.9 to 114.8 tok/s (within noise). Kept. Sharing input loads across 4 rows (0.52 ms) and prefetching (0.46-0.55 ms) were worse.
- Activation quantization on the thread pool: 111.0 against 114.7 tok/s, because the product stages grew by the same amount. Reverted.
- A pool round trip costs 0.45 us, at most 0.25% of a token; not worth removing.
- Workers prefetching the next stage's weights: 113.83 to 114.03 tok/s with 4 cache lines, 111.04 with 16. Reverted.
- Sending the grammar-mask request before the forward pass: constrained decode 8.693 to 8.587 ms per token; the mask costs about 0.19 ms per token. Reverted.

Decode on the CPU is now close to its limit, about 115 tok/s.

## Shared kernel library

The model-independent kernels (matrix products, attention, vector math, sampling, thread pool, Metal host, tokenizer) moved from `src/` into `../lib/` and are linked as a static library. No speed change; 24 unit tests in `../lib/tests/`. Kept.

## Tokenizer

BPE merging in `../lib/tokenizer.S` keeps the symbols of a piece in a linked list and the candidate pairs in a min-heap ordered by merge rank, then position; a popped pair whose rank no longer matches its neighbours is skipped. Added tokens are tried only at bytes that begin one of them, looked up in a 256-bit first-byte table built at load. Time beyond startup:

- 100 KB of one repeated letter: 4600 to 10 ms;
- 100 KB of random lowercase letters: 11700 to 13 ms;
- 20 KB of Han text: 166 to 2.6 ms;
- 120 KB of English chat text: 12.0 to 6.7 ms.

Token ids unchanged. Kept.

## Flint 1.1

2026-12-03. The engine moved to Flint 1.1 INT4 (`RecursiveSI/flint-v1.1-int4`): same architecture and tokenizer, but one BF16 scale and bias per 32 inputs instead of 64. The kernels in `../lib/matmul4.S` and the engine constants follow group 32; Flint 1.0 support and the group-64 path were removed. Decode went from about 113 tok/s (Flint 1.0, 2026-12-02) to 101-104 tok/s; on 2026-12-03 `scripts/bench.sh` gives 103.8 tok/s after a 300-token prompt and 98.3 after 2000 (best of 3). CPU prefill on 300 tokens: 2391 ms, 125.45 tok/s. The fixtures under `../tests/fixtures/gen` and `../tests/fixtures/layers` were regenerated from this engine's CPU path; they are now a regression guard, no longer an fp32 MLX reference.

## Prefetch and spin length

2026-12-03, Flint 1.1, median of five runs of 256 decode tokens after a 300-token prompt, baseline 101.44 tok/s. Ideas taken from `sidx04/llm.asm` (`aarch64/DESIGN.md:820-831`, `aarch64/threads.s:414-424`).

- `prfm` 256 bytes ahead on the four weight row streams of `_matmul4_rows`: 101.09 tok/s. Reverted.
- `prfm` on the key and value streams of `_attn_block`, 16000-token prompt, median of three: 66.70 to 67.39 tok/s (+1.0%). Reverted.
- `POOL_SPIN_ITERS` 0x8000: 101.78 tok/s; 0x20000: 102.49 tok/s (+1.0%). Reverted.

Profile of the same decode: gate+up 27.20%, qkv 16.61%, down 15.30%, o_proj 14.46%, lm_head 8.84%, attention 7.71%.

## Group reduce in the rows kernel

2026-12-03, Flint 1.1, median of five runs of 256 decode tokens after a 300-token prompt, baseline 101.98 tok/s (micro 23.6 GB/s at 2048 inputs). One `Lq_chunk` iteration (64 inputs, four rows) is 127 instructions, 32 of them `usdot`.

- Integer group sums stored to a stack buffer, scales and biases applied in a pass after the loop: 91.93 tok/s (micro 17.7 GB/s). Reverted.
- Reduce kept inline with the four rows in the lanes, 101 instructions per iteration: 101.64 tok/s (micro 23.8 GB/s). Reverted.

Removing 26 of 127 instructions did not change the speed, so the scale and bias work does not limit this loop. `lib/tests/test_matmul4.c:173` compares the batch path with the rows path byte for byte, so the two paths must keep the same float order.

## Matmul core hypotheses

2026-12-03, Flint 1.1, 256 decode tokens after a 300-token prompt, base and variant alternated five times in one run, medians.

- H1, `prfm pldl2strm` one 4-row block (4 KB) ahead per `Lq_chunk` iteration in `_matmul4_rows`: 98.84 to 101.96 tok/s (+3.2%) and 98.83 to 101.23 (+2.4%). Kept. Two blocks ahead: +0.6%. `pldl1keep` one block ahead: +1.5%.
- H4, NEON greedy argmax in `_sample_token`: sampling 20.16 to 2.79 ms per 256 tokens, decode 99.45 to 100.21 tok/s (+0.8%), token ids identical. Kept.
- H1 and H4 together: 103.02 to 105.11 tok/s (+2.0%).
- H2, router in one pool job with the shared expert gate and up: 98.39 to 99.50 (+1.13%) and 99.82 to 99.97 (+0.15%); router plus gate+up 3.153 to 3.159 ms per token. Reverted.
- H3, SiLU and multiply inside the gate+up job: 99.41 to 99.36 and 102.29 to 102.57 (+0.27%). Reverted.
- H0, time lost per pool call against the lm_head rate (217 GB/s): wake-up 0.2 to 0.5 us, imbalance 1.3 to 2.7 us, unexplained 1.9 to 5.5 us. One thread runs at 29.1 GB/s in cache and 27.7 to 28.8 GB/s streaming, for every matrix shape of the decode path, so cache misses, first touch and uneven row ranges do not explain it.

Decode reads 1606 MB of weights, scales and biases per token: 165 GB/s at 103 tok/s. lm_head streams at 226 GB/s with 10 threads, 198 with 8, 221 with 14; decode is 96.63, 103.06 and 88.18 tok/s with 8, 10 and 14 threads.

## Pool range claiming and attention split

2026-12-03, Flint 1.1, base and variant alternated in one run, medians.

- Thread pool, one slot word holding front and end, the owner claims from the front and thieves from the back (`pool_run_chunks`), 256 decode tokens after a 300-token prompt: owner halves and thief quarters 101.23 to 106.01 tok/s in one set and 106.41 to 105.07 in the next; owner quarters 105.29 to 105.65; owner and thief halves 105.35 to 104.34. Token ids identical at 1, 2, 4, 10 and 14 threads. Reverted.
- `ATTN_BLOCKS` in `src/model.S`, 64 decode tokens after a 16000-token prompt, median of three: 20 blocks 68.06 to 67.13 tok/s; 40 blocks 67.55 to 71.45 (+5.8%); 80 blocks 68.22 to 71.25. With 40 blocks attention goes from 5.925 to 5.261 ms per token and its join wait from 61.51 to 17.90 ms per 63 tokens. Token ids identical on the 300-token and 16000-token prompts; on the 2000-token prompt the first 178 generated tokens match and the rest differ, because more blocks change the order of the partial sums above 640 keys. Kept with 40 blocks: rerun 64.93 to 69.14 tok/s (+6.5%), all checks pass.
