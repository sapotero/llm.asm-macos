# Plan

Speed work on the Flint 1.1 engine. One job at a time, in order. Each job is one branch, one pull request.

## Baseline

Apple M4 Pro, 48 GB, High Power, 10 threads, 2026-12-03, `rec` 0.1.3 for comparison.

- Decode, 300-token prompt: 103.8 tok/s, `rec` 131.2 tok/s.
- Decode, 2000-token prompt: 98.3 tok/s, `rec` 124.0 tok/s.
- Decode, 129807-token prompt: about 20 tok/s; `rec` 32 tokens in 1.057 s including the first token.
- First token, 129807-token prompt: 589.5 s, `rec` 480.5 s.

## Rules for every job

- Read the named `rec` source first and write down what it does, with file and line. The clone is read-only data.
- Measure before and after with the same command, five runs, report the median. One model process at a time.
- Keep a change only if the median improves by 2% or more and `make test`, `make gputest` and `make check` pass. Otherwise revert it and record the numbers in `docs/experiments-cpu.md` or `docs/experiments-gpu.md`.
- No new GPU kernel, no loop with a bound that is not a constant or a clamped parameter, no atomics or waits in a shader. Every GPU run goes under `perl -e 'alarm 60; exec @ARGV'`.
- No prompt longer than 32000 tokens in a job. The 130k measurement is made once for the README diagram.
- Weights stay memory-mapped from the safetensors files. No repacked copy of the weights.
- Port 11600 belongs to the running server. Do not use or stop it.

## Measurement commands

Run from `flint/`.

- Short decode: `bash -c 'build/asm-llm --tokens "$(cat tests/fixtures/gen/02.ids)" -n 256 --temp 0 2>&1 >/dev/null' | grep decode`
- Profile: the same command with `--profile`.
- Long decode: a 16000-token prompt (the ids of `tests/fixtures/gen/03.ids` eight times, comma-joined), `-n 64 --temp 0`, read the `decode` line.
- Kernel micro benchmark: `../lib/build/test_matmul4` (1-thread GB/s of weights only; 10-thread ns per row in the `batch ... threads 10` lines).
- Thread count: the profile command with `-t N`.
- The profile GB/s column counts 9/16 byte per weight (`src/prof.S:79-80`, scale only, a group-64 leftover); real bytes with scales and biases are 10/16 per weight, so multiply the printed GB/s by 10/9.

## Jobs

### 1. Matmul core

Facts behind the list (2026-12-03, `--profile`, 10 threads, 103.06 tok/s, 9.703 ms per token):

- Bytes per token with scales and biases (0.625 byte per weight): q 5.24 MB, k 0.66, v 0.66, o 5.24 per layer (x49: qkv 321.2 MB, o 256.9 MB); dense gate+up 15.73, down 7.86 per layer (x2); routed gate+up 7.86, down 3.93 per MoE layer; shared gate+up 2.62, down 1.31 per MoE layer; router bf16 1.05 per MoE layer; lm_head 192.2 MB; embedding 1.3 KB. Total 1606 MB per token, 165 GB/s average.
- Per stage: qkv 1.623 ms, 198 GB/s; o_proj 1.402 ms, 183 GB/s; gate+up 2.641 ms (524.3 MB), 199 GB/s; down 1.480 ms (262.1 MB), 177 GB/s; lm_head 0.849 ms, 226 GB/s; router+top6 0.382 ms, 129 GB/s.
- CPU memory ceiling is about 226-230 GB/s: lm_head gives 198 GB/s at `-t 8`, 226 at `-t 10`, 221 at `-t 14` (decode 96.63, 103.06, 88.18 tok/s). Efficiency cores add no bandwidth.
- Compute ceiling: one thread 41.9 ns per row at 2048 inputs (1280 bytes) = 30.5 GB/s, x10 = 305 GB/s, above the memory ceiling. This is why cutting 127 to 101 instructions per `Lq_chunk` changed nothing.
- Loss is per call: at 226 GB/s the stages would take qkv 29.0, o 23.2, gate+up 47.3, down 23.7 us per layer; measured 33.1, 28.6, 53.9, 30.2 us, so 4-6.6 us lost per call, about 1.1 ms per token. Main-thread join wait accounts for 1.0-2.0 us per call.
- Serial main-thread work with nine idle workers: act quant 0.151, silu 0.112, sampling 0.078, qk-norm+rope 0.072, residual 0.068, rmsnorm 0.051, kv store 0.037 ms per token.
- CPU bound: 1606 MB at 228 GB/s is 7.04 ms; with attention and serial work about 8.4 ms, about 119 tok/s. `rec` at 131 tok/s is out of reach for the CPU without reading fewer bytes per token.

#### H0. Split the per-call loss (measurement, no speed change)

- Change: (a) `src/prof.S:79-80` count 10/16 byte per weight. (b) In `../lib/threads.S`, when `_pool_prof` is on, record per call the time from the wake store to each worker's first chunk, and from the first finished worker to the last. (c) In `../lib/tests/test_matmul4.c` `bench`: a 10-thread run on a 6.5 MB matrix (5120 x 2048, the qkv size) repeated over 40 different copies, and a 1-thread run on a 2 MB matrix repeated 100 times (L2 resident).
- Evidence: the 4-6.6 us per call above has no known cause; wake latency, imbalance and stream start-up give different fixes.
- Measure: profile command; `test_matmul4`.
- Keep: always kept if `make test` passes (measurement only). Results decide between H1 and the later items.
- Touches: `src/prof.S`, `../lib/threads.S`, `../lib/tests/test_matmul4.c`; collides with nothing below except H2 (both read pool timing).
- Size: small.

#### H1. Software prefetch one row block ahead in `_matmul4_rows`

- Change: `../lib/matmul4.S`, `_matmul4_rows`, loop `Lq_chunk`. Keep one extra pointer that starts at the first weight byte after row 3 of the block (the next block, contiguous since rows are contiguous) and advances 128 bytes per iteration; issue one `prfm pldl2strm` on it per iteration. One iteration consumes 4 x 32 = 128 weight bytes and a block has in_dim/64 iterations and in_dim/64 lines, so the prefetch stays exactly one block (4 KB at 2048 inputs) ahead.
- Evidence: per-thread rate falls from 30.5 GB/s (1 thread) to 24.7 (`-t 8`) and 22.6 (`-t 10`) while the bandwidth stays below the ceiling at `-t 8`, which points to too few misses in flight. The earlier test (`docs/experiments-cpu.md:85`) prefetched only 256 bytes ahead inside each row, less than the hardware prefetcher already covers; a 4 KB lookahead that crosses 16 KB page boundaries is not tested.
- Measure: short decode, five runs, median; profile for qkv, o_proj, down; `test_matmul4` 10-thread `rows` value.
- Keep: median +2% or more and `make test` passes (output is unchanged, prefetch has no effect on values). Drop otherwise; also try 2 blocks ahead once before dropping.
- Touches: `Lq_chunk` and `Lq_block` only. Collides with H6 (same file, other function) and H7.
- Size: small.

#### H2. Run the router with the shared expert gate and up products in one pool job

- Change: `src/model.S`, `Lmoe` (`model.S:598-635`) with `mm_job` (`model.S:216-257`) and `router_job` (`model.S:260-270`). Give `mm_ents` an entry kind for the bf16 router rows (calls `_dot_bf16_rows` instead of `_matmul4_rows_batch`), queue router plus `LR_SH_GATE_W` and `LR_SH_UP_W` in one `mm_go`, then sigmoid and top-6, then the routed gate and up in a second `mm_go`. The shared gate and up leave the second job.
- Evidence: router+top6 0.382 ms per token at 129 GB/s for 49.3 MB, against about 0.22 ms at 226 GB/s; the router is a separate 1 MB pool call per MoE layer (`model.S:603-607`, 25.6 rows per thread with `ROUTER_CHUNK` 2). The shared gate and up read the same normalized vector and do not depend on the router.
- Measure: short decode, five runs, median; profile rows router+top6 and gate+up.
- Keep: median +2% or more, outputs identical to before (same functions, same inputs). Expected 0.1-0.15 ms per token, so likely 1-1.5%; drop if below 2%.
- Touches: `mm_job`, `Lmoe` gate+up part. Collides with H3 (same job); do H2 and H3 one after the other.
- Size: medium.

#### H3. SiLU and multiply inside the gate and up job

- Change: `src/model.S`, `mm_job` and `Lexp_up` (`model.S:620-653`), dense path `model.S:576-585`. Queue gate and up of one expert as a paired entry: a worker takes the same 8 rows of gate and of up, then writes `silu(g) * u` into `CTX_EXP_A` (or `CTX_MLP_A`) using the same per-element arithmetic as `_silu_mul_f32`, so the serial `_silu_mul_f32` calls disappear.
- Evidence: silu 0.112 ms per token on the main thread while nine workers idle (profile row silu, 1.16%).
- Measure: short decode, five runs, median; `make test` (fixtures compare outputs).
- Keep: median +2% or more and identical generated tokens; expected about 1%, combine with H2 before judging if each alone is below 2%.
- Touches: `mm_job`, `Lexp_up`, `Lexp_silu`. Collides with H2.
- Size: medium.

#### H4. Vector greedy argmax for temperature 0

- Change: `../lib/sample.S`, `_sample_token` greedy loop (`sample.S:18-28`), one float per iteration with a branch over 150144 logits. Replace with a 4-lane `fmax` scan of 16 floats per iteration, then a second pass for the first index equal to the maximum (keeps the lowest index on ties, as now).
- Evidence: sampling 0.078 ms per token (0.80%).
- Measure: short decode, five runs, median; token ids must match `tests/fixtures/gen` exactly.
- Keep: identical tokens and +0.5% or more on the median (below the 2% rule, so merge it with another job's pull request rather than alone). NaN logits must behave as now (`fcmp`, `b.le`).
- Touches: `../lib/sample.S` only. Collides with nothing.
- Size: small.

#### H5. Draft tokens verified in one block (prompt lookup)

- Change: `src/main.S` decode loop and `src/model.S` `_model_forward_block` with `MAX_BLOCK` 8 already used for prefill. Draft up to 3 tokens by matching the last 2-3 generated ids in the prompt and output, run them as one block through the batched CPU path, keep the accepted prefix. At temperature 0 the output equals plain decode because the batched path is bit-identical to token-by-token (`docs/experiments-cpu.md:50`, `../lib/tests/test_matmul4.c:173`).
- Evidence: `test_matmul4` today at 10 threads, 2048 inputs: 6.123 ns per row and input for 1 input, 4.118 for 4. Per two accepted tokens: 1052 MB of non-expert bytes read once instead of twice, routed experts up to about 1.8 times.
- Measure: short decode and a repetitive prompt (code or a quoted document), five runs, median; generated ids must match plain decode.
- Keep: +5% or more on the short decode with identical ids. Drop otherwise.
- Touches: decode loop, block path; needs H6 for 2- and 3-token blocks.
- Size: large.

#### H6. Batch path for 2 and 3 inputs

- Change: `../lib/matmul4.S`, `_matmul4_rows_batch`, `bptr` (`matmul4.S:228-234`) clamps input pointers to the last input, so 2 or 3 inputs cost the work of 4.
- Evidence: 10 threads, 2048 inputs: 8.236 ns per row and input at 2 inputs against 6.123 at 1 (0.74x); 1 thread 70.1 against 41.9 ns.
- Measure: `test_matmul4` batch lines; must keep byte-identical output (`test_matmul4.c:173`).
- Keep: 2 inputs at or below 2 x the 1-input time per row. Only matters for H5 or short prompt blocks.
- Touches: `Lb_*` code. Same file as H1 (different function).
- Size: medium.

#### H7. SME2 kernel for the rows path

- Change: new streaming-mode function next to `_matmul4_rows` using multi-vector `usdot` into ZA (CPU reports `FEAT_SME2` 1, `sme_max_svl_b` 64).
- Evidence against: decode is at the memory ceiling (lm_head 226 GB/s, `-t 14` no gain); compute is not the limit. Only try if H0 shows the per-call loss comes from compute.
- Keep: +2% median. Size: large. Collides with H1.

#### Not to repeat

- Fewer instructions in `Lq_chunk` (8-row blocks, `tbl` nibble decode, bias out of the loop, `sdot`/`usmmla`): compute is 305 GB/s against a 228 GB/s memory ceiling, and the 101-instruction loop changed nothing.
- Efficiency cores: `-t 14` 88.18 tok/s against 103.06.
- Single int8 activation instead of main plus residual: changes greedy output (`docs/experiments-cpu.md:17`).
- Pruning lm_head rows: every row can be the argmax or in the top 20; no safe skip.

### 2. Decode attention at long context

- Files: `../lib/attn.S` (`_attn_block`, `_attn_merge`), callers in `src/model.S`. Decode at a 16000-token prompt: 66.7 tok/s; at 129807 tokens about 20 tok/s.
- Reference: `rec` `kernels/megakernel.py:620-693` (partial pass per part of the sequence, online softmax with one exp per step, sinks start the running maximum), `:277-318` (merge), `:890-903` (number of parts), `kernels/kv_teams.py:80-145`.
- First profile the 16000-token decode and report bytes read per second in attention. Then try, one at a time: a different split of the sequence across threads; one pass over keys and values instead of two if the code does two.

### 3. Decode on the GPU

- Reference: `rec` `kernels/megakernel.py:823-975`, `resident_block.py:78-88`. It needs a resident kernel with barriers between phases. Not started without an explicit go from the owner.

### Later, not started

- Sliding-window prompt processing in 512-query tiles: `rec` `kernels/m4_max_prefill.py:86-104`.
- Sort prompt tokens by expert, one fused gate and up product per expert: `rec` `kernels/m4_max_prefill.py:49-144`.
- Speed against context length diagram for the README, measured once.
