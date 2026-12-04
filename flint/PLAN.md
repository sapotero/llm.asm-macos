# Plan

Speed work on the Flint 1.1 engine. Three jobs run in parallel, each in its own worktree and branch, one pull request each. Engine runs are serialized with the shared lock (see Measurement commands).

## Baseline

Apple M4 Pro, 48 GB, High Power, 10 threads, 2026-12-03, after H1 (prefetch one row block ahead) and H4 (vector argmax); `rec` 0.1.3 for comparison.

- Decode, 300-token prompt: 105 tok/s (256 tokens), `rec` 124-139 tok/s. Profile run with `-n 64`: 110.25 tok/s.
- Decode, 2000-token prompt: 98.3 tok/s (measured before H1 and H4), `rec` 124.0 tok/s.
- Decode, 16000-token prompt: 66.7 tok/s; profile run with `-n 64`: 68.05 tok/s, attention 5.951 ms per token (40.5%).
- Decode, 129807-token prompt: about 20 tok/s, `rec` about 30.
- First token, 300 tokens: 557 ms, `rec` 808 ms.
- First token, 2000 tokens: 2330 ms, `rec` 2612 ms.
- First token, 16000 tokens: 24.0 s (666.55 tok/s).
- First token, 129807 tokens: 589.5 s, `rec` 480.5 s.

## Rules for every job

- Read the named `rec` source first and write down what it does, with file and line. The clone is read-only data.
- Measure before and after with the same command, five runs, report the median. One model process at a time.
- Keep a change only if the median improves by 2% or more and `make test`, `make gputest` and `make check` pass. Otherwise revert it and record the numbers in `docs/experiments-cpu.md` or `docs/experiments-gpu.md`.
- No new GPU kernel, no loop with a bound that is not a constant or a clamped parameter, no atomics or waits in a shader. Every GPU run goes under `perl -e 'alarm 60; exec @ARGV'`.
- No prompt longer than 32000 tokens in a job. The 130k measurement is made once for the README diagram.
- Weights stay memory-mapped from the safetensors files. No repacked copy of the weights.
- Port 11600 belongs to the running server. Do not use or stop it.

## Measurement commands

Run from `flint/`. Prefix every engine, `test_matmul4`, `forward_driver` and `make check` run with the shared lock: `/usr/bin/lockf -k /private/tmp/claude-501/-Users-sapotero-GolandProjects-llm-asm/2fd05273-61f8-452f-9ecf-39ec7fcb8506/scratchpad/bench.lock`.

- Base binary for alternated runs: before the first edit, `make build/asm-llm && cp build/asm-llm build/asm-llm.base`. Alternate base and variant five times each in one session and compare medians.
- Short decode: `bash -c 'build/asm-llm --tokens "$(cat tests/fixtures/gen/02.ids)" -n 256 --temp 0 2>&1 >/dev/null' | grep decode`
- Profile: the same command with `--profile`.
- 16000-token prompt file: `for i in 1 2 3 4 5 6 7 8; do cat tests/fixtures/gen/03.ids; done | paste -sd, - > build/long16k.ids`
- Long decode: `perl -e 'alarm 180; exec @ARGV' build/asm-llm --tokens "$(cat build/long16k.ids)" -n 64 --temp 0 2>&1 >/dev/null | grep decode`; add `--profile` for the attention row.
- Token identity: `build/asm-llm --tokens "$(cat FILE)" -n 256 --temp 0 --print-tokens 2>&1 >/dev/null | grep GEN_TOKENS`, once with `build/asm-llm.base`, once with `build/asm-llm`, then `cmp`. FILE: `tests/fixtures/gen/02.ids`, `tests/fixtures/gen/03.ids`; for `build/long16k.ids` use `-n 64`.
- GPU prompt stages at 16000 tokens: `perl -e 'alarm 60; exec @ARGV' build/forward_driver --ids build/long16k.ids --dump build/long16k.f32 models/flint-v1.1 tests/fixtures long 10 16384`; read `tokens ... time`, the `attention` value of `gpu split ms` and `argmax`. Compare two dumps with `build/logitcmp A.f32 B.f32`.
- Kernel micro benchmark: `../lib/build/test_matmul4` (1-thread GB/s of weights only; 10-thread ns per row in the `batch ... threads 10` lines).
- Thread count: the profile command with `-t N`.
- The profile GB/s column counts 9/16 byte per weight (`src/prof.S:79-80`), the Flint 1.0 size of a weight with its group-64 scale and bias. Flint 1.1 reads 10/16 byte per weight (group 32), so multiply the printed GB/s by 10/9.

## Jobs

Facts behind the choice (2026-12-03, 10 threads):

- Short decode is at the memory ceiling: 1606 MB per token; lm_head 0.838 ms = 229 GB/s real; qkv 211, o_proj 201, gate+up 207, down 186 GB/s real (300-token profile, x10/9). At 229 GB/s the four product stages would save 0.80 ms per token; H0 put the loss per call at wake-up 0.2-0.5 us, uneven finish 1.3-2.7 us, unexplained 1.9-5.5 us.
- Compute ceiling of the int8 kernel: 41.1 ns per row at 2048 inputs on one thread (`test_matmul4`), 305 GB/s on 10 threads, only 1.35x above the memory ceiling.
- Decode attention at 16000 tokens: 5.951 ms per token for 496 MB of fp16 keys and values (14 full layers x 4 heads x 16032 positions x 512 B, plus 35 sliding layers x 513 positions) = 83 GB/s; main-thread wait 62.78 ms over 63 tokens = 1.0 ms per token (17%). At 129807 tokens about 41 of 50 ms per token is attention (3.72 GB, about 90 GB/s).
- Prompt time fits t = 1.0725e-3 n + 2.673e-8 n^2 seconds (16000: 24.0 s measured, 129807: 589.5 s; predicts 2.25 s at 2000, measured 2.33 s). The n^2 part is full-layer GPU attention: 6.84 s at 16000 (28%), 450 s at 129807 (76%), 4.3 TFLOPS. The linear part, 1.07 ms per token, is already below `rec` at 2000 tokens.

### 1. Thread pool: owner claims from the front, thieves from the back

- Files and functions: `../lib/threads.S` `pool_run_chunks` (`Lchunks_range`, `Lchunk_claim`, `Lchunk_retry`, `Lchunks_next`), `_pool_run` (`Lrun_reset_cursor`); `../lib/lib.h` `POOL_GRAB_SHIFT`, `POOL_MAX_CHUNK`, new `POOL_OWN_SHIFT`.
- Evidence: today one grab takes a quarter of what is left, for the owner and for a thief alike, from the same front cursor. A 512-row range with chunk 8 (qkv) takes 15 claims per thread per call, each one a CAS plus a fresh `mm_job` and `_matmul4_rows_batch` entry; a thief takes the rows the owner was about to stream (and had prefetched one block ahead with H1). Grabbing an eighth instead of a quarter, about twice the claims, cost 2.7% (106.9 to 104.0 tok/s, `docs/experiments-cpu.md:32`), about 80 ns per claim. Half was never tried. Uneven finish 1.3-2.7 us per call (H0).
- Expected: 15 to 7 owner claims per call saves about 0.65 us per call, about 0.13 ms per token over about 200 product calls, plus part of the 1.3-2.7 us uneven finish: +1.5 to 3% short decode. Confidence: medium-low.
- Step 0, probe: set `POOL_GRAB_SHIFT` to 1 in the current code, measure short decode (five alternated runs), record the median, restore 2.
- Step 1: make the slot word a packed range. Low 32 bits: next free row (front); high 32 bits: end row. In `Lrun_reset_cursor` store `start | min(start + range, total) << 32` instead of `start`. Row counts stay below 2^32 (largest job: lm_head, 150144 rows).
- Step 2: in `pool_run_chunks` drop the end computation of `Lchunks_range` (end now comes from the word). In `Lchunk_claim` load the word, split front and end, `rem = end - front`, go to `Lchunks_next` when `rem` is 0.
- Step 3, owner (`x26 == x27`): `piece = rem >> POOL_OWN_SHIFT`, rounded down to a multiple of the job chunk, at least one chunk, at most `POOL_MAX_CHUNK` and at most `rem`. New word `(front + piece) | end << 32`; run `fn(arg, front, front + piece)`.
- Step 4, thief (`x26 != x27`): `cut = end - (rem >> POOL_GRAB_SHIFT)` rounded down to a multiple of the job chunk; if `cut <= front` or `cut == end` then `cut = front`. New word `front | cut << 32`; run `fn(arg, cut, end)`. The owner's stream is never split; thieves eat the tail.
- Step 5: both claims use one `cas` on the packed word and retry with the returned value, as `Lchunk_retry` does now. `POOL_OWN_SHIFT` 1 in `lib.h`.
- Sweep (`POOL_OWN_SHIFT`, `POOL_GRAB_SHIFT`): (1, 2), (2, 2), (1, 1). (2, 2) isolates tail stealing from fewer claims.
- The uncommitted per-call profiling patch (`git -C ../../llm.asm-macos-wt/h0 diff`) is not needed: its numbers are already recorded and the keep rule is the decode median. It edits `_pool_run` and `Lworker_enter`; apply it only locally for diagnosis, never in this pull request.
- Measure: short decode, five alternated runs, median; long decode (attention runs through the pool with chunk 1) and `--no-gpu` prompt time on `02.ids` must not lose more than 1%.
- Keep: short decode median +2% or more. Drop otherwise and record all sweep points.
- Correctness: work split changes no arithmetic (every row and every attention part is computed by the same code whoever claims it), so GEN_TOKENS must be byte-identical on `02.ids`, `03.ids` and `build/long16k.ids`; `make test`, `make gputest`, `make check`.
- Do not touch: `flint/src/model.S` (job 2 owns the attention split, `MM_CHUNK` stays 8), `../lib/attn.S` (job 2), `../lib/gpu.metal` and `../lib/gpu.S` (job 3).
- Size: small to medium.

### 2. Decode attention: finer split of long sequences

- Files and functions: `src/model.S` constant `ATTN_BLOCKS` (`model.S:39`), `Lattn_span` (`model.S:541-555`), `attn_job` (`model.S:273-336`), `attn_parts` (`model.S:103`); `../lib/attn.S` `_attn_block`, `_attn_merge` read only unless a step below names them.
- Facts from the code: one pool call per layer and token; jobs = 4 key/value heads x blocks, blocks = min(10, ceil(n/64)); each job is one contiguous key range of one head (`attn_job`, part p covers keys p*n/blocks to (p+1)*n/blocks); the last finisher of a head merges its parts (`_attn_merge`). Keys and values are read in one pass: per 32-key tile, scores over the keys, then the values of the same tile (`_attn_block` `Lscore`, `Lvalue_chunk`). `rec` (`kernels/megakernel.py:620-693`) also reads keys and values in one pass with an online softmax per step, but interleaves tokens across parts (`token += parts`) because it runs on GPU lanes; contiguous ranges stay right for CPU streams.
- What limits it: compute, not memory. 83 GB/s against 229. Per key and head the kernel issues 512 `fmla` (8 query heads x 128 x 2) plus about 120 other FP ops (`fcvtl`, reductions, softmax passes, `omerge`), about 158 cycles at 4 FP ops per cycle; measured about 240 thread-cycles. The 16000-token profile shows 1.0 ms per token of main-thread wait in attention (17%): at 16000 tokens a job is 1600 keys (about 85 us) and each thread owns 4 jobs, so the first thread to finish has nothing left to steal. At 300 tokens the same wait is 0.154 of 0.606 ms.
- Expected: jobs of about 400 keys cut the tail from about one 85 us job to about one 21 us job per full layer: about 0.67 ms per token at 16000 tokens, 68.05 to about 71 tok/s (+4 to 5%); about 0.11 ms (+1%) at 2000; if the tail stays 17% at 129807 tokens, about 5 ms of 50 (+10%). Confidence: medium (the wait is measured, its cause is inferred).
- Step 1: raise `ATTN_BLOCKS` from 10 to 40; keep `ATTN_BLOCK_SHIFT` 6 and the formula blocks = min(ATTN_BLOCKS, ceil(n/64)). Then n <= 640 keeps exactly today's split and summation order, so the 300-token decode is unchanged bit for bit. `attn_parts` grows to 4 x 40 x 4160 bytes; `_attn_merge` takes any part count (stack (nb + 1) x 32 bytes); `attn_done` counts to the new block count.
- Step 2: sweep `ATTN_BLOCKS` 20, 40, 80; keep the smallest value within 1% of the best.
- Step 3, only if step 1 is kept: read the attention `wait` column again. If it is still above 0.3 ms per token at 16000 tokens, record it with the per-key rate (attention ms / (key-heads per token)) for the next plan; do not change `_attn_block` arithmetic in this job.
- Measure: long decode with `--profile`, five alternated runs: decode tok/s, attention ms per token, attention wait. Also the 2000-token decode (`03.ids`, `-n 256`).
- Keep: long decode median +2% or more and 2000-token decode not slower than 1%.
- Correctness: GEN_TOKENS byte-identical on `02.ids` (guaranteed by step 1), `03.ids` and `build/long16k.ids` (summation order changes above 640 keys; any difference means drop and record the first differing position); `make test` (`lib/tests/test_math.c` `test_attn`), `make check` (`long-1024` to `long-5000` run the CPU attention with `--no-gpu`).
- Do not touch: `../lib/threads.S`, `../lib/lib.h` (job 1), `../lib/gpu.metal`, `../lib/gpu.S` (job 3), any other part of `model.S`.
- Size: small.

### 3. Prompt attention on the GPU: tiling of kernel `attn`

- Files and functions: `../lib/gpu.metal` kernel `attn` and its constants `AT`, `AK`, `NKB`, `CL`, `PER` (`gpu.metal:196-307`); `../lib/gpu.S` `_gpu_attn` (`gpu.S:427-447`: grid x = ceil(n/8), 256 threads).
- Facts from the code: one threadgroup per 8 prompt tokens and key/value head; each simdgroup is one token with its 8 query heads as matrix rows. Per 64-key tile: load keys to threadgroup memory, barrier, scores (16 x 8 MMA), softmax, load values, barrier, 128 MMA, barrier. Threadgroup memory is 16 KB keys/values + 16 KB scores = 32 KB, the per-threadgroup maximum, so loads and MMA of a core do not overlap unless the core holds a second threadgroup (unverified). The 8x8 query fragments are reloaded from device memory on every tile (16 loads per tile per simdgroup, more bytes than the key tile share). Sliding layers already read only the window (`tlo`, `gpu.metal:239,247`); `rec` (`m4_max_prefill.py:86-104`, top-level `rec_mlx`) needs 512-query tiles only to do the same through MLX SDPA.
- Evidence: the n^2 term above, 6.84 s at 16000 and 450 s at 129807 tokens, is this kernel on the 14 full layers, at 4.3 TFLOPS. `rec` is 109 s faster at 129807 with a slower linear part, so its attention is about 1.4x faster.
- Expected: 1.2-1.5x on the attention stage: 16000-token first token 24.0 to about 21.7-22.9 s (-5 to -10%); 129807 tokens about 440-515 s. Confidence: low-medium (share measured, mechanism inferred).
- Step 0: measure the `attention` split and total time at 16000 tokens with `forward_driver`, five runs.
- Step 1, `AK` 64 to 32: `NKB` 4, `CL` 8, `PER` 16; threadgroup memory 16 KB. All loops keep constant bounds; `nj` keeps its existing clamp.
- Step 2, hoist the query fragments: load `simdgroup_float8x8 mq[16]` once before the `jb` loop and use them in the score loop. Watch register spills (time is the judge).
- Step 3, `AT` 8 to 16 with `AK` 32: 16 simdgroups, 512 threads; scores 16 KB + keys 8 KB = 24 KB; `PER` 8. In `_gpu_attn`: grid x = ceil(n/16) (`add #15`, `lsr #4`), threads 512. Halves key/value tile loads per prompt token. If the pipeline's maximum threads per threadgroup is below 512 the dispatch fails (`gpu: dispatch failed`); then skip this step.
- Try the steps one at a time on top of the best previous one; record each.
- Measure: `forward_driver` at 16000 tokens, five alternated runs per variant: `attention` ms and total s. Then the 2000-token first token (`03.ids`, `-n 1`, `prefill` line).
- Keep: total 16000-token prompt time -2% or more and the 2000-token prompt not slower than 1%.
- Correctness: `make gputest` (`attn_case` 64 and 600 tokens, with and without window), `make check` (`forward-01`, `forward-02`, `long-1024` to `long-5000`: same argmax and cosine >= 0.999 against the CPU path); `logitcmp` of the 16000-token dumps base against variant: same argmax, cosine >= 0.9999; GEN_TOKENS byte-identical on `02.ids` and `03.ids` (both take the GPU prompt path).
- Do not touch: `src/model.S`, `../lib/attn.S` (job 2), `../lib/threads.S`, `../lib/lib.h` (job 1), other kernels in `gpu.metal`.
- Size: medium.

### GPU decode

#### How `rec` does it

- One dispatch per 8 tokens (`resident_block.py:70`), 36 to 40 threadgroups of 256 threads; grid barrier `sync_all` (`megakernel.py:137-159`): device fence, atomic arrival counter, spin bounded at 10M iterations with an abort flag.
- Phases per layer: norm and q/k/v, q/k norm, rope, cache store (`megakernel.py:873-889`); attention partials (`:892-902`); merge (`:903`); o_proj (`:905`); router (`:912`); routed gate/up (`:926`), down (`:928`); dense gate/up, silu, down (`:933-942`); residual. About 7 barriers per MoE layer; lm_head (`:972`), argmax and the next token's embedding on the GPU (`resident_block.py:12-48`).
- What the barriers save: one kernel launch plus drain per phase (about 340 per token) and the host round trip per token (8 tokens per commit).

#### Measured (`build/gpu_driver models/flint-v1.1 decode`, M4 Pro, after 10 warm-up tokens)

- M1 one `mv` per command buffer, commit and wait: k_proj 512x2048 median 132 us, min 96 us; q_proj 4096x2048 median 116 us, min 96 us.
- M2 N chained `mv` in one buffer (N 1, 8, 64, 400): k_proj same matrix 100, 124, 273, 1182 us, 2.71 us per dispatch; q_proj same matrix 112, 232, 1361, 7873 us, 19.4 us per dispatch (cache-hot, 270 GB/s); a different 512x2048 expert per dispatch 145, 151, 318, 1347 us, 3.0 us per dispatch (218 GB/s). Encoding 400 dispatches on the CPU: 66 to 93 us.
- M3 lm_head 192.2 MB as one `mv`: median 0.902 ms, 213 GB/s (min 0.865 ms, 222 GB/s); CPU 10 threads 0.840 ms, 229 GB/s. 16 q_proj of layers 0-15 chained, 83.9 MB: median 0.511 ms, 164 GB/s.
- M4 simulated token, 1237 `mv`/`rt` dispatches, 1606 MB, no attention, no norms: buffers of at most 512 dispatches and no ordering between dispatches (lower bound) median 8.466 ms (min 8.361, 190 GB/s); commit and wait after each dependent stage (242 per token) median 36.305 ms (150 us per stage).
- M5 CPU lm_head x4 (10 threads) and GPU lm_head x4 at the same time: CPU 139 GB/s, GPU at least 139 GB/s, sum at least 278 GB/s against 229 GB/s CPU alone.

#### Verdict: not worth building in barrier-free form

- Host-ordered decode (commit and wait per stage): 36.3 ms against CPU 9.5 ms.
- Unordered lower bound 8.47 ms: 1.03 ms under the CPU, above `rec` 7.2 to 8.1 ms, before attention, norms and ordering. About 291 ordering points per token (6 per MoE layer) leave at most 3.5 us each to break even with the CPU.
- `mv` streams 164 to 213 GB/s, below the CPU's 226 to 229 GB/s, so the GPU alone does not win on bandwidth.
- CPU plus GPU together gives 278 GB/s (1606 MB in 5.8 ms ideal), but each handoff costs a round trip (96 us minimum); splitting only lm_head saves 0.84 - 192/278 = 0.15 ms minus one round trip, under the 2% bar.
- Beating `rec` needs a resident kernel with grid spin barriers: needs owner approval. The bounded alternative is the staged plan below.

#### Staged design (bounded dispatches only, each stage gated)

- Stage 1, host only: `_gpu_barrier` in `../lib/gpu.S` (`memoryBarrierWithScope:` buffers on the existing concurrent encoder, no shader change; missing today). Extend M4 with a barrier at each dependent stage. Measure the ordered token; stop the whole job if it exceeds 8.8 ms (more than 1 us per barrier).
- Stage 2, `mv` for 0.6 to 5 MB products (fixed grid, loops bounded by `in_dim`): gate M4 unordered at most 7.3 ms (220 GB/s, `rec`'s effective 1606 MB / 7.2 ms = 223 GB/s) and M3 16 q_proj at least 200 GB/s.
- Stage 3, decode glue as separate bounded kernels, each checked against the CPU in `tests/gpu_driver.c`: rmsnorm, q/k norm and rope, cache store, `attn` with n = 1, router top-6 over a fixed 256 inputs, expert weights addressed through ids read from a buffer (no wait), silu, residual. Gate: one commit and wait per token, ordered token at most 8.0 ms, logits cosine at least 0.9999 and same argmax as the CPU.
- Stage 4: argmax over a fixed 150144 and embedding lookup on the GPU, K tokens encoded per command buffer: removes the 0.1 ms round trip per token. Gate: greedy tokens byte-identical to the CPU on `02.ids` and `03.ids`.
- Expected per token: 8.47 + 291 x barrier cost + attention (unmeasured) + 0.1 ms before stage 2; about 7.3 + 0.3 + attention after stage 2 at 1 us per barrier.

### Not chosen

- Draft tokens verified in one block (H5): verifying 4 tokens costs 16.46 ns per row against 5.85 for one (`test_matmul4`, 10 threads, 2.8x) because the int8 kernel's compute ceiling is only 1.35x above memory; routed experts (35% of bytes) are not shared between tokens; a 2-token block after H6 would cost about 1.5x a token and need more than 50% draft acceptance, which is unmeasured and unlikely for chat; the 513-slot sliding ring is also overwritten by rejected drafts.
- Batch path for 2 and 3 inputs (H6): 2 inputs cost 8.205 ns per row and input against 4.115 at 4, but decode never calls it with 2 or 3 inputs, so no headline number moves without H5.
- SME2 rows kernel (H7): decode is at the memory ceiling (229 GB/s real on lm_head) and the NEON kernel's compute is 305 GB/s.
- Serial main-thread work: act quant 0.149, silu 0.110, qk-norm+rope 0.071, residual 0.067, rmsnorm 0.051, kv store 0.042, sampling 0.011 ms per token; each under 1.7%, and the pool versions of act quant and silu were slower or flat.
- lm_head: 0.838 ms at 229 GB/s real, at the ceiling; no row can be skipped.
- Expert-sorted fused gate and up for prompts (`rec` `kernels/m4_max_prefill.py:49-144`): tokens are already grouped per expert on the GPU (`group` stage) and the linear prompt part (1.07 ms per token) is already faster than `rec`.
- Decode attention on the GPU: needs a split-key kernel (a new kernel) and the owner's go; reference `rec` `kernels/megakernel.py:620-693`, `:277-318`, `:890-903`.
- Speed against context length diagram for the README: measurement only, once, after these jobs.

### Not to repeat

- Fewer instructions in `Lq_chunk` (8-row blocks, `tbl` nibble decode, bias out of the loop, `sdot`/`usmmla`, group sums to a stack buffer, 101-instruction inline reduce): compute is 305 GB/s against a 229 GB/s memory ceiling.
- Efficiency cores: `-t 14` 88.18 tok/s against 103.06.
- Single int8 activation instead of main plus residual: changes greedy output.
- Pruning lm_head rows: every row can be the argmax or in the top 20.
- `prfm` 256 bytes ahead inside each row; two blocks ahead (+0.6%); `pldl1keep` one block ahead (+1.5%). One block ahead `pldl2strm` is kept (H1).
- `prfm` on the key and value streams of `_attn_block`: +1.0% at 16000 tokens.
- `POOL_SPIN_ITERS` 0x8000 and 0x20000: within 1%.
- Pool grab of an eighth; job chunks of 4 or 64 rows.
- Router in one pool job with the shared gate and up (H2): +1.13% and +0.15%.
- SiLU and multiply inside the gate+up job (H3): +0.27%.
- Activation quantization on the thread pool: slower (111.0 against 114.7 tok/s).
- Workers prefetching the next stage's weights: +0.2% with 4 lines, slower with 16.
- Grammar-mask request before the forward pass: about 1%.
- CPU attention with `fmlal` (fails the 1e-5 tolerance) or 64-key tiles (cosine 0.999971).
- CPU prompt blocks of 16 tokens.
- GPU: half-precision inputs to `mm` (layer-5 error 2.84e-3), hi+lo half split, 128x64 tiles, one dispatch for all 256 experts, 32 rows per simdgroup in `ms`, `MS_MAX_BATCH` 8 or 32.
- Any persistent or polling GPU kernel (`docs/experiments-gpu.md`, `RISKS.md`).
