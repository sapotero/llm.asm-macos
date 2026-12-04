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

In order. Results of finished jobs are in `docs/experiments-cpu.md` and `docs/experiments-gpu.md`.

### 1. Check decode at a 2000-token prompt

- One run after the 40-block attention split gave 92.07 tok/s; the benchmark before it gave 98.3.
- Measure `ATTN_BLOCKS` 10 against 40 at 2000 tokens, five alternating runs. If 40 is slower there, make the block count depend on the sequence length so that 2000 tokens keep the old split and 16000 tokens keep the new one.

### 2. Ordered dispatches on the GPU (stage 1 of GPU decode)

- Add `_gpu_barrier` to `../lib/gpu.S`: `memoryBarrierWithScope:` on the existing concurrent encoder. No shader change.
- Rerun `build/gpu_driver models/flint-v1.1 decode` with a barrier at each of the 242 dependent stages.
- Stop rule: if the ordered token is above 8.8 ms, GPU decode in bounded form is closed.
- Later stages, each with its own stop rule: a faster `mv` for 0.6 to 5 MB products (all matmuls of a token at most 7.3 ms); norms, rope, cache store, one-token attention, top-6 and SiLU as separate bounded kernels (full token at most 8.0 ms, same argmax as the CPU); argmax and embedding on the GPU with several tokens per command buffer (tokens identical to the CPU).
- A resident kernel with barriers between phases, as in `rec` `kernels/megakernel.py:137-159`, is not started without the owner.

### 3. Attention kernel without the half-to-single conversion

- `../lib/attn.S` converts every 16-bit key and value to fp32 (`fcvtl`, `fcvtl2`) before `fmla`. Decode attention at 16000 tokens reads 83 GB/s, limited by computation, and is 37% of decode time.
- This CPU has FEAT_BF16: `bfdot` multiplies eight 16-bit pairs into fp32 in one instruction and `bfmlalb`/`bfmlalt` do the same for the weighted sum of values.
- Needs the cache stored as BF16 instead of IEEE half, in `src/model.S` and in the GPU kernels that write and read it. Output changes in the last bits.
- First measure in `../lib/tests`: a micro benchmark of the current key and value loops against `bfdot` and `bfmlal` versions on the same data. Do the format change only if the micro benchmark is 20% or more faster.

### 4. Speed against context length, once

- Decode tok/s and first-token time at 1K, 2K, 4K, 8K, 16K, 32K, 64K and 128K tokens, ours and `rec`, one run each.
- One diagram in `README.md` and the numbers below it. Repeat only after a major improvement.

### 5. Serial work on the main thread

- Per token: activation quantization 0.149 ms, SiLU 0.110, q/k norm and rope 0.071, cache store 0.042; 3.9% of a token together.
- Each alone is under 2%. Do them as one job, measured together.

### 6. Server defaults

- Default output limit 4096 tokens in `server/server.mjs`; the model documentation recommends at least 32768 for hard problems, thinking included. Raise the default and the value in `opencode.jsonc`.

### 7. Difference from `rec` on the 2000-token prompt

- Text at temperature 0 differs from `rec` at character 93; the 300-token and 129807-token prompts match. Find the first token where the top two logits swap and how close they are.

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
